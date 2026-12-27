"""Speech for the Claude engine, on the NVIDIA card: hears turns, writes them down, speaks replies.

One websocket per conversation.

In:  binary  the microphone, 24 kHz 16-bit mono
     {"type":"clear"}                              forget what was heard so far
     {"type":"say","id":1,"text":"…","lang":"en"}  speak this, after what's queued
     {"type":"cancel"}                             drop everything still to be spoken
     {"type":"guard"}                              another voice speaks: only tell the user's words from its echo
     {"type":"played","audio":"…","text":"…"}      a piece of what that voice says, base64, and its words if known
Out: {"type":"speech_started"}
     {"type":"maybe"} {"type":"ignored"}           only as a guard: sound that may be the user, and that it wasn't
     {"type":"turn","text":"…"}                    the user finished; "" if there were no words
     {"type":"audio","id":1}                       and then its audio: one binary message, 24 kHz

Silero finds the speech, Parakeet writes it down, Supertonic speaks.
"""
import asyncio
import base64
import json
import logging
import os
import re
import time
import unicodedata
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import soxr
from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed

log = logging.getLogger("speech")

WIRE_RATE = 24000
RATE = 16000
FRAME = 512  # Silero's frame: 32 ms
FRAME_MS = 32
CONTEXT = 64


def _env(name: str, default):
    return type(default)(os.environ.get(name) or default)


START_P, STOP_P = _env("SPEECH_START", 0.5), _env("SPEECH_STOP", 0.35)
# This much speech is a user talking. After the first question it takes words too, so noise or an echo doesn't stop a reply: see `Words`.
START_MS = _env("START_MS", 96)
# A pause this long is written down; the turn ends after a longer one, depending on whether it sounds finished.
PEEK_MS, END_MS, UNFINISHED_END_MS = _env("PEEK_MS", 288), _env("END_MS", 480), _env("UNFINISHED_END_MS", 1100)
MAX_TURN_MS = 60000
# Sound that may only be noise, or the reply itself coming back: how often it's checked for words, and how much is kept.
CHECK_MS, UNSURE_MS = 256, 4000
# The device plays a reply a little later than it's sent.
ECHO_LAG_S = 0.4
# As a guard, the other voice is written down in pieces this long.
PIECE_S = 2.0
PREROLL_FRAMES = 12
# Tried in this order: Ultra gets more of the words right, above all in Hungarian and in noise; v3 is the fallback.
PARAKEETS = [
    ("Masterx/parakeet-tdt-0.6b-ultra-onnx", "99b09f030a5a6efeaa13cf2cf54592100ce2c3f1"),
    ("istupakov/parakeet-tdt-0.6b-v3-onnx", None),
]
if _env("SPEECH_PARAKEET", "ultra") == "v3":
    PARAKEETS = PARAKEETS[1:]
MODELS = Path(_env("HF_HOME", "models"))
VOICE, STEPS, SPEED = _env("SPEECH_VOICE", "F1"), _env("SPEECH_STEPS", 8), _env("SPEECH_SPEED", 1.05)

HANGING = set(
    "and but or so because if the a an to of for with in on at is are my your that which how um uh er hmm like "
    "és de vagy mert hogy ha a az egy meg is hát ami aki amikor szóval ö öö hm".split()
)


def finished(text: str) -> bool:
    """Whether the words sound like a whole turn, not a pause in the middle of one."""
    words = re.findall(r"\w+", text.lower())
    if not words:
        return True
    return text.rstrip()[-1:] in ".?!" and words[-1] not in HANGING


# What noise is written down as.
HUMS = set("m mm mmm hm hmm mhm uh um uhm ah oh eh er oo om hu a o".split())
# One of these is enough to stop a reply, if it isn't the reply's own.
STOPS = set("stop wait enough cancel allj varj eleg".split())
NUMBERS = set(
    "zero one two three four five six seven eight nine ten twenty thirty forty fifty sixty seventy eighty ninety hundred "
    "percent degree degrees nulla egy ket ketto harom negy ot hat het nyolc kilenc tiz husz harminc negyven otven hatvan "
    "hetven nyolcvan kilencven szaz szazalek fok".split()
)


class Words:
    """What was heard, set against what was being said: noise has no words, an echo has only the reply's own."""

    def __init__(self, heard: str, said: str = "") -> None:
        self.heard = heard
        words = [(self._plain(m[0]), m.start()) for m in re.finditer(r"\w+", heard)]
        self.spans = [(word, at) for word, at in words if word not in HUMS]
        self.said = re.findall(r"\w+", self._plain(said))
        self.run_together = "".join(self.said)

    @staticmethod
    def _plain(text: str) -> str:
        """Without accents, which a misheard echo often gets wrong."""
        return "".join(c for c in unicodedata.normalize("NFD", text.lower()) if not unicodedata.combining(c))

    @staticmethod
    def _alike(a: str, b: str) -> bool:
        if a == b:
            return True
        if min(len(a), len(b)) < 3:
            return False
        return a.startswith(b) or b.startswith(a) or SequenceMatcher(None, a, b).ratio() >= 0.7

    def _echo(self, word: str) -> bool:
        return (len(word) > 4 and word in self.run_together) or any(self._alike(word, w) for w in self.said)

    def new(self) -> list[str]:
        """The words that aren't the reply's."""
        return [word for word, _ in self.spans if not self._echo(word)]

    def stops(self) -> bool:
        return any(word in STOPS for word in self.new())

    def over_reply(self, cut_short: bool = False) -> bool:
        """Whether the user is talking over the reply: the latest words are nearly all theirs, or tell it to stop.

        An echo is misheard here and there, above all where a piece of it starts or ends (`cut_short`), and in numbers.
        """
        if self.stops():
            return True
        new = self.new()
        words = [word for word, _ in (self.spans[:-1] if cut_short else self.spans)]
        # The second is for a longer question, which shares its "the" and "from" with the reply.
        for latest, all_new, sure in ((words[-4:], 3, 2), (words[-8:], 4, 4)):
            latest = [word for word in latest if word in new]
            if len(latest) >= all_new and sum(len(w) > 2 and w.isalpha() and w not in NUMBERS for w in latest) >= sure:
                return True
        return False

    def without_echo(self) -> str:
        """The text without the piece of the reply it starts with, if it does."""
        longest = 0
        for start in range(len(self.said)):
            n = 0
            while n < len(self.spans) and start + n < len(self.said) and self._alike(self.spans[n][0], self.said[start + n]):
                n += 1
            longest = max(longest, n)
        if 2 <= longest < len(self.spans):
            return self.heard[self.spans[longest][1] :]
        return self.heard


def parakeet(repo: str, revision: str | None) -> Path:
    """The folder with this Parakeet's files, downloaded the first time.

    Plain files, not the Hugging Face cache: there the big model's second file
    is a link into another folder, which onnxruntime refuses to follow.
    """
    from huggingface_hub import snapshot_download

    folder = MODELS / repo.split("/")[1]
    if not folder.exists():
        log.info("downloading %s (2.5 GB)", repo)
        partial = folder.with_name(folder.name + ".partial")
        snapshot_download(repo, revision=revision, local_dir=partial, ignore_patterns=["*int8*", "*fp16*"])
        partial.rename(folder)  # so a download cut short isn't taken for the model
    return folder


def load_parakeet(providers: list):
    """The first Parakeet that downloads, loads and runs."""
    import onnx_asr

    for repo, revision in PARAKEETS:
        try:
            asr = onnx_asr.load_model("nemo-parakeet-tdt-0.6b-v3", parakeet(repo, revision), providers=providers)
            asr.recognize(np.zeros(RATE, dtype=np.float32), sample_rate=RATE)
            log.info("using %s", repo)
            return asr
        except Exception:
            if repo == PARAKEETS[-1][0]:
                raise
            log.exception("%s didn't work, trying the next one", repo)


class Models:
    def __init__(self) -> None:
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from supertonic import TTS

        cuda = "CUDAExecutionProvider" in ort.get_available_providers()
        gpu = [("CUDAExecutionProvider", {"arena_extend_strategy": "kSameAsRequested", "cudnn_conv_algo_search": "HEURISTIC"})]
        providers = (gpu if cuda else []) + ["CPUExecutionProvider"]
        self.asr = load_parakeet(providers)
        self.tts = TTS()
        if cuda:
            # supertonic only takes providers by name, and loads on the processor otherwise.
            for part in ("dp_ort", "text_enc_ort", "vector_est_ort", "vocoder_ort"):
                path = str(getattr(self.tts.model, part)._model_path)
                setattr(self.tts.model, part, ort.InferenceSession(path, providers=providers))
        self.on_gpu = cuda and "CUDAExecutionProvider" in self.tts.model.vocoder_ort.get_providers()
        self.voice = self.tts.get_voice_style(VOICE)
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        self.vad = ort.InferenceSession(
            hf_hub_download("onnx-community/silero-vad", "onnx/model.onnx"), options, providers=["CPUExecutionProvider"]
        )
        self.sample_rate = self.tts.sample_rate

    def hear(self, audio: np.ndarray) -> str:
        return (self.asr.recognize(audio, sample_rate=RATE) or "").strip()

    def say(self, text: str, lang: str) -> bytes:
        wav, _ = self.tts.synthesize(text, voice_style=self.voice, lang=lang, total_steps=STEPS, speed=SPEED)
        wav = soxr.resample(np.asarray(wav, dtype=np.float32).reshape(-1), self.sample_rate, WIRE_RATE)
        # The silence it starts with only delays the reply; a little after it keeps sentences apart.
        loud = np.flatnonzero(np.abs(wav) > 0.01)
        if len(loud):
            wav = wav[max(0, loud[0] - WIRE_RATE // 50) : loud[-1] + WIRE_RATE // 5]
        return (np.clip(wav, -1, 1) * 32767).astype("<i2").tobytes()

    def warm_up(self) -> None:
        for lang, text in (("en", "Hello."), ("hu", "Kérlek, kapcsold le a konyhában a lámpát, és mondd el, mi van."), ("en", "That's a good question, so let me think about it for a second before I answer.")) * 2:
            pcm = np.frombuffer(self.say(text, lang), dtype="<i2").astype(np.float32) / 32768
            self.hear(soxr.resample(pcm, WIRE_RATE, RATE))


class Vad:
    """Silero, frame by frame."""

    def __init__(self, session) -> None:
        self._session = session
        self.reset()

    def reset(self) -> None:
        self._state = np.zeros((2, 1, 128), np.float32)
        self._context = np.zeros(CONTEXT, np.float32)

    def __call__(self, frame: np.ndarray) -> float:
        x = np.concatenate([self._context, frame])[None]
        out, self._state = self._session.run(None, {"input": x, "state": self._state, "sr": np.array(RATE, np.int64)})
        self._context = frame[-CONTEXT:]
        return float(out[0, 0])


class Conversation:
    def __init__(self, ws, models: Models, ears: ThreadPoolExecutor, mouth: ThreadPoolExecutor) -> None:
        self.ws, self.models, self.ears, self.mouth = ws, models, ears, mouth
        self.vad = Vad(models.vad)
        self.resampler = soxr.ResampleStream(WIRE_RATE, RATE, 1, dtype="float32")
        self.to_say: asyncio.Queue = asyncio.Queue()
        self.said = 0  # bumped by a cancel: what was asked for before it isn't sent
        self.playing_until = 0.0
        self.sayings: deque = deque(maxlen=500)  # [from, until, words] of each sentence sent
        self.guarding = False
        self.piece: list[bytes] = []
        self.piece_from = 0.0
        self.noting: set[asyncio.Task] = set()
        self.clear()

    def clear(self) -> None:
        self.answering = self.guarding  # from the first question on, only words count as a user talking
        self.resampler.clear()
        self.vad.reset()
        self.rest = np.zeros(0, np.float32)
        self.preroll: deque = deque(maxlen=PREROLL_FRAMES)
        self.turn: list[np.ndarray] = []
        self.talking = self.unsure = False
        self.speech_ms = self.silence_ms = 0
        self.peek: asyncio.Future | None = None
        self.check: asyncio.Future | None = None
        self.checked_ms = self.seen = 0

    async def mic(self, pcm: bytes) -> None:
        audio = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
        self.rest = np.concatenate([self.rest, self.resampler.resample_chunk(audio)])
        while len(self.rest) >= FRAME:
            frame, self.rest = self.rest[:FRAME], self.rest[FRAME:]
            await self.frame(frame)

    async def frame(self, frame: np.ndarray) -> None:
        p = self.vad(frame)
        if not self.talking:
            self.preroll.append(frame)
            # Speech counts up and silence counts it down, so one soft frame doesn't start over.
            self.speech_ms = self.speech_ms + FRAME_MS if p >= START_P else max(0, self.speech_ms - FRAME_MS)
            if self.speech_ms >= START_MS:
                self.talking = True
                self.silence_ms = 0
                self.turn = list(self.preroll)
                self.preroll.clear()
                self.began = time.monotonic() - len(self.turn) * FRAME_MS / 1000
                self.unsure = self.answering
                self.check, self.checked_ms, self.seen = None, CHECK_MS, 0
                if not self.unsure:
                    await self.send({"type": "speech_started"})
                elif self.guarding:
                    await self.send({"type": "maybe"})
            return
        self.turn.append(frame)
        if self.unsure:
            await self.look_for_words()
        if p >= (START_P if self.silence_ms else STOP_P):
            self.silence_ms = 0
            self.peek = None
        else:
            self.silence_ms += FRAME_MS
        full = len(self.turn) * FRAME_MS >= MAX_TURN_MS
        if self.peek is None and (self.silence_ms >= PEEK_MS or full):
            audio = np.concatenate(self.turn)
            self.peek = asyncio.get_running_loop().run_in_executor(self.ears, self.models.hear, audio)
        if self.peek is None or (self.silence_ms < END_MS and not full):
            return
        text = await self.peek
        if full or self.silence_ms >= (END_MS if finished(text) else UNFINISHED_END_MS):
            length = len(self.turn) * FRAME_MS / 1000
            log.info("heard %.1f s, ended after %d ms of silence", length, self.silence_ms)
            words = Words(text, self.said_since(self.began))
            if self.unsure:
                # What began after the reply can't be its echo: then one word will do.
                if not (words.new() if self.began > self.playing_until else words.over_reply()):
                    log.info("ignored it: %s", "only the reply's own words" if words.spans else "no words")
                    self.clear_turn()
                    if self.guarding:
                        await self.send({"type": "ignored"})
                    return
                await self.send({"type": "speech_started"})
            self.clear_turn()
            self.answering = self.answering or bool(words.spans)
            await self.send({"type": "turn", "text": words.without_echo()})

    async def look_for_words(self) -> None:
        """While a reply is made or spoken: say that the user is talking only once there are words of theirs."""
        if self.check is not None and self.check.done():
            # Twice in a row: a piece of the reply cut off in the middle of a word is easily misheard, but only once.
            words = Words(self.check.result(), self.said_since(self.began))
            self.seen = self.seen + 1 if words.over_reply(cut_short=True) else 0
            self.check = None
            if self.seen >= 2 or words.stops():
                self.unsure = False
                await self.send({"type": "speech_started"})
                return
        self.checked_ms += FRAME_MS
        if self.check is None and self.checked_ms >= CHECK_MS:
            self.checked_ms = 0
            self.check = asyncio.get_running_loop().run_in_executor(self.ears, self.models.hear, np.concatenate(self.turn))
        extra = len(self.turn) - UNSURE_MS // FRAME_MS
        if extra > 0:
            del self.turn[:extra]
            self.began += extra * FRAME_MS / 1000

    def said_since(self, when: float) -> str:
        """What a sound that began then may be an echo of."""
        now = time.monotonic()
        return " ".join(words for start, until, words in self.sayings if start <= now and until + ECHO_LAG_S >= when)

    def played(self, audio: bytes, text: str) -> None:
        """As a guard: note what the other voice says, and when. It comes faster than it's played."""
        now = time.monotonic()
        start = max(now, self.playing_until)
        self.playing_until = start + len(audio) / 2 / WIRE_RATE
        if text:  # it comes about when its audio does
            self.sayings.append([start - 3, self.playing_until + 6, text])
        if not self.piece:
            self.piece_from = start
        self.piece.append(audio)
        if self.playing_until - self.piece_from >= PIECE_S or not audio:
            whole, self.piece = b"".join(self.piece), []
            if whole:
                self.note_later([self.piece_from, self.playing_until, ""], whole)

    def note_later(self, saying: list, audio: bytes) -> None:
        self.sayings.append(saying)
        noting = asyncio.create_task(self.note_words(saying, audio))
        self.noting.add(noting)
        noting.add_done_callback(self.noting.discard)

    async def note_words(self, saying: list, audio: bytes) -> None:
        """Add how the sentence is written down when it's heard: "21°C" comes back as "twenty-one degrees"."""
        pcm = np.frombuffer(audio, dtype="<i2").astype(np.float32) / 32768
        try:
            heard = await asyncio.get_running_loop().run_in_executor(
                self.ears, lambda: self.models.hear(soxr.resample(pcm, WIRE_RATE, RATE))
            )
        except Exception:
            log.exception("couldn't write down what was said")
            return
        saying[2] += " " + heard

    def clear_turn(self) -> None:
        self.turn, self.talking, self.unsure, self.peek, self.check = [], False, False, None, None
        self.speech_ms = self.silence_ms = 0

    async def send(self, message: dict, audio: bytes | None = None) -> None:
        await self.ws.send(json.dumps(message, ensure_ascii=False))
        if audio is not None:
            await self.ws.send(audio)

    async def speak(self) -> None:
        while True:
            said, message = await self.to_say.get()
            if said != self.said:
                continue
            started = time.monotonic()
            try:
                audio = await asyncio.get_running_loop().run_in_executor(
                    self.mouth, self.models.say, message["text"], message.get("lang", "en")
                )
            except Exception:
                log.exception("couldn't say %d characters", len(message["text"]))
                audio = b""
            if said != self.said:
                continue
            now = time.monotonic()
            length = len(audio) / 2 / WIRE_RATE
            saying = [max(now, self.playing_until), max(now, self.playing_until) + length, message["text"]]
            self.playing_until = saying[1]
            log.info("said %.1f s in %d ms", length, (now - started) * 1000)
            await self.send({"type": "audio", "id": message["id"]}, audio)
            if audio:
                self.note_later(saying, audio)

    async def run(self) -> None:
        speaking = asyncio.create_task(self.speak())
        try:
            async for message in self.ws:
                if isinstance(message, bytes):
                    await self.mic(message)
                    continue
                data = json.loads(message)
                if data["type"] == "say":
                    self.to_say.put_nowait((self.said, data))
                elif data["type"] == "cancel":
                    self.said += 1
                    self.playing_until = 0.0
                    self.piece = []
                    now = time.monotonic()
                    for saying in self.sayings:
                        saying[1] = min(saying[1], now)
                elif data["type"] == "clear":
                    self.clear()
                elif data["type"] == "guard":
                    self.guarding = self.answering = True
                elif data["type"] == "played":
                    self.played(base64.b64decode(data.get("audio", "")), data.get("text", ""))
        except ConnectionClosed:
            pass
        finally:
            speaking.cancel()


async def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    for noisy in ("websockets", "httpx", "supertonic"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    started = time.monotonic()
    log.info("loading the models")
    models = Models()
    models.warm_up()
    log.info("ready in %.0f s, on the %s, voice %s", time.monotonic() - started, "GPU" if models.on_gpu else "processor", VOICE)
    ears, mouth = ThreadPoolExecutor(1), ThreadPoolExecutor(1)
    async with serve(
        lambda ws: Conversation(ws, models, ears, mouth).run(), "0.0.0.0", _env("SPEECH_PORT", 8766), max_size=None, compression=None
    ):
        await asyncio.Future()


if __name__ == "__main__":
    asyncio.run(main())
