"""Speech for the Claude engine, on the NVIDIA card: hears turns, writes them down, speaks replies.

One websocket per conversation.

In:  binary  the microphone, 24 kHz 16-bit mono
     {"type":"clear"}                              forget what was heard so far
     {"type":"say","id":1,"text":"…","lang":"en"}  speak this, after what's queued
     {"type":"cancel"}                             drop everything still to be spoken
Out: {"type":"speech_started"}
     {"type":"turn","text":"…"}                    the user finished; "" if there were no words
     {"type":"audio","id":1}                       and then its audio: one binary message, 24 kHz

Silero finds the speech, Parakeet writes it down, Supertonic speaks.
"""
import asyncio
import json
import logging
import os
import re
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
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
# This much speech is a user talking; while a reply plays it takes more, so a cough or an echo doesn't stop it.
START_MS, START_WHILE_SPEAKING_MS = _env("START_MS", 96), _env("START_WHILE_SPEAKING_MS", 256)
# A pause this long is written down; the turn ends after a longer one, depending on whether it sounds finished.
PEEK_MS, END_MS, UNFINISHED_END_MS = _env("PEEK_MS", 288), _env("END_MS", 480), _env("UNFINISHED_END_MS", 1100)
MAX_TURN_MS = 60000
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
        self.clear()

    def clear(self) -> None:
        self.resampler.clear()
        self.vad.reset()
        self.rest = np.zeros(0, np.float32)
        self.preroll: deque = deque(maxlen=PREROLL_FRAMES)
        self.turn: list[np.ndarray] = []
        self.talking = False
        self.speech_ms = self.silence_ms = 0
        self.peek: asyncio.Future | None = None
        self.peeked_at = 0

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
            needed = START_WHILE_SPEAKING_MS if time.monotonic() < self.playing_until else START_MS
            if self.speech_ms >= needed:
                self.talking = True
                self.silence_ms = 0
                self.turn = list(self.preroll)
                self.preroll.clear()
                await self.send({"type": "speech_started"})
            return
        self.turn.append(frame)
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
            self.clear_turn()
            await self.send({"type": "turn", "text": text})

    def clear_turn(self) -> None:
        self.turn, self.talking, self.peek = [], False, None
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
            self.playing_until = max(now, self.playing_until) + length
            log.info("said %.1f s in %d ms", length, (now - started) * 1000)
            await self.send({"type": "audio", "id": message["id"]}, audio)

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
                elif data["type"] == "clear":
                    self.clear()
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
