"""The Grok engine: one Grok speech-to-speech session (grok-voice-*).

Grok's API follows OpenAI's Realtime API, so this is RealtimeSession with what
differs: the session's settings, web and X search running on Grok's side, and
what happens when the user talks over a reply.
"""
import asyncio
import base64
import logging
import re
import time

from app import prompts
from app.guard import Guard
from app.realtime import RealtimeSession
from app.session import SessionSetup

logger = logging.getLogger(__name__)

# Said on its own, this takes the wake back. The device's own "stop" only works
# once a reply is playing, and Grok would answer it like any other question.
NEVER_MIND = re.compile(
    r"(?:(?:oh|ah|um|uh|hey|no|sorry|actually|ok|okay|alexa|grok|jarvis|claude) )*"
    r"(?:(?:stop|never ?mind|cancel(?: that)?|forget (?:it|about it|that)|nothing|go away|shut up|be quiet"
    r"|mégsem?|semmi|hagyjuk|hagyd|állj)(?: |$))+"
    r"(?:please|thanks|thank you|now|alexa|grok|jarvis|claude|köszi|köszönöm)?"
)


class Heard:
    """What was said with Grok lately, by whom, which outlives the sessions: Grok starts each one knowing nothing.

    The user's side is there only if it's transcribed (log_what_you_say).
    """

    MAX_LINES = 24
    MAX_CHARS = 600  # of one line

    def __init__(self) -> None:
        self.lines: list[dict] = []
        self._used = 0.0

    def user_spoke(self, item_id: str) -> None:
        """Keep the turn's place: its words may come after the reply to it."""
        self._add("The user", "", item_id)

    def user_said(self, item_id: str, text: str) -> None:
        for line in reversed(self.lines):
            if item_id and line["id"] == item_id:
                line["text"] = text
                return
        self._add("The user", text, item_id)

    def replied(self, text: str, cut: bool) -> None:
        if text:
            self._add("You", text + (" … (the user cut in)" if cut else ""), "")

    def _add(self, who: str, text: str, item_id: str) -> None:
        self.lines = [*self.lines, {"who": who, "text": text, "id": item_id}][-self.MAX_LINES :]
        self._used = time.monotonic()

    def recall(self, max_age_s: float) -> str:
        """For the instructions of a new session; "" if it's too long ago."""
        if time.monotonic() - self._used > max_age_s:
            self.lines = []
        said = [f"{line['who']}: {line['text'][: self.MAX_CHARS]}" for line in self.lines if line["text"]]
        return "\n".join([prompts.EARLIER, *said]) if said else ""


def _words(text: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", text.lower()).split())



class GrokSession(RealtimeSession):
    TRANSCRIPTION_MODEL = "grok-transcribe"
    # An error this soon after a response.cancel is taken as "nothing to
    # cancel": Grok's error codes for that aren't documented.
    CANCEL_RACE_S = 2.0
    GUARD_TIMEOUT_S = 2.0

    def __init__(self, *args, heard: Heard, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._heard = heard
        self._cancelled_at = float("-inf")
        s = self.settings
        self._guard = (
            Guard(s.speech_url, self._talked_over, self._said_over) if s.speech_url and s.interrupt_response else None
        )
        self._words_playing = ""  # of the reply, not yet given to the guard

    async def connect(self, timeout: float) -> None:
        if self._guard is not None:
            await asyncio.gather(super().connect(timeout), self._guard.open(self.GUARD_TIMEOUT_S))
        else:
            await super().connect(timeout)

    async def close(self) -> None:
        if self._guard is not None:
            await self._guard.close()
        await super().close()

    async def send_audio(self, audio: bytes) -> None:
        await super().send_audio(audio if self._guard is None else await self._guard.for_grok(audio))

    async def clear_input(self) -> None:
        if self._guard is not None:
            await self._guard.clear()
        await super().clear_input()

    async def interrupt(self) -> None:
        if self._guard is not None:
            await self._guard.stopped()
        await super().interrupt()

    async def _talked_over(self) -> None:
        """The speech server hears the user over the reply."""
        await self._guard.stopped()
        if self._response_id is not None:
            await self._cancel_response()
        self._events.user_started()

    async def _said_over(self, text: str) -> None:
        """What they said, which Grok didn't hear."""
        self._events.user_stopped()
        if not re.search(r"\w", text):
            self._events.turn_failed("heard no words")
            return
        if self.settings.log_what_you_say:
            logger.info(f"🗣️ user, over the reply: {text}")
        if NEVER_MIND.fullmatch(_words(text)):
            await self._events.dismissed()
            return
        self._heard.user_said("", text)
        await self._send({
            "type": "conversation.item.create",
            "item": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": text}]},
        })
        await self._send({"type": "response.create"})

    async def _on_response_output_audio_delta(self, event: dict) -> None:
        await super()._on_response_output_audio_delta(event)
        if self._guard is not None and event.get("response_id") not in self._cancelled:
            words, self._words_playing = self._words_playing, ""
            await self._guard.playing(base64.b64decode(event.get("delta", "")), words)

    async def _on_response_output_audio_transcript_delta(self, event: dict) -> None:
        await super()._on_response_output_audio_transcript_delta(event)
        self._words_playing += event.get("delta", "")

    def _session_config(self, setup: SessionSetup) -> dict:
        s = self.settings
        pcm = {"type": "audio/pcm", "rate": 24000}
        turn_detection: dict = {"type": "server_vad"}
        # Grok's guide doesn't document these, so they're sent only when set.
        for name, value in (
            ("threshold", s.grok_vad_threshold),
            ("silence_duration_ms", s.grok_vad_silence_ms),
        ):
            if value is not None:
                turn_detection[name] = value
        audio_input: dict = {"format": pcm}
        if s.log_what_you_say:
            audio_input["transcription"] = {"model": self.TRANSCRIPTION_MODEL}
        tools = list(setup.tools.definitions)
        if s.enable_web_search:
            search: dict = {"type": "web_search"}
            home = setup.home
            location = {
                key: value
                for key, value in (("city", home.town), ("country", home.country), ("timezone", home.time_zone))
                if value
            }
            if location:
                search["location"] = location
            tools.append(search)
        if s.enable_x_search:
            tools.append({"type": "x_search"})
        return {
            "voice": s.voice,
            "instructions": "\n\n".join(filter(None, (
                prompts.grok(s, setup.home), prompts.HEARING, prompts.clock(setup.home.time_zone),
                self._heard.recall(s.grok_remember_s),
            ))),
            "reasoning": {"effort": s.reasoning_effort},
            "turn_detection": turn_detection,
            "audio": {"input": audio_input, "output": {"format": pcm, "speed": s.speed}},
            "tools": tools,
        }

    async def _on_input_audio_buffer_speech_started(self, event: dict) -> None:
        # Grok stops its reply by itself when the user talks over it; audio of
        # that reply still on its way must not play after the user's words.
        if self._response_id is not None:
            logger.info("✋ talked over: dropping the rest of the reply")
            self._cancelled.add(self._response_id)
        if self._guard is not None:
            await self._guard.stopped()
        await super()._on_input_audio_buffer_speech_started(event)

    async def _on_response_created(self, event: dict) -> None:
        await super()._on_response_created(event)
        # A reply to a "never mind" may only now be starting.
        await self._kill_racing_response()

    async def _on_conversation_item_input_audio_transcription_completed(self, event: dict) -> None:
        await super()._on_conversation_item_input_audio_transcription_completed(event)
        text = (event.get("transcript") or "").strip()
        if NEVER_MIND.fullmatch(_words(text)):
            await self._events.dismissed()
        else:
            self._heard.user_said(event.get("item_id") or "", text)

    async def _on_input_audio_buffer_committed(self, event: dict) -> None:
        if item_id := event.get("item_id"):
            self._heard.user_spoke(item_id)

    async def _on_response_done(self, event: dict) -> None:
        cut = (event.get("response") or {}).get("id") in self._cancelled
        self._heard.replied(self._reply_text.strip(), cut)
        self._words_playing = ""
        await super()._on_response_done(event)

    async def _cancel_response(self) -> None:
        self._cancelled_at = time.monotonic()
        await super()._cancel_response()

    async def _on_error(self, event: dict) -> None:
        if self._configured.is_set() and time.monotonic() - self._cancelled_at < self.CANCEL_RACE_S:
            logger.warning(f"⚠️ error right after a cancel, ignored: {event.get('error')}")
            return
        await super()._on_error(event)
