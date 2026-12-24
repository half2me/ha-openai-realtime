"""The Grok engine: one Grok speech-to-speech session (grok-voice-*).

Grok's API follows OpenAI's Realtime API, so this is RealtimeSession with what
differs: the session's settings, web and X search running on Grok's side, and
what happens when the user talks over a reply.
"""
import logging
import time

from app import prompts
from app.realtime import RealtimeSession
from app.session import SessionSetup

logger = logging.getLogger(__name__)


class GrokSession(RealtimeSession):
    TRANSCRIPTION_MODEL = "grok-transcribe"
    # An error this soon after a response.cancel is taken as "nothing to
    # cancel": Grok's error codes for that aren't documented.
    CANCEL_RACE_S = 2.0

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._cancelled_at = float("-inf")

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
            "instructions": f"{prompts.grok(s, setup.home)}\n\n{prompts.HEARING}\n\n{prompts.clock(setup.home.time_zone)}",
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
        await super()._on_input_audio_buffer_speech_started(event)

    async def _cancel_response(self) -> None:
        self._cancelled_at = time.monotonic()
        await super()._cancel_response()

    async def _on_error(self, event: dict) -> None:
        if self._configured.is_set() and time.monotonic() - self._cancelled_at < self.CANCEL_RACE_S:
            logger.warning(f"⚠️ error right after a cancel, ignored: {event.get('error')}")
            return
        await super()._on_error(event)
