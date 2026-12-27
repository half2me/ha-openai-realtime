"""The voice agent: the device's conversations, carried out by OpenAI sessions.

One OpenAI session per conversation. A session opens when the device wakes (or
mic audio arrives with none open), holding the mic audio until OpenAI has
configured it. What the session is configured with that comes from Home
Assistant, its tools and language, is read while it connects to OpenAI, so
each session has Home Assistant as it is then. Once the conversation on the
device has ended, and nothing has happened since for the idle timeout, the
session closes. A connection that dies ends the session; the next wake opens a
new one.

The conversation on the device runs from a wake (or mic audio) until it sends
`flush` (a follow-up window closed without speech), `interrupt`, or
disconnects, or until `idle` when no follow-up window will open. As a
fallback, once `idle` has been sent, it ends when its follow-up window would
have.

The conversation is the session's: OpenAI holds it, and it ends with the
session. At a wake once a session that has an age limit nears it, the add-on
rolls over to a new one, so a turn isn't cut off by the limit; the new session
starts afresh, as one after a lost connection does.

The model can also speak unasked, when an automation asks (app/event_bus.py):
an announcement, or the start of a conversation. That waits until the device
is free, and then goes like a reply, opening a session if none is open.

The session itself, the connection to OpenAI and what its events mean, is the
engine's (app/session.py); the agent owns the rest.
"""
import asyncio
import enum
import json
import logging
import time
from typing import Awaitable, Callable, Optional

from openai import AsyncOpenAI

from app.audio import OPENAI_RATE, InputResampler, ReplyAudio, SessionRecording
from app.config import Settings
from app.device import DeviceServer
from app import prompts
from app.phases import PhaseTracker, TurnLiveness
from app.claude_chat import ClaudeSession, Memory
from app.config import wake_word_key
from app.grok import GrokSession, Heard
from app.live import LiveSession
from app.realtime import RealtimeSession
from app.session import Session, SessionFailed, SessionSetup
from app.tls import server_context
from app.tools import Tools

logger = logging.getLogger(__name__)

_INPUT_BYTES_PER_S = OPENAI_RATE * 2


class SessionState(enum.Enum):
    CLOSED = "closed"
    OPENING = "opening"
    OPEN = "open"
    CLOSING = "closing"


class Agent:
    # How long a new session may take to connect and be configured.
    OPEN_TIMEOUT_S = 10.0
    # A wake rolls a session this old over to a new one, ahead of the 60-min cap.
    ROLLOVER_AGE_S = 50 * 60
    # Mic audio held while a session opens; older audio is dropped beyond this.
    BUFFER_LIMIT_S = 10.0
    IDLE_CHECK_S = 1.0
    CLAUDE_IDLE_S = 60
    IDLE_UNSTICK_COOLDOWN_S = 2.0
    # The device holds a follow-up window for up to this long while its reply
    # audio drains, then opens it; this much more covers the network.
    PLAYBACK_DRAIN_FALLBACK_S = 3.0
    FOLLOW_UP_MARGIN_S = 1.0
    # How long an automation's request waits for the device to be free.
    SPEAK_WAIT_S = 120.0
    SPEAK_POLL_S = 0.2
    # How long the model has to begin speaking once asked; then the request is given up.
    SPEAK_START_TIMEOUT_S = 15.0
    # How long the device listens after a conversation an automation started,
    # when follow-up windows are off: that conversation wants an answer.
    STARTED_CONVERSATION_LISTEN_MS = 8000
    # How long a reply spoken unasked may take to play, once begun.
    SPEAK_FINISH_TIMEOUT_S = 300.0
    # The phase sent to the device, as an Assist satellite's state.
    SATELLITE_STATE = {"listening": "listening", "thinking": "processing", "replying": "responding", "idle": "idle"}
    # A cancelled tool's result: the call may or may not have taken effect.
    TOOL_STOPPED = "Stopped: the user said stop before this finished, so it may or may not have taken effect."
    # How a request to speak unasked went.
    SPOKEN = "spoken"
    STOPPED = "stopped"
    DROPPED = "dropped"
    FAILED = "failed"

    def __init__(
        self, settings: Settings, client: AsyncOpenAI, session_setup: Callable[[], Awaitable[SessionSetup]]
    ):
        self.settings = settings
        self._client = client
        self._session_setup = session_setup
        # The open session's tools.
        self._tools = Tools()
        self.device = DeviceServer(
            settings.websocket_host,
            settings.websocket_port,
            secret=settings.device_secret,
            tls=server_context(settings.tls_dir),
            hello={
                "follow_up_ms": settings.follow_up_ms,
                "follow_up_open_delay_ms": settings.follow_up_open_delay_ms,
                "wake_open_delay_ms": settings.wake_open_delay_ms,
                "playback_prebuffer_ms": settings.playback_prebuffer_ms,
                "mic_while_replying": not settings.mute_mic_while_speaking,
            },
            handler=self,
        )
        self._liveness = TurnLiveness()
        self.phases = PhaseTracker(
            send_phase=self._send_phase,
            liveness=self._liveness,
            idle_debounce_s=settings.phase_idle_debounce_s,
            on_idle=self._device_went_idle,
            on_real_speech=self._real_speech,
        )
        # Which engine the next session is: the wake word may choose Claude.
        self._engine = settings.engine
        self._claude_memory = Memory()
        self._grok_heard = Heard()
        if settings.engine == "grok":
            # Grok searches the web without saying so: give it longer than a
            # turn that shows its tools before calling the turn dead.
            self.phases.THINKING_TIMEOUT_S = 40.0
        self._reply = ReplyAudio(self._play_chunk, self._reply_started, self._reply_stopped)
        self._resampler = InputResampler(settings.device_input_rate)

        self._session: Optional[Session] = None
        self._recording: Optional[SessionRecording] = None
        self._state = SessionState.CLOSED
        self._opened_at = 0.0
        self._last_activity = 0.0
        self._buffered_audio: list[bytes] = []
        self._buffered_bytes = 0
        self._wake_while_closing = False
        # A wake that no speech has followed yet: the user wants a session now.
        self._awaiting_speech = False
        # Until when the conversation on the device lasts: forever while it
        # listens or a turn runs; a moment that has passed once it has ended.
        self._engaged_until = 0.0
        # A stop since the wake: the next `idle` opens no follow-up window.
        self._stopped = False
        self._deaf = False
        # The follow-up window the device was told to open after the reply
        # the model speaks unasked; None for the usual one.
        self._speak_listen_ms: Optional[int] = None
        # One request to speak at a time; set when the reply it asked for starts.
        self._speak_lock = asyncio.Lock()
        self._reply_began = asyncio.Event()
        # Resolves with how the reply spoken unasked ended, while one is under way.
        self._unasked_end: Optional[asyncio.Future] = None
        # Told the conversation's state, as an Assist satellite's, and whether
        # the device is connected: whenever either changes.
        self.on_state: Callable[[str, bool], None] = lambda state, connected: None
        # Told the device's MAC address when it connects (firmware 1.5.0 and later).
        self.on_device: Callable[[str], None] = lambda mac: None
        self._satellite_state = "idle"
        self._open_task: Optional[asyncio.Task] = None
        self._idle_task: Optional[asyncio.Task] = None
        self._tasks: set[asyncio.Task] = set()

        # Tool calls of the response being generated, as (call_id, task, the
        # stops before it): a stop after a call means its result goes unanswered.
        self._tool_calls: list[tuple[str, asyncio.Task, int]] = []
        self._tools_running: set[asyncio.Task] = set()
        self._stops = 0
        self._last_idle_unstick = 0.0

    # --- running ---------------------------------------------------------------

    async def run(self) -> None:
        """Serve the device until cancelled."""
        self._reply.start()
        try:
            await self.device.serve()
        finally:
            await self._shutdown()

    async def _shutdown(self) -> None:
        for task in (self._open_task, self._idle_task, *self._tasks):
            if task is not None:
                task.cancel()
        if self._session is not None:
            await self._session.close()
        self._stop_recording()
        self.phases.stop()
        await self._reply.stop()

    def _spawn(self, coro, name: str) -> asyncio.Task:
        task = asyncio.create_task(coro, name=name)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

    def _note_activity(self) -> None:
        """Something happened in the conversation; the idle timeout restarts."""
        self._last_activity = time.monotonic()

    # --- the device ----------------------------------------------------------------

    async def device_connected(self) -> None:
        self.on_state(self._satellite_state, True)

    async def device_disconnected(self) -> None:
        self._end_unasked(self.FAILED)
        self._end_engagement()
        # The device goes idle when its connection drops.
        self._report_state("idle")

    async def device_message(self, message_type: str, data: dict) -> None:
        if message_type == "start":
            if isinstance(mac := data.get("mac"), str) and mac:
                self.on_device(mac)
            # Once per connection: a reconnect mid-utterance may have left half
            # a sentence in the input buffer.
            logger.info("🎬 device (re)connected → input audio cleared")
            await self._clear_input_audio()
        elif message_type == "wake":
            # Before the new question's audio, which follows the wake: what
            # OpenAI holds is from before it. The clear also resets OpenAI's
            # turn detection, which a segment the mic cut off leaves waiting
            # for an end: the new question would only get one.
            logger.info("👋 device wake → input audio cleared")
            await self._clear_input_audio()
            self._choose_engine(str(data.get("wake_word") or ""))
            if self._session is not None:
                self._session.woke()
            self._on_wake()
        elif message_type == "flush":
            # A follow-up window closed without speech: drop the partial
            # utterance, so a later wake can't complete it into a stale answer.
            logger.info("🧽 device flush → input audio cleared")
            self._end_engagement()
            # The device has gone idle by itself.
            self._report_state("idle")
            await self._clear_input_audio()
        elif message_type == "interrupt":
            await self._interrupt()

    def _choose_engine(self, wake_word: str) -> None:
        """The wake word says who the user wants to talk to; a session with someone else makes way."""
        s = self.settings
        engine = s.engine
        if wake_word_key(wake_word) in s.claude_wake_words:
            if s.speech_url and s.anthropic_api_key:
                engine = "claude"
            else:
                logger.warning(f"⚠️ {wake_word!r} is for Claude, which needs SPEECH_URL and ANTHROPIC_API_KEY")
        if engine == self._engine:
            return
        logger.info(f"🔀 {wake_word or 'wake'}: {engine} instead of {self._engine}")
        self._engine = engine
        if self._state in (SessionState.OPEN, SessionState.OPENING):
            self._state = SessionState.CLOSING
            self._stop_tools()
            self._reply.flush()
            self._spawn(self._close(f"switching to {engine}"), "switch_engine")

    async def device_audio(self, pcm: bytes) -> None:
        if self._deaf:
            return
        self._note_activity()
        self._engaged_until = float("inf")
        audio = self._resampler.resample(pcm)
        if not audio:
            return
        if self._state is SessionState.OPEN:
            await self._send_mic_audio(audio)
            return
        # Opening, closing or closed: hold it for the session that opens next.
        self._buffered_audio.append(audio)
        self._buffered_bytes += len(audio)
        limit = int(self.BUFFER_LIMIT_S * _INPUT_BYTES_PER_S)
        while self._buffered_bytes > limit and len(self._buffered_audio) > 1:
            self._buffered_bytes -= len(self._buffered_audio.pop(0))
        if self._state is SessionState.CLOSED:
            self._begin_open("mic audio")

    async def _interrupt(self) -> None:
        """The device's "stop": it has already silenced itself and closed its mic.

        The add-on drops the reply audio it still holds, and the session drops
        the stop word's audio and the reply being made.
        """
        logger.info("🛑 device interrupt")
        self._end_unasked(self.STOPPED)
        self._stopped = True
        self._stop_tools()
        self._end_engagement()
        # The device has gone idle by itself; no reply may have been playing
        # to end in an `idle` (a stop while a tool runs).
        self._report_state("idle")
        self._reply.flush()
        self._resampler.reset()
        if self._state is SessionState.OPEN:
            await self._session.interrupt()
        else:
            self._drop_buffered_audio()

    async def _clear_input_audio(self) -> None:
        """Drop the user's uncommitted audio: the session's, or ours."""
        self._resampler.reset()
        if self._state is SessionState.OPEN:
            await self._session.clear_input()
        else:
            self._drop_buffered_audio()

    def _drop_buffered_audio(self) -> None:
        self._buffered_audio = []
        self._buffered_bytes = 0

    def _send_phase(self, value: str) -> None:
        logger.info(f"➡️ phase '{value}' to {'the device' if self.device.connected else 'no device'}")
        self.device.send_json({"type": "phase", "value": value})
        self._report_state(self.SATELLITE_STATE[value])

    def _report_state(self, state: str) -> None:
        """The conversation's state on the device, as an Assist satellite's, for on_state."""
        self._satellite_state = state
        self.on_state(state, self.device.connected)

    def _end_engagement(self) -> None:
        """The conversation on the device has ended; the idle timeout counts from now."""
        self._engaged_until = min(self._engaged_until, time.monotonic())

    def _device_went_idle(self) -> None:
        # Idle before the reply began is a turn declared dead, not one heard.
        self._end_unasked(self.SPOKEN if self._reply_began.is_set() else self.FAILED)
        s = self.settings
        follow_up_ms = s.follow_up_ms if self._speak_listen_ms is None else self._speak_listen_ms
        self._speak_listen_ms = None
        if self._stopped or not follow_up_ms:
            self._end_engagement()
        else:
            follow_up_s = s.follow_up_open_delay_ms / 1000 + follow_up_ms / 1000
            self._engaged_until = (
                time.monotonic() + self.PLAYBACK_DRAIN_FALLBACK_S + follow_up_s + self.FOLLOW_UP_MARGIN_S
            )

    def end_conversation(self) -> None:
        """The model ended the conversation: the device opens no follow-up window after this reply."""
        self._stopped = True
        self.device.send_json({"type": "end"})
        # With the mic open while it speaks, the model can hear its own goodbye
        # and answer it: it hears nothing more until the next wake.
        self._deaf = True
        self._spawn(self._clear_input_audio(), "clear_input")

    async def dismissed(self) -> None:
        """The user took it back ("never mind"): go quiet, without a reply or a follow-up window."""
        logger.info("🙊 never mind: going quiet")
        self._end_unasked(self.STOPPED)
        self._stopped = True
        self._deaf = True
        self._stop_tools()
        self._end_engagement()
        self._reply.flush()
        self.phases.dismiss()
        if self._state is SessionState.OPEN:
            await self._session.interrupt()

    def _real_speech(self) -> None:
        if self._session is not None:
            self._session.real_speech()

    # --- reply audio -----------------------------------------------------------------

    def _play_chunk(self, chunk: bytes) -> None:
        self._note_activity()
        self.device.send_audio(chunk)
        if self._recording is not None:
            self._recording.reply(chunk)

    def _reply_started(self) -> None:
        self._reply_began.set()
        self.phases.bot_started()

    def _reply_stopped(self) -> None:
        self._note_activity()
        self.phases.bot_stopped()

    # --- speaking unasked -------------------------------------------------------------------

    async def announce(self, message: str) -> str:
        """An automation's announcement: said word for word, and the device doesn't listen after it."""
        return await self._speak_unasked(prompts.announcement(message), 0, f"announcement {message[:60]!r}")

    async def start_conversation(self, message: Optional[str], prompt: Optional[str]) -> str:
        """A conversation an automation starts: the model speaks first, then the device listens.

        It says `message` word for word if there is one, or else something of
        its own about `prompt`.
        """
        listen_ms = self.settings.follow_up_ms or self.STARTED_CONVERSATION_LISTEN_MS
        what = f"conversation starting {message[:60]!r}" if message else f"conversation about {prompt[:60]!r}"
        return await self._speak_unasked(prompts.conversation_start(message, prompt), listen_ms, what)

    async def _speak_unasked(self, instruction: str, listen_ms: int, what: str) -> str:
        """Have the model speak once the device is free, then listen for `listen_ms`.

        Free means connected, with no conversation going on it and nothing
        being said or done: the request waits for that up to SPEAK_WAIT_S,
        and is dropped after. The device is told first (`speak`), so it plays
        the reply though nobody woke it, and knows how long to listen after.

        Returns how it went: SPOKEN once the reply has played (the device has
        gone idle after it), STOPPED if a stop cut it off, DROPPED if the
        device wasn't free in time, FAILED if it couldn't be said.
        """
        async with self._speak_lock:
            logger.info(f"📣 An automation asks: {what}")
            deadline = time.monotonic() + self.SPEAK_WAIT_S
            while not self._free_to_speak():
                if time.monotonic() >= deadline:
                    why = "offline" if not self.device.connected else "busy"
                    logger.warning(f"⚠️ Dropped the {what}: the device was {why} for {self.SPEAK_WAIT_S:.0f} s")
                    return self.DROPPED
                await asyncio.sleep(self.SPEAK_POLL_S)
            if not await self._session_open(what):
                return self.FAILED
            self._note_activity()
            self._engaged_until = float("inf")
            self._stopped = False
            self._deaf = False
            self._speak_listen_ms = listen_ms
            self._reply_began.clear()
            self._unasked_end = asyncio.get_running_loop().create_future()
            try:
                self.device.send_json({"type": "speak", "listen_ms": listen_ms})
                await self._session.speak(instruction)
                try:
                    await asyncio.wait_for(self._reply_began.wait(), self.SPEAK_START_TIMEOUT_S)
                except asyncio.TimeoutError:
                    logger.warning(f"⚠️ The model didn't speak the {what} within {self.SPEAK_START_TIMEOUT_S:.0f} s")
                    self._speak_listen_ms = None
                    self._end_engagement()
                    return self.FAILED
                try:
                    result = await asyncio.wait_for(asyncio.shield(self._unasked_end), self.SPEAK_FINISH_TIMEOUT_S)
                except asyncio.TimeoutError:
                    result = self.FAILED
                logger.info(f"📣 The {what}: {result}")
                return result
            finally:
                self._unasked_end = None

    def _end_unasked(self, result: str) -> None:
        """The reply the model was asked to speak unasked has ended, as `result` says."""
        if self._unasked_end is not None and not self._unasked_end.done():
            self._unasked_end.set_result(result)

    def _free_to_speak(self) -> bool:
        # The conversation on the device, not the last phase sent: a stop
        # mid-sentence ends the one and leaves the other at `listening`.
        return (
            self.device.connected
            and self._state in (SessionState.CLOSED, SessionState.OPEN)
            and not self._busy()
            and time.monotonic() >= self._engaged_until
        )

    async def _session_open(self, what: str) -> bool:
        """Open a session if none is; False if it fails (the failure is logged and told to the device)."""
        if self._state is SessionState.CLOSED:
            self._begin_open(what)
        while self._state is SessionState.OPENING:
            await asyncio.sleep(self.SPEAK_POLL_S)
        return self._state is SessionState.OPEN

    # --- opening a session --------------------------------------------------------------

    def _on_wake(self) -> None:
        """The user is about to speak: open a session if none is open."""
        self._note_activity()
        self._awaiting_speech = True
        self._engaged_until = float("inf")
        self._stopped = False
        self._deaf = False
        self._speak_listen_ms = None
        if self._state is SessionState.CLOSED:
            self._begin_open("wake")
        elif self._state is SessionState.CLOSING:
            self._wake_while_closing = True
        elif self._state is SessionState.OPEN and self._session.ROLLS_OVER and self._should_roll_over():
            self._state = SessionState.CLOSING
            self._spawn(self._roll_over(), "roll_over")

    def _busy(self) -> bool:
        busy = self._session is not None and self._session.busy
        return busy or self._liveness.in_flight > 0 or self._reply.playing

    def _should_roll_over(self) -> bool:
        return not self._busy() and time.monotonic() - self._opened_at >= self.ROLLOVER_AGE_S

    async def _roll_over(self) -> None:
        await self._close("rolling over before the 60-minute cap")
        if self._state is SessionState.CLOSED:
            self._begin_open("rollover")

    def _begin_open(self, why: str) -> None:
        self._state = SessionState.OPENING
        self._open_task = asyncio.create_task(self._open(why), name="open_session")

    async def _open(self, why: str) -> None:
        started = time.monotonic()
        logger.info(f"🔌 opening a voice session with {self._engine} ({why})")
        session: Session
        if self._engine == "claude":
            session = ClaudeSession(self.settings, self._client, self, self._claude_memory)
        elif self._engine == "grok":
            session = GrokSession(self.settings, self._client, self, heard=self._grok_heard)
        else:
            engine = {"live": LiveSession}.get(self._engine, RealtimeSession)
            session = engine(self.settings, self._client, self)
        self._session = session
        setup_task = asyncio.create_task(self._session_setup(), name="session_setup")
        try:
            try:
                await session.connect(self.OPEN_TIMEOUT_S)
            except Exception as e:
                await self._fail_open(f"could not connect to the voice API: {e!r}")
                return
            try:
                setup = await setup_task
            except Exception as e:
                await session.close()
                await self._fail_open(f"could not set up the session: {e!r}")
                return
        finally:
            setup_task.cancel()
        self._tools = setup.tools
        try:
            await session.configure(setup, self.OPEN_TIMEOUT_S)
        except SessionFailed as e:
            await session.close()
            await self._fail_open(str(e))
            return

        self._state = SessionState.OPEN
        self._opened_at = time.monotonic()
        if self.settings.enable_recording:
            try:
                self._recording = SessionRecording(self.settings.recording_dir)
            except OSError as e:
                logger.warning(f"⚠️ Could not start recording: {e!r}")
        buffered_ms = self._buffered_bytes * 1000 // _INPUT_BYTES_PER_S
        for audio in self._buffered_audio:
            await self._send_mic_audio(audio)
        self._drop_buffered_audio()
        self._note_activity()
        self._idle_task = asyncio.create_task(self._close_when_idle(), name="close_when_idle")
        logger.info(
            f"✅ voice session open in {(self._opened_at - started) * 1000:.0f} ms "
            f"({buffered_ms} ms of audio held meanwhile)"
        )

    async def _send_mic_audio(self, audio: bytes) -> None:
        await self._session.send_audio(audio)
        if self._recording is not None:
            self._recording.mic(audio)

    def _stop_recording(self) -> None:
        if self._recording is not None:
            self._recording.close()
            self._recording = None

    async def _fail_open(self, reason: str) -> None:
        if self._state is not SessionState.OPENING:
            return  # already failed by the other path
        logger.error(f"❌ voice session failed to open: {reason}")
        self._state = SessionState.CLOSED
        self._session = None
        self._drop_buffered_audio()
        # The device plays its error sound and goes idle on `error`.
        self.device.send_json({"type": "error", "message": reason[:200]})
        self.phases.force_idle(f"session failed to open: {reason}")

    # --- closing a session ---------------------------------------------------------------

    async def _close_when_idle(self) -> None:
        while self._state is SessionState.OPEN:
            await asyncio.sleep(self.IDLE_CHECK_S)
            if self._state is not SessionState.OPEN:
                return
            now = time.monotonic()
            if self._busy() or now < self._engaged_until:
                continue
            quiet = now - max(self._last_activity, self._liveness.last_activity, self._engaged_until)
            # An open conversation with Claude costs nothing.
            keep_s = self.CLAUDE_IDLE_S if self._engine == "claude" else self.settings.session_idle_timeout_s
            if quiet >= keep_s:
                self._idle_task = None
                await self._close(f"idle for {quiet:.0f} s")
                return

    async def _close(self, reason: str) -> None:
        """Close the session, and with it the conversation."""
        self._state = SessionState.CLOSING
        self._drop_buffered_audio()
        current = asyncio.current_task()
        for task in (self._open_task, self._idle_task):
            if task is not None and task is not current and not task.done():
                task.cancel()
        self._open_task = self._idle_task = None
        session, self._session = self._session, None
        if session is not None:
            await session.close()
        self._stop_recording()
        self._tool_calls = []
        self._state = SessionState.CLOSED
        age = time.monotonic() - self._opened_at if self._opened_at else 0.0
        logger.info(f"🔌 voice session closed after {age:.0f} s ({reason})")
        # The user woke the device or spoke while it closed: they want a session.
        if self._wake_while_closing or self._buffered_audio:
            self._wake_while_closing = False
            self._begin_open("woken while closing")

    async def session_lost(self, session: Session, reason: str) -> None:
        """OpenAI's connection died, or the session ended. The next wake opens another."""
        if session is not self._session:
            return  # one already replaced
        if self._state is SessionState.OPENING:
            if self._open_task is not None:
                self._open_task.cancel()
            await self._session.close()
            await self._fail_open(reason)
        elif self._state is SessionState.OPEN:
            # Lost just after a wake (perhaps before it was noticed, so the
            # wake found it still open): open the next one now.
            if self._awaiting_speech:
                self._wake_while_closing = True
            await self._close(f"lost: {reason[:90]}")
            self._end_unasked(self.FAILED)
            # Mid-turn, the turn is lost with the session: say so. Between
            # turns there's nothing to tell the device.
            if self.phases.current not in (None, "idle"):
                self.device.send_json({"type": "error", "message": "connection to the voice API lost"})
                self.phases.force_idle(f"session lost: {reason}")

    # --- the session's events ---------------------------------------------------------------

    def user_started(self) -> None:
        self._awaiting_speech = False
        self._reply.flush()
        self.phases.user_started()

    def user_stopped(self) -> None:
        self.phases.user_stopped()

    def reply_audio(self, audio: bytes) -> None:
        self._reply.feed(audio)

    def reply_ended(self) -> None:
        self._reply.end_of_reply()

    def tool_call(self, call_id: str, name: str, arguments: str) -> None:
        # One at a time, in the model's order: two calls on the same device
        # must not finish the wrong way round.
        previous = self._tool_calls[-1][1] if self._tool_calls else None
        task = self._spawn(self._run_tool(name, arguments, after=previous), f"tool_{name}")
        self._tools_running.add(task)
        task.add_done_callback(self._tools_running.discard)
        self._tool_calls.append((call_id, task, self._stops))

    def _stop_tools(self) -> None:
        """A stop ends the turn's work: the tools still running are cancelled."""
        self._stops += 1
        if self._tools_running:
            logger.info(f"🛑 cancelling {len(self._tools_running)} running tool(s)")
        for task in self._tools_running:
            task.cancel()

    async def _run_tool(self, name: str, arguments: str, after: Optional[asyncio.Task]) -> str:
        self._work_started()
        try:
            if after is not None:
                await asyncio.wait({after})
            try:
                args = json.loads(arguments) if arguments else {}
            except ValueError:
                args = {}
            return await self._tools.call(name, args)
        except Exception as e:
            logger.exception(f"❌ tool {name} failed")
            return f"Error calling tool {name}: {e}"
        finally:
            self._liveness.tool_finished()

    def work_started(self) -> None:
        self._work_started()

    def _work_started(self) -> None:
        # The model is working on the user's turn, so the user has finished
        # speaking: the device listens for "stop" from now on.
        if self._liveness.in_flight == 0:
            logger.info(f"➡️ working to {'the device' if self.device.connected else 'no device'}")
            self.device.send_json({"type": "working"})
        self._liveness.tool_started()

    def work_finished(self) -> None:
        self._liveness.tool_finished()

    def response_done(self, session: Session) -> None:
        if self._tool_calls:
            calls, self._tool_calls = self._tool_calls, []
            # A goodbye said along with the call to end is the last word: an answer would say goodbye again.
            done = session.spoke and all(task.get_name() == "tool_end_conversation" for _, task, _ in calls)
            self._spawn(self._answer_tool_calls(session, calls, done), "tool_results")

    async def _answer_tool_calls(
        self, session: Session, calls: list[tuple[str, asyncio.Task, int]], done: bool
    ) -> None:
        """Send the calls' results, once all are in, for the model to answer with.

        After a stop, the results still go into the conversation, so it stays
        whole, but nothing answers them: the user asked for the turn to end.
        """
        await asyncio.wait([task for _, task, _ in calls])
        results = [
            (call_id, self.TOOL_STOPPED if task.cancelled() else task.result())
            for call_id, task, _ in calls
        ]
        answer = all(stops == self._stops for _, _, stops in calls)
        if not answer:
            logger.info("🛑 tool results added unanswered: the user said stop")
        elif done:
            logger.info("👋 it has said goodbye: no more replies")
            answer = False
        if session is self._session:  # not if the session the calls belong to has closed
            await session.send_tool_results(results, answer=answer)

    def turn_failed(self, reason: str) -> None:
        """A turn ended without a reply: put the device back to idle, so the user can try again."""
        now = time.monotonic()
        if now - self._last_idle_unstick >= self.IDLE_UNSTICK_COOLDOWN_S:
            self._last_idle_unstick = now
            self._end_unasked(self.FAILED)
            self.phases.force_idle(f"turn ended on error: {reason[:60]}")

    def error(self, reason: str) -> None:
        # Errors leave the session usable, but a turn waiting for a reply may get none.
        if self.phases.current == "thinking":
            self.turn_failed(reason)

