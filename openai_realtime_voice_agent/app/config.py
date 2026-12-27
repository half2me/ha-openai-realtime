"""The add-on's settings, read from the environment run.sh exports."""
import logging
import os
from dataclasses import dataclass

logger = logging.getLogger(__name__)


def _str(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


def _bool(name: str, default: bool) -> bool:
    return _str(name, "true" if default else "false").lower() == "true"


def _int(name: str, default: int, low: int | None = None, high: int | None = None) -> int:
    try:
        value = int(_str(name, str(default)))
    except ValueError:
        value = default
    if low is not None:
        value = max(low, value)
    if high is not None:
        value = min(high, value)
    return value


def _float(name: str, default: float, low: float | None = None, high: float | None = None) -> float:
    try:
        value = float(_str(name, str(default)))
    except ValueError:
        value = default
    if low is not None:
        value = max(low, value)
    if high is not None:
        value = min(high, value)
    return value


def _choice(name: str, choices: tuple[str, ...], default: str) -> str:
    value = _str(name, default).lower()
    if value not in choices:
        logger.warning(f"⚠️ Unknown {name} {value!r}, falling back to {default}")
        return default
    return value


def _resolve_choice(name: str, custom_name: str, default: str) -> str:
    """A dropdown option with a "custom" escape hatch.

    The add-on UI renders these as a `list(...|custom)` dropdown plus a sibling
    free-text *_custom field. "custom" picks the custom field's value; an empty
    value falls back to `default`.
    """
    choice = _str(name, default)
    if choice.lower() == "custom":
        custom = _str(custom_name)
        if custom:
            return custom
        logger.warning(f"⚠️ {name}=custom but {custom_name} is empty; falling back to {default!r}")
        return default
    return choice or default


# The device secret travels in an HTTP header: visible ASCII, no spaces. The
# device keeps at most DEVICE_SECRET_MAX_LENGTH, and the integration gives it no
# longer one.
DEVICE_SECRET_MIN_LENGTH = 16
DEVICE_SECRET_MAX_LENGTH = 128


def device_secret_problem(secret: str) -> str | None:
    """Why `secret` can't be the device secret, or None if it can."""
    if len(secret) < DEVICE_SECRET_MIN_LENGTH:
        return f"device_secret must be at least {DEVICE_SECRET_MIN_LENGTH} characters"
    if len(secret) > DEVICE_SECRET_MAX_LENGTH:
        return f"device_secret must be at most {DEVICE_SECRET_MAX_LENGTH} characters"
    if not all("!" <= c <= "~" for c in secret):
        return "device_secret may only contain visible ASCII characters, no spaces"
    return None


ENGINES = ("realtime", "live", "grok")
XAI_BASE_URL = "https://api.grok.com/v1"


def wake_word_key(word: str) -> str:
    """A wake word however it's written: "Hey Jarvis" and "hey_jarvis" are one."""
    return " ".join(word.lower().replace("_", " ").split())


def _optional(name: str, kind):
    """A setting left out unless it's set; None too if it isn't a number."""
    try:
        return kind(_str(name)) if _str(name) else None
    except ValueError:
        logger.warning(f"⚠️ {name} isn't a number, ignoring it")
        return None


@dataclass
class Settings:
    openai_api_key: str
    # What the device sends as `Authorization: Bearer <secret>` to connect.
    device_secret: str
    # "realtime" (gpt-realtime-*) or "live" (GPT-Live); each has its own settings below.
    engine: str
    # The owner's own instructions, after the add-on's built-in ones (app/prompts.py).
    house_rules: str
    model: str
    voice: str
    speed: float
    # How hard a reasoning model thinks before answering; ignored by models that don't reason.
    reasoning_effort: str
    # None = no limit (the API default).
    max_output_tokens: int | None
    # semantic_vad, OpenAI's recommended mode, or the classic silence-based server_vad.
    turn_detection_type: str
    vad_eagerness: str
    vad_threshold: float
    vad_prefix_padding_ms: int
    vad_silence_duration_ms: int
    # Whether the device stops sending the mic while the assistant speaks: the
    # engine's own setting. On: speaker echo can't reach the model; the
    # device's "stop" interrupts.
    mute_mic_while_speaking: bool
    # Whether OpenAI hearing the user stops the reply (barge-in): only when the
    # mic stays open while it speaks.
    interrupt_response: bool
    # Whether OpenAI creates a response when it detects the end of a turn.
    create_response: bool
    # Whether to transcribe the user, for the log only: the model hears the
    # audio itself.
    log_what_you_say: bool
    # The languages to expect when transcribing: ISO 639-1 codes, comma
    # separated; "auto" for no hint, or "" for Home Assistant's language (read
    # for each session).
    transcription_language: str
    noise_reduction: str
    enable_web_search: bool
    # Hard questions go to Claude when there's a key (engine grok).
    anthropic_api_key: str
    claude_model: str
    claude_effort: str
    claude_timeout_s: int
    # Conversations with Claude itself (app/claude_chat.py), begun by these
    # wake words, when there's a key and a speech server.
    claude_wake_words: list[str]
    speech_url: str
    claude_url: str
    claude_chat_model: str
    claude_chat_effort: str
    claude_remember_s: int
    # The same for Grok.
    grok_remember_s: int
    # Grok only: search posts on X; turn detection settings, None for Grok's own.
    enable_x_search: bool
    grok_vad_threshold: float | None
    grok_vad_silence_ms: int | None
    # The API to connect to; None for OpenAI's.
    api_base_url: str | None
    # Where the home is, when there's no Home Assistant to ask.
    home_country: str
    home_time_zone: str
    home_temperature_unit: str
    web_search_model: str
    # Whether the model may end the conversation, so the device stops listening.
    enable_end_conversation: bool
    ha_mcp_url: str
    ha_token: str
    # The town or city the home is in, for local answers; Home Assistant's
    # configuration has its country, time zone and units but not its town.
    home_town: str
    # The Supervisor's API, and the add-on's token for it; empty outside Home Assistant.
    supervisor_url: str
    supervisor_token: str
    # Empty = offer every Home Assistant tool.
    mcp_tool_allowlist: list[str]
    websocket_host: str
    websocket_port: int
    device_input_rate: int
    follow_up_ms: int
    follow_up_open_delay_ms: int
    wake_open_delay_ms: int
    playback_prebuffer_ms: int
    phase_idle_debounce_s: float
    # How long the OpenAI session, and with it the conversation, stays open
    # after the last thing that happened in it: the engine's own setting.
    session_idle_timeout_s: int
    # The conversation's size, in tokens, at which OpenAI truncates it (0 = the model's limit).
    max_context_tokens: int
    # GPT-Live: the voice model and its voice, and the backend model it hands
    # work to, with that model's reasoning effort and service tier.
    live_model: str
    live_voice: str
    live_backend_model: str
    live_reasoning_effort: str
    live_service_tier: str
    enable_recording: bool
    recording_dir: str
    # Where the device connection's certificate and key are kept.
    tls_dir: str

    @classmethod
    def from_env(cls) -> "Settings":
        settings = cls._from_env()
        if settings.engine == "grok":
            full_duplex = _bool("FULL_DUPLEX", True)
            settings.openai_api_key = _str("XAI_API_KEY")
            settings.api_base_url = _str("XAI_BASE_URL") or XAI_BASE_URL
            settings.model = _str("GROK_MODEL") or "grok-voice-latest"
            settings.voice = _str("GROK_VOICE") or "eve"
            settings.speed = _float("GROK_SPEED", 1.0, 0.7, 1.5)
            settings.reasoning_effort = _choice("GROK_REASONING", ("high", "none"), "high")
            settings.turn_detection_type = "server_vad"
            settings.mute_mic_while_speaking = not full_duplex
            settings.interrupt_response = full_duplex
            # Minutes a session is open may be billed, so none is kept waiting.
            settings.session_idle_timeout_s = _int("KEEP_CONVERSATION_SECONDS", 0, 0, 600)
        return settings

    @classmethod
    def _from_env(cls) -> "Settings":
        max_output_tokens = _int("MAX_OUTPUT_TOKENS", 0)
        noise_reduction = _str("NOISE_REDUCTION").lower()
        return cls(
            openai_api_key=_str("OPENAI_API_KEY"),
            device_secret=_str("DEVICE_SECRET"),
            engine=_choice("ENGINE", ENGINES, "realtime"),
            house_rules=os.environ.get("HOUSE_RULES", ""),
            model=_resolve_choice("OPENAI_MODEL", "OPENAI_MODEL_CUSTOM", "gpt-realtime-2.1"),
            voice=_resolve_choice("OPENAI_VOICE", "OPENAI_VOICE_CUSTOM", "marin"),
            speed=_float("OPENAI_SPEED", 1.0, 0.25, 1.5),
            reasoning_effort=_choice("REASONING_EFFORT", ("minimal", "low", "medium", "high", "xhigh"), "low"),
            max_output_tokens=max_output_tokens if max_output_tokens > 0 else None,
            turn_detection_type=_choice("TURN_DETECTION_TYPE", ("semantic_vad", "server_vad"), "semantic_vad"),
            vad_eagerness=_choice("VAD_EAGERNESS", ("low", "medium", "high", "auto"), "low"),
            vad_threshold=_float("VAD_THRESHOLD", 0.5),
            vad_prefix_padding_ms=_int("VAD_PREFIX_PADDING_MS", 300),
            vad_silence_duration_ms=_int("VAD_SILENCE_DURATION_MS", 800),
            mute_mic_while_speaking=(
                _bool("LIVE_MUTE_MIC_WHILE_SPEAKING", False)
                if _choice("ENGINE", ENGINES, "realtime") == "live"
                else _bool("MUTE_MIC_WHILE_SPEAKING", True)
            ),
            interrupt_response=not _bool("MUTE_MIC_WHILE_SPEAKING", True),
            create_response=_bool("SEMANTIC_VAD_CREATE_RESPONSE", True),
            log_what_you_say=_bool("LOG_WHAT_YOU_SAY", False),
            transcription_language=_str("TRANSCRIPTION_LANGUAGE").lower(),
            noise_reduction=noise_reduction if noise_reduction in ("near_field", "far_field") else "",
            enable_web_search=_bool("ENABLE_WEB_SEARCH", True),
            anthropic_api_key=_str("ANTHROPIC_API_KEY"),
            claude_model=_str("CLAUDE_MODEL") or "claude-opus-5-6",
            claude_effort=_choice("CLAUDE_EFFORT", ("low", "medium", "high"), "medium"),
            claude_timeout_s=_int("CLAUDE_TIMEOUT_SECONDS", 90, 10, 600),
            claude_wake_words=[
                wake_word_key(w) for w in _str("CLAUDE_WAKE_WORDS", "hey jarvis, hey claude").split(",") if w.strip()
            ],
            speech_url=_str("SPEECH_URL"),
            claude_url=_str("CLAUDE_URL") or "https://api.anthropic.com/v1/messages",
            claude_chat_model=_str("CLAUDE_CHAT_MODEL") or "claude-sonnet-5-6",
            claude_chat_effort=_choice("CLAUDE_CHAT_EFFORT", ("low", "medium", "high"), "low"),
            claude_remember_s=_int("CLAUDE_REMEMBER_MINUTES", 30, 0) * 60,
            grok_remember_s=_int("GROK_REMEMBER_MINUTES", 30, 0) * 60,
            enable_x_search=_bool("ENABLE_X_SEARCH", False),
            grok_vad_threshold=_optional("GROK_VAD_THRESHOLD", float),
            grok_vad_silence_ms=_optional("GROK_VAD_SILENCE_MS", int),
            api_base_url=None,
            home_country=_str("HOME_COUNTRY"),
            home_time_zone=_str("HOME_TIME_ZONE"),
            home_temperature_unit=_str("HOME_TEMPERATURE_UNIT"),
            web_search_model=_resolve_choice("WEB_SEARCH_MODEL", "WEB_SEARCH_MODEL_CUSTOM", "gpt-6-luna"),
            enable_end_conversation=_bool("ENABLE_END_CONVERSATION", True),
            ha_mcp_url=_str("HA_MCP_URL") or "http://supervisor/core/api/mcp",
            ha_token=_str("LONGLIVED_TOKEN") or _str("SUPERVISOR_TOKEN"),
            home_town=_str("HOME_TOWN"),
            supervisor_url=_str("SUPERVISOR_URL", "http://supervisor"),
            supervisor_token=_str("SUPERVISOR_TOKEN"),
            mcp_tool_allowlist=[t.strip() for t in _str("MCP_TOOL_ALLOWLIST").split(",") if t.strip()],
            websocket_host=_str("WEBSOCKET_HOST", "0.0.0.0"),
            websocket_port=_int("WEBSOCKET_PORT", 8080),
            device_input_rate=_int("DEVICE_INPUT_SAMPLE_RATE", 16000),
            follow_up_ms=_int("FOLLOW_UP_LISTEN_SECONDS", 8, 0, 60) * 1000,
            follow_up_open_delay_ms=_int("FOLLOW_UP_OPEN_DELAY_MS", 700, 0, 5000),
            wake_open_delay_ms=_int("WAKE_OPEN_DELAY_MS", 700, 0, 5000),
            playback_prebuffer_ms=_int("PLAYBACK_PREBUFFER_MS", 150, 0, 2000),
            phase_idle_debounce_s=_int("PHASE_IDLE_DEBOUNCE_MS", 1500, 0) / 1000,
            session_idle_timeout_s=(
                _int("LIVE_SESSION_REUSE_TIMEOUT_SECONDS", 0, 0)
                if _choice("ENGINE", ENGINES, "realtime") == "live"
                else _int("SESSION_REUSE_TIMEOUT_SECONDS", 300, 0)
            ),
            max_context_tokens=_int("MAX_CONTEXT_TOKENS", 8000, 0),
            live_model=_str("LIVE_MODEL") or "gpt-live-1",
            live_voice=_resolve_choice("LIVE_VOICE", "LIVE_VOICE_CUSTOM", "marin"),
            live_backend_model=_resolve_choice("LIVE_BACKEND_MODEL", "LIVE_BACKEND_MODEL_CUSTOM", "gpt-6-luna"),
            live_reasoning_effort=_choice(
                "LIVE_REASONING_EFFORT", ("none", "low", "medium", "high", "xhigh"), "low"
            ),
            live_service_tier=_choice("LIVE_SERVICE_TIER", ("auto", "default", "priority"), "auto"),
            enable_recording=_bool("ENABLE_RECORDING", False),
            # The add-on's own folder in Home Assistant's addon_configs share.
            recording_dir=_str("RECORDING_DIR", "/config/recordings"),
            tls_dir=_str("TLS_DIR", "/config/tls"),
        )
