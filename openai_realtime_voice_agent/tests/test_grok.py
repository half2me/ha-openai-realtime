"""The Grok engine, end to end between a fake device and a fake Grok."""
import asyncio, base64
import pytest, pytest_asyncio
from tests.fakes import wait_until

@pytest.fixture
def addon_env(addon_env, openai, monkeypatch):
    for n in ("OPENAI_API_KEY",): monkeypatch.delenv(n, raising=False)
    env = {k: v for k, v in addon_env.items() if k not in ("OPENAI_API_KEY", "DEVICE_SECRET")}
    return {**env, "ENGINE": "grok", "XAI_API_KEY": "k", "XAI_BASE_URL": openai.base_url,
            "DEVICE_SECRET": "test-device-secret", "ENABLE_WEB_SEARCH": "true", "HOME_COUNTRY": "HU",
            "ENABLE_END_CONVERSATION": "true", "FOLLOW_UP_LISTEN_SECONDS": "1"}

async def test_session_config(session):
    assert "model=grok-voice-latest" in session.uri
    c = session.of_type("session.update")[0]["session"]
    assert c["turn_detection"] == {"type": "server_vad"} and c["voice"] == "eve"
    assert c["reasoning"] == {"effort": "high"}
    assert c["audio"]["input"]["format"] == c["audio"]["output"]["format"] == {"type": "audio/pcm", "rate": 24000}
    assert {"type": "web_search", "location": {"country": "HU"}} in c["tools"]
    assert [t.get("name") for t in c["tools"] if t["type"] == "function"] == ["end_conversation"]
    assert not {"truncation", "type", "max_output_tokens"} & set(c)
    assert "CLOCK: This conversation began on" in c["instructions"]
    assert "can't control" in c["instructions"] and "GetLiveContext" not in c["instructions"]

async def test_conversation_audio_both_ways(device, session):
    await device.send_audio(b"\x01\x00" * 16000) if hasattr(device, "send_audio") else await device.ws.send(b"\x01\x00" * 16000)
    await session.wait_for("input_audio_buffer.append")
    await session.user_turn()
    await session.reply(b"\x02\x00" * 24000)
    await wait_until(lambda: len(device.audio if isinstance(device.audio, (bytes, bytearray)) else b"".join(device.audio)) >= 40000, 4, "reply audio")

async def test_mic_open_and_setting(start_addon):
    a = await start_addon(); d = await a.connect()
    assert d.messages[0]["mic_while_replying"] is True
    await d.close()

async def test_half_duplex(start_addon):
    a = await start_addon(FULL_DUPLEX="false"); d = await a.connect()
    assert d.messages[0]["mic_while_replying"] is False
    await d.close()

async def test_talking_over_drops_late_audio(device, session, running):
    await session.user_turn()
    r = await session.start_response()
    await r.audio(b"\x02\x00" * 4800)
    await asyncio.sleep(0.2)
    await session.speech_started()
    await asyncio.sleep(0.1)
    get = lambda: len(device.audio if isinstance(device.audio, (bytes, bytearray)) else b"".join(device.audio))
    before = get()
    await r.audio(b"\x03\x00" * 24000)
    await r.finish("cancelled")
    await asyncio.sleep(0.5)
    assert get() == before
    r2 = await session.reply(b"\x04\x00" * 9600)
    await wait_until(lambda: get() > before, 3, "the next reply plays")

async def test_closes_soon_after(device, session):
    await session.user_turn()
    await session.reply(b"\x02\x00" * 2400)
    await asyncio.wait_for(session.closed.wait(), 12)

async def test_makes_and_keeps_secret(start_addon):
    a = await start_addon(DEVICE_SECRET=None)
    s = (a.tls_dir / "device_secret").read_text()
    assert len(s) == 64 and a.app.settings.device_secret == s

async def test_long_question_while_talking_over_keeps_the_mic_open(device, session, running):
    await session.user_turn()
    r = await session.start_response()
    await r.audio(b"\x02\x00" * 48000)
    await device.wait_for_phase("replying")
    item = await session.speech_started()
    await device.wait_for_phase("listening", 2)
    await r.finish("cancelled")
    await asyncio.sleep(2.2)  # still talking, past the 1.5 s idle debounce
    assert device.phases[-1] == "listening"
    await session.speech_stopped(item)
    await device.wait_for_phase("thinking", 2)
    await asyncio.sleep(2)
    assert device.phases[-1] == "thinking"
    await session.reply(b"\x04\x00" * 9600)
    await device.wait_for_phase("replying", 2)
    await device.wait_for_phase("idle")

def test_clock():
    from datetime import datetime
    from zoneinfo import ZoneInfo
    from app import prompts
    assert datetime.now(ZoneInfo("Europe/Budapest")).strftime("%A") in prompts.clock("Europe/Budapest")
    assert "(Europe/Budapest)" in prompts.clock("Europe/Budapest")
    assert "(UTC)" in prompts.clock("") and "convert it to No/Where" in prompts.clock("No/Where")

@pytest.mark.parametrize("text,hit", [
    ("Stop.", 1), ("Never mind.", 1), ("Nevermind", 1), ("Oh, sorry, never mind!", 1), ("Stop, stop, stop.", 1),
    ("Actually, forget it, thanks.", 1), ("Mégse.", 1), ("Hagyjuk, köszi.", 1), ("Alexa, cancel that please", 1),
    ("Stop the music.", 0), ("When does the bus stop?", 0), ("Never mind the weather, what's the time?", 0),
    ("Turn off the light", 0), ("No.", 0), ("Okay", 0), ("Cancel my alarm", 0), ("", 0)])
def test_never_mind_words(text, hit):
    from app.grok import NEVER_MIND, _words
    assert bool(NEVER_MIND.fullmatch(_words(text))) == bool(hit)


@pytest.mark.parametrize("reply_first", [True, False])
async def test_never_mind_goes_quiet(device, session, running, reply_first):
    item = await session.speech_started()
    await session.speech_stopped(item)
    await device.wait_for_phase("thinking")
    if reply_first:
        r = await session.start_response()
        await r.audio(b"\x02\x00" * 24000)
        await device.wait_for_phase("replying")
    await session.transcript(item, "Never mind.")
    await device.wait_for_phase("idle")
    assert device.phases[-2:] == ["listening", "idle"]
    before = len(device.audio)
    if reply_first:
        await r.finish("cancelled")
    else:
        r = await session.start_response()
        await r.audio(b"\x02\x00" * 24000)
    await session.wait_for("response.cancel")
    await asyncio.sleep(2)
    assert len(device.audio) == before and device.phases[-1] == "idle"
    heard = session.count("input_audio_buffer.append")
    await device.send_audio(b"\x01\x00" * 1600)
    await asyncio.sleep(0.3)
    assert session.count("input_audio_buffer.append") == heard


async def test_does_not_hear_its_goodbye(device, session, running):
    await session.user_turn()
    await session.function_call("end_conversation", {})
    await session.wait_for("conversation.item.create")
    heard = session.count("input_audio_buffer.append")
    await device.send_audio(b"\x01\x00" * 1600)
    await asyncio.sleep(0.3)
    assert session.count("input_audio_buffer.append") == heard
    await device.send({"type": "wake"})
    await device.send_audio(b"\x01\x00" * 1600)
    await session.wait_for("input_audio_buffer.append", heard + 1)


@pytest.mark.parametrize("name,answered", [("end_conversation", False), ("other_tool", True)])
async def test_says_goodbye_only_once(device, session, running, name, answered):
    await session.user_turn()
    r = await session.start_response()
    await r.audio(b"\x02\x00" * 12000)
    await r.transcript("Take care.")
    await session.send({
        "type": "response.function_call_arguments.done", "response_id": r.id, "item_id": "item_f",
        "output_index": 1, "call_id": "call_f", "name": name, "arguments": "{}",
    })
    await r.finish()
    await session.wait_for("conversation.item.create")
    await asyncio.sleep(0.3)
    assert session.count("response.create") == answered
    if not answered:
        await device.wait_for_phase("idle", timeout=5)
        assert device.phases[-2:] == ["replying", "idle"]


def test_home_rules_only_with_home_assistant(monkeypatch):
    from app import prompts
    from app.config import Settings
    from app.session import Home
    monkeypatch.setenv("ENGINE", "grok"); monkeypatch.setenv("XAI_API_KEY", "k")
    home = Home(town="", country="HU", time_zone="", temperature_unit="")
    monkeypatch.setenv("LONGLIVED_TOKEN", ""); monkeypatch.delenv("SUPERVISOR_TOKEN", raising=False)
    assert "HOME: You control" not in prompts.grok(Settings.from_env(), home)
    monkeypatch.setenv("LONGLIVED_TOKEN", "t")
    text = prompts.grok(Settings.from_env(), home)
    assert "HOME: You control" in text and "LIMITS" not in text and "Talk like a person" in text


@pytest.mark.parametrize("minutes", ["30", "0"])
async def test_remembers_the_last_conversation(start_addon, openai, monkeypatch, minutes):
    from app.agent import Agent
    monkeypatch.setattr(Agent, "IDLE_CHECK_S", 0.05)
    addon = await start_addon(LOG_WHAT_YOU_SAY="true", SESSION_REUSE_TIMEOUT_SECONDS="0", GROK_REMEMBER_MINUTES=minutes)
    device = await addon.connect()
    await device.send({"type": "wake"})
    await wait_until(lambda: len(openai.connections) == 1, 3, "a session")
    first = openai.connections[0]
    await wait_until(lambda: first.of_type("session.update"), 3, "its settings")
    assert "EARLIER" not in first.of_type("session.update")[0]["session"]["instructions"]
    item = await first.speech_started()
    await first.speech_stopped(item)
    await first.reply(b"\x02\x00" * 2400, transcript="Low heat, and stir.")
    await first.transcript(item, "How do I make scrambled eggs?")  # after the reply, as it can be
    await asyncio.wait_for(first.closed.wait(), 15)
    await device.send({"type": "wake"})
    await wait_until(lambda: len(openai.connections) == 2, 3, "the next session")
    second = openai.connections[1]
    await wait_until(lambda: second.of_type("session.update"), 3, "its settings")
    told = second.of_type("session.update")[0]["session"]["instructions"]
    said = "The user: How do I make scrambled eggs?\nYou: Low heat, and stir."
    assert told.endswith(said) if minutes == "30" else "EARLIER" not in told and "eggs" not in told
    await device.close()


def test_heard():
    from app.grok import Heard
    heard = Heard()
    assert heard.recall(60) == ""
    heard.user_spoke("a")
    heard.replied("One two", cut=True)
    assert heard.recall(60).splitlines()[1:] == ["You: One two … (the user cut in)"]
    for i in range(100):
        heard.user_said("", f"line {i}")
    lines = heard.recall(60).splitlines()[1:]
    assert len(lines) == Heard.MAX_LINES and lines[-1] == "The user: line 99"
