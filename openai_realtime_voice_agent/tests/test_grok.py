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
