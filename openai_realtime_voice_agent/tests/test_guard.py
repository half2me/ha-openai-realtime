"""Grok with the speech server telling the user from the reply's echo."""
import asyncio

import pytest
import pytest_asyncio
from websockets.asyncio.server import serve

from app.guard import Guard
from tests.fakes import wait_until
from tests.test_claude_chat import FakeSpeech

MIC = b"\x01\x00" * 1600  # 100 ms at the device's 16 kHz


@pytest_asyncio.fixture
async def speech():
    fake = FakeSpeech()
    async with serve(fake.handle, "127.0.0.1", 0, max_size=None) as server:
        fake.url = f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}"
        yield fake


@pytest.fixture
def addon_env(addon_env, openai, speech):
    env = {k: v for k, v in addon_env.items() if k != "OPENAI_API_KEY"}
    return {**env, "ENGINE": "grok", "XAI_API_KEY": "k", "XAI_BASE_URL": openai.base_url, "SPEECH_URL": speech.url,
            "ENABLE_END_CONVERSATION": "true", "FOLLOW_UP_LISTEN_SECONDS": "4", "LOG_WHAT_YOU_SAY": "true"}


def heard(session) -> bytes:
    """What Grok got from the microphone."""
    import base64
    return b"".join(base64.b64decode(e["audio"]) for e in session.of_type("input_audio_buffer.append"))


async def talk(device, n=5):
    for _ in range(n):
        await device.send_audio(MIC)
    await asyncio.sleep(0.2)


async def replying(device, session, seconds=5.0):
    await session.user_turn()
    r = await session.start_response()
    await r.transcript("Low heat, and stir.")
    await r.audio(b"\x02\x00" * int(24000 * seconds))
    await device.wait_for_phase("replying")
    return r


async def test_grok_hears_the_user_but_not_its_reply(device, session, speech):
    assert speech.received[0] == {"type": "guard"}
    await talk(device)
    assert any(heard(session)) and not speech.mic
    await replying(device, session)
    played = [m for m in speech.received if m["type"] == "played"]
    assert played[0]["text"] == "Low heat, and stir." and not any(m["text"] for m in played[1:])
    before = len(heard(session))
    await talk(device)
    after = heard(session)[before:]
    assert after and not any(after) and any(speech.mic)  # silence for Grok


async def test_talking_over_stops_the_reply_and_reaches_grok_as_text(device, session, speech):
    r = await replying(device, session)
    await talk(device)
    await speech.start_talking()
    await session.wait_for("response.cancel")
    await device.wait_for_phase("listening", 2)
    await wait_until(lambda: {"type": "cancel"} in speech.received, 3, "the guard told")
    await r.finish("cancelled")
    creates = session.count("response.create")
    await speech.hears("And how much butter?", started=False)
    await session.wait_for("response.create", creates + 1)
    assert session.created_items()[-1] == {
        "type": "message", "role": "user", "content": [{"type": "input_text", "text": "And how much butter?"}]}
    before = len(heard(session))
    await talk(device)
    assert any(heard(session)[before:])  # Grok listens again


async def test_never_mind_over_the_reply(device, session, speech):
    r = await replying(device, session)
    await talk(device)
    await speech.start_talking()
    await session.wait_for("response.cancel")
    await r.finish("cancelled")
    creates = session.count("response.create")
    await speech.hears("Never mind.", started=False)
    await device.wait_for_phase("idle")
    assert session.count("response.create") == creates


async def test_grok_listens_again_after_the_reply(device, session, speech):
    r = await replying(device, session, seconds=0.5)
    await r.finish()
    await talk(device, 3)
    await asyncio.sleep(0.5 + Guard.TAIL_S)
    before = len(heard(session))
    await talk(device, 3)
    got = heard(session)[before:]
    assert any(got) and len(got) > 3 * 4800  # with a moment from before
    # Too late for the speech server to have a say.
    await speech.hears("Hello?")
    await asyncio.sleep(0.2)
    assert session.count("response.cancel") == 0


async def test_a_doubt_keeps_grok_out_a_little_longer(device, session, speech):
    import json
    r = await replying(device, session, seconds=0.3)
    await r.finish()
    await talk(device, 3)
    await speech.ws.send(json.dumps({"type": "maybe"}))
    await asyncio.sleep(0.3 + Guard.TAIL_S)
    before = len(heard(session))
    await talk(device, 3)
    assert not any(heard(session)[before:])
    await speech.ws.send(json.dumps({"type": "ignored"}))
    await asyncio.sleep(0.1)
    await talk(device, 3)
    assert any(heard(session)[before:])


async def test_without_the_speech_server_grok_hears_everything(start_addon, wake):
    device = await (await start_addon(SPEECH_URL="ws://127.0.0.1:9")).connect()
    session = await wake(device)
    await replying(device, session)
    await talk(device)
    assert any(heard(session))
    await device.close()


async def test_losing_the_speech_server_midway(device, session, speech):
    await replying(device, session)
    await talk(device)
    await speech.ws.close()
    await asyncio.sleep(0.1)
    before = len(heard(session))
    await talk(device)
    assert any(heard(session)[before:])
