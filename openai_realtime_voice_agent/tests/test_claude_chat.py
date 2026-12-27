"""Conversations with Claude, begun by their own wake word: a fake speech server and a fake Claude."""
import asyncio
import json

import pytest
import pytest_asyncio
from aiohttp import web
from websockets.asyncio.server import serve

from app import claude_chat
from app.claude_chat import Memory, Sentences, language, spoken
from tests.fakes import wait_until


class FakeSpeech:
    """Speaks 100 ms per character asked for, unless held."""

    def __init__(self):
        self.received, self.mic, self.ws, self.ms_per_char, self.connections = [], bytearray(), None, 10, 0

    async def handle(self, ws):
        self.ws = ws
        self.connections += 1
        async for m in ws:
            if isinstance(m, bytes):
                self.mic += m
                continue
            m = json.loads(m)
            self.received.append(m)
            if m["type"] == "say":
                await ws.send(json.dumps({"type": "audio", "id": m["id"]}))
                await ws.send(b"\x05\x00" * (24 * self.ms_per_char * len(m["text"])))

    @property
    def said(self):
        return [m["text"] for m in self.received if m["type"] == "say"]

    async def start_talking(self):
        await self.ws.send(json.dumps({"type": "speech_started"}))

    async def hears(self, text, started=True):
        if started:
            await self.start_talking()
        await self.ws.send(json.dumps({"type": "turn", "text": text}))


def text(*pieces, stop="end_turn"):
    return [("text", list(pieces))], stop


class FakeClaude:
    def __init__(self):
        self.requests, self.answers, self.hold = [], [], None

    async def handle(self, request):
        self.requests.append(json.loads(json.dumps(await request.json())))
        assert request.headers["x-api-key"] == "claude-key"
        answer = self.answers.pop(0)
        if isinstance(answer, int):
            return web.json_response({"error": {"message": "nope"}}, status=answer)
        blocks, stop = answer
        r = web.StreamResponse(headers={"content-type": "text/event-stream"})
        await r.prepare(request)

        async def ev(type_, **kw):
            await r.write(f"event: {type_}\ndata: {json.dumps({'type': type_, **kw})}\n\n".encode())

        try:
            await ev("message_start", message={"usage": {"input_tokens": 5}})
            for i, (kind, value) in enumerate(blocks):
                if kind == "text":
                    await ev("content_block_start", index=i, content_block={"type": "text", "text": "", "citations": None})
                    for piece in value:
                        if piece is HOLD:
                            await self.hold.wait()
                            continue
                        await ev("content_block_delta", index=i, delta={"type": "text_delta", "text": piece})
                elif kind == "thinking":
                    await ev("content_block_start", index=i, content_block={"type": "thinking", "thinking": "", "signature": ""})
                    await ev("content_block_delta", index=i, delta={"type": "signature_delta", "signature": "sig"})
                elif kind == "raw":
                    await ev("content_block_start", index=i, content_block=value)
                else:
                    await ev("content_block_start", index=i, content_block={"type": "tool_use", "id": f"tu{i}", "name": kind, "input": {}})
                    await ev("content_block_delta", index=i, delta={"type": "input_json_delta", "partial_json": json.dumps(value)[:4]})
                    await ev("content_block_delta", index=i, delta={"type": "input_json_delta", "partial_json": json.dumps(value)[4:]})
                await ev("content_block_stop", index=i)
            await ev("message_delta", delta={"stop_reason": stop}, usage={"output_tokens": 3})
            await ev("message_stop")
        except (ConnectionResetError, asyncio.CancelledError):
            pass
        return r


HOLD = object()


@pytest_asyncio.fixture
async def speech():
    fake = FakeSpeech()
    async with serve(fake.handle, "127.0.0.1", 0, max_size=None) as server:
        fake.url = f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}"
        yield fake


@pytest_asyncio.fixture
async def claude():
    fake = FakeClaude()
    app = web.Application()
    app.router.add_post("/v1/messages", fake.handle)
    runner = web.AppRunner(app, shutdown_timeout=0.1)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    fake.url = f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}/v1/messages"
    fake.hold = asyncio.Event()
    yield fake
    fake.hold.set()
    await runner.cleanup()


@pytest.fixture
def addon_env(addon_env, openai, speech, claude, monkeypatch):
    env = {k: v for k, v in addon_env.items() if k != "OPENAI_API_KEY"}
    monkeypatch.setattr(claude_chat.ClaudeSession, "RETRY_AFTER_S", 0.05)
    return {**env, "ENGINE": "grok", "XAI_API_KEY": "k", "XAI_BASE_URL": openai.base_url, "ANTHROPIC_API_KEY": "claude-key",
            "SPEECH_URL": speech.url, "CLAUDE_URL": claude.url, "ENABLE_END_CONVERSATION": "true",
            "ENABLE_WEB_SEARCH": "true", "HOME_COUNTRY": "HU", "HOME_TIME_ZONE": "Europe/Budapest"}


async def wake(device, speech, word="Hey Jarvis"):
    n = speech.connections
    await device.send({"type": "wake", "wake_word": word})
    await wait_until(lambda: speech.connections > n, 3, "speech server connected")


def words(message):
    return [b["text"] for b in message["content"] if b["type"] == "text" and not b["text"].startswith("<time>")]


async def test_a_conversation_without_grok(device, speech, claude, openai):
    claude.answers = [text("Hi there, ", "Ben. ", "What's", " up?"), text("Bye.")]
    await wake(device, speech)
    await device.send_audio(b"\x01\x00" * 16000)
    await wait_until(lambda: len(speech.mic) > 40000, 3, "mic audio")
    await speech.hears("Hello.")
    await device.wait_for_phase("replying")
    await device.wait_for_phase("idle", timeout=5)
    assert speech.said == ["Hi there, Ben.", "What's up?"]
    assert openai.connections == []
    r = claude.requests[0]
    assert r["model"] == "claude-sonnet-5-6" and r["output_config"] == {"effort": "low"} and "thinking" not in r
    assert r["messages"][0]["content"][0]["text"].startswith("<time>") and words(r["messages"][0]) == ["Hello."]
    assert [t["name"] for t in r["tools"]] == ["end_conversation", "web_search"]
    assert r["tools"][1]["user_location"] == {"type": "approximate", "timezone": "Europe/Budapest"}
    assert "The home is in HU." in r["system"]
    assert "You are Claude" in r["system"] and "Grok" not in r["system"]
    await speech.hears("And?")
    await wait_until(lambda: len(claude.requests) == 2, 3, "second question")
    assert [m["role"] for m in claude.requests[1]["messages"]] == ["user", "assistant", "user"]
    assert words(claude.requests[1]["messages"][1]) == ["Hi there, Ben. What's up?"]


async def test_other_wake_words_are_groks_and_claude_remembers(device, speech, claude, openai):
    claude.answers = [text("One."), text("Two.")]
    await wake(device, speech)
    await speech.hears("First.")
    await device.wait_for_phase("replying")
    await device.wait_for_phase("idle", timeout=5)
    await device.send({"type": "wake", "wake_word": "Alexa"})
    grok = await openai.connection(0)
    await grok.wait_for("session.update")
    await device.send_audio(b"\x01\x00" * 1600)
    await grok.wait_for("input_audio_buffer.append")
    await wake(device, speech, "hey_jarvis")
    await asyncio.wait_for(grok.closed.wait(), 3)
    await speech.hears("Second.")
    await wait_until(lambda: len(claude.requests) == 2, 3, "second question")
    assert words(claude.requests[1]["messages"][0]) == ["First."]


async def test_a_wake_without_a_word_is_groks(device, speech, openai):
    await device.send({"type": "wake"})
    await openai.connection(0)
    await asyncio.sleep(0.2)
    # Grok only has the speech server guard it.
    assert all(m["type"] != "say" for m in speech.received) and speech.connections <= 1


async def test_talking_over_it(device, speech, claude):
    speech.ms_per_char = 100
    claude.answers = [text("A first sentence here. ", "Then the second one. ", "And a third. ", HOLD, "Never said."), text("Sure.")]
    await wake(device, speech)
    await speech.hears("Tell me a story.")
    await device.wait_for_phase("replying")
    await asyncio.sleep(0.4)
    await speech.start_talking()
    await device.wait_for_phase("listening", 2)
    await wait_until(lambda: {"type": "cancel"} in speech.received, 2, "cancel")
    await asyncio.sleep(0.2)
    before = len(device.audio)
    await asyncio.sleep(2)
    assert len(device.audio) == before and device.phases[-1] == "listening"
    await speech.hears("Wait, a shorter one.", started=False)
    await device.wait_for_phase("replying", 2)
    sent = claude.requests[1]["messages"]
    assert [m["role"] for m in sent] == ["user", "assistant", "user"]
    assert words(sent[1]) == ["A first sentence here. … (the user cut in here)"]


async def test_cut_after_claude_was_done_writing(device, speech, claude):
    speech.ms_per_char = 100
    claude.answers = [text("A first sentence here. ", "Then the second one."), text("Ok.")]
    await wake(device, speech)
    await speech.hears("Go.")
    await device.wait_for_phase("replying")
    await asyncio.sleep(0.3)
    await speech.hears("Stop there, what about Mars?")
    await wait_until(lambda: len(claude.requests) == 2, 3, "second question")
    assert words(claude.requests[1]["messages"][1]) == ["A first sentence here. … (the user cut in here)"]


async def test_a_question_in_two_halves_is_one(device, speech, claude):
    claude.answers = [text(HOLD, "x"), text("Right.")]
    await wake(device, speech)
    await speech.hears("What is the capital")
    await wait_until(lambda: claude.requests, 3, "question")
    await speech.hears("of Hungary?")
    await wait_until(lambda: len(claude.requests) == 2, 3, "whole question")
    assert len(claude.requests[1]["messages"]) == 1
    assert words(claude.requests[1]["messages"][0]) == ["What is the capital", "of Hungary?"]


@pytest.mark.parametrize("while_answering", [True, False])
async def test_never_mind(device, speech, claude, while_answering):
    claude.answers = [text(HOLD, "x"), text("Hm.")]
    await wake(device, speech)
    if while_answering:
        await speech.hears("What is love?")
        await wait_until(lambda: claude.requests, 3, "question")
    await speech.hears("Never mind.")
    await device.wait_for_phase("idle")
    assert speech.said == [] and len(claude.requests) == while_answering
    claude.answers = [text("Hm.")]
    await device.send({"type": "wake", "wake_word": "hey jarvis"})
    await speech.hears("Other question.")
    await wait_until(lambda: len(claude.requests) == while_answering + 1, 3, "next question")
    # What was asked first and then called off isn't answered after all.
    assert words(claude.requests[-1]["messages"][-1]) == ["Other question."]


async def test_no_words(device, speech, claude):
    await wake(device, speech)
    await speech.hears("")
    await device.wait_for_phase("idle")
    assert not claude.requests


async def test_tools(device, speech, claude, running):
    done = []

    async def lamp(args):
        done.append(args)
        return "off"

    await wake(device, speech)
    await wait_until(lambda: running[0].app.agent._tools.names, 3, "tools")
    running[0].app.agent._tools._handlers["lamp"] = lamp
    claude.answers = [([("thinking", None), ("lamp", {"on": False})], "tool_use"), text("Lamp's off.")]
    await speech.hears("Lamp off.")
    await device.wait_for_phase("replying")
    assert done == [{"on": False}]
    sent = claude.requests[1]["messages"]
    assert sent[1]["content"] == [{"type": "thinking", "thinking": "", "signature": "sig"},
                                  {"type": "tool_use", "id": "tu1", "name": "lamp", "input": {"on": False}}]
    assert sent[2]["content"] == [{"type": "tool_result", "tool_use_id": "tu1", "content": "off"}]


async def test_talking_while_a_tool_runs(device, speech, claude, running):
    go = asyncio.Event()

    async def slow(args):
        await go.wait()
        return "done"

    await wake(device, speech)
    await wait_until(lambda: running[0].app.agent._tools.names, 3, "tools")
    running[0].app.agent._tools._handlers["slow"] = slow
    claude.answers = [([("slow", {})], "tool_use"), text("Both done.")]
    await speech.hears("Do it.")
    await wait_until(lambda: {"type": "working"} in device.messages, 3, "working")
    await speech.hears("And hurry.")
    await asyncio.sleep(0.2)
    assert len(claude.requests) == 1
    go.set()
    await device.wait_for_phase("replying")
    last = claude.requests[1]["messages"][-1]["content"]
    assert [b["type"] for b in last] == ["tool_result", "text"] and last[1]["text"] == "And hurry."


async def test_stop_while_a_tool_runs(device, speech, claude, running):
    async def slow(args):
        await asyncio.sleep(60)

    await wake(device, speech)
    await wait_until(lambda: running[0].app.agent._tools.names, 3, "tools")
    running[0].app.agent._tools._handlers["slow"] = slow
    claude.answers = [([("slow", {})], "tool_use"), text("Yes.")]
    await speech.hears("Do it.")
    await wait_until(lambda: {"type": "working"} in device.messages, 3, "working")
    await device.send({"type": "interrupt"})
    await asyncio.sleep(0.3)
    assert len(claude.requests) == 1
    await device.send({"type": "wake", "wake_word": "hey jarvis"})
    await speech.hears("Are you there?")
    await wait_until(lambda: len(claude.requests) == 2, 3, "next question")
    assert [m["role"] for m in claude.requests[1]["messages"]] == ["user", "assistant", "user", "assistant", "user"]


async def test_says_goodbye_and_stops_listening(device, speech, claude):
    claude.answers = [([("text", ["Good night."]), ("end_conversation", {})], "tool_use"), text("Sleep well.")]
    await wake(device, speech)
    await speech.hears("Good night.")
    await wait_until(lambda: {"type": "end"} in device.messages, 3, "end")
    await device.wait_for_phase("idle", timeout=5)
    assert speech.said == ["Good night."] and device.phases[-2:] == ["replying", "idle"]
    assert len(claude.requests) == 1  # another answer would say goodbye again
    assert "error" not in [m["type"] for m in device.messages]


async def test_web_search_goes_on_after_a_pause(device, speech, claude):
    search = {"type": "server_tool_use", "id": "s1", "name": "web_search", "input": {}}
    found = {"type": "web_search_tool_result", "tool_use_id": "s1", "content": []}
    claude.answers = [([("text", ["Let me look."]), ("raw", search), ("raw", found)], "pause_turn"), text("Sunny.")]
    await wake(device, speech)
    await speech.hears("Weather?")
    await wait_until(lambda: speech.said == ["Let me look.", "Sunny."], 3, "both")
    assert [b["type"] for b in claude.requests[1]["messages"][-1]["content"]] == ["text", "server_tool_use", "web_search_tool_result"]
    assert {"type": "working"} in device.messages
    await device.wait_for_phase("idle", timeout=5)


@pytest.mark.parametrize("answers,says,asked", [
    ([529, text("Fine.")], "Fine.", 2), ([529, 529], "Sorry, I can't reach Claude right now.", 2),
    ([401], "Claude refused the request.", 1)])
async def test_claude_in_trouble(device, speech, claude, answers, says, asked, caplog):
    claude.answers = answers
    await wake(device, speech)
    await speech.hears("Hello?")
    await device.wait_for_phase("replying")
    assert speech.said[0].startswith(says) and len(claude.requests) == asked and "claude-key" not in caplog.text


async def test_speech_server_down(start_addon):
    addon = await start_addon(SPEECH_URL="ws://127.0.0.1:9")
    device = await addon.connect()
    await device.send({"type": "wake", "wake_word": "hey jarvis"})
    await wait_until(device.errors if callable(device.errors) else lambda: device.errors, 5, "error")
    await device.close()


async def test_without_a_speech_server_its_grok(start_addon, openai):
    addon = await start_addon(SPEECH_URL="")
    device = await addon.connect()
    await device.send({"type": "wake", "wake_word": "hey jarvis"})
    await openai.connection(0)
    await device.close()


@pytest.mark.parametrize("whole,pieces", [
    ("Hello there. How are you?", ["Hello there.", "How are you?"]),
    ("It's 27.5 degrees. Nice!", ["It's 27.5 degrees.", "Nice!"]),
    ("Ma 2026. december 24. van. Jó napot!", ["Ma 2026. december 24. van.", "Jó napot!"]),
    ("Ask Dr. Kovács about it. He knows.", ["Ask Dr. Kovács about it.", "He knows."]),
    ("Well, that is a fairly long first clause, and it goes on. Yes, a second one that is just as long, here.",
     ["Well, that is a fairly long first clause,", "and it goes on.", "Yes, a second one that is just as long, here."]),
    ("**Bold** move:\n- one\n- two", ["Bold move:", "one", "two"]),
    ("See [this](https://x.y/z).", ["See this."]), ("…", [])])
@pytest.mark.parametrize("step", [1, 7, 1000])
def test_sentences(whole, pieces, step):
    s, out = Sentences(), []
    for i in range(0, len(whole), step):
        out += s.feed(whole[i:i + step])
    out += s.rest()
    # A sentence that has come whole needn't be split for speed.
    assert " ".join(out) == " ".join(pieces) and (step == 1000 or out == pieces)


@pytest.mark.parametrize("said,default,lang", [
    ("Kapcsold le a lámpát!", "en", "hu"), ("Turn off the light.", "hu", "en"), ("Igen, kész.", "en", "hu"),
    ("Budapest.", "hu", "hu"), ("Budapest.", "en", "en"), ("The café is open.", "en", "en"), ("Szia Ben!", "en", "hu")])
def test_language(said, default, lang):
    assert language(said, default) == lang


def test_memory_forgets():
    m = Memory()
    m.messages = [{"role": "user" if i % 2 == 0 else "assistant", "content": [{"type": "text", "text": str(i)}]} for i in range(64)]
    m.touch()
    m.recall(60)
    m.trim()
    assert 30 <= len(m.messages) <= 34 and m.messages[0]["role"] == "user"
    m.recall(-1)
    assert m.messages == []
