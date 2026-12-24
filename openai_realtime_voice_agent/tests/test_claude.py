import asyncio, json
import pytest
from aiohttp import web
from app.claude import ask_claude, ASK_CLAUDE_DEFINITION
from app.config import Settings
from app import prompts
from app.main import *  # noqa
from app.session import Home


async def serve(handler):
    app = web.Application(); app.router.add_post("/v1/messages", handler)
    runner = web.AppRunner(app); await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0); await site.start()
    return runner, f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}/v1/messages"


async def run(handler, args={"question": "Why?"}, timeout=5):
    runner, url = await serve(handler)
    try:
        return await ask_claude("sk-secret", "claude-opus-5-6", "medium", timeout, url)(args)
    finally:
        await runner.cleanup()


async def test_answer_and_request():
    seen = {}
    async def h(r):
        seen.update(await r.json()); seen["key"] = r.headers["x-api-key"]
        return web.json_response({"content": [{"type": "thinking", "thinking": "x"}, {"type": "text", "text": "Because."}],
                                  "stop_reason": "end_turn", "usage": {"input_tokens": 1, "output_tokens": 2}})
    out = await run(h)
    assert out.endswith("Because.") and "x\n" not in out
    assert seen["model"] == "claude-opus-5-6" and seen["output_config"] == {"effort": "medium"} and seen["key"] == "sk-secret"
    assert seen["messages"] == [{"role": "user", "content": "Why?"}]


async def test_refused_hides_key(caplog):
    async def h(r): return web.json_response({"error": {"message": "invalid x-api-key"}}, status=401)
    out = await run(h)
    assert "isn't working" in out and "sk-secret" not in caplog.text and "invalid" in caplog.text


async def test_timeout():
    async def h(r): await asyncio.sleep(3); return web.json_response({})
    assert "too long" in await run(h, timeout=0.3)


async def test_empty():
    async def h(r): return web.json_response({"content": []})
    assert "no answer" in await run(h)


@pytest.mark.parametrize("token", ["", "ha"])
def test_only_with_key(monkeypatch, token):
    for k, v in {"ENGINE": "grok", "XAI_API_KEY": "k", "LONGLIVED_TOKEN": token}.items(): monkeypatch.setenv(k, v)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    home = Home(town="", country="HU", time_zone="", temperature_unit="")
    assert "ask_claude" not in prompts.grok(Settings.from_env(), home)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "c")
    assert "ask_claude" in prompts.grok(Settings.from_env(), home)
