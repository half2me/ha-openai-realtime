"""Hand a hard question to Claude and get back something short to say aloud."""
import logging

import httpx

from app.tools import Handler

logger = logging.getLogger(__name__)

URL = "https://api.anthropic.com/v1/messages"
VERSION = "2026-10-21"

ASK_CLAUDE_DEFINITION = {
    "type": "function",
    "name": "ask_claude",
    "description": (
        "Hand a question to Claude, a slower model that thinks deeply. Use it when the user asks for Claude, or "
        "asks you to think hard, and for questions that need careful reasoning: working through a problem, "
        "planning, comparing options, maths, code or engineering. Not for small talk, simple facts, the weather "
        "or news: answer those yourself. It takes from several seconds to a minute."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "question": {
                "type": "string",
                "description": (
                    "The full question in the user's language. Claude hears nothing of this conversation, so "
                    "include every detail that matters from it."
                ),
            }
        },
        "required": ["question"],
    },
}

SYSTEM = (
    "A voice assistant in someone's home passes you a question it wants thought through. Your answer is read "
    "aloud, so write plain spoken sentences: no lists, headings, markdown, symbols, code or links. Give the "
    "conclusion first, then the one or two reasons that matter most. Keep it under about 100 words unless the "
    "question asks for more. Answer in the language of the question. You can't ask anything back: if something "
    "is missing, say what you assumed. If you aren't sure, or it depends on recent events you may not know of, "
    "say so."
)


def ask_claude(api_key: str, model: str, effort: str, timeout_s: float, url: str = URL) -> Handler:
    async def ask(arguments: dict) -> str:
        question = str(arguments.get("question", "")).strip()
        if not question:
            return "No question was given."
        logger.info(f"🧠 ask_claude ({model}, {effort}): {question!r}")
        try:
            async with httpx.AsyncClient(timeout=timeout_s) as http:
                response = await http.post(
                    url,
                    headers={"x-api-key": api_key, "anthropic-version": VERSION},
                    json={
                        "model": model,
                        "max_tokens": 16000,
                        "output_config": {"effort": effort},
                        "system": SYSTEM,
                        "messages": [{"role": "user", "content": question}],
                    },
                )
        except httpx.TimeoutException:
            logger.error(f"❌ ask_claude: no answer in {timeout_s:.0f} s")
            return "Claude took too long. Say so, and offer your own answer."
        except httpx.HTTPError as e:
            logger.error(f"❌ ask_claude failed: {e!r}")
            return "Claude couldn't be reached. Say so, and offer your own answer."
        if response.status_code != 200:
            # The body names the problem (a wrong key, no credit); it never holds the key.
            logger.error(f"❌ ask_claude: HTTP {response.status_code}: {response.text[:300]}")
            return "Claude refused the request. Say Claude isn't working right now, and offer your own answer."
        body = response.json()
        answer = "".join(b.get("text", "") for b in body.get("content", []) if b.get("type") == "text").strip()
        usage = body.get("usage") or {}
        logger.info(
            f"🧠 Claude answered in {response.elapsed.total_seconds():.1f} s "
            f"({usage.get('input_tokens')} in, {usage.get('output_tokens')} out, {body.get('stop_reason')}): {answer}"
        )
        if not answer:
            return "Claude gave no answer. Say so, and offer your own answer."
        return f"Claude's answer, to pass on in your own voice without leaving out anything important:\n{answer}"

    return ask
