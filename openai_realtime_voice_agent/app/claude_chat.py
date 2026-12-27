"""The Claude engine: the user's words go to Claude as text, and its answer is spoken sentence by sentence.

Nothing here is a speech-to-speech model. The speech server
(standalone/speech/server.py), on the owner's own NVIDIA card, decides when the
user has spoken, writes it down and speaks the reply; Claude's Messages API
does the thinking, uses the tools and searches the web. Only text leaves the
home, and only while there is something to answer, so an open conversation
costs nothing.
"""
import asyncio
import json
import logging
import re
import time
from dataclasses import replace
from datetime import datetime, timezone
from typing import Optional
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import httpx
from openai import AsyncOpenAI
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed

from app import prompts
from app.claude import VERSION
from app.config import Settings
from app.grok import NEVER_MIND, _words
from app.session import SessionEvents, SessionFailed, SessionSetup

logger = logging.getLogger(__name__)

# --- text to speak ------------------------------------------------------------------

_SENTENCE = re.compile(r"[.!?…]+[\"'”’)]*\s+(?=[\"'“„(¿¡]*[^\W\d_])|\n+")
_CLAUSE = re.compile(r"[,;:–—]\s+")
_ABBREVIATION = re.compile(r"\b(?:dr|mr|mrs|ms|st|prof|ifj|id|kb|pl|ill|stb|vs|[a-z])\.\s+$", re.I)


class Sentences:
    """Cuts streaming text where a speaker would pause. The first piece may be
    just a clause, so that speech starts sooner."""

    FIRST_CLAUSE = 30

    def __init__(self) -> None:
        self._text = ""
        self._first = True

    def feed(self, text: str) -> list[str]:
        self._text += text
        out = []
        while (cut := self._cut()) is not None:
            piece, self._text = self._text[:cut], self._text[cut:]
            if piece := spoken(piece):
                out.append(piece)
                self._first = False
        return out

    def _cut(self) -> Optional[int]:
        for match in _SENTENCE.finditer(self._text):
            end, after = match.end(), self._text[match.end():].lstrip("\"'“„(¿¡")
            # "24. december": a small letter follows, so it's no sentence end.
            if "\n" not in match.group() and (after[:1].islower() or _ABBREVIATION.search(self._text[:end])):
                continue
            return end
        if self._first:
            for match in _CLAUSE.finditer(self._text):
                if match.start() >= self.FIRST_CLAUSE:
                    return match.end()
        return None

    def rest(self) -> list[str]:
        piece, self._text = spoken(self._text), ""
        return [piece] if piece else []


def spoken(text: str) -> str:
    """Text without what can't be said aloud."""
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"https?://\S+", "", text)
    text = re.sub(r"^\s*(?:[-*•]|#+)\s+", "", text, flags=re.M)
    text = re.sub(r"[*_`#|~]+", "", text)
    text = " ".join(text.split())
    return text if re.search(r"\w", text) else ""


_HUNGARIAN = set(
    "a az és hogy nem van egy is ez azt meg de ha már csak még mint most vagy itt ott igen ki mi kell lesz volt "
    "fok jó napot szia köszönöm kérlek mennyi hány milyen nincs rendben kész be fel le éppen szívesen".split()
)
_ENGLISH = set(
    "the and is it to of you i that in for on what are this with not do be can have so but a my your was it's "
    "i'm yes no off done here there okay how will would about at or if hi hello thanks".split()
)


def language(text: str, default: str) -> str:
    """"en" or "hu"; `default` when it could be either."""
    words = re.findall(r"[^\W\d_]+(?:'[^\W\d_]+)?", text.lower())
    hu = sum(w in _HUNGARIAN for w in words) + sum(1 for w in words if re.search("[áéíóöőúüű]", w))
    en = sum(w in _ENGLISH for w in words)
    return default if hu == en else "hu" if hu > en else "en"


# --- the conversation -----------------------------------------------------------------


class Memory:
    """The conversation with Claude, which outlives the sessions: a wake soon enough carries on with it."""

    MAX_MESSAGES = 60

    def __init__(self) -> None:
        self.messages: list[dict] = []
        self.language = "en"
        self.clock = 0.0  # when Claude was last told the time
        self._used = 0.0

    def touch(self) -> None:
        self._used = time.monotonic()

    def recall(self, max_age_s: float) -> None:
        if time.monotonic() - self._used > max_age_s:
            self.messages, self.clock = [], 0.0

    def trim(self) -> None:
        """Forget the oldest turns, starting what's left at something the user said."""
        if len(self.messages) <= self.MAX_MESSAGES:
            return
        for i in range(self.MAX_MESSAGES // 2, len(self.messages)):
            if is_said(self.messages[i]):
                self.messages, self.clock = self.messages[i:], 0.0
                return


def is_said(message: dict) -> bool:
    """Whether a message holds the user's words only, not tool results."""
    return message["role"] == "user" and all(block["type"] == "text" for block in message["content"])


def open_calls(messages: list[dict]) -> list[str]:
    """The ids of the last message's tool calls: nothing has answered them."""
    if not messages or messages[-1]["role"] != "assistant":
        return []
    return [block["id"] for block in messages[-1]["content"] if block["type"] == "tool_use"]


class ClaudeError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(f"HTTP {status}: {message}" if status else message)
        self.status = status


class ClaudeSession:
    ROLLS_OVER = False
    spoke = False
    WEB_SEARCH = "web_search_20250305"  # the basic one: it needs no code execution, and is quicker
    MAX_SEARCHES = 3
    MAX_TOKENS = 8000
    TELL_TIME_EVERY_S = 300
    RETRY_AFTER_S = 0.6
    APOLOGY = {
        "en": "Sorry, I can't reach Claude right now.",
        "hu": "Bocsánat, most nem érem el Claude-ot.",
    }
    REFUSED = {
        "en": "Claude refused the request. The app's log says why.",
        "hu": "Claude elutasította a kérést. Az okát az alkalmazás naplója mutatja.",
    }

    def __init__(self, settings: Settings, client: AsyncOpenAI, events: SessionEvents, memory: Memory):
        self.settings = settings
        self._events = events
        self._memory = memory
        self._speech = None
        self._reader: Optional[asyncio.Task] = None
        self._http = httpx.AsyncClient(timeout=httpx.Timeout(settings.claude_timeout_s, connect=5.0))
        self._prewarm: Optional[asyncio.Task] = None
        self._closing = False
        self._system = ""
        self._tools: list[dict] = []
        self._time_zone = ""
        # The answer being made, and whether Claude's part of it is done.
        self._turn: Optional[asyncio.Task] = None
        self._writing = False
        # What was asked to be spoken and hasn't come back yet, by id; ids of a dropped reply are not in it.
        self._unsaid: dict[int, str] = {}
        self._next_id = 0
        # This answer's sentences, with when each starts playing.
        self._playing: list[tuple[float, str]] = []
        self._playing_until = 0.0
        self._waiting_words: list[str] = []
        self._said_something = False
        self._heard_at = 0.0

    @property
    def busy(self) -> bool:
        return self._writing or bool(self._unsaid)

    # --- opening and closing ---------------------------------------------------------

    async def connect(self, timeout: float) -> None:
        self._prewarm = asyncio.create_task(self._open_line())
        self._speech = await asyncio.wait_for(
            connect(self.settings.speech_url, max_size=None, compression=None), timeout
        )
        self._reader = asyncio.create_task(self._read())

    async def _open_line(self) -> None:
        """Have the connection to Claude ready before there's a question."""
        try:
            await self._http.get(self.settings.claude_url.replace("/v1/messages", "/"))
        except httpx.HTTPError:
            pass

    async def configure(self, setup: SessionSetup, timeout: float) -> None:
        s = self.settings
        if not s.anthropic_api_key:
            raise SessionFailed("ANTHROPIC_API_KEY isn't set")
        self._system = prompts.claude(s, setup.home)
        self._time_zone = setup.home.time_zone
        self._tools = [
            {"name": d["name"], "description": d["description"], "input_schema": d["parameters"]}
            for d in setup.tools.definitions
            if d["name"] != "ask_claude"
        ]
        if s.enable_web_search:
            search: dict = {"type": self.WEB_SEARCH, "name": "web_search", "max_uses": self.MAX_SEARCHES}
            # Without the country: Claude's search takes only some, and refuses the whole request over
            # any other (HU, for one). The instructions name the country anyway.
            if location := replace(setup.home, country="").web_search_location():
                search["user_location"] = location
            self._tools.append(search)
        self._memory.recall(s.claude_remember_s)
        if calls := open_calls(self._memory.messages):  # the last session ended while these ran
            self._memory.messages += [
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": c, "content": "The connection was lost; unknown."} for c in calls
                ]},
                {"role": "assistant", "content": [{"type": "text", "text": "(stopped)"}]},
            ]

    async def close(self) -> None:
        self._closing = True
        for task in (self._turn, self._prewarm):
            if task is not None:
                task.cancel()
        self._keep_what_was_heard()
        if self._speech is not None:
            await self._speech.close()
        if self._reader is not None and self._reader is not asyncio.current_task():
            await asyncio.gather(self._reader, return_exceptions=True)
        await self._http.aclose()

    # --- what the agent sends ----------------------------------------------------------

    async def _send(self, message: dict | bytes) -> None:
        try:
            await self._speech.send(message if isinstance(message, bytes) else json.dumps(message, ensure_ascii=False))
        except ConnectionClosed:
            pass  # the reader reports it

    async def send_audio(self, audio: bytes) -> None:
        await self._send(audio)

    async def clear_input(self) -> None:
        await self._send({"type": "clear"})

    async def interrupt(self) -> None:
        await self._cut()
        self._waiting_words = []
        # What was asked and then stopped must not be answered with the next question.
        messages = self._memory.messages
        if messages and is_said(messages[-1]):
            messages.pop()
            self._memory.clock = 0.0
        await self.clear_input()

    async def send_tool_results(self, results: list[tuple[str, str]], *, answer: bool) -> None:
        calls = open_calls(self._memory.messages)
        blocks = [
            {"type": "tool_result", "tool_use_id": call_id, "content": output or "(nothing)"}
            for call_id, output in results
            if call_id in calls
        ]
        if not blocks:
            return
        self._memory.messages.append({"role": "user", "content": blocks})
        words, self._waiting_words = self._waiting_words, []
        if words:
            self._add_words(" ".join(words))
        if answer or words:
            self._answer()
        else:
            self._memory.messages.append({"role": "assistant", "content": [{"type": "text", "text": "(stopped)"}]})

    async def speak(self, instruction: str) -> None:
        self._add_words(f"[{instruction}]")
        self._answer()

    def woke(self) -> None:
        pass

    def real_speech(self) -> None:
        pass

    # --- the speech server ----------------------------------------------------------------

    async def _read(self) -> None:
        reason = "the speech server closed the connection"
        try:
            audio_of: Optional[int] = None
            async for message in self._speech:
                if isinstance(message, bytes):
                    self._said(audio_of, message)
                    continue
                data = json.loads(message)
                if data["type"] == "audio":
                    audio_of = data["id"]
                elif data["type"] == "speech_started":
                    await self._cut()
                    self._events.user_started()
                elif data["type"] == "turn":
                    self._heard_at = time.monotonic()
                    await self._heard(data["text"].strip())
        except Exception as e:
            logger.exception("❌ reading from the speech server failed")
            reason = repr(e)
        if not self._closing:
            await self._events.session_lost(self, reason)

    async def _heard(self, text: str) -> None:
        self._events.user_stopped()
        if not re.search(r"\w", text):
            logger.info("👂 no words in that")
            if not open_calls(self._memory.messages):
                self._events.turn_failed("heard no words")
            return
        if self.settings.log_what_you_say:
            logger.info(f"🗣️ You: {text}")
        if NEVER_MIND.fullmatch(_words(text)):
            await self._events.dismissed()
            return
        self._memory.language = language(text, self._memory.language)
        if open_calls(self._memory.messages) and not self._closing:
            self._waiting_words.append(text)  # goes along with the tools' results
            return
        self._add_words(text)
        self._answer()

    def _said(self, reply_id: Optional[int], audio: bytes) -> None:
        """A sentence's audio has come."""
        text = self._unsaid.pop(reply_id, None)
        if text is None:
            return  # of a reply dropped since
        now = time.monotonic()
        if not self._playing:
            logger.info(f"⏱️ speaking {(now - self._heard_at) * 1000:.0f} ms after the end of the turn was noticed")
        start = max(now, self._playing_until)
        self._playing.append((start, text))
        self._playing_until = start + len(audio) / 48000
        if audio:
            self._events.reply_audio(audio)
        self._maybe_ended()

    def _maybe_ended(self) -> None:
        if not self._writing and not self._unsaid:
            self._events.reply_ended()

    async def _say(self, text: str) -> None:
        self._next_id += 1
        self._unsaid[self._next_id] = text
        self._said_something = True
        self._memory.language = language(text, self._memory.language)
        await self._send({"type": "say", "id": self._next_id, "text": text, "lang": self._memory.language})

    # --- the conversation -------------------------------------------------------------------

    def _add_words(self, text: str) -> None:
        """Add what the user said. A question cut off before its answer began is one with what follows."""
        memory = self._memory
        blocks = [{"type": "text", "text": text}]
        now = time.monotonic()
        if not memory.clock or now - memory.clock > self.TELL_TIME_EVERY_S:
            memory.clock = now
            blocks.insert(0, {"type": "text", "text": f"<time>{self._time()}</time>"})
        if memory.messages and memory.messages[-1]["role"] == "user":
            memory.messages[-1]["content"].extend(blocks)
        else:
            memory.trim()
            memory.messages.append({"role": "user", "content": blocks})
        memory.touch()
        self._said_something = False

    def _time(self) -> str:
        try:
            now, zone = datetime.now(ZoneInfo(self._time_zone)), self._time_zone
        except (ZoneInfoNotFoundError, ValueError):
            now, zone = datetime.now(timezone.utc), "UTC"
        return f"{now:%A} {now.day} {now:%B %Y}, {now:%H:%M} ({zone})"

    async def _cut(self) -> None:
        """Drop the answer being made or spoken."""
        if self._turn is not None and not self._turn.done():
            self._turn.cancel()
            await asyncio.wait({self._turn})
        if self._unsaid or time.monotonic() < self._playing_until:
            logger.info("✋ talked over: dropping the rest of the reply")
            await self._send({"type": "cancel"})
        self._keep_what_was_heard()

    def _keep_what_was_heard(self) -> None:
        """Leave in the conversation only as much of the reply as was really spoken."""
        now, messages = time.monotonic(), self._memory.messages
        whole = not self._writing and not self._unsaid and now >= self._playing_until
        if not whole and not open_calls(messages):
            if not self._writing and messages and messages[-1]["role"] == "assistant":
                messages.pop()
            heard = " ".join(text for start, text in self._playing if start < now)
            if heard:
                messages.append(
                    {"role": "assistant", "content": [{"type": "text", "text": f"{heard} … (the user cut in here)"}]}
                )
        self._writing = False
        self._unsaid = {}
        self._playing = []
        self._playing_until = 0.0

    def _answer(self) -> None:
        self._playing = []
        self._writing = True
        self._turn = asyncio.create_task(self._make_answer(), name="claude_answer")

    async def _make_answer(self) -> None:
        started = time.monotonic()
        try:
            blocks = await self._ask_again_if_needed()
        except (ClaudeError, httpx.HTTPError) as e:
            logger.error(f"❌ Claude: {e!r}" if not isinstance(e, ClaudeError) else f"❌ Claude: {e}")
            refused = isinstance(e, ClaudeError) and 400 <= e.status < 500 and e.status != 429
            await self._say((self.REFUSED if refused else self.APOLOGY)[self._memory.language])
            self._writing = False
            return
        except Exception:
            logger.exception("❌ answering failed")
            self._writing = False
            self._events.turn_failed("answering failed")
            return
        if not any(b["type"] in ("text", "tool_use") for b in blocks):
            blocks = [{"type": "text", "text": "(silence)"}]
        self._memory.messages.append({"role": "assistant", "content": blocks})
        self._memory.touch()
        text = "".join(b["text"] for b in blocks if b["type"] == "text").strip() if self._said_something else ""
        self.spoke = bool(text)
        if text and self.settings.log_what_you_say:
            logger.info(f"💬 Claude: {text}")
        logger.info(f"🧠 Claude was done in {time.monotonic() - started:.1f} s")
        self._writing = False
        calls = [b for b in blocks if b["type"] == "tool_use"]
        for call in calls:
            self._events.tool_call(call["id"], call["name"], json.dumps(call["input"]))
        if calls:
            self._events.response_done(self)
        elif not self._said_something:
            self._events.turn_failed("Claude said nothing")
            return
        self._maybe_ended()

    async def _ask_again_if_needed(self) -> list[dict]:
        """One answer from Claude: again if it paused in a long search, and once more if it was overloaded."""
        blocks: list[dict] = []
        retried = False
        while True:
            try:
                more, stop = await self._ask(blocks)
            except (ClaudeError, httpx.TransportError) as e:
                worth_it = not isinstance(e, ClaudeError) or e.status in (0, 408, 429) or e.status >= 500
                if retried or not worth_it or self._said_something:
                    raise
                logger.warning(f"⚠️ Claude: {e!r}; trying once more")
                retried = True
                await asyncio.sleep(self.RETRY_AFTER_S)
                continue
            blocks += more
            if stop != "pause_turn":
                return blocks

    async def _ask(self, so_far: list[dict]) -> tuple[list[dict], str]:
        s = self.settings
        messages = self._memory.messages + ([{"role": "assistant", "content": so_far}] if so_far else [])
        body = {
            "model": s.claude_chat_model,
            "max_tokens": self.MAX_TOKENS,
            "output_config": {"effort": s.claude_chat_effort},
            "cache_control": {"type": "ephemeral"},
            "system": self._system,
            "messages": messages,
            "tools": self._tools,
            "stream": True,
        }
        headers = {"x-api-key": s.anthropic_api_key, "anthropic-version": VERSION}
        blocks: dict[int, dict] = {}
        arguments: dict[int, str] = {}
        sentences, stop, usage, first = Sentences(), "", {}, True
        started, searching = time.monotonic(), 0
        try:
            async with self._http.stream("POST", s.claude_url, headers=headers, json=body) as response:
                if response.status_code != 200:
                    # The body names the problem (a wrong key, no credit); it never holds the key.
                    raise ClaudeError(response.status_code, (await response.aread()).decode(errors="replace")[:300])
                async for line in response.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    event = json.loads(line[5:])
                    kind, i = event["type"], event.get("index")
                    if kind == "error":
                        raise ClaudeError(0, str(event.get("error")))
                    if kind == "message_start":
                        usage.update(event["message"].get("usage") or {})
                    elif kind == "message_delta":
                        stop = event["delta"].get("stop_reason") or stop
                        usage.update(event.get("usage") or {})
                    elif kind == "content_block_start":
                        block = blocks[i] = {k: v for k, v in event["content_block"].items() if v is not None}
                        if block["type"] == "server_tool_use":
                            logger.info("🔎 Claude searches the web")
                            searching += 1
                            self._events.work_started()
                        elif block["type"].endswith("_tool_result") and searching:
                            searching -= 1
                            self._events.work_finished()
                        elif block["type"] == "text" and block.get("text"):
                            for piece in sentences.feed(block["text"]):
                                await self._say(piece)
                    elif kind == "content_block_delta":
                        block, delta = blocks[i], event["delta"]
                        if delta["type"] == "text_delta":
                            if first:
                                logger.info(f"⏱️ Claude's first word after {(time.monotonic() - started) * 1000:.0f} ms")
                                first = False
                            block["text"] += delta["text"]
                            for piece in sentences.feed(delta["text"]):
                                await self._say(piece)
                        elif delta["type"] == "input_json_delta":
                            arguments[i] = arguments.get(i, "") + delta["partial_json"]
                        elif delta["type"] == "thinking_delta":
                            block["thinking"] = block.get("thinking", "") + delta["thinking"]
                        elif delta["type"] == "signature_delta":
                            block["signature"] = delta["signature"]
                        elif delta["type"] == "citations_delta":
                            block["citations"] = (block.get("citations") or []) + [delta["citation"]]
                    elif kind == "content_block_stop":
                        block = blocks[i]
                        if block["type"] in ("tool_use", "server_tool_use"):
                            block["input"] = json.loads(arguments.get(i) or "{}")
                            # What it said before a tool runs shouldn't wait for the tool.
                            for piece in sentences.rest():
                                await self._say(piece)
        finally:
            for _ in range(searching):
                self._events.work_finished()
        for piece in sentences.rest():
            await self._say(piece)
        logger.info(
            f"🧾 {usage.get('input_tokens')} in, {usage.get('cache_read_input_tokens')} from cache, "
            f"{usage.get('cache_creation_input_tokens')} to cache, {usage.get('output_tokens')} out ({stop})"
        )
        # The API takes no empty text back.
        return [b for _, b in sorted(blocks.items()) if b["type"] != "text" or b["text"].strip()], stop
