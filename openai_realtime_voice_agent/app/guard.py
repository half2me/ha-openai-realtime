"""Keeps Grok from hearing itself, with the speech server's help.

The device's microphone picks up some of the reply it plays, and Grok, whose
turn detection runs on its own servers, takes that for the user. So while a
reply plays, Grok gets silence and the speech server (standalone/speech) gets
the microphone. That one knows the reply's words: when it hears others, the
reply stops, and what the user said goes to Grok as text.

Without the speech server, Grok hears everything, as before.
"""
import asyncio
import base64
import json
import logging
import time
from typing import Awaitable, Callable, Optional

from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed

logger = logging.getLogger(__name__)

BYTES_PER_S = 48000  # 24 kHz, 16-bit, mono


class Guard:
    # The device plays the reply a little after it's sent, and the room rings on.
    TAIL_S = 0.6
    # How long after the reply the server may still be making up its mind.
    DOUBT_S = 3.0
    # What Grok gets of the moment before it listens again, so a first word isn't cut.
    HELD_BYTES = int(0.3 * BYTES_PER_S)

    def __init__(self, url: str, on_started: Callable[[], Awaitable[None]], on_turn: Callable[[str], Awaitable[None]]):
        self._url = url
        self._on_started, self._on_turn = on_started, on_turn
        self._ws = None
        self._reader: Optional[asyncio.Task] = None
        self._until = 0.0  # when the reply sent so far has played
        self._maybe = False  # the server hears something that may be the user
        self._talking = False  # it is the user, and they haven't finished
        self._closed_to_grok = False
        self._held = bytearray()

    async def open(self, timeout: float) -> None:
        try:
            self._ws = await asyncio.wait_for(connect(self._url, max_size=None, compression=None), timeout)
        except Exception as e:
            logger.warning(f"⚠️ no speech server, so Grok may hear itself: {e!r}")
            return
        self._reader = asyncio.create_task(self._read())
        await self._send({"type": "guard"})

    async def close(self) -> None:
        ws, self._ws = self._ws, None
        if ws is not None:
            await ws.close()
        if self._reader is not None and self._reader is not asyncio.current_task():
            await asyncio.gather(self._reader, return_exceptions=True)

    async def playing(self, audio: bytes, text: str) -> None:
        """A piece of the reply is on its way to the device."""
        self._until = max(time.monotonic(), self._until) + len(audio) / BYTES_PER_S
        await self._send({"type": "played", "audio": base64.b64encode(audio).decode("ascii"), "text": text})

    async def stopped(self) -> None:
        """The reply was cut off."""
        self._until = 0.0
        await self._send({"type": "cancel"})

    async def clear(self) -> None:
        self._maybe = self._talking = False
        self._held.clear()
        await self._send({"type": "clear"})

    async def for_grok(self, audio: bytes) -> bytes:
        """What Grok gets of this piece from the microphone."""
        now = time.monotonic()
        listening_for_it = self._ws is not None and (
            now < self._until + self.TAIL_S
            or self._talking
            or (self._maybe and now < self._until + self.TAIL_S + self.DOUBT_S)
        )
        if listening_for_it:
            self._closed_to_grok = True
            self._held += audio
            del self._held[: -self.HELD_BYTES]
            await self._send(audio)
            return bytes(len(audio))  # silence, so Grok's turn detection goes on
        if self._closed_to_grok:
            self._closed_to_grok = False
            audio = bytes(self._held) + audio
            await self.clear()
        return audio

    async def _send(self, message: dict | bytes) -> None:
        if self._ws is None:
            return
        try:
            await self._ws.send(message if isinstance(message, bytes) else json.dumps(message))
        except ConnectionClosed:
            pass  # the reader reports it

    async def _read(self) -> None:
        try:
            async for message in self._ws:
                if isinstance(message, bytes):
                    continue
                data = json.loads(message)
                if data["type"] == "maybe":
                    self._maybe = True
                elif data["type"] == "ignored":
                    self._maybe = False
                elif not self._closed_to_grok:
                    continue  # too late: Grok has the microphone, and hears it itself
                elif data["type"] == "speech_started":
                    self._maybe, self._talking = False, True
                    logger.info("✋ the user talks over the reply")
                    await self._on_started()
                elif data["type"] == "turn" and self._talking:
                    self._talking = False
                    self._held.clear()  # Grok gets these words as text
                    await self._on_turn(data["text"].strip())
        except ConnectionClosed:
            pass
        except Exception:
            logger.exception("❌ reading from the speech server failed")
        if self._ws is not None:
            logger.warning("⚠️ lost the speech server: Grok may hear itself")
        self._ws, self._maybe, self._talking = None, False, False
