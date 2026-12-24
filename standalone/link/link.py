"""Does for the Voice PE what Home Assistant would, so it works without one.

The firmware needs a client on its ESPHome API: it starts listening for its
wake word only once one connects, and restarts every 15 minutes without one.
This is that client, and it stays connected. On first contact it also gives the
device an encryption key and its link to the backend (address, secret and
certificate), which the device accepts once its centre button is pressed.
"""
import asyncio
import base64
import hashlib
import hmac
import logging
import os
import secrets
import socket
import sys
from pathlib import Path

from aioesphomeapi import APIClient, APIConnectionError, TextSensorInfo, TextSensorState
from aioesphomeapi.core import EncryptionPlaintextAPIError, InvalidEncryptionKeyAPIError

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logging.getLogger("aioesphomeapi").setLevel(logging.ERROR)
log = logging.getLogger("link")

DATA = Path(os.environ.get("DATA_DIR", "/data"))
KEY_FILE = DATA / "api_key"  # the device's ESPHome encryption key; Home Assistant asks for it
GIVEN_SECRET_FILE = DATA / "given_secret"  # the secret last set on the device
ACTION = "set_addon_link"
RETRY_S = 5.0
# What a device without a key of its own yet encrypts with, on newer ESPHome
# versions; older ones aren't encrypted until they have one.
NO_KEY_YET = base64.b64encode(bytes(32)).decode()


def settings() -> dict[str, str]:
    """settings.env, with the environment's own values winning."""
    values: dict[str, str] = {}
    path = os.environ.get("SETTINGS_FILE")
    if path:
        for line in Path(path).read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                name, value = line.split("=", 1)
                values[name.strip()] = value.strip().strip("\"'")
    return {**values, **os.environ}


def write_private(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as f:
        f.write(text)


def pem(certificate: str) -> str:
    """The certificate as the firmware keeps it: one trailing newline."""
    return certificate.rstrip("\r\n") + "\n"


def fingerprint(url: str, certificate: str) -> str:
    """What the device's "Add-on link" shows for this link."""
    return hashlib.sha256(f"{url}\n{pem(certificate)}".encode()).hexdigest()[:16]


def proof(device_secret: str, url: str, secret: str, certificate: str) -> str:
    """A linked device takes a new link only with this, keyed by the secret it has."""
    link = f"{url}\n{secret}\n{pem(certificate)}"
    return hmac.new(device_secret.encode(), link.encode(), hashlib.sha256).hexdigest()


def own_address(towards: str, port: int) -> str:
    """This machine's address on the network the device is on."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.connect((towards, port))
        return s.getsockname()[0]


class Link:
    def __init__(self) -> None:
        env = settings()
        self.host = env.get("VOICE_PE_IP", "").strip()
        if not self.host:
            sys.exit("VOICE_PE_IP is required: set it in settings.env")
        self.api_port = int(env.get("VOICE_PE_API_PORT", "6053"))
        self.port = int(env.get("WEBSOCKET_PORT", "8765"))
        self.nas = env.get("NAS_IP", "").strip()
        self.tls = Path(env.get("TLS_DIR", "/data/tls"))
        self.set_secret = env.get("DEVICE_SECRET", "").strip()
        self.said: str | None = None

    def say(self, text: str, level: int = logging.INFO) -> None:
        """Log it, once until something else is said."""
        if text != self.said:
            self.said = text
            log.log(level, text)

    def key(self) -> str:
        if not KEY_FILE.exists():
            write_private(KEY_FILE, base64.b64encode(secrets.token_bytes(32)).decode())
        return KEY_FILE.read_text().strip()

    async def backend(self) -> tuple[str, str, str]:
        """The backend's address, secret and certificate, once it has made them."""
        certificate, secret = self.tls / "certificate.pem", self.tls / "device_secret"
        while not (certificate.exists() and (self.set_secret or secret.exists())):
            self.say("Waiting for the backend's first start (is XAI_API_KEY set?)")
            await asyncio.sleep(1)
        address = self.nas or own_address(self.host, self.api_port)
        return (
            f"wss://{address}:{self.port}/",
            self.set_secret or secret.read_text().strip(),
            certificate.read_text(),
        )

    async def run(self) -> None:
        while True:
            try:
                await self.session()
            except (EncryptionPlaintextAPIError, InvalidEncryptionKeyAPIError):
                # Not our key: either it has none yet, or something else's.
                if await self.adopt():
                    continue
                self.say(
                    "The Voice PE has another encryption key, so something else (Home Assistant?) set it up. "
                    "Factory reset it: hold its centre button about 22 s until the lights turn solid red, let go, "
                    "then give it your Wi-Fi again.",
                    logging.ERROR,
                )
            except (APIConnectionError, OSError, asyncio.TimeoutError) as e:
                self.say(f"Can't reach the Voice PE at {self.host}: {e}. Retrying", logging.WARNING)
            await asyncio.sleep(RETRY_S)

    async def adopt(self) -> bool:
        """Give a device without an encryption key ours; False if it has one already."""
        for first_key in (NO_KEY_YET, None):
            client = APIClient(self.host, self.api_port, None, noise_psk=first_key, client_info="grok-voice link")
            try:
                await client.connect(login=True)
                if await client.noise_encryption_set_key(self.key().encode()):
                    self.say("New Voice PE: encryption key set")
                    await asyncio.sleep(2)  # it drops its clients to start using the key
                    return True
            except (APIConnectionError, OSError, asyncio.TimeoutError):
                pass  # not this way: it has a key, or takes the other way
            finally:
                await client.disconnect(force=True)
        return False

    async def session(self) -> None:
        """Connect, and stay connected until the device goes away."""
        gone = asyncio.Event()

        async def on_stop(expected: bool) -> None:
            gone.set()

        client = APIClient(self.host, self.api_port, None, noise_psk=self.key(), client_info="grok-voice link")
        try:
            await client.connect(on_stop=on_stop, login=True)
            entities, services = await client.list_entities_services()
            action = next((s for s in services if s.name == ACTION), None)
            keys = {e.key: e.name for e in entities if isinstance(e, TextSensorInfo)}
            if action is None or not {"Add-on link", "Add-on connection"} <= set(keys.values()):
                self.say("This Voice PE doesn't have the speech-to-speech firmware: install it first", logging.ERROR)
                return
            states: dict[str, str] = {}
            changed = asyncio.Event()

            def on_state(state) -> None:
                if isinstance(state, TextSensorState) and state.key in keys and not state.missing_state:
                    states[keys[state.key]] = state.state
                    changed.set()

            client.subscribe_states(on_state)
            while not gone.is_set():
                waits = [asyncio.create_task(changed.wait()), asyncio.create_task(gone.wait())]
                try:
                    await asyncio.wait(waits, return_when=asyncio.FIRST_COMPLETED)
                finally:
                    for task in waits:
                        task.cancel()
                changed.clear()
                if not gone.is_set() and "Add-on connection" in states and "Add-on link" in states:
                    await self.check(client, action, states)
            self.say("The Voice PE went away. Reconnecting", logging.WARNING)
        finally:
            await client.disconnect(force=True)

    async def check(self, client: APIClient, action, states: dict[str, str]) -> None:
        """Link the device if it needs it, and say how things stand."""
        url, secret, certificate = await self.backend()
        connection = states["Add-on connection"]
        ours = states["Add-on link"] == fingerprint(url, certificate)
        if connection == "awaiting button" and ours:
            self.say("👉 Press the Voice PE's centre button once to accept the link")
            return
        if ours and connection == "connected":
            self.say(f"✅ Ready: the Voice PE is connected to {url}")
            return
        if ours and connection == "connecting":
            self.say(f"The Voice PE is linked but can't reach {url} yet", logging.WARNING)
            return
        given = GIVEN_SECRET_FILE.read_text().strip() if GIVEN_SECRET_FILE.exists() else secret
        result = await client.execute_service(
            action,
            {
                "url": url,
                "secret": secret,
                "certificate": certificate,
                "proof": proof(given, url, secret, certificate),
            },
            return_response=False,
        )
        if result is not None and not result.success:
            self.say(
                f"The Voice PE refused the link: {result.error_message}. If it stays, factory reset it "
                "(hold its centre button about 22 s until solid red).",
                logging.ERROR,
            )
            return
        write_private(GIVEN_SECRET_FILE, secret)
        self.say(f"Link to {url} given to the Voice PE")


if __name__ == "__main__":
    try:
        asyncio.run(Link().run())
    except KeyboardInterrupt:
        pass
