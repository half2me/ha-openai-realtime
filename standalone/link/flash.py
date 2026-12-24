"""Installs firmware on the Voice PE over the network, keeping its Wi-Fi and its link (firmware 1.8.0-ben.1 or later).

In the link container:  /data/venv/bin/python /grok/link/flash.py /grok/firmware.ota.bin

It offers the file on this machine for as long as it takes and asks the device,
over its encrypted ESPHome API, to install it.
"""
import asyncio
import hashlib
import socket
import sys
import threading
from functools import partial
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from aioesphomeapi import APIClient

from link import KEY_FILE, settings

TIMEOUT_S = 240


class Offer(BaseHTTPRequestHandler):
    def __init__(self, image: bytes, sent: threading.Event, *args) -> None:
        self.image, self.sent = image, sent
        super().__init__(*args)

    def do_GET(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Length", str(len(self.image)))
        self.end_headers()
        self.wfile.write(self.image)
        self.sent.set()

    def log_message(self, *args) -> None:
        pass


async def main(path: str) -> None:
    image = Path(path).read_bytes()
    if image[:1] != b"\xe9" or not 1_000_000 < len(image) < 0x7C0000:
        sys.exit(f"{path} isn't a firmware.ota.bin")
    address = settings()["VOICE_PE_IP"]
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        probe.connect((address, 9))
        here = probe.getsockname()[0]
    sent = threading.Event()
    server = HTTPServer((here, 0), partial(Offer, image, sent))
    threading.Thread(target=server.serve_forever, daemon=True).start()

    async def connect() -> APIClient:
        client = APIClient(address, 6053, None, noise_psk=KEY_FILE.read_text().strip())
        await asyncio.wait_for(client.connect(login=True), 10)
        return client

    client = await connect()
    print(f"now on {(await client.device_info()).project_version}")
    _, services = await client.list_entities_services()
    action = next((s for s in services if s.name == "install_firmware"), None)
    if action is None:
        sys.exit("this firmware can't be updated over the network: use the USB cable")
    result = client.execute_service(
        action, {"url": f"http://{here}:{server.server_port}/firmware.bin", "checksum": hashlib.md5(image).hexdigest()}
    )
    if asyncio.iscoroutine(result):
        await result
    print("sent to the device; it restarts when it's done")
    if not await asyncio.to_thread(sent.wait, TIMEOUT_S):
        sys.exit("the device didn't fetch it")
    for _ in range(40):
        await asyncio.sleep(3)
        try:
            client = await connect()
            print(f"now on {(await client.device_info()).project_version}")
            await client.disconnect()
            return
        except Exception:
            continue
    sys.exit("the device hasn't come back")


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1]))
