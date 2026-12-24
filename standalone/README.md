# Grok on the Home Assistant Voice PE, without Home Assistant

    Voice PE  <-- encrypted, LAN -->  backend  <-- internet -->  Grok
        ^---- link: starts the wake word, sets up the connection

Based on craig-b/ha-openai-realtime 0.12.0 (MIT, see LICENSE), with a Grok engine added.

## What this fork changes

- **Grok engine** (`app/grok.py`): speech to speech through xAI's live voice API.
- **Claude for hard questions** (`app/claude.py`): Grok can pass a question to Claude.
- **Conversations with Claude itself** (`app/claude_chat.py`, `standalone/speech`): say "Hey Jarvis" instead of
  "Alexa" and Claude answers, with nothing going to xAI. Hearing (Parakeet, 25 languages) and speaking
  (Supertonic) run on your own NVIDIA card; Claude gets text. Needs firmware 1.8.0-ben.1.
- **Firmware updates over Wi-Fi** (`link/flash.py`), from firmware 1.8.0-ben.1 on.
- **Runs without Home Assistant** (this folder): `link` does the part Home Assistant normally does.
- **Firmware fix** (`va_client`): talking over an answer could make old audio play again. Found by
  reading the code and simulating it; still to be confirmed on a device.
- **Firmware**: XMOS audio chip 1.4.1, with the echo canceller following the volume
  (esphome/home-assistant-voice-pe pull request 682). No update entity, so the published
  firmware doesn't replace this one.

## Set up

1. **Flash the Voice PE.** In Chrome, open https://craig-b.github.io/ha-openai-realtime/ with the
   Voice PE connected by USB-C. Press Install, then enter your Wi-Fi when asked. It must be on a
   network that can reach the NAS. That is the published firmware, without this fork's firmware
   changes; for those, build `firmware/home-assistant-voice.realtime.yaml` with ESPHome.
2. **Give it a fixed IP** in UniFi.
3. **Copy this folder**, plus `openai_realtime_voice_agent/app` as `app`, to
   `/mnt/POOL/apps/grok-voice` on the NAS.
4. **Edit `settings.env`**: fill in `XAI_API_KEY` and `VOICE_PE_IP`.
5. **Install the app**: Apps > Discover Apps > (three dots) > Install via YAML. Paste
   `truenas-app.yaml`.
6. **Watch the `link` container's log.** When it says so, press the Voice PE's centre button once.
   It then says "Ready".
7. Say **"Alexa"**, wait for the chime, and talk. "Stop" or the centre button stops it.

For conversations with Claude, fill in `ANTHROPIC_API_KEY` too and keep the `speech` service. Its first start
takes a while: the log says "ready" when it's done. Without an NVIDIA card, remove it and `SPEECH_URL`.

Restart the app after changing `settings.env`.

## If something's off

| What happens | Try |
|---|---|
| It cuts itself off or answers itself | `FULL_DUPLEX=false` |
| It answers before you've finished | `GROK_VAD_SILENCE_MS=800` (not in Grok's guide, so it may be refused) |
| Error sound after the wake word | The `backend` log says why: usually the API key or credit |
| Claude answers before you've finished | Raise `END_MS` (480) in the `speech` service's environment |
| Error sound after "Hey Jarvis" | The `speech` log: it must say "ready" |
| `link` can't reach the Voice PE | Check its IP, and that the NAS can reach its network (port 6053) |
| Linked but not connected | The Voice PE must reach the NAS on port 8765; set `NAS_IP` if the address shown is wrong |
| "Another encryption key" | Factory reset: hold the centre button about 22 s until solid red |

`LOG_WHAT_YOU_SAY=true` logs what it hears. To change the port, change it in both files.

## Good to know

- To install new firmware without a cable, put `firmware.ota.bin` in this folder and run, in the `link`
  container's shell: `/data/venv/bin/python /grok/link/flash.py /grok/firmware.ota.bin`
- Woke it by mistake? Say "never mind", "cancel" or "stop" on its own, or press the centre button.
- Keep both containers running. Without `link`, the wake word doesn't start and the Voice PE
  restarts every 15 minutes.
- Adding Home Assistant later: it asks for the Voice PE's encryption key, which is in `data/api_key`.
  For home control, set `HA_MCP_URL` and `LONGLIVED_TOKEN` in `settings.env`.
- Back to the original firmware: https://esphome.github.io/home-assistant-voice-pe/
