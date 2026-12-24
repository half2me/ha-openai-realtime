#!/bin/sh
# Installs what the speech server needs into /data once (about 3 GB), then runs it.
set -e
V=/data/speech/venv
R=$(sha256sum /grok/speech/requirements.txt | cut -c1-16)
if [ ! -f "$V/ready-$R" ]; then
  echo "Installing the speech server: this takes a few minutes, once"
  rm -rf "$V"
  python -m venv "$V"
  "$V/bin/pip" install -q --no-cache-dir --disable-pip-version-check -r /grok/speech/requirements.txt
  # supertonic brings the processor-only onnxruntime, which shares its files with the GPU one.
  "$V/bin/pip" uninstall -q -y onnxruntime
  "$V/bin/pip" install -q --no-cache-dir --disable-pip-version-check --force-reinstall --no-deps "$(grep ^onnxruntime-gpu /grok/speech/requirements.txt)"
  touch "$V/ready-$R"
fi
LD_LIBRARY_PATH=$(find "$V"/lib/python3*/site-packages/nvidia -type d -name lib | paste -sd: -)
export LD_LIBRARY_PATH HF_HOME=/data/speech/models XDG_CACHE_HOME=/data/speech/models HOME=/data/speech
export SUPERTONIC_CACHE_DIR=/data/speech/models/supertonic
exec "$V/bin/python" -u /grok/speech/server.py
