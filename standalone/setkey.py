"""Puts a key read from stdin into settings.env, readable by root only.

python3 setkey.py [NAME]   (XAI_API_KEY unless named)
"""
import os
import re
import sys

name = sys.argv[1] if len(sys.argv) > 1 else "XAI_API_KEY"
folder = os.path.dirname(os.path.abspath(__file__))
path = os.path.join(folder, "settings.env")
key = sys.stdin.read().strip()
if not key:
    sys.exit("No key was entered. Nothing saved.")
with open(path) as f:
    text = f.read()
line = f"{name}={key}"
text, found = re.subn(rf"(?m)^{re.escape(name)}=.*$", lambda m: line, text)
if not found:
    text = text.rstrip("\n") + f"\n{line}\n"
with open(path, "w") as f:
    f.write(text)
os.chmod(folder, 0o700)
os.chmod(path, 0o600)
print(f"READY: {name} saved")
