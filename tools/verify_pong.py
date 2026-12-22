#!/usr/bin/env python3
"""verify_pong.py — run this on the DESKTOP once the Pong bridge logs DONE.

    python3 verify_pong.py ~/ergo-pong-out/pong.html

Checks, in order:
  1. The file exists and is non-trivial; prints size and line count.
  2. Extracts every <script> block and runs `node --check` on the
     concatenated JavaScript (syntax proof).
  3. Renders the file in a headless Chrome/Chromium and saves a
     screenshot beside it as pong-proof.png; open it and confirm
     paddles, ball and score are visible.

Then copy the verified file to the VM workspace path
~/workspace/ergo-rust/pong.html with pong-proof.png beside it.
"""
import re
import shutil
import subprocess
import sys
import os

path = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser(
    "~/ergo-pong-out/pong.html")
data = open(path, encoding="utf-8", errors="replace").read()
print(f"file: {path}")
print(f"size: {len(data.encode())} bytes, lines: {data.count(chr(10)) + 1}")
for needle in ("<canvas", "score", "keydown", "requestAnimationFrame"):
    print(f"contains {needle!r}: {needle in data}")

scripts = re.findall(r"<script[^>]*>(.*?)</script>", data, re.S | re.I)
print(f"script blocks: {len(scripts)}")
js = "\n".join(scripts)
with open("/tmp/pong-extracted.js", "w") as f:
    f.write(js)
node = shutil.which("node")
if node:
    r = subprocess.run([node, "--check", "/tmp/pong-extracted.js"],
                       capture_output=True, text=True)
    print("node --check:", "OK" if r.returncode == 0 else
          f"FAILED\n{r.stderr}")
else:
    print("node --check: SKIPPED (node not found)")

shot = os.path.join(os.path.dirname(os.path.abspath(path)), "pong-proof.png")
chrome = next((c for c in ("google-chrome", "google-chrome-stable",
                           "chromium", "chromium-browser")
               if shutil.which(c)), None)
if chrome:
    r = subprocess.run(
        [chrome, "--headless=new", "--disable-gpu", "--no-sandbox",
         f"--screenshot={shot}", "--window-size=900,600",
         "file://" + os.path.abspath(path)],
        capture_output=True, text=True, timeout=120)
    print("screenshot:", shot if os.path.exists(shot) else
          f"FAILED\n{r.stderr[-500:]}")
else:
    print("screenshot: SKIPPED (no chrome/chromium found)")
