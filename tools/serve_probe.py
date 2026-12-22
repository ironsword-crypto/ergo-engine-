#!/usr/bin/env python3
"""Step 5 probe: two concurrent chat clients against ergo-engine serve.

The serve loop is documented as strictly serialized (one Forward,
one connection at a time). This measures the honest aggregate:
per-request latency for two identical concurrent requests and the
combined tokens/second. Usage: serve_probe.py [port] [max_tokens]
"""
import http.client
import json
import sys
import threading
import time

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 19350
MAX_TOKENS = int(sys.argv[2]) if len(sys.argv) > 2 else 4

results = {}


def client(name):
    t0 = time.time()
    body = json.dumps({
        "model": "ergo",
        "messages": [{"role": "user", "content": "The capital of France is"}],
        "max_tokens": MAX_TOKENS,
        "temperature": 0,
        "stream": False,
    })
    conn = http.client.HTTPConnection("127.0.0.1", PORT, timeout=3600)
    conn.request("POST", "/v1/chat/completions", body,
                 {"Content-Type": "application/json"})
    resp = conn.getresponse()
    data = resp.read().decode("utf-8", "replace")
    dt = time.time() - t0
    text = ""
    try:
        text = json.loads(data)["choices"][0]["message"]["content"]
    except Exception:
        text = f"<unparsed: {data[:200]}>"
    results[name] = (dt, resp.status, text)
    print(f"{name}: {dt:.1f}s status={resp.status} text={text!r}", flush=True)


t0 = time.time()
threads = [threading.Thread(target=client, args=(f"client-{i}",)) for i in (1, 2)]
for t in threads:
    t.start()
for t in threads:
    t.join()
total = time.time() - t0
toks = MAX_TOKENS * len(threads)
print(f"aggregate: {toks} tokens in {total:.1f}s = {toks / total:.4f} tok/s "
      f"across {len(threads)} concurrent streams (serialized serve)")
