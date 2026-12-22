#!/usr/bin/env python3
"""Offline analysis of Ergo routing traces (wave-2 step 1).

Reads ERT1 files written by the engine under ERGO_ROUTE_TRACE and
produces, per workload and combined:

  * per-layer invocation histograms,
  * the coverage curve C(H): the share of all routed invocations
    captured by the hottest H experts of each layer,
  * session-window C(H) (each layer's own top-H over a sliding
    window of W tokens — the per-session skew the research says
    exceeds the global figure),
  * the pinning promise in s/token, by the research's model:
    saving = C x 17.3 GB of post-cache miss traffic / 1.85 GB/s
    (the vault's measured in-situ rate band midpoint).

Outputs (optional):
  --pin-out FILE   "layer expert" lines, the top-K per layer of the
                   --pin-from trace (default: combined heat)
  --heat-out FILE  "layer expert count" for every routed expert,
                   per layer hottest first (staging / seeding input)
  --heat-json FILE machine-readable heat ranking for a residency
                   chooser (the GPU lane's, or the RAM pin pass):
                   per layer, every routed expert ranked by routing
                   share with cumulative coverage and byte size.

Usage:
  route_analyze.py prose=a.ert code=b.ert mixed=c.ert \
      [--pin-out pins.txt] [--pin-from code] [--k 2] \
      [--heat-out heat.txt] [--window 512]
"""

import struct
import sys
from collections import Counter

MISS_GB_PER_TOKEN = 17.3   # post-cache routed miss traffic (research §2.3)
VAULT_GBPS = 1.85          # measured in-situ band 1.7-2.0, midpoint


def load(path):
    with open(path, "rb") as f:
        data = f.read()
    assert data[:4] == b"ERT1", f"{path}: bad magic"
    topk, n_exp = struct.unpack_from("<II", data, 4)
    rec = 1 + topk
    assert (len(data) - 12) % rec == 0, f"{path}: ragged record stream"
    layers = {}  # layer -> list of per-token index tuples, in order
    for off in range(12, len(data), rec):
        layer = data[off]
        idx = tuple(data[off + 1: off + 1 + topk])
        layers.setdefault(layer, []).append(idx)
    return topk, n_exp, layers


def coverage(hist_by_layer, h):
    """Invocation-weighted C(H) over layers."""
    covered = total = 0
    for hist in hist_by_layer.values():
        counts = sorted(hist.values(), reverse=True)
        covered += sum(counts[:h])
        total += sum(counts)
    return covered / total if total else 0.0


def window_coverage(layers, h, window):
    """Mean per-layer top-H coverage inside sliding windows of
    `window` tokens over each layer's own token sequence."""
    vals = []
    for seq in layers.values():
        if len(seq) <= window:
            windows = [seq]
        else:
            windows = [seq[i:i + window] for i in range(0, len(seq) - window + 1, 64)]
        for w in windows:
            hist = Counter()
            for idx in w:
                hist.update(idx)
            counts = sorted(hist.values(), reverse=True)
            tot = sum(counts)
            if tot:
                vals.append(sum(counts[:h]) / tot)
    return sum(vals) / len(vals) if vals else 0.0


def histograms(layers):
    out = {}
    for layer, seq in layers.items():
        hist = Counter()
        for idx in seq:
            hist.update(idx)
        out[layer] = hist
    return out


def merge_hists(a, b):
    out = dict(a)
    for layer, hist in b.items():
        out.setdefault(layer, Counter()).update(hist)
    return out


def main(argv):
    traces = {}
    opts = {"k": 2, "window": 512, "pin_from": None}
    files = {}
    for arg in argv:
        if arg.startswith("--"):
            key, _, val = arg[2:].partition("=")
            opts[key.replace("-", "_")] = val
        else:
            label, _, path = arg.partition("=")
            files[label] = path
    for label, path in files.items():
        topk, n_exp, layers = load(path)
        traces[label] = (topk, layers)
        toks = {len(s) for s in layers.values()}
        print(f"[{label}] {path}: {sum(len(s) for s in layers.values())} records, "
              f"{len(layers)} MoE layers, tokens/layer {sorted(toks)}, topk {topk}")

    combined = {}
    for _, layers in traces.values():
        combined = merge_hists(combined, histograms(layers))

    def report(name, hist_by_layer, layers_for_window):
        print(f"\n== {name} ==")
        print(f"{'H':>3} {'C(H)':>7} {'windowC(H)':>10} {'promise s/tok':>13}")
        for h in (1, 2, 3, 4, 6, 8, 12, 16):
            c = coverage(hist_by_layer, h)
            w = window_coverage(layers_for_window, h, int(opts["window"]))
            saving = c * MISS_GB_PER_TOKEN / VAULT_GBPS
            print(f"{h:>3} {c:>7.3f} {w:>10.3f} {saving:>13.2f}")

    for label, (_, layers) in traces.items():
        report(label, histograms(layers), layers)
    if len(traces) > 1:
        all_layers = {}
        for _, layers in traces.values():
            for layer, seq in layers.items():
                all_layers.setdefault(layer, []).extend(seq)
        report("COMBINED", combined, all_layers)

    pin_from = opts.get("pin_from") or "combined"
    src = combined if pin_from == "combined" else histograms(traces[pin_from][1])
    k = int(opts["k"])
    if opts.get("pin_out"):
        lines = []
        for layer in sorted(src):
            top = sorted(src[layer].items(), key=lambda kv: (-kv[1], kv[0]))[:k]
            for expert, _ in top:
                lines.append(f"{layer} {expert}")
        with open(opts["pin_out"], "w") as f:
            f.write("\n".join(lines) + "\n")
        print(f"\npin file: {opts['pin_out']} — top-{k} per layer from {pin_from}, "
              f"{len(lines)} experts, {len(lines) * 35651584 / 1e9:.2f} GB")
    if opts.get("heat_out"):
        lines = []
        for layer in sorted(src):
            for expert, count in sorted(src[layer].items(), key=lambda kv: (-kv[1], kv[0])):
                lines.append(f"{layer} {expert} {count}")
        with open(opts["heat_out"], "w") as f:
            f.write("\n".join(lines) + "\n")
        print(f"heat file: {opts['heat_out']} — {len(lines)} routed experts from {pin_from}")
    if opts.get("heat_json"):
        import json
        expert_bytes = 35651584  # tier.rs EXPERT_BYTES at published dims
        layers_json = {}
        for layer in sorted(src):
            total = sum(src[layer].values())
            ranked = sorted(src[layer].items(), key=lambda kv: (-kv[1], kv[0]))
            entries = []
            cum = 0.0
            for expert, count in ranked:
                share = count / total if total else 0.0
                cum += share
                entries.append({
                    "expert": expert,
                    "count": count,
                    "share": round(share, 6),
                    "cum_share": round(cum, 6),
                    "bytes": expert_bytes,
                })
            layers_json[str(layer)] = entries
        doc = {
            "format": "ergo-heat-1",
            "source": pin_from,
            "expert_bytes": expert_bytes,
            "layers": layers_json,
        }
        with open(opts["heat_json"], "w") as f:
            json.dump(doc, f, indent=1)
        n = sum(len(v) for v in layers_json.values())
        print(f"heat json: {opts['heat_json']} — {n} ranked experts across "
              f"{len(layers_json)} layers from {pin_from}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
