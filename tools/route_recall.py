#!/usr/bin/env python3
"""Next-layer prediction recall, measured offline from ERT1 traces
(wave-2 step 5, bench-first stage).

For each token and each MoE layer L, the actual top-8 at layer L+1
is the target. Predictors scored by recall@8 (share of the actual
top-8 contained in the predicted 8) and recall@16:

  * static    — the layer's own global top-H (the pin set itself;
                the floor any real predictor must beat)
  * prev-token— the SAME layer's previous-token top-8, used for the
                NEXT layer is meaningless; instead: this token's
                layer-L choice carried to L+1 unchanged (identity)
  * affinity  — co-occurrence mapping learned on the FIRST HALF of
                the trace: for each expert e chosen at layer L, the
                experts most often chosen at L+1 in the same token;
                the prediction for a token is the top-scoring union
                over its 8 layer-L choices. Scored on the SECOND
                HALF only (no train/test leakage).

A predictor only earns a build if its recall promises to hide a
real share of the next layer's miss fetch inside the current
layer's compute — the report prints the implied ceiling: recall x
the routed share of step time.

Usage: route_recall.py trace.ert [trace2.ert ...]
"""

import struct
import sys
from collections import Counter, defaultdict


def load(path):
    with open(path, "rb") as f:
        data = f.read()
    assert data[:4] == b"ERT1", f"{path}: bad magic"
    topk, _ = struct.unpack_from("<II", data, 4)
    rec = 1 + topk
    layers = {}
    for off in range(12, len(data), rec):
        layers.setdefault(data[off], []).append(tuple(data[off + 1: off + 1 + topk]))
    return topk, layers


def recall_at(pred, actual, k):
    return len(set(pred[:k]) & set(actual)) / len(actual)


def main(argv):
    for path in argv:
        topk, layers = load(path)
        ls = sorted(layers)
        n_tokens = min(len(layers[l]) for l in ls)
        half = n_tokens // 2
        print(f"\n== {path}: {n_tokens} tokens, layers {ls[0]}..{ls[-1]} ==")

        # Global per-layer histograms (static predictor).
        global_top = {}
        for l in ls:
            hist = Counter()
            for idx in layers[l]:
                hist.update(idx)
            global_top[l] = [e for e, _ in hist.most_common(16)]

        # Affinity: train on first half. aff[L][e] -> Counter over L+1 experts.
        aff = defaultdict(lambda: defaultdict(Counter))
        for l in ls[:-1]:
            for t in range(half):
                nxt = layers[l + 1][t] if l + 1 in layers else None
                if nxt is None:
                    continue
                for e in layers[l][t]:
                    aff[l][e].update(nxt)

        def affinity_pred(l, chosen, k):
            scores = Counter()
            for e in chosen:
                for cand, c in aff[l][e].items():
                    scores[cand] += c
            return [e for e, _ in scores.most_common(k)]

        stats = {"static": [], "identity": [], "affinity": []}
        stats16 = {"static": [], "identity": [], "affinity": []}
        for l in ls[:-1]:
            if l + 1 not in layers:
                continue
            for t in range(half, n_tokens):
                actual = layers[l + 1][t]
                chosen = layers[l][t]
                preds = {
                    "static": global_top[l + 1],
                    "identity": list(chosen),
                    "affinity": affinity_pred(l, chosen, 16),
                }
                for name, pred in preds.items():
                    stats[name].append(recall_at(pred, actual, topk))
                    stats16[name].append(recall_at(pred, actual, 16))
        for name in stats:
            if stats[name]:
                r8 = sum(stats[name]) / len(stats[name])
                r16 = sum(stats16[name]) / len(stats16[name])
                print(f"  {name:>8}: recall@8 {r8:.3f}  recall@16 {r16:.3f}  "
                      f"(n={len(stats[name])})")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
