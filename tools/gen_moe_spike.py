#!/usr/bin/env python3
"""Reference implementation of ONE Ergo MoE layer, for the M2 spike.

Semantics transcribed from the reference implementation itself —
huggingface/transformers, models/ergo/modeling_ergo.py (fetched
2026-12-20): ErgoTopkRouter, ErgoExperts (has_gate=False,
is_transposed=True, has_post_expert_norm=True), ErgoExpertNorm,
ErgoSharedExpert, ErgoRMSNorm.

Weight orientation follows the CHECKPOINT's stored layout
(up_proj [E, I, H], down_proj [E, H, I], gate_kernel [H, E],
shared [out, in]); the math transposes as the loader would.

Small dimensions, seeded random weights, float64. The Rust engine must
reproduce `output` from the same fixture to < 1e-9.
"""
import json
import numpy as np

rng = np.random.default_rng(20261220)

H, E, K, I, S, T = 32, 6, 2, 16, 24, 4
EPS = 1e-12
SCALING = 2.8284271247461903


def rms_norm(x, weight):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + EPS) * weight


def relu2(x):
    return np.maximum(x, 0.0) ** 2


def w(shape, scale=0.15):
    return rng.normal(0.0, scale, size=shape)


fixture = {
    "dims": {"hidden": H, "experts": E, "topk": K, "moe_intermediate": I,
             "shared_intermediate": S, "tokens": T},
    "eps": EPS,
    "routed_scaling_factor": SCALING,
    "x": w((T, H), 0.7).tolist(),
    "gate_kernel": w((H, E)).tolist(),          # [H, E], logits = x @ G
    "router_bias": w((E,), 0.05).tolist(),
    "up_proj": w((E, I, H)).tolist(),           # stored [E, I, H]
    "down_proj": w((E, H, I)).tolist(),         # stored [E, H, I]
    "expert_norm_weight": (1.0 + w((E, H), 0.05)).tolist(),
    "shared_up": w((S, H)).tolist(),            # stored [S, H]
    "shared_down": w((H, S)).tolist(),          # stored [H, S]
    "shared_norm_weight": (1.0 + w((H,), 0.05)).tolist(),
}

x = np.array(fixture["x"])
G = np.array(fixture["gate_kernel"])
bias = np.array(fixture["router_bias"])
up = np.array(fixture["up_proj"])
down = np.array(fixture["down_proj"])
enorm = np.array(fixture["expert_norm_weight"])
sup = np.array(fixture["shared_up"])
sdown = np.array(fixture["shared_down"])
snorm = np.array(fixture["shared_norm_weight"])

# Router: scores = sigmoid(x @ G); indices = topk(scores + bias);
# weights = scores[idx] normalized to sum 1, times scaling factor.
logits = x @ G
scores = 1.0 / (1.0 + np.exp(-logits))
biased = scores + bias
indices = np.argsort(-biased, axis=1)[:, :K]          # (T, K)
top_scores = np.take_along_axis(scores, indices, axis=1)
weights = top_scores / (top_scores.sum(axis=1, keepdims=True) + 1e-20) * SCALING

# Experts: relu2(x @ up_e^T) @ down_e^T, then per-expert RMSNorm, weighted sum.
out = np.zeros((T, H))
for t in range(T):
    acc = np.zeros(H)
    for j in range(K):
        e = indices[t, j]
        h = relu2(x[t] @ up[e].T)
        y = h @ down[e].T
        y = rms_norm(y, enorm[e])
        acc += weights[t, j] * y
    out[t] = acc

# Shared expert: relu2 MLP then RMSNorm; added to the routed sum.
sh = relu2(x @ sup.T) @ sdown.T
sh = rms_norm(sh, snorm)
out = out + sh

fixture["expected_indices"] = indices.tolist()
fixture["expected_weights"] = weights.tolist()
fixture["output"] = out.tolist()

with open("tests/fixtures/moe-spike.json", "w") as f:
    json.dump(fixture, f)
print("fixture written; output[0][:4] =", out[0][:4])
