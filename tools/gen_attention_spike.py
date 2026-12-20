#!/usr/bin/env python3
"""Reference implementation of Ergo attention + the residual gate, for the
M2 spike's attention half.

Semantics transcribed from huggingface/transformers modeling_ergo.py and
configuration_ergo.py (fetched 2026-12-20):
- layer_types: (idx+1) % global_every == 0 -> full_attention (NoPE),
  else sliding_attention (RoPE, window = local_attention_window).
- wqkv split (nq, nkv, nkv) along heads; per-head RMSNorm on Q and K
  (eps = rms_norm_eps); interleaved rotate_half RoPE with float64
  angles; repeat_kv grouping; scaling = head_dim**-0.5; causal mask,
  plus the sliding window mask; softmax; output projection.
- ErgoResidualGate: bg = sigmoid(w);
  rg = sqrt(1 + bg) * exp(-0.5 * softplus(w)); out = bg*branch + rg*res.

Small dims, seeded weights, float64. Rust must match to < 1e-9.
The fixture's window (3) is deliberately tiny so the window mask bites.
"""
import json
import numpy as np

rng = np.random.default_rng(20261220)

H, NQ, NKV, D, T, WINDOW = 32, 4, 2, 8, 5, 3
EPS = 1e-12
THETA = 1_000_000.0


def w(shape, scale=0.15):
    return rng.normal(0.0, scale, size=shape)


def rms_norm(x, weight):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + EPS) * weight


fixture = {
    "dims": {"hidden": H, "num_heads": NQ, "num_kv_heads": NKV,
             "head_dim": D, "tokens": T, "window": WINDOW},
    "eps": EPS,
    "rope_theta": THETA,
    "x": w((T, H), 0.7).tolist(),
    "wqkv": w(((NQ + 2 * NKV) * D, H)).tolist(),   # stored [out, in]
    "wo": w((H, NQ * D)).tolist(),                 # stored [out, in]
    "q_norm_weight": (1.0 + w((D,), 0.05)).tolist(),
    "k_norm_weight": (1.0 + w((D,), 0.05)).tolist(),
    "gate_weight": w((H,), 0.4).tolist(),
    "gate_residual": w((T, H), 0.7).tolist(),
}

x = np.array(fixture["x"])
W = np.array(fixture["wqkv"])
Wo = np.array(fixture["wo"])
qn = np.array(fixture["q_norm_weight"])
kn = np.array(fixture["k_norm_weight"])

qkv = x @ W.T                                   # (T, (NQ+2NKV)*D)
Q = qkv[:, : NQ * D].reshape(T, NQ, D)
K = qkv[:, NQ * D : (NQ + NKV) * D].reshape(T, NKV, D)
V = qkv[:, (NQ + NKV) * D :].reshape(T, NKV, D)
Q = rms_norm(Q, qn)
K = rms_norm(K, kn)


def rope(z):
    # inv_freq[j] = theta^(-2j/D); emb repeats each freq twice (interleaved).
    inv_freq = THETA ** (-np.arange(0, D, 2) / D)
    pos = np.arange(T)[:, None]
    emb = np.repeat(pos * inv_freq, 2, axis=1)  # (T, D)
    cos, sin = np.cos(emb), np.sin(emb)
    zr = z.copy()
    pairs = z.reshape(T, -1, D // 2, 2)
    c = cos.reshape(T, D // 2, 2)[:, :, 0]
    s = sin.reshape(T, D // 2, 2)[:, :, 0]
    a, b = pairs[..., 0], pairs[..., 1]
    zr = np.stack([a * c[:, None, :] - b * s[:, None, :],
                   b * c[:, None, :] + a * s[:, None, :]], axis=-1)
    return zr.reshape(T, -1, D)


def attend(Q, K, V, sliding):
    rep = NQ // NKV
    Kr = np.repeat(K, rep, axis=1)              # (T, NQ, D)
    Vr = np.repeat(V, rep, axis=1)
    scale = D ** -0.5
    out = np.zeros((T, NQ, D))
    for h in range(NQ):
        scores = Q[:, h] @ Kr[:, h].T * scale   # (T, T)
        for t in range(T):
            for k in range(T):
                if k > t or (sliding and t - k >= WINDOW):
                    scores[t, k] = -np.inf
        p = np.exp(scores - scores.max(axis=1, keepdims=True))
        p = p / p.sum(axis=1, keepdims=True)
        out[:, h] = p @ Vr[:, h]
    return out.reshape(T, NQ * D) @ Wo.T


out_sliding = attend(rope(Q), rope(K), V, sliding=True)
out_full = attend(Q, K, V, sliding=False)
fixture["output_sliding"] = out_sliding.tolist()
fixture["output_full"] = out_full.tolist()

# Residual gate, applied to the sliding branch output.
gw = np.array(fixture["gate_weight"])
res = np.array(fixture["gate_residual"])
bg = 1.0 / (1.0 + np.exp(-gw))
softplus = np.logaddexp(0.0, gw)
rg = np.sqrt(1.0 + bg) * np.exp(-0.5 * softplus)
fixture["gate_output"] = (bg * out_sliding + rg * res).tolist()

with open("tests/fixtures/attention-spike.json", "w") as f:
    json.dump(fixture, f)
print("fixture written; sliding[0][:3] =", out_sliding[0][:3],
      " full[0][:3] =", out_full[0][:3])
