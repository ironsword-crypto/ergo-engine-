#!/usr/bin/env python3
"""Gate 3, the magic-end trial: full numpy forward of the France prompt
(all 5 positions, all 64 layers, engine semantics), then the final
state is read three ways at the head:
  (a) ours:       output.weight as [vocab, H] @ x
  (b) transposed: the same bytes read as [H, vocab]
  (c) embeddings: tok_embeddings (F32) @ x
Target token: "Paris" = 60680. Also compares (a) against the Rust
engine's saved logits.bin (max abs diff + top-5)."""
import json, os, struct, sys
import numpy as np

FLIP_SHARED = os.environ.get("FLIP_SHARED") == "1"

CKPT = sys.argv[1]
LOGITS_BIN = sys.argv[2] if len(sys.argv) > 2 else None
H = 8192
NQ, NKV, D = 64, 8, 128
INTER = 4096
EXPERTS, TOPK = 256, 8
PROMPT = [1120, 5339, 544, 8630, 593]
TARGET = 60680

idx = json.load(open(f"{CKPT}/model.safetensors.index.json"))["weight_map"]
cfg = json.load(open(f"{CKPT}/config.json"))
EPS = float(cfg["rms_norm_eps"])
RSF = float(cfg["moe_routed_scaling_factor"])
THETA = float(cfg["rope_theta"])

_headers = {}
def header(shard):
    if shard not in _headers:
        with open(f"{CKPT}/{shard}", "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            _headers[shard] = (json.loads(f.read(n)), 8 + n)
    return _headers[shard]

def raw(name):
    shard = idx[name]
    hdr, base = header(shard)
    info = hdr[name]
    b, e = info["data_offsets"]
    with open(f"{CKPT}/{shard}", "rb") as f:
        f.seek(base + b)
        return f.read(e - b), info["dtype"], info["shape"]

def raw_info(name):
    shard = idx[name]
    hdr, _ = header(shard)
    info = hdr[name]
    return None, info["dtype"], info["shape"]

def bf16(name):
    data, dt, shape = raw(name)
    u = np.frombuffer(data, dtype=np.uint16).astype(np.uint32) << 16
    return u.view(np.float32).reshape(shape)

def f32(name):
    data, dt, shape = raw(name)
    return np.frombuffer(data, dtype=np.float32).reshape(shape).copy()

def raw_range(name, offset, length):
    shard = idx[name]
    hdr, base = header(shard)
    info = hdr[name]
    b, _ = info["data_offsets"]
    with open(f"{CKPT}/{shard}", "rb") as f:
        f.seek(base + b + offset)
        return f.read(length)

E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6], dtype=np.float32)
def mxfp4_expert(name, scale_name, e):
    _, _, shape = raw_info(name)
    _, _, sshape = raw_info(scale_name)
    E, rows, pbytes = shape
    spr = sshape[2]
    per, sper = rows * pbytes, rows * spr
    data = raw_range(name, e * per, per)
    sdata = raw_range(scale_name, e * sper, sper)
    packed = np.frombuffer(data, dtype=np.uint8).reshape(rows, pbytes)
    scales = np.frombuffer(sdata, dtype=np.uint8).reshape(rows, spr).astype(np.int32)
    scale_val = np.where(scales == 0xFF, np.nan, np.exp2((scales - 127).astype(np.float32)))
    nib = np.empty((rows, pbytes * 2), dtype=np.uint8)
    nib[:, 0::2] = packed & 0x0F
    nib[:, 1::2] = packed >> 4
    vals = E2M1[nib & 7] * np.where(nib & 8, -1.0, 1.0)
    return (vals.reshape(rows, spr, 32) * scale_val[:, :, None]).reshape(rows, pbytes * 2)

def rms(x, w):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + EPS) * w

def gate(branch, residual, w):
    bg = 1.0 / (1.0 + np.exp(-w))
    sp = np.logaddexp(0.0, w)
    rg = np.sqrt(1.0 + bg) * np.exp(-0.5 * sp)
    return bg * branch + rg * residual

def relu2(v):
    r = np.maximum(v, 0)
    return r * r

def rope(x, pos):
    # x: [heads, D]; interleaved pairs, float64 angles like the reference
    j = np.arange(D // 2, dtype=np.float64)
    ang = pos * THETA ** (-(2.0 * j) / D)
    c = np.cos(ang).astype(np.float32)
    s = np.sin(ang).astype(np.float32)
    pairs = x.reshape(x.shape[0], D // 2, 2)
    a, b = pairs[:, :, 0], pairs[:, :, 1]
    out = np.empty_like(pairs)
    out[:, :, 0] = a * c - b * s
    out[:, :, 1] = a * s + b * c
    return out.reshape(x.shape[0], D)

def attn(X, p, sliding):
    S = X.shape[0]
    h = rms(X, f32(p + "attention_norm.weight"))
    proj = h @ bf16(p + "attention.wqkv.weight").T
    q = proj[:, :NQ * D].reshape(S, NQ, D)
    k = proj[:, NQ * D:(NQ + NKV) * D].reshape(S, NKV, D)
    v = proj[:, (NQ + NKV) * D:].reshape(S, NKV, D)
    qn, kn = f32(p + "attention.q_norm.weight"), f32(p + "attention.k_norm.weight")
    q = np.stack([rms(q[:, i, :], qn) for i in range(NQ)], axis=1)
    k = np.stack([rms(k[:, i, :], kn) for i in range(NKV)], axis=1)
    if sliding:
        q = np.stack([rope(q[s], s) for s in range(S)])
        k = np.stack([rope(k[s], s) for s in range(S)])
    out = np.zeros((S, NQ, D), dtype=np.float32)
    scale = D ** -0.5
    for hd in range(NQ):
        kvh = hd // (NQ // NKV)
        sc = np.einsum("sd,td->st", q[:, hd, :], k[:, kvh, :]) * scale
        mask = np.triu(np.ones((S, S), dtype=bool), k=1)
        sc = np.where(mask, -np.inf, sc)
        sc = sc - sc.max(axis=-1, keepdims=True)
        w = np.exp(sc)
        w = w / w.sum(axis=-1, keepdims=True)
        out[:, hd, :] = w @ v[:, kvh, :]
    return out.reshape(S, NQ * D) @ bf16(p + "attention.wo.weight").T

def layer(X, li):
    p = f"layers.{li}."
    sliding = (li + 1) % 4 != 0
    residual = X
    ao = attn(X, p, sliding)
    h2 = rms(ao, f32(p + "post_attention_norm.weight"))
    X = gate(h2, residual, f32(p + "post_attention_residual.scale"))
    residual = X
    h = rms(X, f32(p + "ffn_norm.weight"))
    if li == 0:
        mid = relu2(h @ bf16(p + "feed_forward.up.weight").T)
        ff = mid @ bf16(p + "feed_forward.down.weight").T
    else:
        fp = p + "feed_forward."
        gk = bf16(fp + "gate_kernel")
        bias = f32(fp + "router_bias")
        enorm = f32(fp + "expert_output_norm.scale")
        ff = np.zeros_like(h)
        cache = {}
        for r in range(h.shape[0]):
            logits = h[r] @ gk
            scores = 1.0 / (1.0 + np.exp(-logits))
            order = np.argsort(-(scores + bias))[:TOPK]
            raw_w = scores[order]
            weights = raw_w / (raw_w.sum() + 1e-20) * RSF
            for j, e in enumerate(order):
                e = int(e)
                if e not in cache:
                    cache[e] = (mxfp4_expert(fp + "up_proj", fp + "up_proj_scale", e),
                                mxfp4_expert(fp + "down_proj", fp + "down_proj_scale", e))
                up_e, down_e = cache[e]
                mid = relu2(up_e @ h[r])
                y = down_e @ mid
                ff[r] += weights[j] * rms(y, enorm[e])
        smid = relu2(h @ bf16(fp + "shared_up_proj").T)
        sy = smid @ bf16(fp + "shared_down_proj").T
        if FLIP_SHARED:
            # Variant: the checkpoint stores the shared expert transposed
            # (as it does the routed experts and the gate kernel) — read
            # up as [H, S] and down as [S, H].
            smid = relu2(h @ bf16(fp + "shared_up_proj"))
            sy = smid @ bf16(fp + "shared_down_proj")
        ff = ff + rms(sy, f32(fp + "shared_expert_output_norm.scale"))
    h2 = rms(ff, f32(p + "post_ffn_norm.weight"))
    return gate(h2, residual, f32(p + "post_ffn_residual.scale"))

emb = f32("tok_embeddings.weight")
X = emb[PROMPT].copy()
print("start", flush=True)
for li in range(64):
    X = layer(X, li)
    if li % 8 == 7:
        print(f"layer {li} done, last-row norm {np.linalg.norm(X[-1]):.2f}", flush=True)

x = rms(X[-1], f32("norm.weight"))
print(f"final state norm {np.linalg.norm(x):.4f}")

data, _, _ = raw("output.weight")
u = np.frombuffer(data, dtype=np.uint16).astype(np.uint32) << 16
W = u.view(np.float32)
la = W.reshape(262144, 8192) @ x
lb = W.reshape(8192, 262144).T @ x
lc = emb @ x
tk = json.load(open(f"{CKPT}/tokenizer.json"))
inv = {i: t for t, i in tk["model"]["vocab"].items()}
for name, lg in [("(a) ours", la), ("(b) transposed", lb), ("(c) embeddings", lc)]:
    top = np.argsort(-lg)[:5]
    rank = int((lg > lg[TARGET]).sum())
    print(f"{name}: target 'Paris' logit {lg[TARGET]:.4f} rank {rank}; top5:",
          [(int(i), round(float(lg[i]), 3), repr(inv.get(int(i), '?'))) for i in top], flush=True)

if LOGITS_BIN:
    rust = np.fromfile(LOGITS_BIN, dtype=np.float32)
    print(f"rust logits.bin: len {rust.size}, max abs diff vs (a): {np.abs(rust - la).max():.4f}")
    top = np.argsort(-rust)[:5]
    print("rust top5:", [(int(i), round(float(rust[i]), 3), repr(inv.get(int(i), '?'))) for i in top])
