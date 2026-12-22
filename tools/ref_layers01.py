#!/usr/bin/env python3
"""Gate 3 bisection probe: numpy re-implementation of Ergo layers 0 and 1
for a single token at position 0 (RoPE is the identity at pos 0), using
the engine's own recorded semantics. Compares against the Rust debug
trajectory for token "The" (id 1120):
  embed norm 90.5096 head [-0.40786573, -2.2916548, -0.70467776, 1.3045232]
  L0    norm 125.6832 head [-0.88522655, -0.97015935, -0.113389984, 0.123450786]
  L1    norm 129.8896 head [-0.5440751, -0.51017755, 0.14478551, -1.3099425]
"""
import json, struct, sys
import numpy as np

CKPT = sys.argv[1]
H = 8192
NQ, NKV, D = 64, 8, 128
INTER_DENSE = 32768
INTER = 4096
EXPERTS, TOPK = 256, 8

idx = json.load(open(f"{CKPT}/model.safetensors.index.json"))["weight_map"]
cfg = json.load(open(f"{CKPT}/config.json"))
EPS = float(cfg["rms_norm_eps"])
RSF = float(cfg["moe_routed_scaling_factor"])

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

def bf16(name):
    data, dt, shape = raw(name)
    u = np.frombuffer(data, dtype=np.uint16).astype(np.uint32) << 16
    return u.view(np.float32).reshape(shape)

def f32(name):
    data, dt, shape = raw(name)
    return np.frombuffer(data, dtype=np.float32).reshape(shape).copy()

E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6], dtype=np.float32)
def mxfp4_expert(name, scale_name, e):
    """Dequantize ONE expert of a fused MXFP4 tensor [E, rows, packed]
    with scales [E, rows, spr]; low nibble first, one E8M0 scale per
    32 elements along the row."""
    data, _, shape = raw(name)
    sdata, _, sshape = raw(scale_name)
    E, rows, pbytes = shape
    spr = sshape[2]
    per = rows * pbytes
    sper = rows * spr
    packed = np.frombuffer(data[e * per:(e + 1) * per], dtype=np.uint8).reshape(rows, pbytes)
    scales = np.frombuffer(sdata[e * sper:(e + 1) * sper], dtype=np.uint8).reshape(rows, spr).astype(np.int32)
    scale_val = np.where(scales == 0xFF, np.nan,
                         np.exp2((scales - 127).astype(np.float32)))
    nib = np.empty((rows, pbytes * 2), dtype=np.uint8)
    nib[:, 0::2] = packed & 0x0F
    nib[:, 1::2] = packed >> 4
    vals = E2M1[nib & 7] * np.where(nib & 8, -1.0, 1.0)
    vals = vals.reshape(rows, spr, 32) * scale_val[:, :, None]
    return vals.reshape(rows, pbytes * 2)

def rms(x, w):
    return x / np.sqrt(np.mean(x * x) + EPS) * w

def gate(branch, residual, w):
    bg = 1.0 / (1.0 + np.exp(-w))
    sp = np.logaddexp(0.0, w)
    rg = np.sqrt(1.0 + bg) * np.exp(-0.5 * sp)
    return bg * branch + rg * residual

def relu2(v):
    r = np.maximum(v, 0)
    return r * r

def attn(x, p, sliding):
    h = rms(x, f32(p + "attention_norm.weight"))
    wqkv = bf16(p + "attention.wqkv.weight")
    proj = wqkv @ h
    q = proj[:NQ * D].reshape(NQ, D)
    k = proj[NQ * D:(NQ + NKV) * D].reshape(NKV, D)
    v = proj[(NQ + NKV) * D:].reshape(NKV, D)
    qn, kn = f32(p + "attention.q_norm.weight"), f32(p + "attention.k_norm.weight")
    q = np.stack([rms(q[i], qn) for i in range(NQ)])
    k = np.stack([rms(k[i], kn) for i in range(NKV)])
    # pos 0: RoPE is identity; single cached position -> attention = V
    concat = np.repeat(v, NQ // NKV, axis=0).reshape(-1)
    wo = bf16(p + "attention.wo.weight")
    return wo @ concat

def layer(x, li):
    p = f"layers.{li}."
    sliding = (li + 1) % 4 != 0
    residual = x
    ao = attn(x, p, sliding)
    h2 = rms(ao, f32(p + "post_attention_norm.weight"))
    x = gate(h2, residual, f32(p + "post_attention_residual.scale"))
    residual = x
    h = rms(x, f32(p + "ffn_norm.weight"))
    if li == 0:
        mid = relu2(bf16(p + "feed_forward.up.weight") @ h)
        ff = bf16(p + "feed_forward.down.weight") @ mid
    else:
        fp = p + "feed_forward."
        gk = bf16(fp + "gate_kernel")            # [H, E]
        bias = f32(fp + "router_bias")
        logits = h @ gk
        scores = 1.0 / (1.0 + np.exp(-logits))
        order = np.argsort(-(scores + bias))[:TOPK]
        raw_w = scores[order]
        weights = raw_w / (raw_w.sum() + 1e-20) * RSF
        print(f"  L{li} experts {sorted(order.tolist())}")
        enorm = f32(fp + "expert_output_norm.scale")           # [E, H]
        out = np.zeros(H, dtype=np.float32)
        for j, e in enumerate(order):
            up_e = mxfp4_expert(fp + "up_proj", fp + "up_proj_scale", int(e))      # [I, H]
            down_e = mxfp4_expert(fp + "down_proj", fp + "down_proj_scale", int(e)) # [H, I]
            mid = relu2(up_e @ h)
            y = down_e @ mid
            out += weights[j] * rms(y, enorm[e])
        smid = relu2(bf16(fp + "shared_up_proj") @ h)
        sy = bf16(fp + "shared_down_proj") @ smid
        out += rms(sy, f32(fp + "shared_expert_output_norm.scale"))
        ff = out
    h2 = rms(ff, f32(p + "post_ffn_norm.weight"))
    return gate(h2, residual, f32(p + "post_ffn_residual.scale"))

tok = 1120
emb = f32("tok_embeddings.weight")
x = emb[tok].copy()
print(f"embed norm {np.linalg.norm(x):.4f} head {x[:4].tolist()}")
for li in (0, 1):
    x = layer(x, li)
    print(f"L{li} norm {np.linalg.norm(x):.4f} head {x[:4].tolist()}")
