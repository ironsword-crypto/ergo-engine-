//! The full forward — M3.
//!
//! One token at a time through all 64 layers, weights streamed from the
//! checkpoint by positioned reads (the memory law: nothing larger than
//! a row-block buffer is ever held; the backbone flows, experts are
//! fetched per token by the router's choice). Layer assembly follows
//! `modeling_ergo.py` exactly: four RMSNorms and two residual gates per
//! layer, dense MLP at layer 0, MoE after, final norm, output head.
//!
//! Compute is f32 throughout (the reference's own accumulation dtype
//! for logits and norms). The M2 spikes proved the per-piece semantics
//! in f64; this module is the production assembly those proofs govern.
//! Gate 3 checks this forward's logits against an independent Python
//! streaming reference built from the same published semantics
//! (tools/ref_forward.py), plus the coherence of greedy continuation.

use crate::checkpoint::TensorInfo;
use crate::config::ErgoConfig;
use crate::mxfp4;
use crate::store::Store;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::sync::Arc;

const H: usize = 8192;
const NQ: usize = 64;
const NKV: usize = 8;
const D: usize = 128;
const INTER: usize = 4096; // moe intermediate
const SHARED_INTER: usize = 8192;
const DENSE_INTER: usize = 32768;
const EXPERTS: usize = 256;
const TOPK: usize = 8;

pub type Loc = (Arc<File>, u64, TensorInfo);

fn rms_norm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let inv = 1.0 / (ms + eps).sqrt();
    x.iter().zip(w.iter()).map(|(v, w)| v * inv * w).collect()
}

fn residual_gate(branch: &[f32], residual: &[f32], w: &[f32]) -> Vec<f32> {
    branch
        .iter()
        .zip(residual.iter())
        .zip(w.iter())
        .map(|((b, r), w)| {
            let bg = 1.0 / (1.0 + (-w).exp());
            let softplus = if *w > 20.0 { *w } else { (1.0 + w.exp()).ln() };
            let rg = (1.0 + bg).sqrt() * (-0.5 * softplus).exp();
            bg * b + rg * r
        })
        .collect()
}

fn relu2(v: f32) -> f32 {
    let r = v.max(0.0);
    r * r
}

/// BF16 streaming matvec: out = W x, W stored [rows, cols] BF16.
/// Rows are split across scoped threads; each thread streams its rows
/// in blocks and decodes on the fly.
fn matvec_bf16(loc: &Loc, rows: usize, cols: usize, x: &[f32], out: &mut [f32], threads: usize) {
    let (file, base, _) = loc;
    let row_bytes = cols * 2;
    let chunk_rows = rows.div_ceil(threads.max(1));
    std::thread::scope(|s| {
        let mut rest = &mut *out;
        let mut start = 0usize;
        while start < rows {
            let n = chunk_rows.min(rows - start);
            let (head, tail) = std::mem::take(&mut rest).split_at_mut(n);
            rest = tail;
            let file = file.clone();
            s.spawn(move || {
                let mut buf = vec![0u8; 64 * row_bytes];
                let mut r = 0usize;
                while r < n {
                    let m = 64usize.min(n - r);
                    let bytes = &mut buf[..m * row_bytes];
                    file.read_exact_at(bytes, base + ((start + r) * row_bytes) as u64)
                        .expect("matvec read");
                    for (i, rowb) in bytes.chunks_exact(row_bytes).enumerate() {
                        let mut acc = 0f32;
                        for (j, pair) in rowb.chunks_exact(2).enumerate() {
                            let w = crate::store::bf16_to_f32(u16::from_le_bytes([
                                pair[0], pair[1],
                            ]));
                            acc += w * x[j];
                        }
                        head[r + i] = acc;
                    }
                    r += m;
                }
            });
            start += n;
        }
    });
}

/// BF16 streaming matvec for a matrix stored TRANSPOSED: out = Wᵀ x,
/// W stored [in_dim, out_dim] BF16 row-major (stored row i holds
/// W[i, :] and pairs with x[i]). Input rows are split across scoped
/// threads; each thread streams its rows in blocks, decodes on the
/// fly and accumulates a private partial; partials are joined in
/// thread order at the end, so the result is deterministic.
fn matvec_bf16_t(
    loc: &Loc,
    in_dim: usize,
    out_dim: usize,
    x: &[f32],
    out: &mut [f32],
    threads: usize,
) {
    let (file, base, _) = loc;
    let row_bytes = out_dim * 2;
    let chunk_rows = in_dim.div_ceil(threads.max(1));
    let partials: Vec<Vec<f32>> = std::thread::scope(|s| {
        let mut handles = Vec::new();
        let mut start = 0usize;
        while start < in_dim {
            let n = chunk_rows.min(in_dim - start);
            let file = file.clone();
            let x = &x[start..start + n];
            handles.push(s.spawn(move || {
                let mut acc = vec![0f32; out_dim];
                let mut buf = vec![0u8; 64 * row_bytes];
                let mut r = 0usize;
                while r < n {
                    let m = 64usize.min(n - r);
                    let bytes = &mut buf[..m * row_bytes];
                    file.read_exact_at(bytes, base + ((start + r) * row_bytes) as u64)
                        .expect("matvec_t read");
                    for (i, rowb) in bytes.chunks_exact(row_bytes).enumerate() {
                        let xi = x[r + i];
                        for (o, pair) in rowb.chunks_exact(2).enumerate() {
                            let w = crate::store::bf16_to_f32(u16::from_le_bytes([
                                pair[0], pair[1],
                            ]));
                            acc[o] += w * xi;
                        }
                    }
                    r += m;
                }
                acc
            }));
            start += n;
        }
        handles
            .into_iter()
            .map(|h| h.join().expect("matvec_t join"))
            .collect()
    });
    out.fill(0.0);
    for p in &partials {
        for (o, v) in out.iter_mut().zip(p.iter()) {
            *o += v;
        }
    }
}

/// Advisory readahead: walk a slice's bytes so the kernel pulls them
/// off the device into page cache ahead of the compute reads. Errors
/// are ignored by design — the compute path reads for itself, so no
/// result can depend on this.
fn touch_range(loc: &Loc, len: u64, scratch: &mut [u8]) {
    let (file, base, _) = loc;
    let mut done = 0u64;
    while done < len {
        let n = ((len - done) as usize).min(scratch.len());
        if file.read_exact_at(&mut scratch[..n], base + done).is_err() {
            return;
        }
        done += n as u64;
    }
}

/// One routed expert: y = down(relu2(up(x))), MXFP4 streamed per row.
/// The four locations are THIS expert's slices (base = first byte of
/// the expert's own data, in the vault shard or the NVMe tier file).
/// Checkpoint layout: up [I, H] elements packed along H;
/// down [H, I] elements packed along I (see checkpoint.rs).
fn expert_forward(
    up: &Loc,
    up_scale: &Loc,
    down: &Loc,
    down_scale: &Loc,
    x: &[f32],
    threads: usize,
) -> Vec<f32> {
    // up: mid[i], i in 0..INTER — row i is 4096 packed bytes + 256 scales.
    let mut mid = vec![0f32; INTER];
    {
        let (file, base, _) = up;
        let (sfile, sbase, _) = up_scale;
        let eoff = 0u64;
        let esoff = 0u64;
        let chunk = INTER.div_ceil(threads.max(1));
        std::thread::scope(|s| {
            let mut rest = &mut *mid;
            let mut start = 0usize;
            while start < INTER {
                let n = chunk.min(INTER - start);
                let (head, tail) = std::mem::take(&mut rest).split_at_mut(n);
                rest = tail;
                let (file, sfile) = (file.clone(), sfile.clone());
                s.spawn(move || {
                    let mut packed = vec![0u8; 4096];
                    let mut scales = vec![0u8; 256];
                    let mut row = vec![0f32; H];
                    for (i, slot) in head.iter_mut().enumerate() {
                        let r = start + i;
                        file.read_exact_at(&mut packed, base + eoff + (r * 4096) as u64)
                            .expect("expert up read");
                        sfile
                            .read_exact_at(&mut scales, sbase + esoff + (r * 256) as u64)
                            .expect("expert up scale read");
                        dequant_row(&packed, &scales, &mut row);
                        let mut acc = 0f32;
                        for j in 0..H {
                            acc += row[j] * x[j];
                        }
                        *slot = relu2(acc);
                    }
                });
                start += n;
            }
        });
    }
    // down: y[r], r in 0..H — row r is 2048 packed bytes + 128 scales.
    let mut y = vec![0f32; H];
    let mid_ref = &mid;
    {
        let (file, base, _) = down;
        let (sfile, sbase, _) = down_scale;
        let eoff = 0u64;
        let esoff = 0u64;
        let chunk = H.div_ceil(threads.max(1));
        std::thread::scope(|s| {
            let mut rest = &mut *y;
            let mut start = 0usize;
            while start < H {
                let n = chunk.min(H - start);
                let (head, tail) = std::mem::take(&mut rest).split_at_mut(n);
                rest = tail;
                let (file, sfile) = (file.clone(), sfile.clone());
                s.spawn(move || {
                    let mut packed = vec![0u8; 2048];
                    let mut scales = vec![0u8; 128];
                    let mut row = vec![0f32; INTER];
                    for (i, slot) in head.iter_mut().enumerate() {
                        let r = start + i;
                        file.read_exact_at(&mut packed, base + eoff + (r * 2048) as u64)
                            .expect("expert down read");
                        sfile
                            .read_exact_at(&mut scales, sbase + esoff + (r * 128) as u64)
                            .expect("expert down scale read");
                        dequant_row(&packed, &scales, &mut row);
                        let mut acc = 0f32;
                        for j in 0..INTER {
                            acc += row[j] * mid_ref[j];
                        }
                        *slot = acc;
                    }
                });
                start += n;
            }
        });
    }
    y
}

fn dequant_row(packed: &[u8], scales: &[u8], out: &mut [f32]) {
    let blocks = out.len() / mxfp4::BLOCK_ELEMS;
    let mut block = [0u8; mxfp4::BLOCK_BYTES];
    let mut elems = [0f32; mxfp4::BLOCK_ELEMS];
    for b in 0..blocks {
        block.copy_from_slice(&packed[b * mxfp4::BLOCK_BYTES..(b + 1) * mxfp4::BLOCK_BYTES]);
        mxfp4::dequantize_block(&block, scales[b], &mut elems);
        out[b * mxfp4::BLOCK_ELEMS..(b + 1) * mxfp4::BLOCK_ELEMS].copy_from_slice(&elems);
    }
}

struct LayerSmall {
    attn_norm: Vec<f32>,
    post_attn_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    post_ffn_norm: Vec<f32>,
    attn_gate: Vec<f32>,
    ffn_gate: Vec<f32>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    gate_kernel: Option<Vec<f32>>, // [H * E], row-major [h][e]
    router_bias: Option<Vec<f32>>,
    expert_norm: Option<Vec<f32>>, // [E * H]
    shared_norm: Option<Vec<f32>>,
}

#[derive(Clone)]
struct LayerLocs {
    wqkv: Loc,
    wo: Loc,
    dense_up: Option<Loc>,
    dense_down: Option<Loc>,
    exp_up: Option<Loc>,
    exp_up_scale: Option<Loc>,
    exp_down: Option<Loc>,
    exp_down_scale: Option<Loc>,
    shared_up: Option<Loc>,
    shared_down: Option<Loc>,
}

#[derive(Default, Clone)]
struct KvCache {
    // Per position: NKV * D values, post-RoPE for K.
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
}

pub struct Forward {
    cfg: ErgoConfig,
    store: Store,
    threads: usize,
    small: Vec<Option<LayerSmall>>,
    locs: Vec<Option<LayerLocs>>,
    embed: Option<Loc>,
    output: Option<Loc>,
    final_norm: Option<Vec<f32>>,
    caches: Vec<KvCache>,
    pub position: usize,
}

impl Forward {
    pub fn new(cfg: ErgoConfig, store: Store, threads: usize) -> Self {
        let layers = cfg.num_hidden_layers;
        Forward {
            cfg,
            store,
            threads: threads.max(1),
            small: (0..layers).map(|_| None).collect(),
            locs: (0..layers).map(|_| None).collect(),
            embed: None,
            output: None,
            final_norm: None,
            caches: vec![KvCache::default(); layers],
            position: 0,
        }
    }

    /// Drop all KV state and rewind to position 0 (serve mode reuses
    /// one Forward across requests; a request whose prompt does not
    /// extend the stepped sequence starts from a clean state).
    pub fn reset(&mut self) {
        for c in &mut self.caches {
            c.k.clear();
            c.v.clear();
        }
        self.position = 0;
    }

    fn small(&mut self, layer: usize) -> &LayerSmall {
        if self.small[layer].is_none() {
            let p = |s: &str| format!("layers.{layer}.{s}");
            let st = &mut self.store;
            let moe = layer >= self.cfg.num_dense_blocks;
            let small = LayerSmall {
                attn_norm: st.f32_vec(&p("attention_norm.weight")).expect("attn norm"),
                post_attn_norm: st
                    .f32_vec(&p("post_attention_norm.weight"))
                    .expect("post attn norm"),
                ffn_norm: st.f32_vec(&p("ffn_norm.weight")).expect("ffn norm"),
                post_ffn_norm: st
                    .f32_vec(&p("post_ffn_norm.weight"))
                    .expect("post ffn norm"),
                attn_gate: st
                    .f32_vec(&p("post_attention_residual.scale"))
                    .expect("attn gate"),
                ffn_gate: st
                    .f32_vec(&p("post_ffn_residual.scale"))
                    .expect("ffn gate"),
                q_norm: st
                    .f32_vec(&p("attention.q_norm.weight"))
                    .expect("q norm"),
                k_norm: st
                    .f32_vec(&p("attention.k_norm.weight"))
                    .expect("k norm"),
                gate_kernel: if moe {
                    Some(st.f32_vec(&p("feed_forward.gate_kernel")).expect("gate kernel"))
                } else {
                    None
                },
                router_bias: if moe {
                    Some(st.f32_vec(&p("feed_forward.router_bias")).expect("router bias"))
                } else {
                    None
                },
                expert_norm: if moe {
                    Some(
                        st.f32_vec(&p("feed_forward.expert_output_norm.scale"))
                            .expect("expert norm"),
                    )
                } else {
                    None
                },
                shared_norm: if moe {
                    Some(
                        st.f32_vec(&p("feed_forward.shared_expert_output_norm.scale"))
                            .expect("shared norm"),
                    )
                } else {
                    None
                },
            };
            self.small[layer] = Some(small);
        }
        self.small[layer].as_ref().unwrap()
    }

    /// One resolution path for a routed expert's four slices: the
    /// tier's staged copy when it stands, else the vault slices. The
    /// bool is residence — true: tier shelf, false: vault — which the
    /// two-shelf fetch partitions on.
    fn expert_locs(&mut self, layer: usize, e: usize) -> (Loc, Loc, Loc, Loc, bool) {
        if let Some(s) = self.store.expert_slice_locs(layer, e) {
            return (s.0, s.1, s.2, s.3, true);
        }
        let locs = self.locs(layer);
        let mk = |loc: &Loc, per: u64| (loc.0.clone(), loc.1 + e as u64 * per, loc.2.clone());
        (
            mk(locs.exp_up.as_ref().unwrap(), crate::tier::UP_BYTES),
            mk(
                locs.exp_up_scale.as_ref().unwrap(),
                crate::tier::UP_SCALE_BYTES,
            ),
            mk(locs.exp_down.as_ref().unwrap(), crate::tier::DOWN_BYTES),
            mk(
                locs.exp_down_scale.as_ref().unwrap(),
                crate::tier::DOWN_SCALE_BYTES,
            ),
            false,
        )
    }

    fn locs(&mut self, layer: usize) -> LayerLocs {
        if self.locs[layer].is_none() {
            let p = |s: &str| format!("layers.{layer}.{s}");
            let st = &mut self.store;
            let moe = layer >= self.cfg.num_dense_blocks;
            let locs = LayerLocs {
                wqkv: st.locate(&p("attention.wqkv.weight")).expect("wqkv"),
                wo: st.locate(&p("attention.wo.weight")).expect("wo"),
                dense_up: if moe {
                    None
                } else {
                    Some(st.locate(&p("feed_forward.up.weight")).expect("dense up"))
                },
                dense_down: if moe {
                    None
                } else {
                    Some(st.locate(&p("feed_forward.down.weight")).expect("dense down"))
                },
                exp_up: if moe {
                    Some(st.locate(&p("feed_forward.up_proj")).expect("exp up"))
                } else {
                    None
                },
                exp_up_scale: if moe {
                    Some(st.locate(&p("feed_forward.up_proj_scale")).expect("exp up scale"))
                } else {
                    None
                },
                exp_down: if moe {
                    Some(st.locate(&p("feed_forward.down_proj")).expect("exp down"))
                } else {
                    None
                },
                exp_down_scale: if moe {
                    Some(
                        st.locate(&p("feed_forward.down_proj_scale"))
                            .expect("exp down scale"),
                    )
                } else {
                    None
                },
                shared_up: if moe {
                    Some(st.locate(&p("feed_forward.shared_up_proj")).expect("shared up"))
                } else {
                    None
                },
                shared_down: if moe {
                    Some(
                        st.locate(&p("feed_forward.shared_down_proj"))
                            .expect("shared down"),
                    )
                } else {
                    None
                },
            };
            self.locs[layer] = Some(locs);
        }
        self.locs[layer].as_ref().unwrap().clone()
    }

    fn embed_row(&mut self, token: u32) -> Vec<f32> {
        if self.embed.is_none() {
            self.embed = Some(self.store.locate("tok_embeddings.weight").expect("embed"));
        }
        let (file, base, _) = self.embed.as_ref().unwrap();
        let mut buf = vec![0u8; H * 4];
        file.read_exact_at(&mut buf, base + token as u64 * (H * 4) as u64)
            .expect("embed read");
        buf.chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect()
    }

    /// Advance one token; returns the logits for the next token.
    pub fn step(&mut self, token: u32) -> Vec<f32> {
        let pos = self.position;
        let eps = self.cfg.rms_norm_eps as f32;
        let mut x = self.embed_row(token);
        if pos == 0 && std::env::var_os("ERGO_DEBUG_LAYERS").is_some() {
            let n = x.iter().map(|v| v * v).sum::<f32>().sqrt();
            eprintln!("DBG embed norm {n:.4} head {:?}", &x[..4]);
        }
        for layer in 0..self.cfg.num_hidden_layers {
            let sliding = (layer + 1) % self.cfg.global_attention_every_n_layers != 0;
            // --- attention block ---
            let residual = x.clone();
            let (q_all, new_k, new_v) = {
                let (h, qn, kn) = {
                    let small = self.small(layer);
                    (
                        rms_norm(&x, &small.attn_norm, eps),
                        small.q_norm.clone(),
                        small.k_norm.clone(),
                    )
                };
                let locs = self.locs(layer);
                let mut proj = vec![0f32; (NQ + 2 * NKV) * D];
                matvec_bf16(&locs.wqkv, (NQ + 2 * NKV) * D, H, &h, &mut proj, self.threads);
                let mut q = proj[..NQ * D].to_vec();
                let mut k = proj[NQ * D..(NQ + NKV) * D].to_vec();
                let v = proj[(NQ + NKV) * D..].to_vec();
                for hd in 0..NQ {
                    let n = rms_norm(&q[hd * D..(hd + 1) * D], &qn, eps);
                    q[hd * D..(hd + 1) * D].copy_from_slice(&n);
                }
                for hd in 0..NKV {
                    let n = rms_norm(&k[hd * D..(hd + 1) * D], &kn, eps);
                    k[hd * D..(hd + 1) * D].copy_from_slice(&n);
                }
                if sliding {
                    apply_rope(&mut q, NQ, pos, self.cfg.rope_theta);
                    apply_rope(&mut k, NKV, pos, self.cfg.rope_theta);
                }
                (q, k, v)
            };
            let cache = &mut self.caches[layer];
            cache.k.push(new_k);
            cache.v.push(new_v);
            if sliding && cache.k.len() > self.cfg.local_attention_window {
                cache.k.remove(0);
                cache.v.remove(0);
            }
            let attn_vec = {
                let cache = &self.caches[layer];
                let t_len = cache.k.len();
                let scale = (D as f32).powf(-0.5);
                let mut concat = vec![0f32; NQ * D];
                let q = &q_all;
                for hd in 0..NQ {
                    let kvh = hd / (NQ / NKV);
                    let mut scores = vec![0f32; t_len];
                    let mut max = f32::NEG_INFINITY;
                    for t in 0..t_len {
                        let kt = &cache.k[t][kvh * D..(kvh + 1) * D];
                        let mut acc = 0f32;
                        for i in 0..D {
                            acc += q[hd * D + i] * kt[i];
                        }
                        scores[t] = acc * scale;
                        if scores[t] > max {
                            max = scores[t];
                        }
                    }
                    let mut sum = 0f32;
                    for t in 0..t_len {
                        scores[t] = (scores[t] - max).exp();
                        sum += scores[t];
                    }
                    for i in 0..D {
                        let mut acc = 0f32;
                        for t in 0..t_len {
                            acc += scores[t] / sum * cache.v[t][kvh * D + i];
                        }
                        concat[hd * D + i] = acc;
                    }
                }
                concat
            };
            let ao = {
                let locs = self.locs(layer);
                let mut out = vec![0f32; H];
                matvec_bf16(&locs.wo, H, NQ * D, &attn_vec, &mut out, self.threads);
                out
            };
            let small = self.small(layer);
            let h2 = rms_norm(&ao, &small.post_attn_norm, eps);
            x = residual_gate(&h2, &residual, &small.attn_gate);
            // --- feed-forward block ---
            let residual = x.clone();
            let h = rms_norm(&x, &small.ffn_norm, eps);
            let ff = if layer < self.cfg.num_dense_blocks {
                let locs = self.locs(layer);
                let mut mid = vec![0f32; DENSE_INTER];
                matvec_bf16(
                    locs.dense_up.as_ref().unwrap(),
                    DENSE_INTER,
                    H,
                    &h,
                    &mut mid,
                    self.threads,
                );
                for v in mid.iter_mut() {
                    *v = relu2(*v);
                }
                let mut out = vec![0f32; H];
                matvec_bf16(
                    locs.dense_down.as_ref().unwrap(),
                    H,
                    DENSE_INTER,
                    &mid,
                    &mut out,
                    self.threads,
                );
                out
            } else {
                self.moe(layer, &h)
            };
            let small = self.small(layer);
            let h2 = rms_norm(&ff, &small.post_ffn_norm, eps);
            x = residual_gate(&h2, &residual, &small.ffn_gate);
            if pos == 0 && std::env::var_os("ERGO_DEBUG_LAYERS").is_some() {
                let n = x.iter().map(|v| v * v).sum::<f32>().sqrt();
                eprintln!("DBG L{layer} norm {n:.4} head {:?}", &x[..4]);
            }
        }
        if self.final_norm.is_none() {
            self.final_norm = Some(self.store.f32_vec("norm.weight").expect("final norm"));
        }
        let x = rms_norm(&x, self.final_norm.as_ref().unwrap(), eps);
        if self.output.is_none() {
            self.output = Some(self.store.locate("output.weight").expect("output"));
        }
        let mut logits = vec![0f32; self.cfg.vocab_size];
        matvec_bf16(
            self.output.as_ref().unwrap(),
            self.cfg.vocab_size,
            H,
            &x,
            &mut logits,
            self.threads,
        );
        self.position += 1;
        logits
    }

    fn moe(&mut self, layer: usize, h: &[f32]) -> Vec<f32> {
        let eps = self.cfg.rms_norm_eps as f32;
        let (indices, weights) = {
            let small = self.small(layer);
            let gk = small.gate_kernel.as_ref().unwrap();
            let bias = small.router_bias.as_ref().unwrap();
            let mut scores = vec![0f32; EXPERTS];
            for e in 0..EXPERTS {
                let mut acc = 0f32;
                for hh in 0..H {
                    acc += h[hh] * gk[hh * EXPERTS + e];
                }
                scores[e] = 1.0 / (1.0 + (-acc).exp());
            }
            let mut order: Vec<usize> = (0..EXPERTS).collect();
            order.sort_by(|&a, &b| {
                (scores[b] + bias[b])
                    .partial_cmp(&(scores[a] + bias[a]))
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            let indices: Vec<usize> = order[..TOPK].to_vec();
            let raw: Vec<f32> = indices.iter().map(|&e| scores[e]).collect();
            let sum: f32 = raw.iter().sum();
            let weights = raw
                .iter()
                .map(|w| w / (sum + 1e-20) * self.cfg.moe_routed_scaling_factor as f32)
                .collect::<Vec<_>>();
            (indices, weights)
        };
        // Two-shelf fetch (the King's design, 2026-12-21): resolve
        // every selected expert's slices up front, then set two
        // fetcher threads walking the shelves in parallel — staged
        // experts stream off the tier drive while vault-resident
        // experts stream off the vault drive — warming both devices
        // ahead of the compute below. Advisory only: the arithmetic
        // reads what it needs regardless, so results cannot depend
        // on the fetchers.
        let resolved: Vec<(Loc, Loc, Loc, Loc, bool)> = indices
            .iter()
            .map(|&e| self.expert_locs(layer, e))
            .collect();
        let mut out = vec![0f32; H];
        std::thread::scope(|s| {
            for want_tier in [true, false] {
                let batch: Vec<&(Loc, Loc, Loc, Loc, bool)> =
                    resolved.iter().filter(|r| r.4 == want_tier).collect();
                if batch.is_empty() {
                    continue;
                }
                s.spawn(move || {
                    let mut scratch = vec![0u8; 8 * 1024 * 1024];
                    for (up, ups, down, downs, _) in batch {
                        for (loc, len) in [
                            (up, crate::tier::UP_BYTES),
                            (ups, crate::tier::UP_SCALE_BYTES),
                            (down, crate::tier::DOWN_BYTES),
                            (downs, crate::tier::DOWN_SCALE_BYTES),
                        ] {
                            touch_range(loc, len, &mut scratch);
                        }
                    }
                });
            }
            for (j, &e) in indices.iter().enumerate() {
                let (up, ups, down, downs, _) = &resolved[j];
                let y = expert_forward(up, ups, down, downs, h, self.threads);
                let small = self.small(layer);
                let enorm = small.expert_norm.as_ref().unwrap();
                let yn = rms_norm(&y, &enorm[e * H..(e + 1) * H], eps);
                for r in 0..H {
                    out[r] += weights[j] * yn[r];
                }
            }
        });
        // Shared expert. The checkpoint stores both shared matrices
        // TRANSPOSED — [in, out], like the routed experts and the
        // gate kernel (Gate 3, 2026-12-21: the FLIP_SHARED France
        // probe crowned "▁Paris" top-1, logit 41.428, only with this
        // reading; the [out, in] reading produced newline tokens).
        // So the math is mid = relu2(h @ W_up_stored), then
        // out = mid @ W_down_stored, normed after, as the probe does.
        let (mut smid, mut sy) = (vec![0f32; SHARED_INTER], vec![0f32; H]);
        {
            let locs = self.locs(layer);
            matvec_bf16_t(
                locs.shared_up.as_ref().unwrap(),
                H,
                SHARED_INTER,
                h,
                &mut smid,
                self.threads,
            );
            for v in smid.iter_mut() {
                *v = relu2(*v);
            }
            matvec_bf16_t(
                locs.shared_down.as_ref().unwrap(),
                SHARED_INTER,
                H,
                &smid,
                &mut sy,
                self.threads,
            );
        }
        let small = self.small(layer);
        let syn = rms_norm(&sy, small.shared_norm.as_ref().unwrap(), eps);
        for r in 0..H {
            out[r] += syn[r];
        }
        out
    }
}

fn apply_rope(x: &mut [f32], heads: usize, pos: usize, theta: f64) {
    for hd in 0..heads {
        let head = &mut x[hd * D..(hd + 1) * D];
        let orig = head.to_vec();
        for j in 0..D / 2 {
            let angle = pos as f64 * theta.powf(-((2 * j) as f64) / D as f64);
            let (s, c) = angle.sin_cos();
            let (s, c) = (s as f32, c as f32);
            head[2 * j] = orig[2 * j] * c - orig[2 * j + 1] * s;
            head[2 * j + 1] = orig[2 * j + 1] * c + orig[2 * j] * s;
        }
    }
}
