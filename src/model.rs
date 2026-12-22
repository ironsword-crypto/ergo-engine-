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
use std::collections::HashMap;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::sync::Arc;

// Dimensions come from ErgoConfig at runtime (the published
// values: hidden 8192, 64 Q / 8 KV heads of 128, MoE intermediate
// 4096, shared 8192, dense 32768, 256 experts, top-8). Deriving
// them from the config is what lets synthetic checkpoints run the
// same code in tests.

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

/// Sliding-window KV trim slack: caches may hold the window plus
/// this many extra entries before the front is trimmed. Attention
/// reads only the last `window` entries either way (see `attend`),
/// so trimming is purely a memory bound — and speculative decoding
/// can hold trims while it verifies a draft, then roll the cache
/// back by truncation alone.
const KV_TRIM_SLACK: usize = 64;

/// The sigmoid top-k router (selection on biased scores, weights
/// from unbiased scores, normalized, times the routed scaling
/// factor). Shared by the per-token and batched MoE paths so the
/// two can never drift apart.
fn route(small: &LayerSmall, h: &[f32], cfg: &ErgoConfig) -> (Vec<usize>, Vec<f32>) {
    let gk = small.gate_kernel.as_ref().unwrap();
    let bias = small.router_bias.as_ref().unwrap();
    let n_experts = cfg.num_experts;
    let h_dim = cfg.hidden_size;
    let mut scores = vec![0f32; n_experts];
    for e in 0..n_experts {
        let mut acc = 0f32;
        for hh in 0..h_dim {
            acc += h[hh] * gk[hh * n_experts + e];
        }
        scores[e] = 1.0 / (1.0 + (-acc).exp());
    }
    let mut order: Vec<usize> = (0..n_experts).collect();
    order.sort_by(|&a, &b| {
        (scores[b] + bias[b])
            .partial_cmp(&(scores[a] + bias[a]))
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let indices: Vec<usize> = order[..cfg.num_experts_per_tok].to_vec();
    let raw: Vec<f32> = indices.iter().map(|&e| scores[e]).collect();
    let sum: f32 = raw.iter().sum();
    let weights = raw
        .iter()
        .map(|w| w / (sum + 1e-20) * cfg.moe_routed_scaling_factor as f32)
        .collect::<Vec<_>>();
    (indices, weights)
}

/// A batch of position vectors in [row][position] layout — the
/// layout that lets a batched matmul split rows across threads as
/// one contiguous flat range per thread.
struct BatchMat {
    rows: usize,
    n: usize,
    data: Vec<f32>,
}

impl BatchMat {
    fn from_cols(cols: &[Vec<f32>]) -> BatchMat {
        let rows = cols.first().map(|c| c.len()).unwrap_or(0);
        let n = cols.len();
        let mut data = vec![0f32; rows * n];
        for (p, c) in cols.iter().enumerate() {
            for (r, &v) in c.iter().enumerate() {
                data[r * n + p] = v;
            }
        }
        BatchMat { rows, n, data }
    }
    fn col(&self, p: usize) -> Vec<f32> {
        (0..self.rows).map(|r| self.data[r * self.n + p]).collect()
    }
    fn col_range(&self, p: usize, a: usize, b: usize) -> Vec<f32> {
        (a..b).map(|r| self.data[r * self.n + p]).collect()
    }
}

/// Batched BF16 matmul: out = W · X for a batch of input columns,
/// W stored [rows, cols] BF16. Each weight row is read ONCE and
/// applied to every position — the prefill win. Per-element
/// accumulation runs over cols in ascending order, exactly as
/// matvec_bf16, so a position's result matches stepping it alone.
fn matmat_bf16(loc: &Loc, rows: usize, cols: usize, inp: &BatchMat, threads: usize) -> BatchMat {
    debug_assert_eq!(inp.rows, cols);
    let n = inp.n;
    let (file, base, _) = loc;
    let row_bytes = cols * 2;
    let mut out = vec![0f32; rows * n];
    let chunk_rows = rows.div_ceil(threads.max(1));
    std::thread::scope(|s| {
        let mut rest = out.as_mut_slice();
        let mut start = 0usize;
        while start < rows {
            let m = chunk_rows.min(rows - start);
            let (head, tail) = std::mem::take(&mut rest).split_at_mut(m * n);
            rest = tail;
            let file = file.clone();
            let inp_ref = inp;
            s.spawn(move || {
                let mut buf = vec![0u8; 64 * row_bytes];
                let mut r = 0usize;
                while r < m {
                    let mm = 64usize.min(m - r);
                    let bytes = &mut buf[..mm * row_bytes];
                    crate::store::read_exact_direct(
                        &file,
                        bytes,
                        base + ((start + r) * row_bytes) as u64,
                    )
                    .expect("matmat read");
                    for (i, rowb) in bytes.chunks_exact(row_bytes).enumerate() {
                        let out_row = &mut head[(r + i) * n..(r + i + 1) * n];
                        for (j, pair) in rowb.chunks_exact(2).enumerate() {
                            let w = crate::store::bf16_to_f32(u16::from_le_bytes([
                                pair[0], pair[1],
                            ]));
                            for p in 0..n {
                                out_row[p] += w * inp_ref.data[j * n + p];
                            }
                        }
                    }
                    r += mm;
                }
            });
            start += m;
        }
    });
    BatchMat { rows, n, data: out }
}

/// Batched transposed BF16 matmul: out = Wᵀ · X for a batch of
/// input columns, W stored [in_dim, out_dim] BF16. Mirrors
/// matvec_bf16_t's structure — input rows split across threads,
/// private partials joined in thread order — so per-position
/// results match stepping.
fn matmat_bf16_t(
    loc: &Loc,
    in_dim: usize,
    out_dim: usize,
    inp: &BatchMat,
    threads: usize,
) -> BatchMat {
    debug_assert_eq!(inp.rows, in_dim);
    let n = inp.n;
    let (file, base, _) = loc;
    let row_bytes = out_dim * 2;
    let chunk_rows = in_dim.div_ceil(threads.max(1));
    let partials: Vec<Vec<f32>> = std::thread::scope(|s| {
        let mut handles = Vec::new();
        let mut start = 0usize;
        while start < in_dim {
            let m = chunk_rows.min(in_dim - start);
            let file = file.clone();
            let inp_ref = inp;
            handles.push(s.spawn(move || {
                let mut acc = vec![0f32; out_dim * n];
                let mut buf = vec![0u8; 64 * row_bytes];
                let mut r = 0usize;
                while r < m {
                    let mm = 64usize.min(m - r);
                    let bytes = &mut buf[..mm * row_bytes];
                    crate::store::read_exact_direct(
                        &file,
                        bytes,
                        base + ((start + r) * row_bytes) as u64,
                    )
                    .expect("matmat_t read");
                    for (i, rowb) in bytes.chunks_exact(row_bytes).enumerate() {
                        let in_row = start + r + i;
                        for (o, pair) in rowb.chunks_exact(2).enumerate() {
                            let w = crate::store::bf16_to_f32(u16::from_le_bytes([
                                pair[0], pair[1],
                            ]));
                            let arow = &mut acc[o * n..(o + 1) * n];
                            for p in 0..n {
                                arow[p] += w * inp_ref.data[in_row * n + p];
                            }
                        }
                    }
                    r += mm;
                }
                acc
            }));
            start += m;
        }
        handles
            .into_iter()
            .map(|h| h.join().expect("matmat_t join"))
            .collect()
    });
    let mut out = vec![0f32; out_dim * n];
    for p in &partials {
        for (o, v) in out.iter_mut().zip(p.iter()) {
            *o += v;
        }
    }
    BatchMat {
        rows: out_dim,
        n,
        data: out,
    }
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
                    crate::store::read_exact_direct(
                        &file,
                        bytes,
                        base + ((start + r) * row_bytes) as u64,
                    )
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
                    crate::store::read_exact_direct(
                        &file,
                        bytes,
                        base + ((start + r) * row_bytes) as u64,
                    )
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

/// BF16 matvec over an in-memory weight buffer — the pinned-head
/// twin of matvec_bf16. Identical accumulation order (rows in
/// order, elements in order within a row), so results are
/// bit-identical; only the byte source differs.
fn matvec_bf16_mem(w: &[u8], rows: usize, cols: usize, x: &[f32], out: &mut [f32], threads: usize) {
    let row_bytes = cols * 2;
    let chunk_rows = rows.div_ceil(threads.max(1));
    std::thread::scope(|s| {
        let mut rest = &mut *out;
        let mut start = 0usize;
        while start < rows {
            let n = chunk_rows.min(rows - start);
            let (head, tail) = std::mem::take(&mut rest).split_at_mut(n);
            rest = tail;
            s.spawn(move || {
                let mut r = 0usize;
                while r < n {
                    let m = 64usize.min(n - r);
                    let bytes = &w[(start + r) * row_bytes..(start + r + m) * row_bytes];
                    for (i, rowb) in bytes.chunks_exact(row_bytes).enumerate() {
                        let mut acc = 0f32;
                        for (j, pair) in rowb.chunks_exact(2).enumerate() {
                            let wv = crate::store::bf16_to_f32(u16::from_le_bytes([
                                pair[0], pair[1],
                            ]));
                            acc += wv * x[j];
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

/// Batched BF16 matmul over an in-memory weight buffer — the
/// pinned-head twin of matmat_bf16 (chunk head path). Identical
/// accumulation order; only the byte source differs.
fn matmat_bf16_mem(w: &[u8], rows: usize, cols: usize, inp: &BatchMat, threads: usize) -> BatchMat {
    let n = inp.n;
    let row_bytes = cols * 2;
    let mut out = vec![0f32; rows * n];
    let chunk_rows = rows.div_ceil(threads.max(1));
    std::thread::scope(|s| {
        let mut rest = out.as_mut_slice();
        let mut start = 0usize;
        while start < rows {
            let m = chunk_rows.min(rows - start);
            let (head, tail) = std::mem::take(&mut rest).split_at_mut(m * n);
            rest = tail;
            let inp_ref = inp;
            s.spawn(move || {
                let mut r = 0usize;
                while r < m {
                    let mm = 64usize.min(m - r);
                    let bytes = &w[(start + r) * row_bytes..(start + r + mm) * row_bytes];
                    for (i, rowb) in bytes.chunks_exact(row_bytes).enumerate() {
                        let out_row = &mut head[(r + i) * n..(r + i + 1) * n];
                        for (j, pair) in rowb.chunks_exact(2).enumerate() {
                            let wv = crate::store::bf16_to_f32(u16::from_le_bytes([
                                pair[0], pair[1],
                            ]));
                            for p in 0..n {
                                out_row[p] += wv * inp_ref.data[j * n + p];
                            }
                        }
                    }
                    r += mm;
                }
            });
            start += m;
        }
    });
    BatchMat { rows, n, data: out }
}

/// Expert-cache budget: ERGO_EXPERT_CACHE_MB (MiB), default
/// 4096 MiB. At the real expert size (35.6 MB) the default holds
/// ~112 experts resident — inside the 16 GB engine ceiling with
/// the backbone flow and KV budgets. 0 disables caching (every
/// expert streams, the pre-M4 behaviour).
fn expert_cache_budget() -> usize {
    let mb = std::env::var("ERGO_EXPERT_CACHE_MB")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(4096);
    mb * 1024 * 1024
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
        if crate::store::read_exact_direct(file, &mut scratch[..n], base + done).is_err() {
            return;
        }
        done += n as u64;
    }
}

/// One expert's four weight ranges, held whole (35.6 MB at the real
/// dims) — the unit the expert cache stores and the compute consumes.
pub struct ExpertBytes {
    pub up: Vec<u8>,
    pub up_scale: Vec<u8>,
    pub down: Vec<u8>,
    pub down_scale: Vec<u8>,
}

impl ExpertBytes {
    pub fn byte_len(&self) -> usize {
        self.up.len() + self.up_scale.len() + self.down.len() + self.down_scale.len()
    }
}

/// Blocked positioned read of one whole range. The pre-M4 kernel
/// issued two positioned reads per matrix row (12,288 syscalls per
/// expert); a whole-range read lets the kernel's readahead and the
/// device's queue work at block scale instead.
fn read_range(loc: &Loc, len: u64) -> Vec<u8> {
    let (file, base, _) = loc;
    let mut buf = vec![0u8; len as usize];
    crate::store::read_exact_direct(file, &mut buf, *base).expect("expert range read");
    buf
}

/// Load one expert's bytes from its four slice locations (each Loc's
/// base is the first byte of that expert's own slice).
fn load_expert(locs: &(Loc, Loc, Loc, Loc), strides: (u64, u64, u64, u64)) -> ExpertBytes {
    ExpertBytes {
        up: read_range(&locs.0, strides.0),
        up_scale: read_range(&locs.1, strides.1),
        down: read_range(&locs.2, strides.2),
        down_scale: read_range(&locs.3, strides.3),
    }
}

/// Batch variant of the expert load (M4 fetch programme, step 2):
/// one wave's ranges fly together in a single io_uring batch
/// instead of one thread per expert. Returns None on any batch
/// failure — the caller falls back to the threaded path, which
/// serves the identical bytes.
fn load_experts_batch(
    wave: &[(usize, (Loc, Loc, Loc, Loc))],
    strides: (u64, u64, u64, u64),
) -> Option<Vec<(usize, ExpertBytes)>> {
    let mut all: Vec<ExpertBytes> = Vec::with_capacity(wave.len());
    let mut ranges: Vec<crate::store::BatchRange> = Vec::with_capacity(wave.len() * 4);
    for (_, locs) in wave {
        let mut b = ExpertBytes {
            up: vec![0u8; strides.0 as usize],
            up_scale: vec![0u8; strides.1 as usize],
            down: vec![0u8; strides.2 as usize],
            down_scale: vec![0u8; strides.3 as usize],
        };
        ranges.push(crate::store::BatchRange {
            file: (locs.0).0.clone(),
            off: (locs.0).1,
            ptr: b.up.as_mut_ptr(),
            len: b.up.len(),
        });
        ranges.push(crate::store::BatchRange {
            file: (locs.1).0.clone(),
            off: (locs.1).1,
            ptr: b.up_scale.as_mut_ptr(),
            len: b.up_scale.len(),
        });
        ranges.push(crate::store::BatchRange {
            file: (locs.2).0.clone(),
            off: (locs.2).1,
            ptr: b.down.as_mut_ptr(),
            len: b.down.len(),
        });
        ranges.push(crate::store::BatchRange {
            file: (locs.3).0.clone(),
            off: (locs.3).1,
            ptr: b.down_scale.as_mut_ptr(),
            len: b.down_scale.len(),
        });
        all.push(b);
    }
    crate::store::read_batch_direct(&ranges).ok()?;
    Some(wave.iter().map(|(e, _)| *e).zip(all).collect())
}

/// One routed expert: y = down(relu2(up(x))), MXFP4 consumed from the
/// held bytes. Checkpoint layout: up [I, H] elements packed along H;
/// down [H, I] elements packed along I (see checkpoint.rs). The
/// accumulation order per output element matches the original
/// per-row streaming kernel exactly (rows in order, elements in
/// order within a row), so results are bit-identical to it.
fn expert_compute(
    b: &ExpertBytes,
    x: &[f32],
    h_dim: usize,
    inter: usize,
    threads: usize,
) -> Vec<f32> {
    // up: mid[i], i in 0..inter — row i is h_dim/2 packed bytes +
    // h_dim/32 scales.
    let up_packed = h_dim / 2;
    let up_scales = h_dim / 32;
    let mut mid = vec![0f32; inter];
    {
        let chunk = inter.div_ceil(threads.max(1));
        std::thread::scope(|s| {
            let mut rest = mid.as_mut_slice();
            let mut start = 0usize;
            while start < inter {
                let n = chunk.min(inter - start);
                let (head, tail) = std::mem::take(&mut rest).split_at_mut(n);
                rest = tail;
                s.spawn(move || {
                    let mut row = vec![0f32; h_dim];
                    for (i, slot) in head.iter_mut().enumerate() {
                        let r = start + i;
                        dequant_row(
                            &b.up[r * up_packed..(r + 1) * up_packed],
                            &b.up_scale[r * up_scales..(r + 1) * up_scales],
                            &mut row,
                        );
                        let mut acc = 0f32;
                        for j in 0..h_dim {
                            acc += row[j] * x[j];
                        }
                        *slot = relu2(acc);
                    }
                });
                start += n;
            }
        });
    }
    // down: y[r], r in 0..h_dim — row r is inter/2 packed bytes +
    // inter/32 scales.
    let down_packed = inter / 2;
    let down_scales = inter / 32;
    let mut y = vec![0f32; h_dim];
    let mid_ref = &mid;
    {
        let chunk = h_dim.div_ceil(threads.max(1));
        std::thread::scope(|s| {
            let mut rest = y.as_mut_slice();
            let mut start = 0usize;
            while start < h_dim {
                let n = chunk.min(h_dim - start);
                let (head, tail) = std::mem::take(&mut rest).split_at_mut(n);
                rest = tail;
                s.spawn(move || {
                    let mut row = vec![0f32; inter];
                    for (i, slot) in head.iter_mut().enumerate() {
                        let r = start + i;
                        dequant_row(
                            &b.down[r * down_packed..(r + 1) * down_packed],
                            &b.down_scale[r * down_scales..(r + 1) * down_scales],
                            &mut row,
                        );
                        let mut acc = 0f32;
                        for j in 0..inter {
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

/// Counters for the expert cache, surfaced for measurement.
#[derive(Debug, Default, Clone, Copy)]
pub struct ExpertCacheStats {
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub resident_bytes: usize,
    pub budget_bytes: usize,
}

struct ExpertCacheEntry {
    bytes: Arc<ExpertBytes>,
    last_used: u64,
}

/// The bounded routed-expert cache (the memory law, M4): holds whole
/// expert byte ranges under a hard byte budget — resident bytes can
/// never exceed the budget. Eviction is heat-aware: every access
/// feeds a per-expert heat counter, and the coldest entry (least
/// total use; ties broken by least-recent use) leaves first, so the
/// experts the router actually favours stay resident while one-off
/// visitors stream through. An expert larger than the whole budget
/// is served uncached rather than admitted — the ceiling holds by
/// construction, as with the pager.
pub struct ExpertCache {
    budget_bytes: usize,
    resident_bytes: usize,
    clock: u64,
    entries: HashMap<(usize, usize), ExpertCacheEntry>,
    heat: HashMap<(usize, usize), u64>,
    /// Session-protected experts (wave-2 step 4): evicted only
    /// when no unprotected entry can free the room. A preference
    /// inside the budget, never a pin outside it.
    protected: std::collections::HashSet<(usize, usize)>,
    stats: ExpertCacheStats,
}

impl ExpertCache {
    pub fn new(budget_bytes: usize) -> Self {
        ExpertCache {
            budget_bytes,
            resident_bytes: 0,
            clock: 0,
            entries: HashMap::new(),
            heat: HashMap::new(),
            protected: std::collections::HashSet::new(),
            stats: ExpertCacheStats {
                budget_bytes,
                ..ExpertCacheStats::default()
            },
        }
    }

    /// Mark the session's protected set (see session.rs).
    pub fn set_protected(&mut self, set: std::collections::HashSet<(usize, usize)>) {
        self.protected = set;
    }

    /// The coldest entry of one protection class (least total
    /// heat; ties by least-recent use) — the eviction victim rule,
    /// unchanged within each class.
    fn coldest(&self, protected: bool) -> Option<((usize, usize), usize)> {
        self.entries
            .iter()
            .filter(|(k, _)| self.protected.contains(k) == protected)
            .min_by(|a, b| {
                let ha = self.heat.get(a.0).copied().unwrap_or(0);
                let hb = self.heat.get(b.0).copied().unwrap_or(0);
                ha.cmp(&hb).then(a.1.last_used.cmp(&b.1.last_used))
            })
            .map(|(k, e)| (*k, e.bytes.byte_len()))
    }

    pub fn stats(&self) -> ExpertCacheStats {
        let mut s = self.stats;
        s.resident_bytes = self.resident_bytes;
        s
    }

    /// Hit path of get(): heat/hit bookkeeping, resident bytes if
    /// present. On absence counts a miss — the caller guarantees a
    /// load + insert follows (used by the parallel loader).
    pub fn probe(&mut self, layer: usize, expert: usize) -> Option<Arc<ExpertBytes>> {
        self.clock += 1;
        let now = self.clock;
        *self.heat.entry((layer, expert)).or_insert(0) += 1;
        if let Some(e) = self.entries.get_mut(&(layer, expert)) {
            e.last_used = now;
            self.stats.hits += 1;
            return Some(e.bytes.clone());
        }
        self.stats.misses += 1;
        None
    }

    /// Admit loaded bytes (evicting coldest-heat first until they
    /// fit). Oversized experts are served uncached, as in get().
    pub fn insert(
        &mut self,
        layer: usize,
        expert: usize,
        bytes: Arc<ExpertBytes>,
    ) -> Arc<ExpertBytes> {
        let size = bytes.byte_len();
        if size > self.budget_bytes {
            return bytes;
        }
        while self.resident_bytes + size > self.budget_bytes {
            // Unprotected victims first (the standing coldest-heat
            // rule); a protected entry leaves only when nothing
            // unprotected can free the room.
            let victim = self.coldest(false).or_else(|| self.coldest(true));
            let Some((vk, vlen)) = victim else { break };
            self.entries.remove(&vk);
            self.resident_bytes -= vlen;
            self.stats.evictions += 1;
        }
        self.resident_bytes += size;
        self.entries.insert(
            (layer, expert),
            ExpertCacheEntry {
                bytes: bytes.clone(),
                last_used: self.clock,
            },
        );
        bytes
    }

    /// Fetch an expert's bytes, loading them on a miss. The loader
    /// runs at most once per miss; hits return the resident copy.
    pub fn get(
        &mut self,
        layer: usize,
        expert: usize,
        load: impl FnOnce() -> ExpertBytes,
    ) -> Arc<ExpertBytes> {
        if let Some(b) = self.probe(layer, expert) {
            return b;
        }
        self.insert(layer, expert, Arc::new(load()))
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

/// Phase-0 profiling (M4): where a step's wall time goes, accumulated
/// only when ERGO_PROFILE is set. All fields are nanoseconds except
/// `steps`. The categories partition a step: embed, attention
/// projection (wqkv + Q/K norms + RoPE), attention scores, attention
/// output (wo), dense FFN, MoE router, MoE routed experts, MoE shared
/// expert, output head. Whatever is left (residual gates, norms,
/// cache management) is total minus the sum.
#[derive(Debug, Default, Clone, Copy)]
pub struct Profile {
    pub steps: u64,
    pub total_ns: u128,
    pub embed_ns: u128,
    pub attn_proj_ns: u128,
    pub attn_scores_ns: u128,
    pub attn_wo_ns: u128,
    pub dense_ns: u128,
    pub moe_router_ns: u128,
    pub moe_routed_ns: u128,
    pub moe_shared_ns: u128,
    pub head_ns: u128,
}

impl Profile {
    pub fn accounted_ns(&self) -> u128 {
        self.embed_ns
            + self.attn_proj_ns
            + self.attn_scores_ns
            + self.attn_wo_ns
            + self.dense_ns
            + self.moe_router_ns
            + self.moe_routed_ns
            + self.moe_shared_ns
            + self.head_ns
    }
    pub fn other_ns(&self) -> u128 {
        self.total_ns.saturating_sub(self.accounted_ns())
    }
}

pub struct Forward {
    cfg: ErgoConfig,
    store: Store,
    threads: usize,
    small: Vec<Option<LayerSmall>>,
    locs: Vec<Option<LayerLocs>>,
    embed: Option<Loc>,
    output: Option<Loc>,
    /// The output head's bytes, pinned resident (M4 step 4): the
    /// head is read in full for every token — a guaranteed 100%
    /// cache hit, unlike routed experts at 6–9%.
    head_pinned: Option<Arc<Vec<u8>>>,
    head_pin_tried: bool,
    final_norm: Option<Vec<f32>>,
    caches: Vec<KvCache>,
    pub position: usize,
    pub profile: Option<Profile>,
    expert_cache: ExpertCache,
    prefetch: bool,
    /// The routing trace (wave-2 step 1): present only when
    /// ERGO_ROUTE_TRACE names a path. Recording is write-only —
    /// it observes the router's choices, it never feeds them.
    route_trace: Option<crate::routetrace::RouteTrace>,
    /// Call counter for the head-dump hook (ERGO_DUMP_HEAD_X,
    /// GPU-lane M1): numbers the dumped (activation, logits)
    /// pairs so a bench can pair them with the engine's own
    /// logits.bin. Counts only; never read by any compute path.
    head_dump_n: usize,
    /// The GPU lane (M6, feature `gpu` only): present when
    /// ERGO_GPU=1 opened a device and built the resident set.
    /// Absent — by flag, by build, or by any failure — the CPU
    /// path runs exactly as it always has.
    #[cfg(feature = "gpu")]
    gpu: Option<crate::gpu_ash::GpuEngine>,
    #[cfg(feature = "gpu")]
    gpu_tried: bool,
    /// While true, sliding-window KV trimming is held (speculative
    /// verification is mid-flight and may need to roll back by
    /// truncation). Attention is unaffected — it reads only the
    /// last `window` entries regardless.
    hold_trims: bool,
}

impl Forward {
    pub fn new(cfg: ErgoConfig, store: Store, threads: usize) -> Self {
        let layers = cfg.num_hidden_layers;
        let (cfg_topk, cfg_experts) = (cfg.num_experts_per_tok, cfg.num_experts);
        // Session-keyed residency (wave-2 step 4): when
        // ERGO_SESSION_HEAT names a prior session's heat file, the
        // cache protects that session's hot set (up to
        // ERGO_SESSION_GB, default 2.0 GB of the cache budget).
        let mut expert_cache = ExpertCache::new(expert_cache_budget());
        if let Ok(heat_path) = std::env::var("ERGO_SESSION_HEAT") {
            let budget_gb: f64 = std::env::var("ERGO_SESSION_GB")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(2.0);
            let expert_bytes = {
                let h = cfg.hidden_size as u64;
                let i = cfg.moe_intermediate_size as u64;
                (i * h / 2 + i * h / 32 + h * i / 2 + h * i / 32) as usize
            };
            match std::fs::read_to_string(&heat_path) {
                Ok(text) => match crate::session::protected_from_heat_text(
                    &text,
                    (budget_gb * 1e9) as usize,
                    expert_bytes,
                ) {
                    Ok(set) => {
                        eprintln!(
                            "session cache: {} experts protected ({:.2} GB of the {:.2} GB cache budget) from {heat_path}",
                            set.len(),
                            set.len() as f64 * expert_bytes as f64 / 1e9,
                            expert_cache_budget() as f64 / 1e9
                        );
                        expert_cache.set_protected(set);
                    }
                    Err(e) => eprintln!("session cache: DISABLED — heat file {heat_path}: {e}"),
                },
                Err(e) => eprintln!("session cache: DISABLED — cannot read {heat_path}: {e}"),
            }
        }
        Forward {
            cfg,
            store,
            threads: threads.max(1),
            small: (0..layers).map(|_| None).collect(),
            locs: (0..layers).map(|_| None).collect(),
            embed: None,
            output: None,
            head_pinned: None,
            head_pin_tried: false,
            final_norm: None,
            caches: vec![KvCache::default(); layers],
            position: 0,
            profile: if std::env::var_os("ERGO_PROFILE").is_some() {
                Some(Profile::default())
            } else {
                None
            },
            expert_cache,
            // Prefetch is OPT-IN (ERGO_PREFETCH=1): measured on the
            // desktop 2026-12-21, the advisory touch pass cost
            // ~76 s/step in-situ (171.6 s vs 95.0 s for step 0) —
            // under real page-cache pressure the prefetched pages
            // are evicted before use, so the pass is pure extra
            // traffic. It may still win on an idle machine; the
            // switch stays for that test.
            prefetch: std::env::var_os("ERGO_PREFETCH").is_some(),
            route_trace: std::env::var("ERGO_ROUTE_TRACE").ok().and_then(|p| {
                match crate::routetrace::RouteTrace::open(&p, cfg_topk, cfg_experts) {
                    Ok(t) => {
                        eprintln!("route trace: recording to {p}");
                        Some(t)
                    }
                    Err(e) => {
                        eprintln!("route trace: DISABLED — cannot open {p}: {e}");
                        None
                    }
                }
            }),
            head_dump_n: 0,
            #[cfg(feature = "gpu")]
            gpu: None,
            #[cfg(feature = "gpu")]
            gpu_tried: false,
            hold_trims: false,
        }
    }

    /// Routing-trace records written so far (0 when tracing is off).
    pub fn route_trace_records(&self) -> u64 {
        self.route_trace.as_ref().map(|t| t.records()).unwrap_or(0)
    }

    /// Expert-cache counters (hits, misses, evictions, residency).
    pub fn expert_cache_stats(&self) -> ExpertCacheStats {
        self.expert_cache.stats()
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
        self.hold_trims = false;
    }

    /// Attention for one position against the layer's KV cache,
    /// which must already hold this position's K/V as its last
    /// entry. Sliding layers attend over the last `window` entries
    /// only — the cache may legitimately hold more (trim slack,
    /// held trims), and the attended set is identical either way.
    /// Shared by step() and the batched path so they cannot drift.
    fn attend(&self, layer: usize, q: &[f32], sliding: bool) -> Vec<f32> {
        let (nq, nkv, hd_dim) = (
            self.cfg.num_attention_heads,
            self.cfg.num_key_value_heads,
            self.cfg.head_dim,
        );
        let cache = &self.caches[layer];
        let t_full = cache.k.len();
        let (t0, t_len) = if sliding {
            let w = self.cfg.local_attention_window.min(t_full);
            (t_full - w, w)
        } else {
            (0, t_full)
        };
        let scale = (hd_dim as f32).powf(-0.5);
        let mut concat = vec![0f32; nq * hd_dim];
        for hd in 0..nq {
            let kvh = hd / (nq / nkv);
            let mut scores = vec![0f32; t_len];
            let mut max = f32::NEG_INFINITY;
            for t in 0..t_len {
                let kt = &cache.k[t0 + t][kvh * hd_dim..(kvh + 1) * hd_dim];
                let mut acc = 0f32;
                for i in 0..hd_dim {
                    acc += q[hd * hd_dim + i] * kt[i];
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
            for i in 0..hd_dim {
                let mut acc = 0f32;
                for t in 0..t_len {
                    acc += scores[t] / sum * cache.v[t0 + t][kvh * hd_dim + i];
                }
                concat[hd * hd_dim + i] = acc;
            }
        }
        concat
    }

    /// Push one position's K/V, then trim the front if the cache
    /// outgrew window + slack (unless trims are held).
    fn kv_push(&mut self, layer: usize, k: Vec<f32>, v: Vec<f32>, sliding: bool) {
        let cache = &mut self.caches[layer];
        cache.k.push(k);
        cache.v.push(v);
        if sliding && !self.hold_trims {
            while cache.k.len() > self.cfg.local_attention_window + KV_TRIM_SLACK {
                cache.k.remove(0);
                cache.v.remove(0);
            }
        }
    }

    /// Pin the output head resident, once, if ERGO_PIN_HEAD allows
    /// (default on; "0"/"off" disables) and the residency fits the
    /// engine's ~16 GB ceiling alongside the expert-cache budget:
    /// head 4.3 GB + cache 4 GiB ≈ 8.4 GB at the published dims.
    /// The residency accounting is printed as it is decided.
    fn ensure_head_pin(&mut self) {
        if self.head_pin_tried {
            return;
        }
        self.head_pin_tried = true;
        let enabled = match std::env::var("ERGO_PIN_HEAD") {
            Ok(v) => !(v == "0" || v.eq_ignore_ascii_case("off") || v.eq_ignore_ascii_case("no")),
            Err(_) => true,
        };
        if !enabled {
            return;
        }
        if self.output.is_none() {
            self.output = Some(self.store.locate("output.weight").expect("output"));
        }
        let (file, base, info) = self.output.as_ref().unwrap().clone();
        let len = info.byte_len();
        const CEILING: u64 = 16 * 1024 * 1024 * 1024;
        let cache_budget = expert_cache_budget() as u64;
        if len + cache_budget > CEILING {
            eprintln!(
                "head pin: SKIPPED — head {:.2} GB + expert cache {:.2} GB exceeds the {:.0} GB ceiling",
                len as f64 / 1e9,
                cache_budget as f64 / 1e9,
                CEILING as f64 / 1e9
            );
            return;
        }
        let mut bytes = vec![0u8; len as usize];
        let mut done = 0u64;
        while done < len {
            let n = ((len - done) as usize).min(32 * 1024 * 1024);
            if crate::store::read_exact_direct(
                &file,
                &mut bytes[done as usize..done as usize + n],
                base + done,
            )
            .is_err()
            {
                eprintln!("head pin: SKIPPED — residency read failed; head streams as before");
                return;
            }
            done += n as u64;
        }
        eprintln!(
            "head pin: {:.2} GB resident; expert cache budget {:.2} GB; total {:.2} GB of {:.0} GB ceiling",
            len as f64 / 1e9,
            cache_budget as f64 / 1e9,
            (len + cache_budget) as f64 / 1e9,
            CEILING as f64 / 1e9
        );
        self.head_pinned = Some(Arc::new(bytes));
    }

    /// Read one layer's shared-expert pair whole (the GPU
    /// residency upload source). None on any failure — residency
    /// simply stops growing.
    #[cfg(feature = "gpu")]
    fn read_shared_bytes(&mut self, layer: usize) -> Option<(Vec<u8>, Vec<u8>)> {
        let read = |st: &mut Store, name: &str| -> Option<Vec<u8>> {
            let (file, base, info) = st.locate(name).ok()?;
            let len = info.byte_len() as usize;
            let mut buf = vec![0u8; len];
            let mut done = 0u64;
            while done < len as u64 {
                let n = ((len as u64 - done) as usize).min(32 * 1024 * 1024);
                crate::store::read_exact_direct(
                    &file,
                    &mut buf[done as usize..done as usize + n],
                    base + done,
                )
                .ok()?;
                done += n as u64;
            }
            Some(buf)
        };
        let up = read(&mut self.store, &format!("layers.{layer}.feed_forward.shared_up_proj"))?;
        let down = read(
            &mut self.store,
            &format!("layers.{layer}.feed_forward.shared_down_proj"),
        )?;
        Some((up, down))
    }

    /// Open the GPU lane once, if the build carries it and
    /// ERGO_GPU=1 asks for it: head first, then shared pairs
    /// ascending until the VRAM budget refuses. Any failure at
    /// any point leaves the CPU path standing, with one line
    /// saying why. Never called in a non-gpu build.
    #[cfg(feature = "gpu")]
    fn ensure_gpu(&mut self) {
        if self.gpu_tried {
            return;
        }
        self.gpu_tried = true;
        let on = std::env::var("ERGO_GPU")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("on") || v.eq_ignore_ascii_case("yes"))
            .unwrap_or(false);
        if !on {
            return;
        }
        self.ensure_head_pin();
        let Some(head_bytes) = self.head_pinned.clone() else {
            eprintln!("gpu lane: no pinned head to upload — CPU path stands");
            return;
        };
        let mut engine = match crate::gpu_ash::GpuEngine::new(
            &head_bytes,
            self.cfg.vocab_size,
            self.cfg.hidden_size,
            self.cfg.num_hidden_layers,
            self.threads,
        ) {
            Ok(e) => e,
            Err(e) => {
                eprintln!("gpu lane: unavailable ({e}) — CPU path stands");
                return;
            }
        };
        // M3: heat-chosen routed experts take their slice of the
        // budget next, when ERGO_GPU_HEAT names a heat file (the
        // route analyzer's "layer expert count" lines). Global
        // heat order — count desc, ties by (layer, expert) — up
        // to ERGO_GPU_EXPERT_GB (default 4.0) of VRAM past the
        // head. Without a heat file the lane is M2's exactly.
        if let Ok(heat_path) = std::env::var("ERGO_GPU_HEAT") {
            let expert_gb: f64 = std::env::var("ERGO_GPU_EXPERT_GB")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(4.0);
            match std::fs::read_to_string(&heat_path) {
                Ok(text) => {
                    let mut ranked: Vec<(u64, usize, usize)> = text
                        .lines()
                        .filter_map(|l| {
                            let mut it = l.split_whitespace();
                            let layer: usize = it.next()?.parse().ok()?;
                            let expert: usize = it.next()?.parse().ok()?;
                            let count: u64 = it.next()?.parse().ok()?;
                            Some((count, layer, expert))
                        })
                        .filter(|&(_, layer, e)| {
                            layer >= self.cfg.num_dense_blocks
                                && layer < self.cfg.num_hidden_layers
                                && e < self.cfg.num_experts
                        })
                        .collect();
                    ranked.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
                    let per = {
                        let (h, i) = (self.cfg.hidden_size as u64, self.cfg.moe_intermediate_size as u64);
                        i * h / 2 + i * h / 32 + h * i / 2 + h * i / 32
                    };
                    let ceiling = engine.vram_charged() + (expert_gb * 1e9) as u64;
                    let strides = self.expert_strides();
                    let mut placed = 0usize;
                    for &(_, layer, e) in &ranked {
                        if engine.vram_charged() + per > ceiling {
                            break;
                        }
                        let (up_l, us_l, dn_l, ds_l, _) = self.expert_locs(layer, e);
                        let b = load_expert(&(up_l, us_l, dn_l, ds_l), strides);
                        if !engine.add_expert(
                            layer,
                            e,
                            &b.up,
                            &b.up_scale,
                            &b.down,
                            &b.down_scale,
                            self.cfg.hidden_size,
                            self.cfg.moe_intermediate_size,
                        ) {
                            break;
                        }
                        placed += 1;
                    }
                    eprintln!(
                        "gpu lane: {placed} heat-chosen experts resident (heat {heat_path}, expert budget {expert_gb:.1} GB); VRAM {:.2} GB",
                        engine.vram_charged() as f64 / 1e9
                    );
                }
                Err(e) => {
                    eprintln!("gpu lane: heat file {heat_path} unreadable ({e}) — no experts resident");
                }
            }
        }
        // Shared pairs fill what the budget leaves, ascending —
        // ERGO_GPU_SHARED_LAYERS caps the count when set (the
        // M3 A/B uses it to trade shared layers for experts).
        let shared_cap: usize = std::env::var("ERGO_GPU_SHARED_LAYERS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(usize::MAX);
        let mut shared_placed = 0usize;
        for layer in self.cfg.num_dense_blocks..self.cfg.num_hidden_layers {
            if shared_placed >= shared_cap {
                break;
            }
            let Some((up, down)) = self.read_shared_bytes(layer) else {
                break;
            };
            if !engine.add_shared(
                layer,
                &up,
                &down,
                self.cfg.hidden_size,
                self.cfg.shared_intermediate_size,
            ) {
                break;
            }
            shared_placed += 1;
        }
        eprintln!(
            "gpu lane: {} of {} shared layers resident; VRAM {:.2} GB of {:.0} GB budget",
            engine.resident_shared_layers(),
            self.cfg.num_hidden_layers - self.cfg.num_dense_blocks,
            engine.vram_charged() as f64 / 1e9,
            crate::gpu::VRAM_BUDGET_BYTES as f64 / 1e9
        );
        self.gpu = Some(engine);
    }

    /// One shared-expert matvec (transposed BF16): the GPU lane
    /// when this layer's pair is resident — its per-slice
    /// partials joined here in slice order, the engine's own
    /// join — and the CPU streaming kernel otherwise. A GPU
    /// failure retires the lane and completes the call on CPU.
    fn shared_matvec_t(
        &mut self,
        layer: usize,
        up: bool,
        loc: &Loc,
        in_dim: usize,
        out_dim: usize,
        x: &[f32],
        out: &mut [f32],
    ) {
        let _ = (layer, up); // consumed by the gpu block below
        #[cfg(feature = "gpu")]
        {
            self.ensure_gpu();
            let resident = self
                .gpu
                .as_ref()
                .map(|g| g.shared_resident(layer))
                .unwrap_or(false);
            if resident {
                match self.gpu.as_mut().unwrap().shared_partials(layer, up, x) {
                    Ok(flat) => {
                        out.fill(0.0);
                        for p in flat.chunks_exact(out_dim) {
                            for (o, v) in out.iter_mut().zip(p.iter()) {
                                *o += v;
                            }
                        }
                        return;
                    }
                    Err(e) => {
                        eprintln!(
                            "gpu lane: shared layer {layer} failed ({e}) — CPU path stands"
                        );
                        self.gpu = None;
                    }
                }
            }
        }
        matvec_bf16_t(loc, in_dim, out_dim, x, out, self.threads);
    }

    /// Final norm + output head for one hidden state.
    fn head_logits(&mut self, x: &[f32]) -> Vec<f32> {
        let eps = self.cfg.rms_norm_eps as f32;
        if self.final_norm.is_none() {
            self.final_norm = Some(self.store.f32_vec("norm.weight").expect("final norm"));
        }
        let x = rms_norm(x, self.final_norm.as_ref().unwrap(), eps);
        // Head-dump hook (GPU-lane M1 measurement): when
        // ERGO_DUMP_HEAD_X names a prefix, each head call writes
        // its post-norm activation and its logits to
        // <prefix>.x.<n> / <prefix>.logits.<n> (f32 LE). Pure
        // observation — the dumps are never read back by the
        // engine, and with the variable unset nothing is written.
        let dump_prefix = std::env::var("ERGO_DUMP_HEAD_X").ok();
        let dump_n = self.head_dump_n;
        self.head_dump_n += 1;
        if let Some(p) = &dump_prefix {
            let mut b = Vec::with_capacity(x.len() * 4);
            for v in &x {
                b.extend_from_slice(&v.to_le_bytes());
            }
            let _ = std::fs::write(format!("{p}.x.{dump_n}"), &b);
        }
        if self.output.is_none() {
            self.output = Some(self.store.locate("output.weight").expect("output"));
        }
        self.ensure_head_pin();
        #[cfg(feature = "gpu")]
        self.ensure_gpu();
        let mut logits = vec![0f32; self.cfg.vocab_size];
        #[cfg(feature = "gpu")]
        if self.gpu.is_some() {
            match self.gpu.as_mut().unwrap().head_matvec(&x) {
                Ok(l) => {
                    if let Some(p) = &dump_prefix {
                        let mut b = Vec::with_capacity(l.len() * 4);
                        for v in &l {
                            b.extend_from_slice(&v.to_le_bytes());
                        }
                        let _ = std::fs::write(format!("{p}.logits.{dump_n}"), &b);
                    }
                    return l;
                }
                Err(e) => {
                    eprintln!("gpu lane: head failed ({e}) — CPU path stands");
                    self.gpu = None;
                }
            }
        }
        if let Some(bytes) = &self.head_pinned {
            matvec_bf16_mem(
                bytes,
                self.cfg.vocab_size,
                self.cfg.hidden_size,
                &x,
                &mut logits,
                self.threads,
            );
        } else {
            matvec_bf16(
                self.output.as_ref().unwrap(),
                self.cfg.vocab_size,
                self.cfg.hidden_size,
                &x,
                &mut logits,
                self.threads,
            );
        }
        if let Some(p) = &dump_prefix {
            let mut b = Vec::with_capacity(logits.len() * 4);
            for v in &logits {
                b.extend_from_slice(&v.to_le_bytes());
            }
            let _ = std::fs::write(format!("{p}.logits.{dump_n}"), &b);
        }
        logits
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

    /// Per-expert byte strides of the four fused ranges, derived
    /// from the config's dims: (up, up_scale, down, down_scale). At
    /// the published dims these equal tier.rs's UP_BYTES etc.
    /// exactly (asserted in the tests); deriving them keeps the
    /// vault path correct for any config, synthetic ones included.
    fn expert_strides(&self) -> (u64, u64, u64, u64) {
        let h = self.cfg.hidden_size as u64;
        let i = self.cfg.moe_intermediate_size as u64;
        (i * h / 2, i * h / 32, h * i / 2, h * i / 32)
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
        let st = self.expert_strides();
        let mk = |loc: &Loc, per: u64| (loc.0.clone(), loc.1 + e as u64 * per, loc.2.clone());
        (
            mk(locs.exp_up.as_ref().unwrap(), st.0),
            mk(locs.exp_up_scale.as_ref().unwrap(), st.1),
            mk(locs.exp_down.as_ref().unwrap(), st.2),
            mk(locs.exp_down_scale.as_ref().unwrap(), st.3),
            false,
        )
    }

    /// Bytes for a set of experts in one layer: cache hits served
    /// in place; misses loaded in PARALLEL waves of at most
    /// `threads` concurrent readers. Loading was the serial wall
    /// inside the MoE block (one 35 MB expert at a time down a
    /// single stream); the fetch width is what the drives reward.
    /// Purely a fetch change — compute consumes the same bytes.
    fn load_experts_parallel(
        &mut self,
        layer: usize,
        want: &[(usize, (Loc, Loc, Loc, Loc))],
    ) -> HashMap<usize, Arc<ExpertBytes>> {
        let mut out: HashMap<usize, Arc<ExpertBytes>> = HashMap::new();
        let mut misses: Vec<(usize, (Loc, Loc, Loc, Loc))> = Vec::new();
        for (e, locs4) in want {
            match self.expert_cache.probe(layer, *e) {
                Some(b) => {
                    out.insert(*e, b);
                }
                None => misses.push((*e, locs4.clone())),
            }
        }
        let strides = self.expert_strides();
        let width = self.threads.max(1);
        for wave in misses.chunks(width) {
            // io_uring batch path (M4 step 2): the whole wave's
            // ranges in one submission batch. Any failure falls
            // back to the threaded load below — identical bytes.
            if crate::store::uring_enabled() {
                if let Some(loaded) = load_experts_batch(wave, strides) {
                    for (e, b) in loaded {
                        out.insert(e, self.expert_cache.insert(layer, e, Arc::new(b)));
                    }
                    continue;
                }
            }
            let loaded: Vec<(usize, ExpertBytes)> = std::thread::scope(|s| {
                let handles: Vec<_> = wave
                    .iter()
                    .map(|(e, locs4)| {
                        let locs4 = locs4.clone();
                        let e = *e;
                        s.spawn(move || (e, load_expert(&locs4, strides)))
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|h| h.join().expect("expert loader thread"))
                    .collect()
            });
            for (e, b) in loaded {
                out.insert(e, self.expert_cache.insert(layer, e, Arc::new(b)));
            }
        }
        out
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

    /// The ranges the NEXT layer will stream (its attention matrices
    /// and FFN bulk), or the output head's range on the last layer.
    /// Their addresses are known before the router runs — only the
    /// routed experts are data-dependent — so they can be warmed
    /// while the current layer computes (Phase 1c).
    fn prefetch_list(&mut self, layer: usize) -> Vec<(Loc, u64)> {
        let mut v: Vec<(Loc, u64)> = Vec::new();
        if layer + 1 < self.cfg.num_hidden_layers {
            let nl = self.locs(layer + 1);
            for loc in [
                Some(nl.wqkv),
                Some(nl.wo),
                nl.dense_up,
                nl.dense_down,
                nl.shared_up,
                nl.shared_down,
            ] {
                if let Some(l) = loc {
                    let len = l.2.byte_len();
                    v.push((l, len));
                }
            }
        } else {
            if self.output.is_none() {
                self.output = Some(self.store.locate("output.weight").expect("output"));
            }
            let l = self.output.as_ref().unwrap().clone();
            let len = l.2.byte_len();
            v.push((l, len));
        }
        v
    }

    fn embed_row(&mut self, token: u32) -> Vec<f32> {
        if self.embed.is_none() {
            self.embed = Some(self.store.locate("tok_embeddings.weight").expect("embed"));
        }
        let (file, base, _) = self.embed.as_ref().unwrap();
        let h_dim = self.cfg.hidden_size;
        let mut buf = vec![0u8; h_dim * 4];
        file.read_exact_at(&mut buf, base + token as u64 * (h_dim * 4) as u64)
            .expect("embed read");
        buf.chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect()
    }

    /// Advance one token; returns the logits for the next token.
    pub fn step(&mut self, token: u32) -> Vec<f32> {
        let t_step = std::time::Instant::now();
        let pos = self.position;
        let eps = self.cfg.rms_norm_eps as f32;
        let (h_dim, nq, nkv, hd_dim, dense_inter) = (self.cfg.hidden_size, self.cfg.num_attention_heads, self.cfg.num_key_value_heads, self.cfg.head_dim, self.cfg.first_dense_intermediate_size);
        let ts = std::time::Instant::now();
        let mut x = self.embed_row(token);
        if let Some(p) = &mut self.profile {
            p.embed_ns += ts.elapsed().as_nanos();
        }
        if pos == 0 && std::env::var_os("ERGO_DEBUG_LAYERS").is_some() {
            let n = x.iter().map(|v| v * v).sum::<f32>().sqrt();
            eprintln!("DBG embed norm {n:.4} head {:?}", &x[..4]);
        }
        for layer in 0..self.cfg.num_hidden_layers {
            let sliding = (layer + 1) % self.cfg.global_attention_every_n_layers != 0;
            // Phase 1c: warm the next layer's backbone ranges on a
            // side thread while this layer computes. Advisory only —
            // touch_range reads into a bounded scratch and ignores
            // errors; the compute below reads for itself regardless.
            let pf_list = self.prefetch_list(layer);
            std::thread::scope(|s| {
                if self.prefetch && !pf_list.is_empty() {
                    s.spawn(|| {
                        let mut scratch = vec![0u8; 8 * 1024 * 1024];
                        for (loc, len) in &pf_list {
                            touch_range(loc, *len, &mut scratch);
                        }
                    });
                }
            // --- attention block ---
            let residual = x.clone();
            let ts = std::time::Instant::now();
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
                let mut proj = vec![0f32; (nq + 2 * nkv) * hd_dim];
                matvec_bf16(&locs.wqkv, (nq + 2 * nkv) * hd_dim, h_dim, &h, &mut proj, self.threads);
                let mut q = proj[..nq * hd_dim].to_vec();
                let mut k = proj[nq * hd_dim..(nq + nkv) * hd_dim].to_vec();
                let v = proj[(nq + nkv) * hd_dim..].to_vec();
                for hd in 0..nq {
                    let n = rms_norm(&q[hd * hd_dim..(hd + 1) * hd_dim], &qn, eps);
                    q[hd * hd_dim..(hd + 1) * hd_dim].copy_from_slice(&n);
                }
                for hd in 0..nkv {
                    let n = rms_norm(&k[hd * hd_dim..(hd + 1) * hd_dim], &kn, eps);
                    k[hd * hd_dim..(hd + 1) * hd_dim].copy_from_slice(&n);
                }
                if sliding {
                    apply_rope(&mut q, nq, pos, self.cfg.rope_theta, hd_dim);
                    apply_rope(&mut k, nkv, pos, self.cfg.rope_theta, hd_dim);
                }
                (q, k, v)
            };
            if let Some(p) = &mut self.profile {
                p.attn_proj_ns += ts.elapsed().as_nanos();
            }
            self.kv_push(layer, new_k, new_v, sliding);
            let ts = std::time::Instant::now();
            let attn_vec = self.attend(layer, &q_all, sliding);
            if let Some(p) = &mut self.profile {
                p.attn_scores_ns += ts.elapsed().as_nanos();
            }
            let ts = std::time::Instant::now();
            let ao = {
                let locs = self.locs(layer);
                let mut out = vec![0f32; h_dim];
                matvec_bf16(&locs.wo, h_dim, nq * hd_dim, &attn_vec, &mut out, self.threads);
                out
            };
            if let Some(p) = &mut self.profile {
                p.attn_wo_ns += ts.elapsed().as_nanos();
            }
            let small = self.small(layer);
            let h2 = rms_norm(&ao, &small.post_attn_norm, eps);
            x = residual_gate(&h2, &residual, &small.attn_gate);
            // --- feed-forward block ---
            let residual = x.clone();
            let h = rms_norm(&x, &small.ffn_norm, eps);
            let ts = std::time::Instant::now();
            let ff = if layer < self.cfg.num_dense_blocks {
                let locs = self.locs(layer);
                let mut mid = vec![0f32; dense_inter];
                matvec_bf16(
                    locs.dense_up.as_ref().unwrap(),
                    dense_inter,
                    h_dim,
                    &h,
                    &mut mid,
                    self.threads,
                );
                for v in mid.iter_mut() {
                    *v = relu2(*v);
                }
                let mut out = vec![0f32; h_dim];
                matvec_bf16(
                    locs.dense_down.as_ref().unwrap(),
                    h_dim,
                    dense_inter,
                    &mid,
                    &mut out,
                    self.threads,
                );
                out
            } else {
                self.moe(layer, &h)
            };
            if layer < self.cfg.num_dense_blocks {
                if let Some(p) = &mut self.profile {
                    p.dense_ns += ts.elapsed().as_nanos();
                }
            }
            let small = self.small(layer);
            let h2 = rms_norm(&ff, &small.post_ffn_norm, eps);
            x = residual_gate(&h2, &residual, &small.ffn_gate);
            if pos == 0 && std::env::var_os("ERGO_DEBUG_LAYERS").is_some() {
                let n = x.iter().map(|v| v * v).sum::<f32>().sqrt();
                eprintln!("DBG L{layer} norm {n:.4} head {:?}", &x[..4]);
            }
            }); // prefetch scope
        }
        let ts = std::time::Instant::now();
        let logits = self.head_logits(&x);
        if let Some(p) = &mut self.profile {
            p.head_ns += ts.elapsed().as_nanos();
            p.total_ns += t_step.elapsed().as_nanos();
            p.steps += 1;
        }
        self.position += 1;
        logits
    }

    fn moe(&mut self, layer: usize, h: &[f32]) -> Vec<f32> {
        let eps = self.cfg.rms_norm_eps as f32;
        let (h_dim, shared_inter, inter) = (self.cfg.hidden_size, self.cfg.shared_intermediate_size, self.cfg.moe_intermediate_size);
        let ts = std::time::Instant::now();
        let (indices, weights) = {
            let cfg = self.cfg.clone();
            let small = self.small(layer);
            route(small, h, &cfg)
        };
        if let Some(t) = &mut self.route_trace {
            t.record(layer, &indices);
        }
        if let Some(p) = &mut self.profile {
            p.moe_router_ns += ts.elapsed().as_nanos();
        }
        // GPU-resident experts (M3) compute first, sequentially
        // on the lane; every other expert flows through the CPU
        // load+compute below exactly as before. ys stays in
        // topk order either way, so the norm + weighted sum is
        // untouched. A GPU failure retires the lane and the
        // expert falls back to the CPU path for this call.
        let mut ys: Vec<Option<Vec<f32>>> = vec![None; indices.len()];
        #[cfg(feature = "gpu")]
        {
            let resident: Vec<usize> = (0..indices.len())
                .filter(|&j| {
                    self.gpu
                        .as_ref()
                        .map(|g| g.expert_resident(layer, indices[j]))
                        .unwrap_or(false)
                })
                .collect();
            for j in resident {
                let e = indices[j];
                match self.gpu.as_mut().unwrap().expert_compute(layer, e, h) {
                    Ok(y) => ys[j] = Some(y),
                    Err(err) => {
                        eprintln!(
                            "gpu lane: expert compute failed ({err}) — lane retired, CPU path stands"
                        );
                        self.gpu = None;
                        break;
                    }
                }
            }
        }
        // Two-shelf fetch (the King's design, 2026-12-21), made
        // real: the selected experts' bytes are LOADED in parallel
        // waves — staged experts streaming off the tier drive,
        // vault-resident experts off the vault drive, at once —
        // instead of one expert at a time down a single stream
        // (the serial load was the MoE block's hidden wall; the
        // earlier advisory touch pass only warmed pages for that
        // serial load and is subsumed by loading in parallel).
        let cpu_js: Vec<usize> = (0..indices.len()).filter(|&j| ys[j].is_none()).collect();
        let resolved: Vec<(Loc, Loc, Loc, Loc, bool)> = cpu_js
            .iter()
            .map(|&j| self.expert_locs(layer, indices[j]))
            .collect();
        let mut out = vec![0f32; h_dim];
        let ts = std::time::Instant::now();
        let want: Vec<(usize, (Loc, Loc, Loc, Loc))> = cpu_js
            .iter()
            .zip(resolved.iter())
            .map(|(&j, r)| (indices[j], (r.0.clone(), r.1.clone(), r.2.clone(), r.3.clone())))
            .collect();
        let bytes_map = self.load_experts_parallel(layer, &want);
        // Compute the experts in parallel (one thread each;
        // expert_compute splits output rows, so its result is
        // thread-count invariant); the weighted sum below stays in
        // topk order — bit-identical to the serial path.
        let computed: Vec<Vec<f32>> = std::thread::scope(|s| {
            let handles: Vec<_> = cpu_js
                .iter()
                .map(|&j| {
                    let b = bytes_map[&indices[j]].clone();
                    s.spawn(move || expert_compute(&b, h, h_dim, inter, 1))
                })
                .collect();
            handles
                .into_iter()
                .map(|hd| hd.join().expect("expert compute thread"))
                .collect()
        });
        for (y, &j) in computed.into_iter().zip(cpu_js.iter()) {
            ys[j] = Some(y);
        }
        let ys: Vec<Vec<f32>> = ys
            .into_iter()
            .map(|y| y.expect("every routed expert computed"))
            .collect();
        for (j, &e) in indices.iter().enumerate() {
            let small = self.small(layer);
            let enorm = small.expert_norm.as_ref().unwrap();
            let yn = rms_norm(&ys[j], &enorm[e * h_dim..(e + 1) * h_dim], eps);
            for r in 0..h_dim {
                out[r] += weights[j] * yn[r];
            }
        }
        if let Some(p) = &mut self.profile {
            p.moe_routed_ns += ts.elapsed().as_nanos();
        }
        let ts = std::time::Instant::now();
        // Shared expert. The checkpoint stores both shared matrices
        // TRANSPOSED — [in, out], like the routed experts and the
        // gate kernel (Gate 3, 2026-12-21: the FLIP_SHARED France
        // probe crowned "▁Paris" top-1, logit 41.428, only with this
        // reading; the [out, in] reading produced newline tokens).
        // So the math is mid = relu2(h @ W_up_stored), then
        // out = mid @ W_down_stored, normed after, as the probe does.
        let (mut smid, mut sy) = (vec![0f32; shared_inter], vec![0f32; h_dim]);
        {
            // Cloned locs: shared_matvec_t may need &mut self
            // (the GPU lane), which the borrowed locs would block.
            let (up_loc, down_loc) = {
                let locs = self.locs(layer);
                (
                    locs.shared_up.clone().expect("shared up loc"),
                    locs.shared_down.clone().expect("shared down loc"),
                )
            };
            self.shared_matvec_t(layer, true, &up_loc, h_dim, shared_inter, h, &mut smid);
            for v in smid.iter_mut() {
                *v = relu2(*v);
            }
            self.shared_matvec_t(layer, false, &down_loc, shared_inter, h_dim, &smid, &mut sy);
        }
        let small = self.small(layer);
        let syn = rms_norm(&sy, small.shared_norm.as_ref().unwrap(), eps);
        for r in 0..h_dim {
            out[r] += syn[r];
        }
        if let Some(p) = &mut self.profile {
            p.moe_shared_ns += ts.elapsed().as_nanos();
        }
        out
    }
}

/// How much of a chunk's head output to compute.
#[derive(Clone, Copy, PartialEq)]
enum HeadMode {
    /// Skip the head entirely (intermediate prefill chunks).
    None,
    /// Logits for the last position only.
    Last,
    /// Logits for every position (speculative verification).
    All,
}

/// Positions per prefill chunk — bounds every batched buffer
/// (largest transient: an All-mode head output, vocab × chunk × 4 B
/// ≈ 33 MB at the published vocab).
pub const PREFILL_CHUNK: usize = 32;

impl Forward {
    /// Ingest many tokens at once; returns the logits after the
    /// last token — the distribution step() would return after
    /// stepping them one by one (proven by the synthetic-checkpoint
    /// equivalence test). The win: backbone matrices are read ONCE
    /// per chunk and applied to every position, and each routed
    /// expert is read once per chunk for all positions routing to
    /// it, instead of once per token.
    pub fn prefill(&mut self, tokens: &[u32]) -> Vec<f32> {
        let mut last = Vec::new();
        let n_chunks = tokens.len().div_ceil(PREFILL_CHUNK).max(1);
        let prof = std::env::var_os("ERGO_PROFILE").is_some();
        for (ci, chunk) in tokens.chunks(PREFILL_CHUNK).enumerate() {
            let mode = if ci + 1 == n_chunks {
                HeadMode::Last
            } else {
                HeadMode::None
            };
            let t = std::time::Instant::now();
            let mut outs = self.chunk_forward(chunk, mode);
            if prof {
                eprintln!(
                    "PROFILE prefill chunk {ci}: {} tokens in {:.1}s ({:.1} ms/token)",
                    chunk.len(),
                    t.elapsed().as_secs_f64(),
                    t.elapsed().as_secs_f64() * 1e3 / chunk.len() as f64
                );
            }
            if let Some(l) = outs.pop() {
                last = l;
            }
        }
        last
    }

    /// One batched chunk through all layers. Positions attend
    /// causally (each position is pushed, then attends, in order —
    /// the cache evolves exactly as sequential stepping evolves
    /// it), and every matmul accumulates in the same order the
    /// per-token kernels use, so results match step() to f32
    /// tolerance (the MoE weighted sum runs in each position's own
    /// topk order, as in moe()).
    fn chunk_forward(&mut self, tokens: &[u32], head: HeadMode) -> Vec<Vec<f32>> {
        let n = tokens.len();
        if n == 0 {
            return Vec::new();
        }
        let (h_dim, nq, nkv, hd_dim) = (
            self.cfg.hidden_size,
            self.cfg.num_attention_heads,
            self.cfg.num_key_value_heads,
            self.cfg.head_dim,
        );
        let eps = self.cfg.rms_norm_eps as f32;
        let base = self.position;
        let mut xs: Vec<Vec<f32>> = tokens.iter().map(|&t| self.embed_row(t)).collect();
        for layer in 0..self.cfg.num_hidden_layers {
            let sliding = (layer + 1) % self.cfg.global_attention_every_n_layers != 0;
            // --- attention, batched projection ---
            let (qn, kn) = {
                let small = self.small(layer);
                (small.q_norm.clone(), small.k_norm.clone())
            };
            let hn: Vec<Vec<f32>> = {
                let small = self.small(layer);
                xs.iter()
                    .map(|x| rms_norm(x, &small.attn_norm, eps))
                    .collect()
            };
            let proj = {
                let locs = self.locs(layer);
                matmat_bf16(
                    &locs.wqkv,
                    (nq + 2 * nkv) * hd_dim,
                    h_dim,
                    &BatchMat::from_cols(&hn),
                    self.threads,
                )
            };
            let mut qs: Vec<Vec<f32>> = Vec::with_capacity(n);
            let mut ks: Vec<Vec<f32>> = Vec::with_capacity(n);
            let mut vs: Vec<Vec<f32>> = Vec::with_capacity(n);
            for p in 0..n {
                let mut q = proj.col_range(p, 0, nq * hd_dim);
                let mut k = proj.col_range(p, nq * hd_dim, (nq + nkv) * hd_dim);
                let v = proj.col_range(p, (nq + nkv) * hd_dim, (nq + 2 * nkv) * hd_dim);
                for hd in 0..nq {
                    let nn = rms_norm(&q[hd * hd_dim..(hd + 1) * hd_dim], &qn, eps);
                    q[hd * hd_dim..(hd + 1) * hd_dim].copy_from_slice(&nn);
                }
                for hd in 0..nkv {
                    let nn = rms_norm(&k[hd * hd_dim..(hd + 1) * hd_dim], &kn, eps);
                    k[hd * hd_dim..(hd + 1) * hd_dim].copy_from_slice(&nn);
                }
                if sliding {
                    apply_rope(&mut q, nq, base + p, self.cfg.rope_theta, hd_dim);
                    apply_rope(&mut k, nkv, base + p, self.cfg.rope_theta, hd_dim);
                }
                qs.push(q);
                ks.push(k);
                vs.push(v);
            }
            // Push + attend per position, in order.
            let mut attn_out: Vec<Vec<f32>> = Vec::with_capacity(n);
            for p in 0..n {
                self.kv_push(layer, ks[p].clone(), vs[p].clone(), sliding);
                attn_out.push(self.attend(layer, &qs[p], sliding));
            }
            let ao = {
                let locs = self.locs(layer);
                matmat_bf16(
                    &locs.wo,
                    h_dim,
                    nq * hd_dim,
                    &BatchMat::from_cols(&attn_out),
                    self.threads,
                )
            };
            {
                let small = self.small(layer);
                for p in 0..n {
                    let col = ao.col(p);
                    let h2 = rms_norm(&col, &small.post_attn_norm, eps);
                    xs[p] = residual_gate(&h2, &xs[p], &small.attn_gate);
                }
            }
            // --- feed-forward ---
            let hn: Vec<Vec<f32>> = {
                let small = self.small(layer);
                xs.iter().map(|x| rms_norm(x, &small.ffn_norm, eps)).collect()
            };
            let ff = if layer < self.cfg.num_dense_blocks {
                let locs = self.locs(layer);
                let dense_inter = self.cfg.first_dense_intermediate_size;
                let mut mid = matmat_bf16(
                    locs.dense_up.as_ref().unwrap(),
                    dense_inter,
                    h_dim,
                    &BatchMat::from_cols(&hn),
                    self.threads,
                );
                for v in mid.data.iter_mut() {
                    *v = relu2(*v);
                }
                let out = matmat_bf16(
                    locs.dense_down.as_ref().unwrap(),
                    h_dim,
                    dense_inter,
                    &mid,
                    self.threads,
                );
                (0..n).map(|p| out.col(p)).collect::<Vec<_>>()
            } else {
                self.moe_chunk(layer, &hn)
            };
            {
                let small = self.small(layer);
                for p in 0..n {
                    let h2 = rms_norm(&ff[p], &small.post_ffn_norm, eps);
                    xs[p] = residual_gate(&h2, &xs[p], &small.ffn_gate);
                }
            }
        }
        self.position += n;
        match head {
            HeadMode::None => Vec::new(),
            HeadMode::Last => vec![self.head_logits(&xs[n - 1].clone())],
            HeadMode::All => {
                if self.final_norm.is_none() {
                    self.final_norm =
                        Some(self.store.f32_vec("norm.weight").expect("final norm"));
                }
                let normed: Vec<Vec<f32>> = {
                    let w = self.final_norm.as_ref().unwrap();
                    xs.iter().map(|x| rms_norm(x, w, eps)).collect()
                };
                if self.output.is_none() {
                    self.output = Some(self.store.locate("output.weight").expect("output"));
                }
                self.ensure_head_pin();
                let out = if let Some(bytes) = &self.head_pinned {
                    matmat_bf16_mem(
                        bytes,
                        self.cfg.vocab_size,
                        h_dim,
                        &BatchMat::from_cols(&normed),
                        self.threads,
                    )
                } else {
                    let loc = self.output.as_ref().unwrap().clone();
                    matmat_bf16(
                        &loc,
                        self.cfg.vocab_size,
                        h_dim,
                        &BatchMat::from_cols(&normed),
                        self.threads,
                    )
                };
                (0..n).map(|p| out.col(p)).collect()
            }
        }
    }

    /// The MoE block for a batch of positions: route every position
    /// first, group positions by expert so each needed expert is
    /// loaded ONCE for the whole chunk, then sum each position's
    /// contributions in its own topk order (bit-matching moe()).
    fn moe_chunk(&mut self, layer: usize, hs: &[Vec<f32>]) -> Vec<Vec<f32>> {
        let n = hs.len();
        let (h_dim, inter) = (self.cfg.hidden_size, self.cfg.moe_intermediate_size);
        let eps = self.cfg.rms_norm_eps as f32;
        let cfg = self.cfg.clone();
        let routes: Vec<(Vec<usize>, Vec<f32>)> = {
            let small = self.small(layer);
            hs.iter().map(|h| route(small, h, &cfg)).collect()
        };
        if let Some(t) = &mut self.route_trace {
            for (idx, _) in &routes {
                t.record(layer, idx);
            }
        }
        let mut groups: HashMap<usize, Vec<usize>> = HashMap::new();
        for (p, (idx, _)) in routes.iter().enumerate() {
            for &e in idx {
                groups.entry(e).or_default().push(p);
            }
        }
        // Load the distinct experts in parallel waves (two-shelf:
        // each load reads from whichever shelf holds the expert),
        // then compute in parallel across experts. The earlier
        // advisory touch pass is subsumed — loading IS the fetch.
        let mut expert_list: Vec<usize> = groups.keys().copied().collect();
        expert_list.sort_unstable();
        let want: Vec<(usize, (Loc, Loc, Loc, Loc))> = expert_list
            .iter()
            .map(|&e| {
                let r = self.expert_locs(layer, e);
                (e, (r.0, r.1, r.2, r.3))
            })
            .collect();
        let bytes_map = self.load_experts_parallel(layer, &want);
        // Compute per expert; stash the normed outputs so each
        // position's weighted sum runs in its own topk order.
        let mut normed: HashMap<(usize, usize), Vec<f32>> = HashMap::new();
        let width = self.threads.max(1);
        for wave in expert_list.chunks(width) {
            let computed: Vec<(usize, Vec<(usize, Vec<f32>)>)> = std::thread::scope(|s| {
                let handles: Vec<_> = wave
                    .iter()
                    .map(|&e| {
                        let b = bytes_map[&e].clone();
                        let pos: Vec<usize> = groups[&e].clone();
                        let hsb: Vec<Vec<f32>> =
                            pos.iter().map(|&p| hs[p].clone()).collect();
                        s.spawn(move || {
                            let ys: Vec<Vec<f32>> = hsb
                                .iter()
                                .map(|h| expert_compute(&b, h, h_dim, inter, 1))
                                .collect();
                            (e, pos.into_iter().zip(ys).collect::<Vec<_>>())
                        })
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|hd| hd.join().expect("chunk expert thread"))
                    .collect()
            });
            for (e, pys) in computed {
                let small = self.small(layer);
                let enorm = small.expert_norm.as_ref().unwrap();
                for (p, y) in pys {
                    let yn = rms_norm(&y, &enorm[e * h_dim..(e + 1) * h_dim], eps);
                    normed.insert((p, e), yn);
                }
            }
        }
        let mut out: Vec<Vec<f32>> = (0..n).map(|_| vec![0f32; h_dim]).collect();
        for p in 0..n {
            let (idx, wts) = &routes[p];
            for (j, &e) in idx.iter().enumerate() {
                let yn = &normed[&(p, e)];
                for r in 0..h_dim {
                    out[p][r] += wts[j] * yn[r];
                }
            }
        }
        // Shared expert, batched through the transposed kernels.
        {
            let locs = self.locs(layer);
            let shared_inter = self.cfg.shared_intermediate_size;
            let mut mid = matmat_bf16_t(
                locs.shared_up.as_ref().unwrap(),
                h_dim,
                shared_inter,
                &BatchMat::from_cols(hs),
                self.threads,
            );
            for v in mid.data.iter_mut() {
                *v = relu2(*v);
            }
            let sy = matmat_bf16_t(
                locs.shared_down.as_ref().unwrap(),
                shared_inter,
                h_dim,
                &mid,
                self.threads,
            );
            let small = self.small(layer);
            for p in 0..n {
                let col = sy.col(p);
                let syn = rms_norm(&col, small.shared_norm.as_ref().unwrap(), eps);
                for r in 0..h_dim {
                    out[p][r] += syn[r];
                }
            }
        }
        out
    }
}

/// Index of the largest logit (greedy choice; first max wins).
fn argmax(v: &[f32]) -> usize {
    let mut best = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &x) in v.iter().enumerate() {
        if x > best_v {
            best_v = x;
            best = i;
        }
    }
    best
}

/// Speculative-decoding state (Phase 3). The checkpoint carries
/// no DSpark draft head (verified: 1,275 tensors, backbone only),
/// so drafts come from n-gram / prompt-lookup over the token
/// history — free, and exact for the repetitive text (code,
/// markup, boilerplate) that dominates long generations.
/// Verification is greedy-exact: accepted tokens are precisely the
/// tokens sequential greedy decoding would have produced.
pub struct SpecState {
    history: Vec<u32>,
    logits: Vec<f32>,
    /// Rounds run / tokens drafted / tokens accepted (draft only).
    pub rounds: u64,
    pub drafted: u64,
    pub accepted: u64,
}

/// Longest n-gram draft length per round (plus the known token).
pub const SPEC_MAX_DRAFT: usize = 8;

/// Draft continuation cap per round (tokens beyond the known
/// one): ERGO_SPEC_K, clamped to 1..=SPEC_MAX_DRAFT-1, default
/// SPEC_MAX_DRAFT-1 (the Phase 3 behaviour). The fetch
/// programme's step 5 measures the short-draft economics the
/// research predicts: at K=4–6 the verification pass amortises
/// the dense set without the expert-union blowup that killed
/// long drafts.
fn spec_draft_cap() -> usize {
    static CAP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| {
        std::env::var("ERGO_SPEC_K")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .map(|k| k.clamp(1, SPEC_MAX_DRAFT - 1))
            .unwrap_or(SPEC_MAX_DRAFT - 1)
    })
}

impl Forward {
    pub fn spec_begin(&mut self, history: Vec<u32>, logits: Vec<f32>) -> SpecState {
        SpecState {
            history,
            logits,
            rounds: 0,
            drafted: 0,
            accepted: 0,
        }
    }

    pub fn spec_logits<'a>(&self, st: &'a SpecState) -> &'a [f32] {
        &st.logits
    }

    /// The tokens actually fed to the model under this state
    /// (prompt + fed generation) — the serve layer's bookkeeping
    /// for prefix reuse.
    pub fn spec_history(&self, st: &SpecState) -> Vec<u32> {
        st.history.clone()
    }

    /// Draft continuation for `first` (the token greedy decoding
    /// would emit next) from the history's most recent earlier
    /// occurrence of its longest matching suffix n-gram.
    fn draft(&self, history: &[u32], first: u32) -> Vec<u32> {
        let mut seq: Vec<u32> = history.to_vec();
        seq.push(first);
        for n in (1..=4usize).rev() {
            if seq.len() <= n {
                continue;
            }
            let pat = &seq[seq.len() - n..];
            // Most recent earlier occurrence of pat.
            let mut found: Option<usize> = None;
            let mut i = seq.len() - n;
            while i > 0 {
                i -= 1;
                if &seq[i..i + n] == pat {
                    found = Some(i + n);
                    break;
                }
            }
            if let Some(start) = found {
                let cont: Vec<u32> = seq[start..]
                    .iter()
                    .copied()
                    .take(spec_draft_cap())
                    .collect();
                if !cont.is_empty() {
                    let mut d = vec![first];
                    d.extend_from_slice(&cont);
                    return d;
                }
            }
        }
        vec![first]
    }

    /// One speculative round. Feeds the pending token (argmax of
    /// the current distribution) plus a drafted continuation,
    /// verifies them in ONE batched pass, and rolls the KV state
    /// back to the verified prefix. Returns the tokens fed this
    /// round — exactly the tokens sequential greedy decoding would
    /// have emitted and fed — at least one, up to SPEC_MAX_DRAFT.
    /// The following token stays pending in the state (see
    /// spec_logits) and is fed by the next round. Falls back to a
    /// plain step when the history offers no draft.
    pub fn spec_round(&mut self, st: &mut SpecState) -> Vec<u32> {
        let first = argmax(&st.logits) as u32;
        let drafts = self.draft(&st.history, first);
        st.rounds += 1;
        if drafts.len() < 2 {
            let logits = self.step(drafts[0]);
            st.history.push(drafts[0]);
            st.logits = logits;
            return vec![drafts[0]];
        }
        st.drafted += (drafts.len() - 1) as u64;
        let pos0 = self.position;
        let lens0: Vec<usize> = self.caches.iter().map(|c| c.k.len()).collect();
        self.hold_trims = true;
        let outs = self.chunk_forward(&drafts, HeadMode::All);
        self.hold_trims = false;
        // Greedy verification: outs[i] is the distribution after
        // drafts[i]; drafts[i+1] stands iff it is outs[i]'s argmax.
        let mut matched = 0usize;
        while matched < drafts.len() - 1 && argmax(&outs[matched]) as u32 == drafts[matched + 1] {
            matched += 1;
        }
        // outs[matched]'s argmax is the pending token — it stays
        // in st.logits (below) and becomes the next round's first
        // token. Return only the tokens this round FED
        // (drafts[0..=matched]); returning the pending token here
        // as well would emit it twice (once now, once when fed).
        let accepted: Vec<u32> = drafts[..=matched].to_vec();
        st.accepted += matched as u64;
        // Roll the KV state back to the accepted prefix: the chunk
        // appended drafts.len() entries per layer; keep the first
        // matched + 1 (the correction token's own KV is computed by
        // the next round/step, as sequential decoding would).
        for (layer, cache) in self.caches.iter_mut().enumerate() {
            let keep = lens0[layer] + matched + 1;
            cache.k.truncate(keep);
            cache.v.truncate(keep);
        }
        self.position = pos0 + matched + 1;
        // History tracks FED tokens only (position-aligned): the
        // correction token is emitted but not yet fed — it rides in
        // st.logits and is fed as the next round's first token.
        st.history.extend_from_slice(&drafts[..=matched]);
        st.logits = outs[matched].clone();
        accepted
    }
}

fn apply_rope(x: &mut [f32], heads: usize, pos: usize, theta: f64, hd_dim: usize) {
    for hd in 0..heads {
        let head = &mut x[hd * hd_dim..(hd + 1) * hd_dim];
        let orig = head.to_vec();
        for j in 0..hd_dim / 2 {
            let angle = pos as f64 * theta.powf(-((2 * j) as f64) / hd_dim as f64);
            let (s, c) = angle.sin_cos();
            let (s, c) = (s as f32, c as f32);
            head[2 * j] = orig[2 * j] * c - orig[2 * j + 1] * s;
            head[2 * j + 1] = orig[2 * j + 1] * c + orig[2 * j] * s;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fake_bytes(n: usize) -> ExpertBytes {
        ExpertBytes {
            up: vec![0u8; n],
            up_scale: Vec::new(),
            down: Vec::new(),
            down_scale: Vec::new(),
        }
    }

    #[test]
    fn cache_hit_after_miss_and_stats() {
        let mut c = ExpertCache::new(1024);
        let loads = std::cell::Cell::new(0);
        let load = || {
            loads.set(loads.get() + 1);
            fake_bytes(100)
        };
        let _ = c.get(1, 7, &load);
        let _ = c.get(1, 7, &load);
        let _ = c.get(1, 8, &load);
        assert_eq!(loads.get(), 2, "second fetch of expert 7 must be a hit");
        let s = c.stats();
        assert_eq!(s.hits, 1);
        assert_eq!(s.misses, 2);
        assert_eq!(s.resident_bytes, 200);
    }

    #[test]
    fn cache_evicts_the_coldest_not_the_hottest() {
        let mut c = ExpertCache::new(100);
        let _ = c.get(0, 1, || fake_bytes(40)); // A: heat 1
        let _ = c.get(0, 2, || fake_bytes(40)); // B: heat 1
        let _ = c.get(0, 1, || fake_bytes(40)); // A hit: heat 2
        let _ = c.get(0, 3, || fake_bytes(40)); // C: forces one eviction — B is coldest
        let s = c.stats();
        assert_eq!(s.evictions, 1);
        assert!(s.resident_bytes <= 100);
        let hits = c.stats().hits;
        let _ = c.get(0, 1, || fake_bytes(40)); // A survived -> hit
        assert_eq!(c.stats().hits, hits + 1);
        let _ = c.get(0, 2, || fake_bytes(40)); // B was evicted -> miss
        assert_eq!(c.stats().hits, hits + 1);
    }

    #[test]
    fn session_protection_holds_the_set_under_pressure() {
        // Wave-2 step 4: a protected expert survives eviction
        // pressure that removes unprotected entries; when every
        // entry is protected the ceiling still holds (protection
        // is a preference, not a pin).
        let mut c = ExpertCache::new(120);
        c.set_protected(std::collections::HashSet::from([(0, 2)]));
        let _ = c.get(0, 1, || fake_bytes(40));
        let _ = c.get(0, 2, || fake_bytes(40)); // protected
        let _ = c.get(0, 3, || fake_bytes(40)); // cache full at 120
        let _ = c.get(0, 4, || fake_bytes(40)); // forces one eviction
        let hits = c.stats().hits;
        let _ = c.get(0, 2, || fake_bytes(40));
        assert_eq!(c.stats().hits, hits + 1, "protected expert was evicted");
        let mut c2 = ExpertCache::new(80);
        c2.set_protected(std::collections::HashSet::from([(0, 1), (0, 2), (0, 3)]));
        for e in 1..=3usize {
            let _ = c2.get(0, e, || fake_bytes(40));
            assert!(c2.stats().resident_bytes <= 80, "ceiling broke");
        }
    }

    #[test]
    fn cache_ceiling_holds_and_oversized_is_served_uncached() {
        let mut c = ExpertCache::new(64);
        for e in 0..50usize {
            let _ = c.get(3, e, || fake_bytes(16));
            assert!(c.stats().resident_bytes <= 64, "ceiling broke");
        }
        let mut big = ExpertCache::new(10);
        let _ = big.get(0, 0, || fake_bytes(40)); // larger than budget
        assert_eq!(big.stats().resident_bytes, 0);
        let _ = big.get(0, 0, || fake_bytes(40)); // still a miss
        assert_eq!(big.stats().misses, 2);
        let mut off = ExpertCache::new(0);
        let _ = off.get(0, 0, || fake_bytes(8));
        assert_eq!(off.stats().resident_bytes, 0);
    }

    #[test]
    fn strides_match_tier_constants_at_published_dims() {
        // The vault path derives strides from the config; the tier
        // file layout uses tier.rs's constants. They must agree at
        // the published dims (H 8192, intermediate 4096).
        let h = 8192u64;
        let i = 4096u64;
        assert_eq!(i * h / 2, crate::tier::UP_BYTES);
        assert_eq!(i * h / 32, crate::tier::UP_SCALE_BYTES);
        assert_eq!(h * i / 2, crate::tier::DOWN_BYTES);
        assert_eq!(h * i / 32, crate::tier::DOWN_SCALE_BYTES);
    }

    // ---- Synthetic checkpoint: batched vs sequential equivalence ----

    const SYNTH_CONFIG: &str = r#"{
        "architectures": ["ErgoForCausalLM"], "model_type": "ergo", "model_flavor": "synthetic",
        "hidden_size": 64, "num_hidden_layers": 3, "vocab_size": 96,
        "max_position_embeddings": 4096, "tie_word_embeddings": false,
        "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
        "local_attention_window": 6, "global_attention_every_n_layers": 2,
        "global_attention_scale": null, "rope_theta": 10000.0,
        "num_dense_blocks": 1, "first_dense_intermediate_size": 128, "intermediate_size": 32,
        "num_experts": 8, "num_experts_per_tok": 2, "moe_intermediate_size": 32,
        "shared_intermediate_size": 48, "moe_latent_size": 0,
        "moe_routing_method": "sigmoid_topk", "moe_load_balance_strategy": "deepseek",
        "moe_routed_scaling_factor": 2.8284271247461903, "moe_expert_output_rms_norm": true,
        "rms_norm_eps": 1e-6, "quantization_config": {"quant_method": "mxfp4"},
        "bos_token_id": 2, "eos_token_id": 1, "pad_token_id": 0
    }"#;

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            self.0 = x;
            x.wrapping_mul(0x2545F4914F6CDD1D)
        }
        fn f32r(&mut self, lo: f32, hi: f32) -> f32 {
            let u = (self.next() >> 40) as f32 / (1u64 << 24) as f32;
            lo + u * (hi - lo)
        }
        fn bf16(&mut self, n: usize, lo: f32, hi: f32) -> Vec<u8> {
            let mut v = Vec::with_capacity(n * 2);
            for _ in 0..n {
                v.extend_from_slice(&((self.f32r(lo, hi).to_bits() >> 16) as u16).to_le_bytes());
            }
            v
        }
        fn f32s(&mut self, n: usize, lo: f32, hi: f32) -> Vec<u8> {
            let mut v = Vec::with_capacity(n * 4);
            for _ in 0..n {
                v.extend_from_slice(&self.f32r(lo, hi).to_le_bytes());
            }
            v
        }
        fn u8s(&mut self, n: usize) -> Vec<u8> {
            (0..n).map(|_| (self.next() >> 56) as u8).collect()
        }
        fn scales(&mut self, n: usize) -> Vec<u8> {
            // E8M0 exponents near 1.0 (0xFF would be NaN).
            (0..n).map(|_| 124 + (self.next() % 7) as u8).collect()
        }
    }

    /// Write a tiny but complete Ergo checkpoint (1 dense + 2 MoE
    /// layers, sliding window 6, global every 2nd layer) into a temp
    /// dir and return its path. `tag` keeps parallel tests' dirs
    /// apart (same process id, several test threads).
    fn build_synthetic_checkpoint(tag: &str) -> std::path::PathBuf {
        let (h, nq, nkv, d) = (64usize, 4usize, 2usize, 16usize);
        let (layers, vocab, experts, inter, shared, dense_inter) =
            (3usize, 96usize, 8usize, 32usize, 48usize, 128usize);
        let mut rng = Rng(0x9E3779B97F4A7C15);
        let mut tensors: Vec<(String, &str, Vec<usize>, Vec<u8>)> = Vec::new();
        let mut add = |tensors: &mut Vec<(String, &str, Vec<usize>, Vec<u8>)>,
                       name: String,
                       dtype: &'static str,
                       shape: Vec<usize>,
                       bytes: Vec<u8>| {
            tensors.push((name, dtype, shape, bytes));
        };
        add(&mut tensors, "tok_embeddings.weight".into(), "F32", vec![vocab, h], rng.f32s(vocab * h, -0.08, 0.08));
        add(&mut tensors, "norm.weight".into(), "F32", vec![h], rng.f32s(h, 0.9, 1.1));
        add(&mut tensors, "output.weight".into(), "BF16", vec![vocab, h], rng.bf16(vocab * h, -0.08, 0.08));
        for layer in 0..layers {
            let p = |s: &str| format!("layers.{layer}.{s}");
            let qkv_rows = (nq + 2 * nkv) * d;
            add(&mut tensors, p("attention.wqkv.weight"), "BF16", vec![qkv_rows, h], rng.bf16(qkv_rows * h, -0.08, 0.08));
            add(&mut tensors, p("attention.wo.weight"), "BF16", vec![h, nq * d], rng.bf16(h * nq * d, -0.08, 0.08));
            add(&mut tensors, p("attention.q_norm.weight"), "F32", vec![d], rng.f32s(d, 0.9, 1.1));
            add(&mut tensors, p("attention.k_norm.weight"), "F32", vec![d], rng.f32s(d, 0.9, 1.1));
            add(&mut tensors, p("attention_norm.weight"), "F32", vec![h], rng.f32s(h, 0.9, 1.1));
            add(&mut tensors, p("post_attention_norm.weight"), "F32", vec![h], rng.f32s(h, 0.9, 1.1));
            add(&mut tensors, p("ffn_norm.weight"), "F32", vec![h], rng.f32s(h, 0.9, 1.1));
            add(&mut tensors, p("post_ffn_norm.weight"), "F32", vec![h], rng.f32s(h, 0.9, 1.1));
            add(&mut tensors, p("post_attention_residual.scale"), "F32", vec![h], rng.f32s(h, -0.5, 0.5));
            add(&mut tensors, p("post_ffn_residual.scale"), "F32", vec![h], rng.f32s(h, -0.5, 0.5));
            if layer == 0 {
                add(&mut tensors, p("feed_forward.up.weight"), "BF16", vec![dense_inter, h], rng.bf16(dense_inter * h, -0.08, 0.08));
                add(&mut tensors, p("feed_forward.down.weight"), "BF16", vec![h, dense_inter], rng.bf16(h * dense_inter, -0.08, 0.08));
            } else {
                add(&mut tensors, p("feed_forward.gate_kernel"), "BF16", vec![h, experts], rng.bf16(h * experts, -0.08, 0.08));
                add(&mut tensors, p("feed_forward.router_bias"), "F32", vec![experts], rng.f32s(experts, -0.1, 0.1));
                add(&mut tensors, p("feed_forward.expert_output_norm.scale"), "F32", vec![experts * h], rng.f32s(experts * h, 0.9, 1.1));
                add(&mut tensors, p("feed_forward.shared_expert_output_norm.scale"), "F32", vec![h], rng.f32s(h, 0.9, 1.1));
                add(&mut tensors, p("feed_forward.shared_up_proj"), "BF16", vec![h, shared], rng.bf16(h * shared, -0.08, 0.08));
                add(&mut tensors, p("feed_forward.shared_down_proj"), "BF16", vec![shared, h], rng.bf16(shared * h, -0.08, 0.08));
                add(&mut tensors, p("feed_forward.up_proj"), "U8", vec![experts, inter, h / 2], rng.u8s(experts * inter * h / 2));
                add(&mut tensors, p("feed_forward.up_proj_scale"), "U8", vec![experts, inter, h / 32], rng.scales(experts * inter * h / 32));
                add(&mut tensors, p("feed_forward.down_proj"), "U8", vec![experts, h, inter / 2], rng.u8s(experts * h * inter / 2));
                add(&mut tensors, p("feed_forward.down_proj_scale"), "U8", vec![experts, h, inter / 32], rng.scales(experts * h * inter / 32));
            }
        }
        // Serialize one shard + the index.
        let mut header = serde_json::Map::new();
        let mut data: Vec<u8> = Vec::new();
        for (name, dtype, shape, bytes) in &tensors {
            let begin = data.len() as u64;
            data.extend_from_slice(bytes);
            header.insert(
                name.clone(),
                serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [begin, data.len() as u64]}),
            );
        }
        let header_text = serde_json::Value::Object(header).to_string();
        let dir = std::env::temp_dir().join(format!("ergo-synth-{}-{tag}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let shard = "model-00001-of-00001.safetensors";
        let mut file_bytes = (header_text.len() as u64).to_le_bytes().to_vec();
        file_bytes.extend_from_slice(header_text.as_bytes());
        file_bytes.extend_from_slice(&data);
        std::fs::write(dir.join(shard), &file_bytes).unwrap();
        let mut weight_map = serde_json::Map::new();
        for (name, _, _, _) in &tensors {
            weight_map.insert(name.clone(), serde_json::Value::String(shard.to_string()));
        }
        let index = serde_json::json!({
            "metadata": {"total_size": data.len()},
            "weight_map": weight_map,
        });
        std::fs::write(
            dir.join("model.safetensors.index.json"),
            index.to_string(),
        )
        .unwrap();
        dir
    }

    fn argmax(v: &[f32]) -> usize {
        v.iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(i, _)| i)
            .unwrap_or(0)
    }
    fn maxdiff(a: &[f32], b: &[f32]) -> f32 {
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0f32, f32::max)
    }

    #[test]
    fn routing_trace_records_without_changing_outputs() {
        // Wave-2 step 1: the trace observes the router; it must
        // never feed it. Two identical synthetic forwards, one
        // traced — logits must be bit-identical, and the trace
        // must hold one record per MoE layer per stepped token.
        let dir = build_synthetic_checkpoint("trace");
        let cfg = ErgoConfig::from_json(SYNTH_CONFIG).expect("synthetic config parses");
        let tokens: Vec<u32> = vec![5, 11, 42, 7];
        let path =
            std::env::temp_dir().join(format!("ert-model-{}.bin", std::process::id()));
        let mut traced = Forward::new(
            cfg.clone(),
            Store::open(&dir).expect("store opens"),
            2,
        );
        traced.route_trace = Some(
            crate::routetrace::RouteTrace::open(path.to_str().unwrap(), 2, 8)
                .expect("trace opens"),
        );
        let mut plain = Forward::new(cfg, Store::open(&dir).expect("store opens"), 2);
        for &t in &tokens {
            let a = traced.step(t);
            let b = plain.step(t);
            assert_eq!(a, b, "traced forward diverged from untraced");
        }
        // 2 MoE layers (1, 2) × 4 tokens.
        assert_eq!(traced.route_trace_records(), 8);
        drop(traced);
        let bytes = std::fs::read(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(&bytes[0..4], b"ERT1");
        assert_eq!(bytes.len(), 12 + 8 * 3, "header + 8 records of 3 bytes");
        let layers: Vec<u8> = bytes[12..].iter().step_by(3).copied().collect();
        assert_eq!(layers, vec![1, 2, 1, 2, 1, 2, 1, 2]);
    }

    #[test]
    fn batched_prefill_matches_sequential_stepping() {
        let dir = build_synthetic_checkpoint("prefill");
        let cfg = ErgoConfig::from_json(SYNTH_CONFIG).expect("synthetic config parses");
        // 10 tokens against a sliding window of 6: trim/slice paths
        // and both layer kinds (dense, MoE; sliding + global) engage.
        let tokens: Vec<u32> = vec![5, 11, 42, 7, 90, 3, 60, 25, 88, 13];
        let open = |cfg: &ErgoConfig| {
            Forward::new(cfg.clone(), Store::open(&dir).expect("store opens"), 2)
        };
        // A: pure sequential stepping.
        let mut a = open(&cfg);
        let mut la = Vec::new();
        for &t in &tokens {
            la = a.step(t);
        }
        // B: one prefill call.
        let mut b = open(&cfg);
        let lb = b.prefill(&tokens);
        assert_eq!(a.position, b.position);
        assert_eq!(argmax(&la), argmax(&lb), "prefill changed the argmax");
        let d = maxdiff(&la, &lb);
        assert!(d < 1e-3, "prefill vs step max logit diff {d}");
        // C: step a prefix, then chunk_forward in small chunks.
        let mut c = open(&cfg);
        for &t in &tokens[..3] {
            c.step(t);
        }
        let rest = &tokens[3..];
        let n_chunks = rest.chunks(4).count();
        let mut lc = Vec::new();
        for (i, ch) in rest.chunks(4).enumerate() {
            let mode = if i + 1 == n_chunks {
                HeadMode::Last
            } else {
                HeadMode::None
            };
            let outs = c.chunk_forward(ch, mode);
            if let Some(l) = outs.into_iter().last() {
                lc = l;
            }
        }
        assert_eq!(argmax(&la), argmax(&lc), "mixed path changed the argmax");
        let d = maxdiff(&la, &lc);
        assert!(d < 1e-3, "mixed vs step max logit diff {d}");
        // D: the KV states must be equivalent too — one more step
        // from each must agree.
        let na = a.step(17);
        let nb = b.step(17);
        assert_eq!(argmax(&na), argmax(&nb));
        let d = maxdiff(&na, &nb);
        assert!(d < 1e-3, "post-prefill step diff {d}");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn speculative_generation_matches_sequential_greedy() {
        let dir = build_synthetic_checkpoint("spec");
        let cfg = ErgoConfig::from_json(SYNTH_CONFIG).expect("synthetic config parses");
        let prompt: Vec<u32> = vec![5, 11, 42, 7, 90, 3, 60, 25];
        let open = |cfg: &ErgoConfig| {
            Forward::new(cfg.clone(), Store::open(&dir).expect("store opens"), 2)
        };
        // Sequential greedy, 32 tokens.
        let mut a = open(&cfg);
        let mut la = a.prefill(&prompt);
        let mut seq: Vec<u32> = Vec::new();
        for _ in 0..32 {
            let t = argmax(&la) as u32;
            seq.push(t);
            la = a.step(t);
        }
        // Speculative greedy: verification must reproduce the exact
        // same token stream, however the drafts land.
        let mut b = open(&cfg);
        let lb = b.prefill(&prompt);
        let mut st = b.spec_begin(prompt.clone(), lb);
        let mut got: Vec<u32> = Vec::new();
        while got.len() < 32 {
            let acc = b.spec_round(&mut st);
            assert!(!acc.is_empty(), "a round must always yield a token");
            got.extend_from_slice(&acc);
        }
        got.truncate(32);
        assert_eq!(seq, got, "speculative stream diverged from sequential greedy");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn ngram_draft_continues_the_recent_pattern() {
        let dir = build_synthetic_checkpoint("draft");
        let cfg = ErgoConfig::from_json(SYNTH_CONFIG).expect("synthetic config parses");
        let f = Forward::new(cfg, Store::open(&dir).expect("store opens"), 1);
        // History ends mid-pattern; the earlier occurrence's
        // continuation becomes the draft.
        let history = vec![10, 20, 30, 40, 10, 20];
        assert_eq!(f.draft(&history, 30), vec![30, 40, 10, 20, 30]);
        // No earlier occurrence: draft is the known token alone.
        assert_eq!(f.draft(&[1, 2, 3], 9), vec![9]);
        std::fs::remove_dir_all(&dir).ok();
    }
}
