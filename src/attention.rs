//! One Ergo attention layer + the residual gate — the M2 spike,
//! attention half.
//!
//! Semantics transcribed from the reference implementation
//! (huggingface/transformers `modeling_ergo.py` and
//! `configuration_ergo.py`, fetched 2026-12-20):
//! - Layer kinds: `(idx + 1) % global_attention_every_n_layers == 0`
//!   is full attention (NoPE — no position embeddings at all); all
//!   other layers are sliding attention with RoPE and a window.
//! - One fused QKV projection, split (num_heads, num_kv_heads,
//!   num_kv_heads); per-head RMSNorm on Q and K (eps from config).
//! - RoPE in the interleaved pairing (the source's `rotate_half`
//!   splits even/odd elements), angles computed in float64.
//! - Grouped-query attention: each KV head serves
//!   `num_heads / num_kv_heads` query heads, scaling `head_dim^-0.5`,
//!   causal mask, and for sliding layers the window mask (a token
//!   attends to the last `window` positions including itself).
//! - The residual gate (`ErgoResidualGate`): with learned per-dimension
//!   weight w, branch gate `sigmoid(w)`, residual gate
//!   `sqrt(1 + sigmoid(w)) * exp(-softplus(w) / 2)`.
//!
//! Like the MoE spike, this runs in f64 to isolate semantics from
//! precision; the fixture must be reproduced to < 1e-9.

use crate::moe::Mat;

pub struct AttentionLayer {
    pub hidden: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub window: usize,
    pub eps: f64,
    pub rope_theta: f64,
    /// [(NQ + 2*NKV) * D, H], stored orientation [out, in].
    pub wqkv: Mat,
    /// [H, NQ * D], stored orientation [out, in].
    pub wo: Mat,
    /// [D]
    pub q_norm_weight: Vec<f64>,
    /// [D]
    pub k_norm_weight: Vec<f64>,
}

fn rms_norm_head(x: &mut [f64], weight: &[f64], eps: f64) {
    let ms = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
    let inv = 1.0 / (ms + eps).sqrt();
    for i in 0..x.len() {
        x[i] = x[i] * inv * weight[i];
    }
}

impl AttentionLayer {
    /// Full-sequence (prefill) forward. `x` is one row per token.
    /// `sliding` selects the layer kind: true = sliding attention with
    /// RoPE and the window mask; false = full attention, NoPE.
    pub fn forward_seq(&self, x: &[Vec<f64>], sliding: bool) -> Vec<Vec<f64>> {
        let t_len = x.len();
        let d = self.head_dim;
        let nq = self.num_heads;
        let nkv = self.num_kv_heads;
        let rep = nq / nkv;
        let qkv_dim = (nq + 2 * nkv) * d;

        // Project and split.
        let mut q = vec![vec![vec![0f64; d]; nq]; t_len];
        let mut k = vec![vec![vec![0f64; d]; nkv]; t_len];
        let mut v = vec![vec![vec![0f64; d]; nkv]; t_len];
        for t in 0..t_len {
            let mut proj = vec![0f64; qkv_dim];
            for o in 0..qkv_dim {
                let mut acc = 0f64;
                for i in 0..self.hidden {
                    acc += x[t][i] * self.wqkv.at(o, i);
                }
                proj[o] = acc;
            }
            for h in 0..nq {
                q[t][h].copy_from_slice(&proj[h * d..(h + 1) * d]);
                rms_norm_head(&mut q[t][h], &self.q_norm_weight, self.eps);
            }
            for h in 0..nkv {
                let off = (nq + h) * d;
                k[t][h].copy_from_slice(&proj[off..off + d]);
                rms_norm_head(&mut k[t][h], &self.k_norm_weight, self.eps);
                let voff = (nq + nkv + h) * d;
                v[t][h].copy_from_slice(&proj[voff..voff + d]);
            }
        }

        // RoPE (sliding layers only), interleaved pairing.
        if sliding {
            let inv_freq: Vec<f64> = (0..d / 2)
                .map(|j| self.rope_theta.powf(-((2 * j) as f64) / d as f64))
                .collect();
            for t in 0..t_len {
                let cos: Vec<f64> = inv_freq.iter().map(|f| (t as f64 * f).cos()).collect();
                let sin: Vec<f64> = inv_freq.iter().map(|f| (t as f64 * f).sin()).collect();
                for heads in [&mut q[t], &mut k[t]] {
                    for head in heads.iter_mut() {
                        let orig = head.clone();
                        for j in 0..d / 2 {
                            head[2 * j] = orig[2 * j] * cos[j] - orig[2 * j + 1] * sin[j];
                            head[2 * j + 1] = orig[2 * j + 1] * cos[j] + orig[2 * j] * sin[j];
                        }
                    }
                }
            }
        }

        // Attention per query head.
        let scale = (d as f64).powf(-0.5);
        let mut concat = vec![vec![0f64; nq * d]; t_len];
        for h in 0..nq {
            let kvh = h / rep;
            for t in 0..t_len {
                let mut scores = vec![f64::NEG_INFINITY; t_len];
                for kk in 0..t_len {
                    if kk > t || (sliding && t - kk >= self.window) {
                        continue;
                    }
                    let mut acc = 0f64;
                    for i in 0..d {
                        acc += q[t][h][i] * k[kk][kvh][i];
                    }
                    scores[kk] = acc * scale;
                }
                let max = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let mut sum = 0f64;
                let mut probs = vec![0f64; t_len];
                for kk in 0..t_len {
                    if scores[kk] != f64::NEG_INFINITY {
                        probs[kk] = (scores[kk] - max).exp();
                        sum += probs[kk];
                    }
                }
                for i in 0..d {
                    let mut acc = 0f64;
                    for kk in 0..t_len {
                        acc += probs[kk] / sum * v[kk][kvh][i];
                    }
                    concat[t][h * d + i] = acc;
                }
            }
        }

        // Output projection.
        let mut out = vec![vec![0f64; self.hidden]; t_len];
        for t in 0..t_len {
            for o in 0..self.hidden {
                let mut acc = 0f64;
                for i in 0..nq * d {
                    acc += concat[t][i] * self.wo.at(o, i);
                }
                out[t][o] = acc;
            }
        }
        out
    }
}

/// ErgoResidualGate: mix a branch output with the residual stream.
pub fn residual_gate(branch: &[f64], residual: &[f64], weight: &[f64]) -> Vec<f64> {
    branch
        .iter()
        .zip(residual.iter())
        .zip(weight.iter())
        .map(|((b, r), w)| {
            let bg = 1.0 / (1.0 + (-w).exp());
            let softplus = if *w > 20.0 { *w } else { (1.0 + w.exp()).ln() };
            let rg = (1.0 + bg).sqrt() * (-0.5 * softplus).exp();
            bg * b + rg * r
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde::Deserialize;

    #[derive(Deserialize)]
    struct Dims {
        hidden: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        tokens: usize,
        window: usize,
    }

    #[derive(Deserialize)]
    struct Fixture {
        dims: Dims,
        eps: f64,
        rope_theta: f64,
        x: Vec<Vec<f64>>,
        wqkv: Vec<Vec<f64>>,
        wo: Vec<Vec<f64>>,
        q_norm_weight: Vec<f64>,
        k_norm_weight: Vec<f64>,
        gate_weight: Vec<f64>,
        gate_residual: Vec<Vec<f64>>,
        output_sliding: Vec<Vec<f64>>,
        output_full: Vec<Vec<f64>>,
        gate_output: Vec<Vec<f64>>,
    }

    fn flatten(m: &[Vec<f64>]) -> Vec<f64> {
        m.iter().flat_map(|r| r.iter().copied()).collect()
    }

    fn max_diff(a: &[Vec<f64>], b: &[Vec<f64>]) -> f64 {
        a.iter()
            .zip(b.iter())
            .flat_map(|(ra, rb)| ra.iter().zip(rb.iter()).map(|(x, y)| (x - y).abs()))
            .fold(0f64, f64::max)
    }

    #[test]
    fn attention_and_gate_match_reference_fixture() {
        let text = include_str!("../tests/fixtures/attention-spike.json");
        let f: Fixture = serde_json::from_str(text).expect("fixture parses");
        let d = &f.dims;
        let layer = AttentionLayer {
            hidden: d.hidden,
            num_heads: d.num_heads,
            num_kv_heads: d.num_kv_heads,
            head_dim: d.head_dim,
            window: d.window,
            eps: f.eps,
            rope_theta: f.rope_theta,
            wqkv: Mat::new((d.num_heads + 2 * d.num_kv_heads) * d.head_dim, d.hidden, flatten(&f.wqkv)),
            wo: Mat::new(d.hidden, d.num_heads * d.head_dim, flatten(&f.wo)),
            q_norm_weight: f.q_norm_weight.clone(),
            k_norm_weight: f.k_norm_weight.clone(),
        };

        let sliding = layer.forward_seq(&f.x, true);
        assert!(
            max_diff(&sliding, &f.output_sliding) < 1e-9,
            "sliding attention differs: {}",
            max_diff(&sliding, &f.output_sliding)
        );
        let full = layer.forward_seq(&f.x, false);
        assert!(
            max_diff(&full, &f.output_full) < 1e-9,
            "full attention differs: {}",
            max_diff(&full, &f.output_full)
        );

        let gated: Vec<Vec<f64>> = sliding
            .iter()
            .zip(f.gate_residual.iter())
            .map(|(b, r)| residual_gate(b, r, &f.gate_weight))
            .collect();
        assert!(
            max_diff(&gated, &f.gate_output) < 1e-9,
            "residual gate differs: {}",
            max_diff(&gated, &f.gate_output)
        );
    }
}
