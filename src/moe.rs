//! One Ergo MoE layer — the M2 spike.
//!
//! Semantics transcribed from the reference implementation
//! (huggingface/transformers `modeling_ergo.py`, fetched 2026-12-20):
//! sigmoid router with correction bias (selection on biased scores,
//! weights from unbiased scores, normalized, times the routed scaling
//! factor), non-gated ReLU² experts, per-expert RMSNorm applied AFTER
//! each expert's down-projection, a shared ReLU² expert with its own
//! RMSNorm, and the sum of the two branches.
//!
//! Weights are held in the checkpoint's stored orientation
//! (`up_proj [E, I, H]`, `down_proj [E, H, I]`, `gate_kernel [H, E]`,
//! shared `[out, in]`) and transposed in the math, as the loader will.
//!
//! This spike runs in f64 to isolate SEMANTICS from precision: it must
//! reproduce the Python reference fixture to < 1e-9. The production
//! kernels (f32 accumulation paths, MXFP4 inputs) are separate work
//! with their own tolerance budget, set at the full-forward milestone.

/// Row-major dense matrix.
#[derive(Debug, Clone)]
pub struct Mat {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f64>,
}

impl Mat {
    pub fn new(rows: usize, cols: usize, data: Vec<f64>) -> Self {
        assert_eq!(data.len(), rows * cols, "matrix shape mismatch");
        Mat { rows, cols, data }
    }
    #[inline]
    pub fn at(&self, r: usize, c: usize) -> f64 {
        self.data[r * self.cols + c]
    }
}

fn relu2(v: f64) -> f64 {
    let r = v.max(0.0);
    r * r
}

fn rms_norm(x: &[f64], weight: &[f64], eps: f64, out: &mut [f64]) {
    debug_assert_eq!(x.len(), weight.len());
    debug_assert_eq!(x.len(), out.len());
    let ms = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
    let inv = 1.0 / (ms + eps).sqrt();
    for i in 0..x.len() {
        out[i] = x[i] * inv * weight[i];
    }
}

/// Weights of one MoE layer, checkpoint orientation.
pub struct MoeLayer {
    pub hidden: usize,
    pub experts: usize,
    pub topk: usize,
    pub moe_intermediate: usize,
    pub shared_intermediate: usize,
    pub eps: f64,
    pub routed_scaling_factor: f64,
    /// [H, E]
    pub gate_kernel: Mat,
    /// [E]
    pub router_bias: Vec<f64>,
    /// [E] of [I, H]
    pub up_proj: Vec<Mat>,
    /// [E] of [H, I]
    pub down_proj: Vec<Mat>,
    /// [E] of [H]
    pub expert_norm_weight: Vec<Vec<f64>>,
    /// [S, H]
    pub shared_up: Mat,
    /// [H, S]
    pub shared_down: Mat,
    /// [H]
    pub shared_norm_weight: Vec<f64>,
}

/// Router output for one token.
pub struct Routing {
    pub indices: Vec<usize>,
    pub weights: Vec<f64>,
}

impl MoeLayer {
    pub fn route(&self, x: &[f64]) -> Routing {
        debug_assert_eq!(x.len(), self.hidden);
        // logits = x @ gate_kernel; scores = sigmoid(logits)
        let mut scores = vec![0f64; self.experts];
        for e in 0..self.experts {
            let mut acc = 0f64;
            for h in 0..self.hidden {
                acc += x[h] * self.gate_kernel.at(h, e);
            }
            scores[e] = 1.0 / (1.0 + (-acc).exp());
        }
        // Selection on biased scores (top-k, descending).
        let mut order: Vec<usize> = (0..self.experts).collect();
        order.sort_by(|&a, &b| {
            (scores[b] + self.router_bias[b])
                .partial_cmp(&(scores[a] + self.router_bias[a]))
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let indices: Vec<usize> = order[..self.topk].to_vec();
        // Weights from unbiased scores, normalized, scaled.
        let raw: Vec<f64> = indices.iter().map(|&e| scores[e]).collect();
        let sum: f64 = raw.iter().sum();
        let weights = raw
            .iter()
            .map(|w| w / (sum + 1e-20) * self.routed_scaling_factor)
            .collect();
        Routing { indices, weights }
    }

    /// Full layer output for one token.
    pub fn forward_token(&self, x: &[f64]) -> Vec<f64> {
        let h = self.hidden;
        let routing = self.route(x);
        let mut out = vec![0f64; h];
        // Routed experts.
        for (j, &e) in routing.indices.iter().enumerate() {
            let up = &self.up_proj[e];
            let mut mid = vec![0f64; self.moe_intermediate];
            for i in 0..self.moe_intermediate {
                let mut acc = 0f64;
                for hh in 0..h {
                    acc += x[hh] * up.at(i, hh);
                }
                mid[i] = relu2(acc);
            }
            let down = &self.down_proj[e];
            let mut y = vec![0f64; h];
            for r in 0..h {
                let mut acc = 0f64;
                for i in 0..self.moe_intermediate {
                    acc += mid[i] * down.at(r, i);
                }
                y[r] = acc;
            }
            let mut yn = vec![0f64; h];
            rms_norm(&y, &self.expert_norm_weight[e], self.eps, &mut yn);
            for r in 0..h {
                out[r] += routing.weights[j] * yn[r];
            }
        }
        // Shared expert.
        let mut smid = vec![0f64; self.shared_intermediate];
        for i in 0..self.shared_intermediate {
            let mut acc = 0f64;
            for hh in 0..h {
                acc += x[hh] * self.shared_up.at(i, hh);
            }
            smid[i] = relu2(acc);
        }
        let mut sy = vec![0f64; h];
        for r in 0..h {
            let mut acc = 0f64;
            for i in 0..self.shared_intermediate {
                acc += smid[i] * self.shared_down.at(r, i);
            }
            sy[r] = acc;
        }
        let mut syn = vec![0f64; h];
        rms_norm(&sy, &self.shared_norm_weight, self.eps, &mut syn);
        for r in 0..h {
            out[r] += syn[r];
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde::Deserialize;

    #[derive(Deserialize)]
    struct Dims {
        hidden: usize,
        experts: usize,
        topk: usize,
        moe_intermediate: usize,
        shared_intermediate: usize,
        tokens: usize,
    }

    #[derive(Deserialize)]
    struct Fixture {
        dims: Dims,
        eps: f64,
        routed_scaling_factor: f64,
        x: Vec<Vec<f64>>,
        gate_kernel: Vec<Vec<f64>>,
        router_bias: Vec<f64>,
        up_proj: Vec<Vec<Vec<f64>>>,
        down_proj: Vec<Vec<Vec<f64>>>,
        expert_norm_weight: Vec<Vec<f64>>,
        shared_up: Vec<Vec<f64>>,
        shared_down: Vec<Vec<f64>>,
        shared_norm_weight: Vec<f64>,
        expected_indices: Vec<Vec<usize>>,
        expected_weights: Vec<Vec<f64>>,
        output: Vec<Vec<f64>>,
    }

    fn flatten(m: &[Vec<f64>]) -> Vec<f64> {
        m.iter().flat_map(|r| r.iter().copied()).collect()
    }

    #[test]
    fn moe_layer_matches_reference_fixture() {
        let text = include_str!("../tests/fixtures/moe-spike.json");
        let f: Fixture = serde_json::from_str(text).expect("fixture parses");
        let d = &f.dims;
        let layer = MoeLayer {
            hidden: d.hidden,
            experts: d.experts,
            topk: d.topk,
            moe_intermediate: d.moe_intermediate,
            shared_intermediate: d.shared_intermediate,
            eps: f.eps,
            routed_scaling_factor: f.routed_scaling_factor,
            gate_kernel: Mat::new(d.hidden, d.experts, flatten(&f.gate_kernel)),
            router_bias: f.router_bias.clone(),
            up_proj: f
                .up_proj
                .iter()
                .map(|e| Mat::new(d.moe_intermediate, d.hidden, flatten(e)))
                .collect(),
            down_proj: f
                .down_proj
                .iter()
                .map(|e| Mat::new(d.hidden, d.moe_intermediate, flatten(e)))
                .collect(),
            expert_norm_weight: f.expert_norm_weight.clone(),
            shared_up: Mat::new(d.shared_intermediate, d.hidden, flatten(&f.shared_up)),
            shared_down: Mat::new(d.hidden, d.shared_intermediate, flatten(&f.shared_down)),
            shared_norm_weight: f.shared_norm_weight.clone(),
        };

        let mut max_diff = 0f64;
        for t in 0..d.tokens {
            let routing = layer.route(&f.x[t]);
            // Router indices: the reference takes argsort order; compare as sets
            // with matching weights per expert.
            let mut ours: Vec<(usize, f64)> = routing
                .indices
                .iter()
                .copied()
                .zip(routing.weights.iter().copied())
                .collect();
            let mut theirs: Vec<(usize, f64)> = f.expected_indices[t]
                .iter()
                .copied()
                .zip(f.expected_weights[t].iter().copied())
                .collect();
            ours.sort_by_key(|&(e, _)| e);
            theirs.sort_by_key(|&(e, _)| e);
            assert_eq!(
                ours.iter().map(|p| p.0).collect::<Vec<_>>(),
                theirs.iter().map(|p| p.0).collect::<Vec<_>>(),
                "token {t}: routed experts differ"
            );
            for (o, th) in ours.iter().zip(theirs.iter()) {
                assert!(
                    (o.1 - th.1).abs() < 1e-12,
                    "token {t}: routing weight differs"
                );
            }
            let y = layer.forward_token(&f.x[t]);
            for r in 0..d.hidden {
                max_diff = max_diff.max((y[r] - f.output[t][r]).abs());
            }
        }
        assert!(
            max_diff < 1e-9,
            "max output difference {max_diff:e} exceeds 1e-9"
        );
    }
}
