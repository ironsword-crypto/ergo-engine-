//! Ergo model configuration, parsed from the published `config.json`.
//!
//! Field names and semantics follow Amazon's published configuration for
//! `ErgoForCausalLM`. Values are never guessed: the unit tests assert the
//! published numbers from the reference file itself. Where the exact
//! indexing convention is a matter of the reference implementation (e.g.
//! which layers count as "global" under `global_attention_every_n_layers`),
//! this module stores the raw field and leaves the convention to be
//! settled against the reference code at the one-layer spike (M2).

use serde::Deserialize;

#[derive(Debug, Clone, Deserialize)]
pub struct QuantizationConfig {
    pub quant_method: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ErgoConfig {
    pub architectures: Vec<String>,
    pub model_type: String,
    pub model_flavor: String,

    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
    pub tie_word_embeddings: bool,

    // Attention: GQA, learned Q/K RMSNorm (norms live in the weights).
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    /// Sliding-window size for local-attention layers.
    pub local_attention_window: usize,
    /// Every Nth layer is a global (NoPE) attention layer.
    pub global_attention_every_n_layers: usize,
    pub global_attention_scale: Option<f64>,
    pub rope_theta: f64,

    // Feed-forward: layer 0 (the dense blocks) uses a wide ReLU² FFN.
    pub num_dense_blocks: usize,
    pub first_dense_intermediate_size: usize,
    /// Routed-expert intermediate size; also the generic FFN size field.
    pub intermediate_size: usize,

    // Mixture of experts (layers after the dense blocks).
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    pub shared_intermediate_size: usize,
    pub moe_latent_size: usize,
    pub moe_routing_method: String,
    pub moe_load_balance_strategy: String,
    pub moe_routed_scaling_factor: f64,
    pub moe_expert_output_rms_norm: bool,

    pub rms_norm_eps: f64,
    pub quantization_config: QuantizationConfig,

    pub bos_token_id: u32,
    pub eos_token_id: u32,
    pub pad_token_id: u32,
}

impl ErgoConfig {
    pub fn from_json(text: &str) -> Result<Self, serde_json::Error> {
        serde_json::from_str(text)
    }

    /// Layers after the dense blocks are MoE layers.
    pub fn num_moe_layers(&self) -> usize {
        self.num_hidden_layers - self.num_dense_blocks
    }

    /// Total routed experts across the whole model.
    pub fn total_routed_experts(&self) -> usize {
        self.num_moe_layers() * self.num_experts
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PUBLISHED: &str = include_str!("../tests/fixtures/ergo-config.json");

    #[test]
    fn parses_the_published_config() {
        let c = ErgoConfig::from_json(PUBLISHED).expect("published config parses");
        assert_eq!(c.architectures, ["ErgoForCausalLM"]);
        assert_eq!(c.model_type, "ergo");
        assert_eq!(c.hidden_size, 8192);
        assert_eq!(c.num_hidden_layers, 64);
        assert_eq!(c.vocab_size, 262_144);
        assert_eq!(c.max_position_embeddings, 1_048_576);
        assert!(!c.tie_word_embeddings);

        assert_eq!(c.num_attention_heads, 64);
        assert_eq!(c.num_key_value_heads, 8);
        assert_eq!(c.head_dim, 128);
        assert_eq!(c.local_attention_window, 512);
        assert_eq!(c.global_attention_every_n_layers, 4);
        assert_eq!(c.rope_theta, 1_000_000.0);

        assert_eq!(c.num_dense_blocks, 1);
        assert_eq!(c.first_dense_intermediate_size, 32_768);

        assert_eq!(c.num_experts, 256);
        assert_eq!(c.num_experts_per_tok, 8);
        assert_eq!(c.moe_intermediate_size, 4096);
        assert_eq!(c.shared_intermediate_size, 8192);
        assert_eq!(c.moe_latent_size, 0);
        assert_eq!(c.moe_routing_method, "sigmoid_topk");
        assert_eq!(c.moe_load_balance_strategy, "deepseek");
        assert!((c.moe_routed_scaling_factor - 2.828_427_124_746_190_3).abs() < 1e-12);
        assert!(c.moe_expert_output_rms_norm);

        assert_eq!(c.rms_norm_eps, 1e-12);
        assert_eq!(c.quantization_config.quant_method, "mxfp4");

        assert_eq!(c.num_moe_layers(), 63);
        assert_eq!(c.total_routed_experts(), 63 * 256);
    }
}
