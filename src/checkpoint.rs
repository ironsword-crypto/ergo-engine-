//! Checkpoint layout — where every tensor lives, so any piece of Ergo can
//! be paged in alone without touching the rest of the 626 GB.
//!
//! The published checkpoint is sharded safetensors: 65 files, an index
//! (`model.safetensors.index.json`) mapping each of the 1,275 tensors to
//! its shard, and per-shard headers (8-byte little-endian length, then a
//! JSON map of tensor → dtype, shape, byte offsets within the shard's
//! data region). Facts asserted in the tests come from the real published
//! files, fetched 2026-12-20.
//!
//! Anatomy learned from the real headers (shard 3 = layer 1, ~9.7 GB):
//! - Routed experts are fused per layer: `up_proj` U8 [256, 4096, 4096]
//!   (packed MXFP4) with `up_proj_scale` U8 [256, 4096, 256]; `down_proj`
//!   U8 [256, 8192, 2048] with scales [256, 8192, 128]. One expert's full
//!   weights ≈ 33.5 MB — the natural streaming unit.
//! - Attention, shared experts, embeddings and the output head are BF16.
//!   The non-expert backbone totals roughly 42 GB at BF16 — see the port
//!   plan for what that means for the memory ceiling.

use serde::Deserialize;
use std::collections::BTreeMap;

/// The checkpoint index: tensor name → shard file, plus total size.
#[derive(Debug, Clone, Deserialize)]
pub struct Index {
    pub metadata: IndexMetadata,
    pub weight_map: BTreeMap<String, String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct IndexMetadata {
    pub total_size: u64,
}

impl Index {
    pub fn from_json(text: &str) -> Result<Self, serde_json::Error> {
        serde_json::from_str(text)
    }

    pub fn shard_of(&self, tensor: &str) -> Option<&str> {
        self.weight_map.get(tensor).map(String::as_str)
    }

    pub fn shard_count(&self) -> usize {
        self.weight_map
            .values()
            .collect::<std::collections::BTreeSet<_>>()
            .len()
    }

    pub fn tensor_count(&self) -> usize {
        self.weight_map.len()
    }
}

/// One tensor's entry in a shard header.
#[derive(Debug, Clone, PartialEq)]
pub struct TensorInfo {
    pub dtype: String,
    pub shape: Vec<usize>,
    /// Byte offsets within the shard's data region (after the header).
    pub begin: u64,
    pub end: u64,
}

impl TensorInfo {
    pub fn byte_len(&self) -> u64 {
        self.end - self.begin
    }

    /// Absolute byte range within the shard file.
    pub fn file_range(&self, header_len: u64) -> (u64, u64) {
        (8 + header_len + self.begin, 8 + header_len + self.end)
    }

    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }
}

/// A parsed shard header.
#[derive(Debug, Clone)]
pub struct ShardHeader {
    /// Length of the JSON header in bytes (the file's data region starts
    /// at `8 + header_len`).
    pub header_len: u64,
    pub tensors: BTreeMap<String, TensorInfo>,
}

impl ShardHeader {
    /// Parse from the first bytes of a shard file. `bytes` must hold at
    /// least the 8-byte length prefix and the full JSON header.
    pub fn parse(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 8 {
            return Err("shard too short for header length prefix".into());
        }
        let header_len = u64::from_le_bytes(bytes[0..8].try_into().unwrap());
        let json_end = 8 + header_len as usize;
        if bytes.len() < json_end {
            return Err(format!(
                "shard bytes {} shorter than declared header {}",
                bytes.len(),
                header_len
            ));
        }
        let text = std::str::from_utf8(&bytes[8..json_end])
            .map_err(|e| format!("header is not UTF-8: {e}"))?;
        // Publishers may pad the header region (Ergo pads to 1 MiB);
        // parse the first complete JSON object.
        let trimmed = text.trim_end_matches(['\0', ' ']);
        let value: serde_json::Value =
            serde_json::from_str(trimmed).map_err(|e| format!("header JSON: {e}"))?;
        let obj = value
            .as_object()
            .ok_or_else(|| "header JSON is not an object".to_string())?;
        let mut tensors = BTreeMap::new();
        for (name, entry) in obj {
            if name == "__metadata__" {
                continue;
            }
            let dtype = entry["dtype"]
                .as_str()
                .ok_or_else(|| format!("tensor {name}: missing dtype"))?
                .to_string();
            let shape = entry["shape"]
                .as_array()
                .ok_or_else(|| format!("tensor {name}: missing shape"))?
                .iter()
                .map(|v| {
                    v.as_u64()
                        .map(|n| n as usize)
                        .ok_or_else(|| format!("tensor {name}: bad shape element"))
                })
                .collect::<Result<Vec<_>, _>>()?;
            let offsets = entry["data_offsets"]
                .as_array()
                .ok_or_else(|| format!("tensor {name}: missing data_offsets"))?;
            if offsets.len() != 2 {
                return Err(format!("tensor {name}: data_offsets must have 2 entries"));
            }
            let begin = offsets[0]
                .as_u64()
                .ok_or_else(|| format!("tensor {name}: bad offset"))?;
            let end = offsets[1]
                .as_u64()
                .ok_or_else(|| format!("tensor {name}: bad offset"))?;
            if end < begin {
                return Err(format!("tensor {name}: end before begin"));
            }
            tensors.insert(
                name.clone(),
                TensorInfo {
                    dtype,
                    shape,
                    begin,
                    end,
                },
            );
        }
        Ok(ShardHeader {
            header_len,
            tensors,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const REAL_INDEX: &str = include_str!("../tests/fixtures/ergo-index.json");

    #[test]
    fn real_index_facts() {
        let idx = Index::from_json(REAL_INDEX).expect("real index parses");
        assert_eq!(idx.metadata.total_size, 625_993_710_592);
        assert_eq!(idx.tensor_count(), 1275);
        assert_eq!(idx.shard_count(), 65);
        assert_eq!(
            idx.shard_of("tok_embeddings.weight"),
            Some("model-00001-of-00065.safetensors")
        );
        assert_eq!(
            idx.shard_of("layers.1.feed_forward.up_proj"),
            Some("model-00003-of-00065.safetensors")
        );
        assert_eq!(idx.shard_of("no.such.tensor"), None);
    }

    fn synthetic_shard() -> Vec<u8> {
        let header = r#"{"__metadata__":{"format":"pt"},"a.weight":{"dtype":"BF16","shape":[2,2],"data_offsets":[0,8]},"b.scale":{"dtype":"U8","shape":[4],"data_offsets":[8,12]}}"#;
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header.as_bytes());
        bytes.extend_from_slice(&[0u8; 12]); // data region
        bytes
    }

    #[test]
    fn synthetic_header_parses() {
        let bytes = synthetic_shard();
        let h = ShardHeader::parse(&bytes).expect("synthetic header parses");
        assert_eq!(h.tensors.len(), 2);
        let a = &h.tensors["a.weight"];
        assert_eq!(a.dtype, "BF16");
        assert_eq!(a.shape, [2, 2]);
        assert_eq!(a.numel(), 4);
        assert_eq!(a.byte_len(), 8);
        let (fb, fe) = a.file_range(h.header_len);
        assert_eq!(fb, 8 + h.header_len);
        assert_eq!(fe, 8 + h.header_len + 8);
        let b = &h.tensors["b.scale"];
        assert_eq!(b.byte_len(), 4);
    }

    #[test]
    fn truncated_header_is_an_error_not_a_panic() {
        let bytes = synthetic_shard();
        assert!(ShardHeader::parse(&bytes[..4]).is_err());
        assert!(ShardHeader::parse(&bytes[..12]).is_err());
    }
}
