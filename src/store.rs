//! The checkpoint store — M3's streaming reader.
//!
//! Wraps the published index and the 65 shard files: resolves a tensor
//! name to its shard, parses the shard header once, and serves bytes by
//! positioned reads (`read_exact_at`) — the model is never held, only
//! streamed, per the memory law. Small tensors (norms, biases, the
//! router kernel) are materialized whole as f32; large matrices are
//! consumed row-block by row-block by the kernels in `model.rs`.
//!
//! The pager's hard-budget cache (pager.rs) is the M4 tuning layer for
//! the expert stream; the store itself keeps only shard headers and
//! open file handles resident.

use crate::checkpoint::{Index, ShardHeader, TensorInfo};
use crate::tier::{TierManifest, DOWN_BYTES, DOWN_SCALE_BYTES, UP_BYTES, UP_SCALE_BYTES};
use std::collections::HashMap;
use std::fs::File;
use std::io::{self, Read};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub struct Store {
    dir: PathBuf,
    index: Index,
    headers: HashMap<String, ShardHeader>,
    files: HashMap<String, Arc<File>>,
    tier_dir: Option<PathBuf>,
    tier: Option<TierManifest>,
    tier_files: HashMap<String, Arc<File>>,
}

impl Store {
    pub fn open(dir: &Path) -> Result<Self, String> {
        let index_path = dir.join("model.safetensors.index.json");
        let text = std::fs::read_to_string(&index_path)
            .map_err(|e| format!("cannot read {}: {e}", index_path.display()))?;
        let index = Index::from_json(&text).map_err(|e| format!("index parse: {e}"))?;
        Ok(Store {
            dir: dir.to_path_buf(),
            index,
            headers: HashMap::new(),
            files: HashMap::new(),
            tier_dir: None,
            tier: None,
            tier_files: HashMap::new(),
        })
    }

    pub fn tensor_count(&self) -> usize {
        self.index.tensor_count()
    }

    pub fn tensor_names(&self) -> Vec<String> {
        self.index.weight_map.keys().cloned().collect()
    }

    /// Attach a staged NVMe tier (see tier.rs). Staged tensors and
    /// experts are then served from the tier transparently.
    pub fn attach_tier(&mut self, tier_dir: &Path) -> Result<(), String> {
        let manifest = crate::tier::load_manifest(tier_dir)
            .ok_or_else(|| format!("no tier manifest at {}", tier_dir.display()))?;
        self.tier_dir = Some(tier_dir.to_path_buf());
        self.tier = Some(manifest);
        Ok(())
    }

    pub fn tier_attached(&self) -> bool {
        self.tier.is_some()
    }

    fn tier_file(&mut self, rel: &str) -> io::Result<Arc<File>> {
        if let Some(f) = self.tier_files.get(rel) {
            return Ok(f.clone());
        }
        let dir = self.tier_dir.as_ref().expect("tier attached");
        let f = Arc::new(File::open(dir.join(rel))?);
        self.tier_files.insert(rel.to_string(), f.clone());
        Ok(f)
    }

    fn file(&mut self, shard: &str) -> io::Result<Arc<File>> {
        if let Some(f) = self.files.get(shard) {
            return Ok(f.clone());
        }
        let f = Arc::new(File::open(self.dir.join(shard))?);
        self.files.insert(shard.to_string(), f.clone());
        Ok(f)
    }

    fn header(&mut self, shard: &str) -> Result<&ShardHeader, String> {
        if !self.headers.contains_key(shard) {
            let path = self.dir.join(shard);
            let mut f = File::open(&path).map_err(|e| format!("open {shard}: {e}"))?;
            // Headers are ~1 MiB; read 2 MiB to be safe, parse from it.
            let mut buf = vec![0u8; 2 * 1024 * 1024];
            f.read_exact(&mut buf[..8]).map_err(|e| format!("read {shard}: {e}"))?;
            let hlen = u64::from_le_bytes(buf[..8].try_into().unwrap()) as usize;
            if hlen > buf.len() - 8 {
                buf.resize(8 + hlen, 0);
            }
            f.read_exact(&mut buf[8..8 + hlen])
                .map_err(|e| format!("read {shard} header: {e}"))?;
            let header =
                ShardHeader::parse(&buf[..8 + hlen]).map_err(|e| format!("{shard}: {e}"))?;
            self.headers.insert(shard.to_string(), header);
        }
        Ok(&self.headers[shard])
    }

    /// Resolve a tensor to (shared file handle, absolute byte offset of
    /// its data in the shard file, info). The handle supports positional
    /// reads from any thread.
    pub fn locate(&mut self, name: &str) -> Result<(Arc<File>, u64, TensorInfo), String> {
        let shard = self
            .index
            .shard_of(name)
            .ok_or_else(|| format!("tensor {name} not in index"))?
            .to_string();
        let (info, header_len) = {
            let header = self.header(&shard)?;
            let info = header
                .tensors
                .get(name)
                .ok_or_else(|| format!("tensor {name} not in {shard} header"))?
                .clone();
            (info, header.header_len)
        };
        // Tier overlay: a staged copy of this tensor wins.
        if let Some(tier) = &self.tier {
            if let Some(t) = tier.tensors.iter().find(|t| t.name == name) {
                let rel = t.file.clone();
                let bytes = t.bytes;
                let file = self
                    .tier_file(&rel)
                    .map_err(|e| format!("tier open {rel}: {e}"))?;
                let mut tinfo = info.clone();
                tinfo.begin = 0;
                tinfo.end = bytes;
                return Ok((file, 0, tinfo));
            }
        }
        let (begin, _) = info.file_range(header_len);
        let file = self.file(&shard).map_err(|e| format!("open {shard}: {e}"))?;
        Ok((file, begin, info))
    }

    /// If the tier holds this expert, its four slice locations inside
    /// the staged expert file: (up, up_scale, down, down_scale), each
    /// base pointing at the section's first byte.
    pub fn expert_slice_locs(
        &mut self,
        layer: usize,
        expert: usize,
    ) -> Option<(crate::model::Loc, crate::model::Loc, crate::model::Loc, crate::model::Loc)> {
        let tier = self.tier.as_ref()?;
        let entry = tier
            .experts
            .iter()
            .find(|x| x.layer == layer && x.expert == expert)?;
        let rel = entry.file.clone();
        let file = self.tier_file(&rel).ok()?;
        let dummy = |len: u64| TensorInfo {
            dtype: "U8".to_string(),
            shape: vec![],
            begin: 0,
            end: len,
        };
        Some((
            (file.clone(), 0, dummy(UP_BYTES)),
            (file.clone(), UP_BYTES, dummy(UP_SCALE_BYTES)),
            (file.clone(), UP_BYTES + UP_SCALE_BYTES, dummy(DOWN_BYTES)),
            (
                file,
                UP_BYTES + UP_SCALE_BYTES + DOWN_BYTES,
                dummy(DOWN_SCALE_BYTES),
            ),
        ))
    }

    /// Read a whole tensor's bytes (small tensors only — the caller
    /// vouches for the size).
    pub fn tensor_bytes(&mut self, name: &str) -> Result<Vec<u8>, String> {
        let (file, begin, info) = self.locate(name)?;
        let mut buf = vec![0u8; info.byte_len() as usize];
        file.read_exact_at(&mut buf, begin)
            .map_err(|e| format!("read {name}: {e}"))?;
        Ok(buf)
    }

    /// A whole tensor decoded as f32. Accepts F32 (native) and BF16
    /// (widened) storage.
    pub fn f32_vec(&mut self, name: &str) -> Result<Vec<f32>, String> {
        let bytes = self.tensor_bytes(name)?;
        let (_, _, info) = self.locate(name)?;
        match info.dtype.as_str() {
            "F32" => Ok(bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect()),
            "BF16" => Ok(bytes
                .chunks_exact(2)
                .map(|c| bf16_to_f32(u16::from_le_bytes(c.try_into().unwrap())))
                .collect()),
            other => Err(format!("tensor {name}: dtype {other} not f32/bf16")),
        }
    }
}

/// Widen a BF16 to f32 (exact — BF16 is f32's high half).
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}
