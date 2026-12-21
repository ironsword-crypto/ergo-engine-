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
        })
    }

    pub fn tensor_count(&self) -> usize {
        self.index.tensor_count()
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
        let header = self.header(&shard)?;
        let info = header
            .tensors
            .get(name)
            .ok_or_else(|| format!("tensor {name} not in {shard} header"))?
            .clone();
        let (begin, _) = info.file_range(header.header_len);
        let file = self.file(&shard).map_err(|e| format!("open {shard}: {e}"))?;
        Ok((file, begin, info))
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
