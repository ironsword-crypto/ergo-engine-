//! Dense-set striping (M4 fetch programme, step 3, 2026-12-22).
//!
//! The dense set — attention backbone, shared experts, dense
//! layer 0, output head: ~40.5 GB — is read in full for EVERY
//! token, and today it is served essentially from one drive at a
//! time. Striping interleaves it across BOTH NVMe shelves at
//! 4 MiB granularity in the pager layer: no system RAID, and the
//! canonical checkpoint is never touched. A staging pass (the
//! `stage-stripes` command) copies the dense tensors into two leg
//! files — leg A on one drive, leg B on the other — alternating
//! blocks A, B, A, B…, checksums every tensor by re-reading it
//! through the interleave, and writes `stripe-manifest.json`
//! last, in leg A's directory. A stripe directory without a
//! manifest is not attachable, exactly like the tier.
//!
//! At run time the store's `locate` answers striped tensors with
//! a virtual location on leg A's file; the read path (store.rs)
//! translates every read through the interleave and serves the
//! two legs concurrently. Bytes are identical by construction —
//! the interleave is an addressing change, not a data change —
//! and Gate 3 is the empirical proof.

use crate::config::ErgoConfig;
use crate::store::Store;
use crate::tier::fnv1a64;
use serde::{Deserialize, Serialize};
use std::fs::File;
use std::io::{self, Read, Write};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

pub const STRIPE_BLOCK: u64 = 4 * 1024 * 1024;
pub const LEG_A_FILE: &str = "dense-leg-a.bin";
pub const LEG_B_FILE: &str = "dense-leg-b.bin";
pub const MANIFEST_FILE: &str = "stripe-manifest.json";
const FNV_SEED: u64 = 0xcbf29ce484222325;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StripeTensor {
    pub name: String,
    /// Logical byte length of the tensor.
    pub len: u64,
    /// Virtual base: striped tensors are addressed in one virtual
    /// space on leg A's file handle, in staging order.
    pub vbase: u64,
    /// Where this tensor's even blocks begin in leg A / odd in B.
    pub leg_a_base: u64,
    pub leg_b_base: u64,
    pub checksum: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StripeManifest {
    pub version: u32,
    pub block_bytes: u64,
    pub leg_a_file: String,
    pub leg_b_file: String,
    pub total_bytes: u64,
    pub tensors: Vec<StripeTensor>,
}

impl StripeManifest {
    pub fn tensor(&self, name: &str) -> Option<&StripeTensor> {
        self.tensors.iter().find(|t| t.name == name)
    }
}

/// One contiguous piece of a logical read: which leg serves it,
/// at what leg offset, into which buffer offset.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Piece {
    pub leg_a: bool,
    pub leg_off: u64,
    pub buf_off: usize,
    pub len: usize,
}

/// Decompose a logical read `[off, off+len)` of tensor `t` into
/// per-leg pieces, in buffer order. Pure addressing arithmetic.
pub fn pieces(t: &StripeTensor, block: u64, off: u64, len: u64) -> Vec<Piece> {
    let mut out = Vec::new();
    let mut done = 0u64;
    while done < len {
        let pos = off + done;
        let b = pos / block;
        let in_block = pos % block;
        let n = (block - in_block).min(len - done);
        let leg_a = b % 2 == 0;
        let leg_base = if leg_a { t.leg_a_base } else { t.leg_b_base };
        out.push(Piece {
            leg_a,
            leg_off: leg_base + (b / 2) * block + in_block,
            buf_off: done as usize,
            len: n as usize,
        });
        done += n;
    }
    out
}

/// The dense set, by name, in staging order: per layer the
/// attention pair, then the shared expert pair (MoE layers) or
/// the dense FFN pair (dense layers), and the output head last.
/// Embeddings are excluded — only one row is read per token.
pub fn dense_tensor_names(cfg: &ErgoConfig) -> Vec<String> {
    let mut names = Vec::new();
    for layer in 0..cfg.num_hidden_layers {
        let p = |s: &str| format!("layers.{layer}.{s}");
        names.push(p("attention.wqkv.weight"));
        names.push(p("attention.wo.weight"));
        if layer >= cfg.num_dense_blocks {
            names.push(p("feed_forward.shared_up_proj"));
            names.push(p("feed_forward.shared_down_proj"));
        } else {
            names.push(p("feed_forward.up.weight"));
            names.push(p("feed_forward.down.weight"));
        }
    }
    names.push("output.weight".to_string());
    names
}

/// Stage the striped dense set. `store` must be a plain checkpoint
/// store (no tier/stripe overlays). Writes leg A + manifest into
/// `dir_a`, leg B into `dir_b`; the manifest is written last,
/// after every tensor verifies through the interleave.
pub fn stage(
    store: &mut Store,
    cfg: &ErgoConfig,
    dir_a: &Path,
    dir_b: &Path,
) -> Result<StripeManifest, String> {
    std::fs::create_dir_all(dir_a).map_err(|e| format!("mkdir {}: {e}", dir_a.display()))?;
    std::fs::create_dir_all(dir_b).map_err(|e| format!("mkdir {}: {e}", dir_b.display()))?;
    let path_a = dir_a.join(LEG_A_FILE);
    let path_b = dir_b.join(LEG_B_FILE);
    let mut leg_a = File::create(&path_a).map_err(|e| format!("create leg A: {e}"))?;
    let mut leg_b = File::create(&path_b).map_err(|e| format!("create leg B: {e}"))?;

    let block = STRIPE_BLOCK;
    let mut tensors: Vec<StripeTensor> = Vec::new();
    let mut vbase = 0u64;
    let mut leg_a_len = 0u64;
    let mut leg_b_len = 0u64;
    let mut buf = vec![0u8; block as usize];

    for name in dense_tensor_names(cfg) {
        let (file, begin, info) = store
            .locate(&name)
            .map_err(|e| format!("locate {name}: {e}"))?;
        let len = info.byte_len();
        let t = StripeTensor {
            name: name.clone(),
            len,
            vbase,
            leg_a_base: leg_a_len,
            leg_b_base: leg_b_len,
            checksum: 0,
        };
        let mut hash = FNV_SEED;
        let mut done = 0u64;
        let mut b = 0u64;
        while done < len {
            let n = ((len - done) as usize).min(block as usize);
            file.read_exact_at(&mut buf[..n], begin + done)
                .map_err(|e| format!("read {name} at {done}: {e}"))?;
            hash = fnv1a64(&buf[..n], hash);
            if b % 2 == 0 {
                leg_a
                    .write_all(&buf[..n])
                    .map_err(|e| format!("write leg A ({name}): {e}"))?;
                leg_a_len += n as u64;
            } else {
                leg_b
                    .write_all(&buf[..n])
                    .map_err(|e| format!("write leg B ({name}): {e}"))?;
                leg_b_len += n as u64;
            }
            done += n as u64;
            b += 1;
        }
        let mut t = t;
        t.checksum = hash;
        tensors.push(t);
        vbase += len;
    }
    leg_a.sync_all().map_err(|e| format!("sync leg A: {e}"))?;
    leg_b.sync_all().map_err(|e| format!("sync leg B: {e}"))?;
    drop(leg_a);
    drop(leg_b);

    let manifest = StripeManifest {
        version: 1,
        block_bytes: block,
        leg_a_file: LEG_A_FILE.to_string(),
        leg_b_file: LEG_B_FILE.to_string(),
        total_bytes: vbase,
        tensors,
    };

    // Verify: re-read every tensor through the interleave and
    // compare checksums. The manifest is written only if all pass.
    let fa = File::open(&path_a).map_err(|e| format!("reopen leg A: {e}"))?;
    let fb = File::open(&path_b).map_err(|e| format!("reopen leg B: {e}"))?;
    for t in &manifest.tensors {
        let mut hash = FNV_SEED;
        let mut done = 0u64;
        while done < t.len {
            let n = ((t.len - done) as usize).min(buf.len());
            read_logical(&fa, &fb, t, block, done, &mut buf[..n])
                .map_err(|e| format!("verify read {} at {done}: {e}", t.name))?;
            hash = fnv1a64(&buf[..n], hash);
            done += n as u64;
        }
        if hash != t.checksum {
            return Err(format!(
                "stripe verify failed for {}: checksum mismatch",
                t.name
            ));
        }
    }

    let text = serde_json::to_string_pretty(&manifest).map_err(|e| format!("manifest: {e}"))?;
    let mut mf = File::create(dir_a.join(MANIFEST_FILE))
        .map_err(|e| format!("manifest write: {e}"))?;
    mf.write_all(text.as_bytes())
        .map_err(|e| format!("manifest write: {e}"))?;
    mf.sync_all().map_err(|e| format!("manifest sync: {e}"))?;
    Ok(manifest)
}

/// Read a logical range of one striped tensor from the two leg
/// files with plain positioned reads (the staging verifier's
/// path; the store's runtime path adds direct I/O + concurrency).
pub fn read_logical(
    leg_a: &File,
    leg_b: &File,
    t: &StripeTensor,
    block: u64,
    off: u64,
    buf: &mut [u8],
) -> io::Result<()> {
    for p in pieces(t, block, off, buf.len() as u64) {
        let f = if p.leg_a { leg_a } else { leg_b };
        f.read_exact_at(&mut buf[p.buf_off..p.buf_off + p.len], p.leg_off)?;
    }
    Ok(())
}

/// Load a staged stripe manifest, if one stands in `dir_a`.
pub fn load_manifest(dir_a: &Path) -> Option<StripeManifest> {
    let text = std::fs::read_to_string(dir_a.join(MANIFEST_FILE)).ok()?;
    serde_json::from_str(&text).ok()
}

pub fn manifest_path(dir_a: &Path) -> PathBuf {
    dir_a.join(MANIFEST_FILE)
}

/// Read helper for tests and tools: read a whole file to memory
/// via the standard Read path (kept tiny on purpose).
pub fn read_whole(path: &Path) -> io::Result<Vec<u8>> {
    let mut f = File::open(path)?;
    let mut v = Vec::new();
    f.read_to_end(&mut v)?;
    Ok(v)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn t(len: u64, vbase: u64, a: u64, b: u64) -> StripeTensor {
        StripeTensor {
            name: "x".into(),
            len,
            vbase,
            leg_a_base: a,
            leg_b_base: b,
            checksum: 0,
        }
    }

    #[test]
    fn pieces_tile_the_buffer_and_alternate_legs() {
        // block = 100: bytes 0..100 A@0, 100..200 B@0, 200..300 A@100…
        let tt = t(1000, 0, 5000, 9000);
        let ps = pieces(&tt, 100, 50, 400);
        assert_eq!(
            ps,
            vec![
                Piece { leg_a: true, leg_off: 5050, buf_off: 0, len: 50 },
                Piece { leg_a: false, leg_off: 9000, buf_off: 50, len: 100 },
                Piece { leg_a: true, leg_off: 5100, buf_off: 150, len: 100 },
                Piece { leg_a: false, leg_off: 9100, buf_off: 250, len: 100 },
                Piece { leg_a: true, leg_off: 5200, buf_off: 350, len: 50 },
            ]
        );
        // A read wholly inside one block is a single piece.
        let ps = pieces(&tt, 100, 210, 30);
        assert_eq!(ps.len(), 1);
        assert_eq!(ps[0].leg_off, 5100 + 10);
    }

    #[test]
    fn logical_reads_round_trip_through_legs() {
        let dir = std::env::current_dir().unwrap().join("target");
        std::fs::create_dir_all(&dir).unwrap();
        let pa = dir.join("test-leg-a.bin");
        let pb = dir.join("test-leg-b.bin");
        // Logical data: 1000 bytes of a known pattern; block 100.
        let data: Vec<u8> = (0..1000u32).map(|i| (i % 251) as u8).collect();
        let tt = t(1000, 0, 0, 0);
        {
            let mut fa = File::create(&pa).unwrap();
            let mut fb = File::create(&pb).unwrap();
            for p in pieces(&tt, 100, 0, 1000) {
                let f = if p.leg_a { &mut fa } else { &mut fb };
                f.write_all(&data[p.buf_off..p.buf_off + p.len]).unwrap();
            }
        }
        let fa = File::open(&pa).unwrap();
        let fb = File::open(&pb).unwrap();
        let mut got = vec![0u8; 1000];
        read_logical(&fa, &fb, &tt, 100, 0, &mut got).unwrap();
        assert_eq!(got, data);
        // Unaligned interior range.
        let mut got = vec![0u8; 333];
        read_logical(&fa, &fb, &tt, 100, 37, &mut got).unwrap();
        assert_eq!(got, data[37..370]);
        std::fs::remove_file(&pa).ok();
        std::fs::remove_file(&pb).ok();
    }
}
