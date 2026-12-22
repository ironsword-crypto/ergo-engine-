//! The NVMe tier — the pipe work (King's ruling 2026-12-20, ceiling
//! 200 GB set 2026-12-21).
//!
//! A staging shelf on fast storage between the RAM cache and the
//! spinning-disk vault. `stage` copies, under a hard byte ceiling:
//!   1. the whole backbone — every tensor that is not routed-expert
//!      bulk (embeddings, attention, norms, gates, shared experts, the
//!      dense layer, the output head), and
//!   2. a strided first tranche of routed experts, spread evenly over
//!      every MoE layer and across each layer's expert pool, filling
//!      what the ceiling leaves. The learning cache (M4) re-stages by
//!      measured routing heat from there.
//! Every staged file is checksum-verified by a full re-read before the
//! manifest is written; a tier directory without a manifest is
//! invisible to the store. Checksums are FNV-1a 64 — corruption
//! detection for staging, not a security boundary.
//!
//! Tier layout: one file per backbone tensor (`t/<sanitized name>`),
//! one file per staged expert (`e/L<layer>E<expert>.bin`, sections:
//! up packed | up scales | down packed | down scales), and
//! `manifest.json` at the root.

use crate::config::ErgoConfig;
use crate::store::Store;
use serde::{Deserialize, Serialize};
use std::io::{Read, Seek, SeekFrom, Write};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

pub const UP_BYTES: u64 = 4096 * 4096; // one expert's packed up rows
pub const UP_SCALE_BYTES: u64 = 4096 * 256;
pub const DOWN_BYTES: u64 = 8192 * 2048;
pub const DOWN_SCALE_BYTES: u64 = 8192 * 128;
pub const EXPERT_BYTES: u64 = UP_BYTES + UP_SCALE_BYTES + DOWN_BYTES + DOWN_SCALE_BYTES;

pub fn fnv1a64(bytes: &[u8], mut hash: u64) -> u64 {
    for &b in bytes {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}
const FNV_SEED: u64 = 0xcbf29ce484222325;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TierTensor {
    pub name: String,
    pub file: String,
    pub bytes: u64,
    pub checksum: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TierExpert {
    pub layer: usize,
    pub expert: usize,
    pub file: String,
    pub checksum: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TierManifest {
    pub ceiling_bytes: u64,
    pub total_bytes: u64,
    pub tensors: Vec<TierTensor>,
    pub experts: Vec<TierExpert>,
}

fn is_expert_bulk(name: &str) -> bool {
    name.ends_with(".feed_forward.up_proj")
        || name.ends_with(".feed_forward.up_proj_scale")
        || name.ends_with(".feed_forward.down_proj")
        || name.ends_with(".feed_forward.down_proj_scale")
}

/// Copy `len` bytes from `src` at `src_off` into `dst` (appended at its
/// current position), checksumming as we go. Returns the checksum.
fn copy_range(
    src: &std::fs::File,
    src_off: u64,
    len: u64,
    dst: &mut std::fs::File,
) -> std::io::Result<u64> {
    let mut hash = FNV_SEED;
    let mut buf = vec![0u8; 8 * 1024 * 1024];
    let mut done = 0u64;
    while done < len {
        let n = ((len - done) as usize).min(buf.len());
        src.read_exact_at(&mut buf[..n], src_off + done)?;
        hash = fnv1a64(&buf[..n], hash);
        dst.write_all(&buf[..n])?;
        done += n as u64;
    }
    Ok(hash)
}

fn verify_file(path: &Path, expect: u64) -> std::io::Result<bool> {
    let mut f = std::fs::File::open(path)?;
    let mut hash = FNV_SEED;
    let mut buf = vec![0u8; 8 * 1024 * 1024];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hash = fnv1a64(&buf[..n], hash);
    }
    Ok(hash == expect)
}

/// Copy and verify one expert into the tier's `e/` directory;
/// returns its manifest entry. Shared by the stride staging and
/// the heat staging so the file layout and the rolling checksum
/// exist in exactly one place.
fn stage_expert(
    store: &mut Store,
    layer: usize,
    e: usize,
    edir: &Path,
) -> Result<TierExpert, String> {
    let up = store.locate(&format!("layers.{layer}.feed_forward.up_proj"))?;
    let ups = store.locate(&format!("layers.{layer}.feed_forward.up_proj_scale"))?;
    let down = store.locate(&format!("layers.{layer}.feed_forward.down_proj"))?;
    let downs = store.locate(&format!("layers.{layer}.feed_forward.down_proj_scale"))?;
    let fname = format!("L{layer}E{e}.bin");
    let out_path = edir.join(&fname);
    let mut out = std::fs::File::create(&out_path).map_err(|er| format!("create: {er}"))?;
    let mut hash = FNV_SEED;
    for (loc, per_expert) in [
        (&up, UP_BYTES),
        (&ups, UP_SCALE_BYTES),
        (&down, DOWN_BYTES),
        (&downs, DOWN_SCALE_BYTES),
    ] {
        let h = copy_range(&loc.0, loc.1 + e as u64 * per_expert, per_expert, &mut out)
            .map_err(|er| format!("copy L{layer}E{e}: {er}"))?;
        hash = fnv1a64(&h.to_le_bytes(), hash);
    }
    drop(out);
    // Verify: recompute the same rolling checksum from the file.
    let mut f = std::fs::File::open(&out_path).map_err(|er| format!("open: {er}"))?;
    let mut vhash = FNV_SEED;
    for section_len in [UP_BYTES, UP_SCALE_BYTES, DOWN_BYTES, DOWN_SCALE_BYTES] {
        let mut shash = FNV_SEED;
        let mut buf = vec![0u8; 8 * 1024 * 1024];
        let mut done = 0u64;
        while done < section_len {
            let n = ((section_len - done) as usize).min(buf.len());
            f.read_exact(&mut buf[..n]).map_err(|er| format!("verify read: {er}"))?;
            shash = fnv1a64(&buf[..n], shash);
            done += n as u64;
        }
        vhash = fnv1a64(&shash.to_le_bytes(), vhash);
    }
    if vhash != hash {
        return Err(format!("checksum mismatch staging L{layer}E{e}"));
    }
    Ok(TierExpert {
        layer,
        expert: e,
        file: format!("e/{fname}"),
        checksum: hash,
    })
}

/// Stage the tier's backbone (every tensor that is not routed-
/// expert bulk). Returns (manifest entries, total bytes).
fn stage_backbone(
    store: &mut Store,
    tdir: &Path,
    ceiling_bytes: u64,
) -> Result<(Vec<TierTensor>, u64), String> {
    let mut names: Vec<String> = store
        .tensor_names()
        .into_iter()
        .filter(|n| !is_expert_bulk(n))
        .collect();
    names.sort();
    let mut tensors = Vec::new();
    let mut total: u64 = 0;
    for name in &names {
        let (file, base, info) = store.locate(name)?;
        let len = info.byte_len();
        if total + len > ceiling_bytes {
            return Err(format!(
                "backbone alone ({total} + {len} for {name}) exceeds ceiling {ceiling_bytes}"
            ));
        }
        let fname = name.replace('/', "_");
        let out_path = tdir.join(&fname);
        let mut out = std::fs::File::create(&out_path).map_err(|e| format!("create: {e}"))?;
        let hash = copy_range(&file, base, len, &mut out).map_err(|e| format!("copy {name}: {e}"))?;
        drop(out);
        if !verify_file(&out_path, hash).map_err(|e| format!("verify {name}: {e}"))? {
            return Err(format!("checksum mismatch staging {name}"));
        }
        total += len;
        tensors.push(TierTensor {
            name: name.clone(),
            file: format!("t/{fname}"),
            bytes: len,
            checksum: hash,
        });
    }
    Ok((tensors, total))
}

fn write_manifest(tier_dir: &Path, manifest: &TierManifest) -> Result<(), String> {
    let text = serde_json::to_string_pretty(manifest).map_err(|e| format!("manifest: {e}"))?;
    let mut mf = std::fs::File::create(tier_dir.join("manifest.json"))
        .map_err(|e| format!("manifest write: {e}"))?;
    mf.write_all(text.as_bytes())
        .map_err(|e| format!("manifest write: {e}"))?;
    Ok(())
}

/// Stage the tier. Returns the manifest (also written to
/// `<tier_dir>/manifest.json` last, after every file verifies).
pub fn stage(
    store: &mut Store,
    cfg: &ErgoConfig,
    tier_dir: &Path,
    ceiling_bytes: u64,
) -> Result<TierManifest, String> {
    let tdir = tier_dir.join("t");
    let edir = tier_dir.join("e");
    std::fs::create_dir_all(&tdir).map_err(|e| format!("mkdir tier: {e}"))?;
    std::fs::create_dir_all(&edir).map_err(|e| format!("mkdir tier: {e}"))?;

    // 1) Backbone: every tensor that is not routed-expert bulk.
    let (tensors, mut total) = stage_backbone(store, &tdir, ceiling_bytes)?;

    // 2) Experts: strided tranche filling the remaining ceiling.
    let remaining = ceiling_bytes - total;
    let per_layer_affordable = (remaining / EXPERT_BYTES) as usize / cfg.num_moe_layers();
    let per_layer = per_layer_affordable.min(cfg.num_experts);
    let stride = if per_layer > 0 {
        cfg.num_experts / per_layer.max(1)
    } else {
        cfg.num_experts
    };
    let mut experts = Vec::new();
    for layer in cfg.num_dense_blocks..cfg.num_hidden_layers {
        for i in 0..per_layer {
            let e = i * stride;
            if e >= cfg.num_experts {
                break;
            }
            if total + EXPERT_BYTES > ceiling_bytes {
                break;
            }
            experts.push(stage_expert(store, layer, e, &edir)?);
            total += EXPERT_BYTES;
        }
    }

    let manifest = TierManifest {
        ceiling_bytes,
        total_bytes: total,
        tensors,
        experts,
    };
    write_manifest(tier_dir, &manifest)?;
    Ok(manifest)
}

/// Global heat order over (layer, expert, count) triples: count
/// descending, ties by (layer, expert) ascending — the same order
/// the GPU lane's residency chooser uses, so a heat file means the
/// same thing to every consumer. Pure; unit-tested.
pub fn heat_order(counts: &[(usize, usize, u64)]) -> Vec<(usize, usize)> {
    let mut v: Vec<(usize, usize, u64)> = counts.to_vec();
    v.sort_by(|a, b| b.2.cmp(&a.2).then(a.0.cmp(&b.0)).then(a.1.cmp(&b.1)));
    v.into_iter().map(|(l, e, _)| (l, e)).collect()
}

/// Parse the route analyzer's heat file ("layer expert count"
/// lines) into (layer, expert, count) triples.
pub fn parse_heat(text: &str) -> Result<Vec<(usize, usize, u64)>, String> {
    let mut out = Vec::new();
    for (i, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let mut it = line.split_whitespace();
        let (l, e, c) = (it.next(), it.next(), it.next());
        match (l, e, c) {
            (Some(l), Some(e), Some(c)) => out.push((
                l.parse().map_err(|_| format!("heat line {}: bad layer", i + 1))?,
                e.parse().map_err(|_| format!("heat line {}: bad expert", i + 1))?,
                c.parse().map_err(|_| format!("heat line {}: bad count", i + 1))?,
            )),
            _ => return Err(format!("heat line {}: want 'layer expert count'", i + 1)),
        }
    }
    Ok(out)
}

/// Heat-chosen staging (wave-2 step 3): like `stage`, but the
/// expert tranche is chosen by MEASURED routing heat (global
/// order) instead of stride, filling the same ceiling. With
/// `backbone = false` no backbone is staged — an experts-only
/// shelf (the Sabrent's shape: a third reader for hot experts,
/// attached via the store's second tier slot).
pub fn stage_heat(
    store: &mut Store,
    cfg: &ErgoConfig,
    tier_dir: &Path,
    ceiling_bytes: u64,
    counts: &[(usize, usize, u64)],
    backbone: bool,
) -> Result<TierManifest, String> {
    let tdir = tier_dir.join("t");
    let edir = tier_dir.join("e");
    std::fs::create_dir_all(&tdir).map_err(|e| format!("mkdir tier: {e}"))?;
    std::fs::create_dir_all(&edir).map_err(|e| format!("mkdir tier: {e}"))?;

    let (tensors, mut total) = if backbone {
        stage_backbone(store, &tdir, ceiling_bytes)?
    } else {
        (Vec::new(), 0)
    };
    let mut experts = Vec::new();
    for (layer, e) in heat_order(counts) {
        if layer < cfg.num_dense_blocks || layer >= cfg.num_hidden_layers || e >= cfg.num_experts {
            continue; // heat from another shape: not ours to stage
        }
        if total + EXPERT_BYTES > ceiling_bytes {
            break;
        }
        experts.push(stage_expert(store, layer, e, &edir)?);
        total += EXPERT_BYTES;
    }
    let manifest = TierManifest {
        ceiling_bytes,
        total_bytes: total,
        tensors,
        experts,
    };
    write_manifest(tier_dir, &manifest)?;
    Ok(manifest)
}

/// Load a staged tier's manifest, if one stands.
pub fn load_manifest(tier_dir: &Path) -> Option<TierManifest> {
    let text = std::fs::read_to_string(tier_dir.join("manifest.json")).ok()?;
    serde_json::from_str(&text).ok()
}

pub fn tier_file(tier_dir: &Path, rel: &str) -> PathBuf {
    tier_dir.join(rel)
}

/// Seek helper kept for callers that stream a tier file from an offset.
pub fn read_at(path: &Path, off: u64, buf: &mut [u8]) -> std::io::Result<()> {
    let mut f = std::fs::File::open(path)?;
    f.seek(SeekFrom::Start(off))?;
    f.read_exact(buf)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expert_bulk_names_are_the_four_bulk_tensors() {
        assert!(is_expert_bulk("layers.3.feed_forward.up_proj"));
        assert!(is_expert_bulk("layers.3.feed_forward.down_proj_scale"));
        assert!(!is_expert_bulk("layers.3.feed_forward.shared_up_proj"));
        assert!(!is_expert_bulk("layers.0.feed_forward.up.weight"));
        assert!(!is_expert_bulk("output.weight"));
    }

    #[test]
    fn expert_size_matches_checkpoint_anatomy() {
        // 16,777,216 + 1,048,576 + 16,777,216 + 1,048,576
        assert_eq!(EXPERT_BYTES, 35_651_584);
    }

    #[test]
    fn fnv_is_deterministic_and_sensitive() {
        let a = fnv1a64(b"kingdom", FNV_SEED);
        assert_eq!(a, fnv1a64(b"kingdom", FNV_SEED));
        assert_ne!(a, fnv1a64(b"kingdon", FNV_SEED));
    }

    #[test]
    fn heat_order_is_global_count_desc_ties_by_layer_expert() {
        let counts = vec![
            (3, 10, 50),
            (1, 200, 90),
            (3, 4, 50), // ties with (3,10): lower expert first
            (1, 7, 90), // ties with (1,200): lower expert first
            (2, 0, 5),
        ];
        assert_eq!(
            heat_order(&counts),
            vec![(1, 7), (1, 200), (3, 4), (3, 10), (2, 0)]
        );
    }

    #[test]
    fn parse_heat_reads_analyzer_lines() {
        let got = parse_heat("1 7 90\n1 200 90\n\n63 255 3\n").unwrap();
        assert_eq!(got, vec![(1, 7, 90), (1, 200, 90), (63, 255, 3)]);
        assert!(parse_heat("1 7\n").is_err());
        assert!(parse_heat("x y z\n").is_err());
    }

    #[test]
    fn manifest_paths_are_relative_so_the_vault_can_move() {
        // The two-shelf design (2026-12-21): the vault's home is
        // whatever directory the store is opened on, so a tier staged
        // against one home must serve any home of the same
        // checkpoint. That holds only while every path in the
        // manifest stays relative to the tier directory.
        let m = TierManifest {
            ceiling_bytes: 0,
            total_bytes: 0,
            tensors: vec![TierTensor {
                name: "output.weight".into(),
                file: "t/output.weight".into(),
                bytes: 0,
                checksum: 0,
            }],
            experts: vec![TierExpert {
                layer: 1,
                expert: 0,
                file: "e/L1E0.bin".into(),
                checksum: 0,
            }],
        };
        for t in &m.tensors {
            assert!(t.file.starts_with("t/"), "tensor path not tier-relative: {}", t.file);
            assert!(!Path::new(&t.file).is_absolute());
        }
        for e in &m.experts {
            assert!(e.file.starts_with("e/"), "expert path not tier-relative: {}", e.file);
            assert!(!Path::new(&e.file).is_absolute());
        }
    }
}
