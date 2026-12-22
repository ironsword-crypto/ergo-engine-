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
use std::fs::{File, OpenOptions};
use std::io::{self, Read};
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

pub struct Store {
    dir: PathBuf,
    index: Index,
    headers: HashMap<String, ShardHeader>,
    files: HashMap<String, Arc<File>>,
    tier_dir: Option<PathBuf>,
    tier: Option<TierManifest>,
    tier_files: HashMap<String, Arc<File>>,
    /// Second shelf (wave-2 step 3): an experts-only tier on
    /// another device (the Sabrent's shape). Consulted for expert
    /// slices only, after the main tier; backbone tensors never
    /// resolve here.
    tier2_dir: Option<PathBuf>,
    tier2: Option<TierManifest>,
    tier2_files: HashMap<String, Arc<File>>,
    stripe: Option<Arc<StripeLayout>>,
}

/// A staged dense-set stripe (see stripe.rs): the manifest plus
/// the two leg files. Registered globally by leg A's path so the
/// read path can recognise a striped tensor's virtual location
/// (which rides on leg A's handle) and translate it.
pub struct StripeLayout {
    manifest: crate::stripe::StripeManifest,
    leg_a: Arc<File>,
    leg_b: Arc<File>,
}

fn stripe_registry() -> &'static Mutex<HashMap<PathBuf, Arc<StripeLayout>>> {
    static REG: OnceLock<Mutex<HashMap<PathBuf, Arc<StripeLayout>>>> = OnceLock::new();
    REG.get_or_init(|| Mutex::new(HashMap::new()))
}

fn stripe_layout_for(file: &Arc<File>) -> Option<Arc<StripeLayout>> {
    let path = std::fs::read_link(format!("/proc/self/fd/{}", file.as_raw_fd())).ok()?;
    stripe_registry().lock().unwrap().get(&path).cloned()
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
            tier2_dir: None,
            tier2: None,
            tier2_files: HashMap::new(),
            stripe: None,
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

    /// Attach the second shelf (experts only — see the field
    /// note). Its manifest's tensor list is ignored by design.
    pub fn attach_tier2(&mut self, tier_dir: &Path) -> Result<(), String> {
        let manifest = crate::tier::load_manifest(tier_dir)
            .ok_or_else(|| format!("no tier manifest at {}", tier_dir.display()))?;
        self.tier2_dir = Some(tier_dir.to_path_buf());
        self.tier2 = Some(manifest);
        Ok(())
    }

    pub fn tier2_attached(&self) -> bool {
        self.tier2.is_some()
    }

    /// Attach a staged dense-set stripe (see stripe.rs). Striped
    /// tensors are then served through the interleave, ahead of
    /// the tier and checkpoint copies.
    pub fn attach_stripe(&mut self, dir_a: &Path, dir_b: &Path) -> Result<(), String> {
        let manifest = crate::stripe::load_manifest(dir_a)
            .ok_or_else(|| format!("no stripe manifest at {}", dir_a.display()))?;
        let leg_a = Arc::new(
            File::open(dir_a.join(&manifest.leg_a_file))
                .map_err(|e| format!("stripe leg A open: {e}"))?,
        );
        let leg_b = Arc::new(
            File::open(dir_b.join(&manifest.leg_b_file))
                .map_err(|e| format!("stripe leg B open: {e}"))?,
        );
        let layout = Arc::new(StripeLayout {
            manifest,
            leg_a,
            leg_b,
        });
        let key = std::fs::read_link(format!(
            "/proc/self/fd/{}",
            layout.leg_a.as_raw_fd()
        ))
        .map_err(|e| format!("stripe leg A path: {e}"))?;
        stripe_registry()
            .lock()
            .unwrap()
            .insert(key, layout.clone());
        self.stripe = Some(layout);
        Ok(())
    }

    pub fn stripe_attached(&self) -> bool {
        self.stripe.is_some()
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

    fn tier2_file(&mut self, rel: &str) -> io::Result<Arc<File>> {
        if let Some(f) = self.tier2_files.get(rel) {
            return Ok(f.clone());
        }
        let dir = self.tier2_dir.as_ref().expect("tier2 attached");
        let f = Arc::new(File::open(dir.join(rel))?);
        self.tier2_files.insert(rel.to_string(), f.clone());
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
        // Stripe overlay: a striped copy of this tensor wins over
        // both the tier and the checkpoint. The location is
        // virtual — leg A's handle at the tensor's virtual base;
        // the read path translates it through the interleave.
        if let Some(layout) = &self.stripe {
            if let Some(t) = layout.manifest.tensor(name) {
                let mut tinfo = info.clone();
                tinfo.begin = 0;
                tinfo.end = t.len;
                return Ok((layout.leg_a.clone(), t.vbase, tinfo));
            }
        }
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

    /// If a shelf holds this expert, its four slice locations
    /// inside the staged expert file: (up, up_scale, down,
    /// down_scale), each base pointing at the section's first
    /// byte. The main tier is consulted first, then the second
    /// shelf (wave-2 step 3); an expert staged on both is served
    /// from the main tier.
    pub fn expert_slice_locs(
        &mut self,
        layer: usize,
        expert: usize,
    ) -> Option<(crate::model::Loc, crate::model::Loc, crate::model::Loc, crate::model::Loc)> {
        let (rel, second) = {
            let hit = self.tier.as_ref().and_then(|tier| {
                tier.experts
                    .iter()
                    .find(|x| x.layer == layer && x.expert == expert)
                    .map(|entry| (entry.file.clone(), false))
            });
            match hit {
                Some(h) => h,
                None => self.tier2.as_ref().and_then(|tier| {
                    tier.experts
                        .iter()
                        .find(|x| x.layer == layer && x.expert == expert)
                        .map(|entry| (entry.file.clone(), true))
                })?,
            }
        };
        let file = if second {
            self.tier2_file(&rel).ok()?
        } else {
            self.tier_file(&rel).ok()?
        };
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
        if stripe_layout_for(&file).is_some() {
            // Striped tensors must go through the translating read
            // path — a raw read of the anchor handle would return
            // leg A's bytes, not the tensor's.
            let mut done = 0u64;
            while done < buf.len() as u64 {
                let n = ((buf.len() as u64 - done) as usize).min(16 * 1024 * 1024);
                read_exact_direct(&file, &mut buf[done as usize..done as usize + n], begin + done)
                    .map_err(|e| format!("read {name}: {e}"))?;
                done += n as u64;
            }
            return Ok(buf);
        }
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

// ---------------------------------------------------------------------
// O_DIRECT fetch path (M4 step 4, 2026-12-22; DEFAULT ON since
// the fetch programme's step 1, 2026-12-22 — the King's build
// order, after a clean confirming run reproduced Gate 3 exact at
// the programme's best rate family).
//
// Measured motive (tools/fetchbench.rs, desktop, 16 MiB blocks):
// a single buffered positioned-read stream sustains only ~0.39 GB/s
// on BOTH NVMe shelves, while the same stream through O_DIRECT
// sustains 1.73 GB/s (vault) and 2.59 GB/s (project) — the buffered
// path, not the drives, is the choke. The hot read sites in
// model.rs route through read_exact_direct(): each read is served
// by an O_DIRECT "twin" of the same file (opened lazily, cached
// per path), with the range expanded to 4096-byte alignment and
// the wanted slice copied out of an aligned bounce buffer. Any
// failure (no twin, unaligned tail at EOF, short read) falls back
// to the plain buffered read, so the bytes returned are always
// exactly the requested range — the two paths are bit-identical
// by construction, and Gate 3 A/B is the empirical proof.
// ERGO_DIRECT_IO=0 (or off/no) restores the buffered-only path.
// ---------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
const O_DIRECT_FLAG: i32 = 0o0040000;
#[cfg(target_arch = "aarch64")]
const O_DIRECT_FLAG: i32 = 0o0200000;
#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
const O_DIRECT_FLAG: i32 = 0;

const DIRECT_ALIGN: u64 = 4096;

fn direct_io_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| match std::env::var("ERGO_DIRECT_IO") {
        Ok(v) => !(v == "0" || v.eq_ignore_ascii_case("off") || v.eq_ignore_ascii_case("no")),
        Err(_) => true,
    })
}

fn direct_twin(file: &Arc<File>) -> Option<Arc<File>> {
    if O_DIRECT_FLAG == 0 {
        return None;
    }
    static TWINS: OnceLock<Mutex<HashMap<PathBuf, Arc<File>>>> = OnceLock::new();
    let twins = TWINS.get_or_init(|| Mutex::new(HashMap::new()));
    let path = std::fs::read_link(format!("/proc/self/fd/{}", file.as_raw_fd())).ok()?;
    if let Some(f) = twins.lock().unwrap().get(&path) {
        return Some(f.clone());
    }
    let f = OpenOptions::new()
        .read(true)
        .custom_flags(O_DIRECT_FLAG)
        .open(&path)
        .ok()?;
    let arc = Arc::new(f);
    twins.lock().unwrap().insert(path, arc.clone());
    Some(arc)
}

fn read_direct_aligned(file: &File, buf: &mut [u8], off: u64) -> io::Result<()> {
    let a = DIRECT_ALIGN;
    let len = buf.len() as u64;
    let a_off = off & !(a - 1);
    let a_end = (off + len + a - 1) & !(a - 1);
    let a_len = (a_end - a_off) as usize;
    // A 4096-aligned window inside a slightly larger heap buffer —
    // address arithmetic only, no unsafe.
    let mut raw = vec![0u8; a_len + (a as usize - 1)];
    let addr = raw.as_ptr() as usize;
    let pad = (a as usize - (addr % a as usize)) % a as usize;
    let bounce = &mut raw[pad..pad + a_len];
    file.read_exact_at(bounce, a_off)?;
    let skip = (off - a_off) as usize;
    buf.copy_from_slice(&bounce[skip..skip + buf.len()]);
    Ok(())
}

/// Positioned read with the O_DIRECT fast path (see the section
/// note above). Signature mirrors `FileExt::read_exact_at`.
///
/// A striped tensor's location rides on leg A's handle at a
/// virtual base: such reads are translated through the interleave
/// (stripe_read) and NEVER fall through to a raw read of the
/// anchor — leg A's raw bytes are not the tensor's bytes.
pub fn read_exact_direct(file: &Arc<File>, buf: &mut [u8], off: u64) -> io::Result<()> {
    if let Some(layout) = stripe_layout_for(file) {
        return stripe_read(&layout, buf, off);
    }
    read_one(file, buf, off)
}

/// The single-file read: O_DIRECT twin when enabled, buffered
/// fallback on any failure. Stripe leg reads come through here
/// directly (leg handles are real files, not anchors).
fn read_one(file: &Arc<File>, buf: &mut [u8], off: u64) -> io::Result<()> {
    if direct_io_enabled() {
        if let Some(twin) = direct_twin(file) {
            if read_direct_aligned(&twin, buf, off).is_ok() {
                return Ok(());
            }
        }
    }
    file.read_exact_at(buf, off)
}

/// Serve a read from a striped tensor's virtual location: find
/// the tensor span, decompose into interleave pieces, and serve
/// the two legs concurrently when a read spans both.
fn stripe_read(layout: &StripeLayout, buf: &mut [u8], off: u64) -> io::Result<()> {
    let m = &layout.manifest;
    let len = buf.len() as u64;
    let t = m
        .tensors
        .iter()
        .find(|t| off >= t.vbase && off + len <= t.vbase + t.len)
        .ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidInput, "read outside striped tensors")
        })?;
    let pieces = crate::stripe::pieces(t, m.block_bytes, off - t.vbase, len);
    if pieces.iter().all(|p| p.leg_a) || pieces.iter().all(|p| !p.leg_a) {
        for p in &pieces {
            let leg = if p.leg_a { &layout.leg_a } else { &layout.leg_b };
            read_one(leg, &mut buf[p.buf_off..p.buf_off + p.len], p.leg_off)?;
        }
        return Ok(());
    }
    // Carve the buffer into per-piece slices, then serve each leg
    // on its own thread so both drives work the same read.
    let mut a_parts: Vec<(&mut [u8], u64)> = Vec::new();
    let mut b_parts: Vec<(&mut [u8], u64)> = Vec::new();
    let mut rest = buf;
    for p in &pieces {
        let (head, tail) = std::mem::take(&mut rest).split_at_mut(p.len);
        rest = tail;
        if p.leg_a {
            a_parts.push((head, p.leg_off));
        } else {
            b_parts.push((head, p.leg_off));
        }
    }
    let leg_a = layout.leg_a.clone();
    let leg_b = layout.leg_b.clone();
    std::thread::scope(|s| {
        let ha = s.spawn(move || {
            for (slice, o) in a_parts {
                read_one(&leg_a, slice, o)?;
            }
            Ok::<(), io::Error>(())
        });
        let hb = s.spawn(move || {
            for (slice, o) in b_parts {
                read_one(&leg_b, slice, o)?;
            }
            Ok::<(), io::Error>(())
        });
        let ra = ha.join().map_err(|_| io::Error::new(io::ErrorKind::Other, "stripe leg A thread"))?;
        let rb = hb.join().map_err(|_| io::Error::new(io::ErrorKind::Other, "stripe leg B thread"))?;
        ra.and(rb)
    })
}

// ---------------------------------------------------------------------
// io_uring batch fetch (M4 fetch programme, step 2, 2026-12-22).
//
// read_batch_direct() serves a whole list of ranges in ONE
// submission batch: every range is staged through an aligned
// bounce buffer on its file's O_DIRECT twin (the same construction
// as read_exact_direct), all reads are in flight together on one
// shared ring, and the wanted slices are copied out on completion.
// Any failure anywhere — no ring, no twin, a short or errored
// read — falls back to serving every range through
// read_exact_direct, so the bytes delivered are exactly the
// requested ranges either way. Gated by ERGO_URING (default off
// until the desktop bench + Gate 3 A/B rule on it).
// ---------------------------------------------------------------------

pub fn uring_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| match std::env::var("ERGO_URING") {
        Ok(v) => !(v == "0" || v.eq_ignore_ascii_case("off") || v.eq_ignore_ascii_case("no")),
        Err(_) => false,
    })
}

/// One range of a batch read. Caller contract (the same one
/// io_uring itself imposes): `ptr..ptr+len` must be a valid,
/// exclusively-owned buffer that stays alive and unaliased until
/// `read_batch_direct` returns.
pub struct BatchRange {
    pub file: Arc<File>,
    pub off: u64,
    pub ptr: *mut u8,
    pub len: usize,
}

unsafe impl Send for BatchRange {}

struct AlignedBuf {
    ptr: *mut u8,
    layout: std::alloc::Layout,
}

impl AlignedBuf {
    fn new(len: usize) -> io::Result<Self> {
        let layout = std::alloc::Layout::from_size_align(len.max(1), DIRECT_ALIGN as usize)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
        let ptr = unsafe { std::alloc::alloc(layout) };
        if ptr.is_null() {
            return Err(io::Error::new(io::ErrorKind::OutOfMemory, "aligned alloc"));
        }
        Ok(AlignedBuf { ptr, layout })
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        unsafe { std::alloc::dealloc(self.ptr, self.layout) }
    }
}

fn with_ring<T>(f: impl FnOnce(&mut crate::uring::Ring) -> io::Result<T>) -> io::Result<T> {
    static STATE: OnceLock<Mutex<(bool, Option<crate::uring::Ring>)>> = OnceLock::new();
    let state = STATE.get_or_init(|| Mutex::new((false, None)));
    let mut guard = state.lock().unwrap();
    if guard.1.is_none() {
        if guard.0 {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "io_uring unavailable (earlier setup failed)",
            ));
        }
        guard.0 = true;
        guard.1 = Some(crate::uring::Ring::new(256)?);
    }
    f(guard.1.as_mut().unwrap())
}

fn read_batch_uring(ranges: &[BatchRange]) -> io::Result<()> {
    struct Stage {
        bounce: AlignedBuf,
        skip: usize,
        dst: *mut u8,
        len: usize,
    }
    let mut stages: Vec<Stage> = Vec::with_capacity(ranges.len());
    let mut reqs: Vec<crate::uring::BatchReq> = Vec::with_capacity(ranges.len());
    for r in ranges {
        let twin = direct_twin(&r.file)
            .ok_or_else(|| io::Error::new(io::ErrorKind::Other, "no direct twin"))?;
        let a = DIRECT_ALIGN;
        let a_off = r.off & !(a - 1);
        let a_end = (r.off + r.len as u64 + a - 1) & !(a - 1);
        let a_len = (a_end - a_off) as usize;
        if a_len > u32::MAX as usize {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "range too large"));
        }
        let bounce = AlignedBuf::new(a_len)?;
        reqs.push(crate::uring::BatchReq {
            fd: twin.as_raw_fd(),
            fixed_index: None,
            off: a_off,
            buf: bounce.ptr,
            len: a_len as u32,
            res: 0,
        });
        stages.push(Stage {
            bounce,
            skip: (r.off - a_off) as usize,
            dst: r.ptr,
            len: r.len,
        });
    }
    with_ring(|ring| ring.read_batch(&mut reqs))?;
    for s in &stages {
        unsafe {
            std::ptr::copy_nonoverlapping(s.bounce.ptr.add(s.skip), s.dst, s.len);
        }
    }
    Ok(())
}

/// Serve a batch of ranges (see the section note). With ERGO_URING
/// set, the batch flies together on the ring; otherwise — and on
/// any ring failure — each range is served by read_exact_direct.
pub fn read_batch_direct(ranges: &[BatchRange]) -> io::Result<()> {
    if ranges.is_empty() {
        return Ok(());
    }
    if uring_enabled() && read_batch_uring(ranges).is_ok() {
        return Ok(());
    }
    for r in ranges {
        let buf = unsafe { std::slice::from_raw_parts_mut(r.ptr, r.len) };
        read_exact_direct(&r.file, buf, r.off)?;
    }
    Ok(())
}

#[cfg(test)]
mod direct_io_tests {
    use super::*;
    use std::io::Write;

    /// The aligned direct read must return exactly the requested
    /// bytes for unaligned interior ranges, and read_exact_direct
    /// must stay correct even for a range ending at EOF (where the
    /// aligned expansion overruns the file and the buffered
    /// fallback serves the read).
    #[test]
    fn direct_reads_match_buffered() {
        let dir = std::env::current_dir().unwrap().join("target");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("test-direct-io.bin");
        let n = 100_003usize;
        let data: Vec<u8> = (0..n).map(|i| ((i * 7 + 3) % 251) as u8).collect();
        {
            let mut f = File::create(&path).unwrap();
            f.write_all(&data).unwrap();
        }
        let plain = Arc::new(File::open(&path).unwrap());
        // Interior ranges through the raw aligned path.
        for (off, len) in [(0u64, 8192usize), (13, 5000), (999, 1), (4096, 4096)] {
            let mut got = vec![0u8; len];
            read_direct_aligned(&plain, &mut got, off)
                .unwrap_or_else(|e| panic!("direct read at {off}+{len}: {e}"));
            assert_eq!(got, data[off as usize..off as usize + len], "range {off}+{len}");
        }
        // EOF-ending range through the public helper (env-independent:
        // with no twin it is the buffered read; with a twin the direct
        // attempt overruns EOF and the fallback must still deliver).
        let (off, len) = (95_000u64, 5_003usize);
        let mut got = vec![0u8; len];
        read_exact_direct(&plain, &mut got, off).unwrap();
        assert_eq!(got, data[off as usize..off as usize + len]);
        std::fs::remove_file(&path).ok();
    }
}
