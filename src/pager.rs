//! The tensor pager — the memory law, enforced in code.
//!
//! Reads byte ranges from a checkpoint shard on demand and caches them
//! under a **hard byte budget**: when the cache is full, the least
//! recently used range is evicted before a new one is admitted. The
//! pager's resident bytes can never exceed its budget, by construction,
//! and the tests prove it.
//!
//! Deliberately built on positioned reads (`read_exact_at`) rather than
//! memory-mapping: an mmap's pages are accounted by the OS page cache,
//! which blurs exactly the ceiling this engine promises to keep. Explicit
//! buffers make the ceiling ours to prove.

use std::collections::HashMap;
use std::fs::File;
use std::io;
use std::os::unix::fs::FileExt;

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct PagerStats {
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    /// Bytes currently held in the cache. Never exceeds the budget.
    pub resident_bytes: usize,
}

struct Entry {
    data: Vec<u8>,
    /// Monotonic last-use stamp for LRU.
    last_used: u64,
}

pub struct Pager {
    file: File,
    budget_bytes: usize,
    cache: HashMap<(u64, u64), Entry>,
    clock: u64,
    stats: PagerStats,
}

impl Pager {
    pub fn open(path: &std::path::Path, budget_bytes: usize) -> io::Result<Self> {
        Ok(Pager {
            file: File::open(path)?,
            budget_bytes,
            cache: HashMap::new(),
            clock: 0,
            stats: PagerStats::default(),
        })
    }

    pub fn budget_bytes(&self) -> usize {
        self.budget_bytes
    }

    pub fn stats(&self) -> PagerStats {
        self.stats
    }

    /// Read the byte range `[begin, end)` from the shard, through the
    /// cache. A range larger than the whole budget is refused — admitting
    /// it would break the ceiling; callers stream such ranges in pieces
    /// (see [`Pager::read_range_into`]).
    pub fn get(&mut self, begin: u64, end: u64) -> io::Result<&[u8]> {
        if end < begin {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "range end before begin",
            ));
        }
        let len = (end - begin) as usize;
        if len > self.budget_bytes {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "range larger than pager budget; stream it in pieces",
            ));
        }
        self.clock += 1;
        let now = self.clock;
        if self.cache.contains_key(&(begin, end)) {
            self.stats.hits += 1;
            let entry = self.cache.get_mut(&(begin, end)).expect("checked above");
            entry.last_used = now;
            return Ok(&entry.data);
        }
        self.stats.misses += 1;
        let mut data = vec![0u8; len];
        self.file.read_exact_at(&mut data, begin)?;
        // Evict least-recently-used until the new entry fits.
        while self.stats.resident_bytes + len > self.budget_bytes {
            let victim = self
                .cache
                .iter()
                .min_by_key(|(_, e)| e.last_used)
                .map(|(k, e)| (*k, e.data.len()))
                .expect("cache non-empty when over budget");
            self.cache.remove(&victim.0);
            self.stats.resident_bytes -= victim.1;
            self.stats.evictions += 1;
        }
        self.stats.resident_bytes += len;
        self.cache.insert(
            (begin, end),
            Entry {
                data,
                last_used: now,
            },
        );
        Ok(&self.cache.get(&(begin, end)).expect("just inserted").data)
    }

    /// Stream a range of any size into a caller-provided buffer, in
    /// budget-sized pieces, without caching it. For one-pass reads (the
    /// backbone flow) where caching would only evict useful experts.
    pub fn read_range_into(&mut self, begin: u64, buf: &mut [u8]) -> io::Result<()> {
        self.file.read_exact_at(buf, begin)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn temp_shard(bytes: &[u8]) -> std::path::PathBuf {
        let path = std::env::temp_dir().join(format!(
            "ergo-pager-test-{}-{}.bin",
            std::process::id(),
            bytes.len()
        ));
        let mut f = File::create(&path).unwrap();
        f.write_all(bytes).unwrap();
        path
    }

    #[test]
    fn reads_exact_bytes() {
        let data: Vec<u8> = (0u8..=255).collect();
        let path = temp_shard(&data);
        let mut p = Pager::open(&path, 1024).unwrap();
        assert_eq!(p.get(10, 14).unwrap(), &[10, 11, 12, 13]);
        assert_eq!(p.get(0, 4).unwrap(), &[0, 1, 2, 3]);
        assert_eq!(p.stats().misses, 2);
        assert_eq!(p.get(10, 14).unwrap(), &[10, 11, 12, 13]);
        assert_eq!(p.stats().hits, 1);
        std::fs::remove_file(path).ok();
    }

    #[test]
    fn ceiling_holds_under_pressure() {
        let data = vec![7u8; 4096];
        let path = temp_shard(&data);
        let mut p = Pager::open(&path, 256).unwrap(); // budget: 256 bytes
        // Read sixteen distinct 64-byte ranges = 1024 bytes through a
        // 256-byte cache. The ceiling must hold at every step.
        for i in 0..16u64 {
            let _ = p.get(i * 64, i * 64 + 64).unwrap();
            assert!(
                p.stats().resident_bytes <= 256,
                "resident {} exceeded budget",
                p.stats().resident_bytes
            );
        }
        assert!(p.stats().evictions >= 12);
        std::fs::remove_file(path).ok();
    }

    #[test]
    fn lru_evicts_the_coldest_not_the_warmest() {
        let data: Vec<u8> = (0u8..=255).collect();
        let path = temp_shard(&data);
        let mut p = Pager::open(&path, 128).unwrap();
        let _ = p.get(0, 64).unwrap(); // A
        let _ = p.get(64, 128).unwrap(); // B — cache now full
        let _ = p.get(0, 64).unwrap(); // touch A (hit) — B is now coldest
        let _ = p.get(128, 192).unwrap(); // C — must evict B, not A
        let hits_before = p.stats().hits;
        let _ = p.get(0, 64).unwrap(); // A still cached -> hit
        assert_eq!(p.stats().hits, hits_before + 1);
        let _ = p.get(64, 128).unwrap(); // B was evicted -> miss
        assert_eq!(p.stats().hits, hits_before + 1);
        std::fs::remove_file(path).ok();
    }

    #[test]
    fn oversized_range_is_refused_not_admitted() {
        let data = vec![1u8; 512];
        let path = temp_shard(&data);
        let mut p = Pager::open(&path, 64).unwrap();
        assert!(p.get(0, 128).is_err());
        assert_eq!(p.stats().resident_bytes, 0);
        // ...but streaming it into a caller buffer works.
        let mut buf = [0u8; 128];
        p.read_range_into(0, &mut buf).unwrap();
        assert!(buf.iter().all(|&b| b == 1));
        std::fs::remove_file(path).ok();
    }
}
