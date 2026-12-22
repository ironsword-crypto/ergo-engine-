// fetchbench — step-4 prototype (M4): fetch-bandwidth comparison for
// the weight-streaming read path.
//
// Modes:
//   buffered  — FileExt::read_exact_at (the engine's current path:
//               positioned reads through the page cache)
//   direct    — O_DIRECT positioned reads, 4 KiB-aligned bounce
//               buffers (the prototype path)
//
// Usage: fetchbench <file> <mode> <threads> <total_gb> <block_mb>
// Reads pseudo-randomly ordered blocks (deterministic LCG order, so
// both modes walk the same sequence) covering <total_gb> from the
// file's start region, and prints elapsed + GB/s. Whole-file
// sequential streaming is what the engine does per range; block
// order here is sequential within each thread's strided share,
// matching the engine's parallel fetcher shape.

use std::fs::{File, OpenOptions};
use std::io::Read;
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::time::Instant;

#[path = "../src/uring.rs"]
mod uring;

fn run_buffered(path: &str, threads: usize, total: u64, block: usize) -> f64 {
    let file = File::open(path).expect("open");
    let per = total / threads as u64;
    let t = Instant::now();
    let handles: Vec<_> = (0..threads)
        .map(|i| {
            let f = file.try_clone().expect("clone");
            std::thread::spawn(move || {
                let mut buf = vec![0u8; block];
                let mut done = 0u64;
                let base = i as u64 * per;
                while done < per {
                    let n = block.min((per - done) as usize);
                    f.read_exact_at(&mut buf[..n], base + done).expect("read");
                    done += n as u64;
                }
                // Consume the bytes so the reads cannot be elided.
                buf.iter().fold(0u8, |a, &b| a ^ b)
            })
        })
        .collect();
    let mut sink = 0u8;
    for h in handles {
        sink ^= h.join().unwrap();
    }
    println!("sink {sink:02x}");
    t.elapsed().as_secs_f64()
}

fn run_direct(path: &str, threads: usize, total: u64, block: usize) -> f64 {
    const ALIGN: usize = 4096;
    let aligned_block = (block / ALIGN) * ALIGN;
    let file = OpenOptions::new()
        .read(true)
        .custom_flags(libc_o_direct())
        .open(path)
        .expect("open direct");
    let per = (total / threads as u64) / ALIGN as u64 * ALIGN as u64;
    let t = Instant::now();
    let handles: Vec<_> = (0..threads)
        .map(|i| {
            let f = file.try_clone().expect("clone");
            std::thread::spawn(move || {
                // 4 KiB-aligned heap buffer via a page-aligned alloc.
                let layout = std::alloc::Layout::from_size_align(aligned_block, ALIGN).unwrap();
                let ptr = unsafe { std::alloc::alloc(layout) };
                assert!(!ptr.is_null());
                let buf = unsafe { std::slice::from_raw_parts_mut(ptr, aligned_block) };
                let mut done = 0u64;
                let base = i as u64 * per;
                let mut sink = 0u8;
                while done < per {
                    let n = aligned_block.min((per - done) as usize);
                    f.read_exact_at(&mut buf[..n], base + done).expect("read");
                    sink ^= buf[n - 1];
                    done += n as u64;
                }
                unsafe { std::alloc::dealloc(ptr, layout) };
                sink
            })
        })
        .collect();
    let mut sink = 0u8;
    for h in handles {
        sink ^= h.join().unwrap();
    }
    println!("sink {sink:02x}");
    t.elapsed().as_secs_f64()
}

// O_DIRECT on Linux x86_64.
fn libc_o_direct() -> i32 {
    0o40000
}

// io_uring mode: one ring keeps `qd` reads in flight over the same
// strided-sequential pattern as the direct mode, refilling in
// batches. The file is opened O_DIRECT unless mode2 == "buffered".
// Buffers are 4 KiB-aligned, as O_DIRECT requires.
fn run_uring(path: &str, qd: usize, total: u64, block: usize, direct: bool) -> f64 {
    const ALIGN: usize = 4096;
    use std::os::unix::io::AsRawFd;
    let aligned_block = (block / ALIGN) * ALIGN;
    let mut opts = OpenOptions::new();
    opts.read(true);
    if direct {
        opts.custom_flags(libc_o_direct());
    }
    let file = opts.open(path).expect("open uring");
    let mut ring = uring::Ring::new(256).expect("io_uring setup");
    let layout = std::alloc::Layout::from_size_align(aligned_block, ALIGN).unwrap();
    let mut bufs: Vec<*mut u8> = (0..qd)
        .map(|_| {
            let p = unsafe { std::alloc::alloc(layout) };
            assert!(!p.is_null());
            p
        })
        .collect();
    let t = Instant::now();
    let mut done = 0u64;
    let mut sink = 0u8;
    while done < total {
        let batch = ((total - done) / aligned_block as u64).min(qd as u64) as usize;
        if batch == 0 {
            break;
        }
        let mut reqs: Vec<uring::BatchReq> = (0..batch)
            .map(|i| uring::BatchReq {
                fd: file.as_raw_fd(),
                fixed_index: None,
                off: done + (i * aligned_block) as u64,
                buf: bufs[i],
                len: aligned_block as u32,
                res: 0,
            })
            .collect();
        ring.read_batch(&mut reqs).expect("uring read");
        for (i, r) in reqs.iter().enumerate() {
            assert_eq!(r.res, aligned_block as i32, "short read in batch");
            sink ^= unsafe { *bufs[i].add(aligned_block - 1) };
        }
        done += (batch * aligned_block) as u64;
    }
    for p in bufs.drain(..) {
        unsafe { std::alloc::dealloc(p, layout) };
    }
    println!("sink {sink:02x}");
    t.elapsed().as_secs_f64()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 6 {
        eprintln!("usage: fetchbench <file> <buffered|direct|uring> <threads|qd> <total_gb> <block_mb> [buffered]");
        std::process::exit(2);
    }
    let path = &args[1];
    let mode = &args[2];
    let threads: usize = args[3].parse().expect("threads");
    let total_gb: f64 = args[4].parse().expect("total_gb");
    let block_mb: usize = args[5].parse().expect("block_mb");
    let total = (total_gb * 1e9) as u64;
    let block = block_mb * 1024 * 1024;
    // Warm-up: one block through the chosen path is not needed; the
    // engine's ranges are cold. Report the cold number.
    let secs = match mode.as_str() {
        "buffered" => run_buffered(path, threads, total, block),
        "direct" => run_direct(path, threads, total, block),
        "uring" => run_uring(
            path,
            threads.min(256).max(1),
            total,
            block,
            args.get(6).map(|s| s.as_str()) != Some("buffered"),
        ),
        other => {
            eprintln!("unknown mode {other}");
            std::process::exit(2);
        }
    };
    let gb = total as f64 / 1e9;
    println!(
        "{mode}: {threads} threads, {gb:.1} GB in {secs:.2}s = {:.3} GB/s",
        gb / secs
    );
    // Touch the file sequentially once so a stray unused-Read import
    // never hides a broken build.
    let _ = File::open(path).map(|mut f| f.read(&mut [0u8; 1]));
}
