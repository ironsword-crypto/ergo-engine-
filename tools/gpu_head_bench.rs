//! gpu_head_bench — GPU-lane M1: the head-projection proof.
//!
//! Runs the GPU matvec kernel over the REAL output head (the
//! checkpoint's own BF16 bytes, read through the engine's store)
//! against a REAL activation captured from the CPU engine itself
//! (ERGO_DUMP_HEAD_X during a `forward` run), and compares the
//! GPU logits against the CPU engine's own logits for the same
//! call — bitwise. Timings: one-time residency (upload + first
//! call), per-call GPU wall (x upload + dispatch + readback), and
//! a threaded CPU replica of matvec_bf16_mem on the same inputs.
//!
//! Usage: gpu_head_bench <ckpt_dir> <dump_prefix> <call_idx> [reps]
//!
//! The verdict this bench exists to give: EXACT (bitwise equal)
//! or the precise shape of the difference. Anything short of
//! exact means the kernel does not carry traffic.

use std::time::Instant;

use ergo_engine::config::ErgoConfig;
use ergo_engine::gpu::{GpuLane, GpuMatvec, KernelKind, vram_used, VRAM_BUDGET_BYTES};
use ergo_engine::store::{read_exact_direct, Store};

fn read_f32_file(path: &str) -> Vec<f32> {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    assert!(bytes.len() % 4 == 0, "{path}: not a whole number of f32");
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn top1(v: &[f32]) -> (usize, f32) {
    let mut best = 0usize;
    let mut bestv = f32::NEG_INFINITY;
    for (i, &x) in v.iter().enumerate() {
        if x > bestv {
            bestv = x;
            best = i;
        }
    }
    (best, bestv)
}

/// Threaded replica of model::matvec_bf16_mem — same accumulation
/// order (rows in order, elements in order within a row), used
/// for the CPU timing comparison and cross-checked bitwise
/// against the engine's dumped logits before it is believed.
fn matvec_bf16_mem_replica(w: &[u8], rows: usize, cols: usize, x: &[f32], out: &mut [f32], threads: usize) {
    let row_bytes = cols * 2;
    let chunk_rows = rows.div_ceil(threads.max(1));
    std::thread::scope(|s| {
        let mut rest = &mut *out;
        let mut start = 0usize;
        while start < rows {
            let n = chunk_rows.min(rows - start);
            let (head, tail) = std::mem::take(&mut rest).split_at_mut(n);
            rest = tail;
            s.spawn(move || {
                let mut r = 0usize;
                while r < n {
                    let m = 64usize.min(n - r);
                    let bytes = &w[(start + r) * row_bytes..(start + r + m) * row_bytes];
                    for (i, rowb) in bytes.chunks_exact(row_bytes).enumerate() {
                        let mut acc = 0f32;
                        for (j, pair) in rowb.chunks_exact(2).enumerate() {
                            let wv = ergo_engine::store::bf16_to_f32(u16::from_le_bytes([
                                pair[0], pair[1],
                            ]));
                            acc += wv * x[j];
                        }
                        head[r + i] = acc;
                    }
                    r += m;
                }
            });
            start += n;
        }
    });
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 4 {
        eprintln!("usage: gpu_head_bench <ckpt_dir> <dump_prefix> <call_idx> [reps]");
        std::process::exit(2);
    }
    let dir = std::path::Path::new(&args[1]);
    let prefix = &args[2];
    let call_idx: usize = args[3].parse().expect("call_idx");
    let reps: usize = args.get(4).map(|s| s.parse().expect("reps")).unwrap_or(10);

    let cfg_text = std::fs::read_to_string(dir.join("config.json")).expect("config.json");
    let cfg = ErgoConfig::from_json(&cfg_text).expect("config parses");
    let (rows, cols) = (cfg.vocab_size, cfg.hidden_size);
    println!("head shape: {rows} rows x {cols} cols (BF16)");

    // The real head bytes, through the engine's own store.
    let mut store = Store::open(dir).expect("store opens");
    let (file, base, info) = store.locate("output.weight").expect("output.weight");
    let len = info.byte_len() as usize;
    assert_eq!(len, rows * cols * 2, "head byte length");
    let t = Instant::now();
    let mut head = vec![0u8; len];
    let mut done = 0u64;
    while done < len as u64 {
        let n = ((len as u64 - done) as usize).min(32 * 1024 * 1024);
        read_exact_direct(&file, &mut head[done as usize..done as usize + n], base + done)
            .expect("head read");
        done += n as u64;
    }
    println!(
        "head bytes read: {:.2} GB in {:.2} s",
        len as f64 / 1e9,
        t.elapsed().as_secs_f64()
    );

    let x = read_f32_file(&format!("{prefix}.x.{call_idx}"));
    let cpu_logits = read_f32_file(&format!("{prefix}.logits.{call_idx}"));
    assert_eq!(x.len(), cols, "activation width");
    assert_eq!(cpu_logits.len(), rows, "logits width");
    let (ct, cv) = top1(&cpu_logits);
    println!("CPU engine logits (call {call_idx}): top-1 {ct} @ {cv:.4}");

    // CPU replica: timing + a bitwise cross-check of the replica
    // itself against the engine's dump.
    let mut replica = vec![0f32; rows];
    matvec_bf16_mem_replica(&head, rows, cols, &x, &mut replica, 8);
    let replica_diff = replica
        .iter()
        .zip(&cpu_logits)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    println!(
        "CPU replica vs engine dump: {} of {} lanes differ bitwise",
        replica_diff, rows
    );
    let t = Instant::now();
    for _ in 0..reps {
        matvec_bf16_mem_replica(&head, rows, cols, &x, &mut replica, 8);
    }
    let cpu_mean = t.elapsed().as_secs_f64() / reps as f64;
    println!("CPU replica matvec: {:.1} ms mean over {reps} reps", cpu_mean * 1e3);

    // GPU lane: both kernels get their verdict — the plain WGSL
    // kernel and the precise (NoContraction) GLSL kernel.
    let lane = match GpuLane::try_new() {
        Ok(l) => l,
        Err(e) => {
            println!("GPU LANE UNAVAILABLE: {e}");
            std::process::exit(1);
        }
    };
    println!(
        "gpu: {} | max storage binding {} MiB | max buffer {} GiB",
        lane.adapter_name,
        lane.max_storage_binding / (1024 * 1024),
        lane.max_buffer_size / (1024 * 1024 * 1024)
    );
    for kind in [KernelKind::Wgsl, KernelKind::Precise] {
        run_kernel(&lane, kind, &head, rows, cols, &x, &cpu_logits, reps, cpu_mean);
    }
    drop(lane);
    run_ash(&head, rows, cols, &x, &cpu_logits, reps, cpu_mean);
}

/// The raw-Vulkan (ash) attempt: the same committed SPIR-V,
/// delivered to the driver with no translation layer, so the
/// NoContraction decorations reach ANV exactly as glslc wrote
/// them. Same verdict standard.
fn run_ash(
    head: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
    cpu_logits: &[f32],
    reps: usize,
    cpu_mean: f64,
) {
    println!("--- kernel: Precise via ash (raw Vulkan) ---");
    let mut lane = match ergo_engine::gpu_ash::AshLane::try_new() {
        Ok(l) => l,
        Err(e) => {
            println!("ASH LANE UNAVAILABLE: {e}");
            return;
        }
    };
    println!("ash device: {}", lane.device_name);
    let mat = match ergo_engine::gpu_ash::AshMatvec::new(&mut lane, head, rows, cols) {
        Ok(m) => m,
        Err(e) => {
            println!("ASH MATVEC FAILED: {e}");
            return;
        }
    };
    let plan = mat.plan();
    println!(
        "gpu residency (ash): {} buffers, {} chunks; upload (memcpy into ReBAR) {:.1} ms",
        plan.n_buffers,
        plan.n_chunks,
        mat.upload_wall.as_secs_f64() * 1e3
    );
    let (gpu_logits, first_wall) = mat.matvec(&mut lane, x).expect("ash matvec");
    println!("ash first call: {:.1} ms", first_wall.as_secs_f64() * 1e3);
    let mut ndiff = 0usize;
    let mut max_abs = 0f32;
    let mut first_diff: Option<usize> = None;
    for (i, (g, c)) in gpu_logits.iter().zip(cpu_logits).enumerate() {
        if g.to_bits() != c.to_bits() {
            ndiff += 1;
            if first_diff.is_none() {
                first_diff = Some(i);
            }
            let d = (g - c).abs();
            if d > max_abs {
                max_abs = d;
            }
        }
    }
    let (gt, gv) = top1(&gpu_logits);
    let (ct, cv) = top1(cpu_logits);
    if ndiff == 0 {
        println!("VERDICT: EXACT — all {rows} logits bitwise identical to the CPU path");
    } else {
        println!(
            "VERDICT: NOT EXACT — {} of {} logits differ (first at lane {:?}, max abs diff {:.6})",
            ndiff, rows, first_diff, max_abs
        );
    }
    println!("GPU top-1: {gt} @ {gv:.4} | CPU top-1: {ct} @ {cv:.4}");
    let mut times = Vec::new();
    for _ in 0..reps {
        let (_, d) = mat.matvec(&mut lane, x).expect("ash matvec");
        times.push(d.as_secs_f64() * 1e3);
    }
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mean = times.iter().sum::<f64>() / times.len() as f64;
    println!(
        "ash matvec per call: mean {:.1} ms, min {:.1} ms, max {:.1} ms over {reps} reps",
        mean, times[0], times[times.len() - 1]
    );
    println!(
        "head section: CPU {:.1} ms vs GPU(ash) {:.1} ms per call",
        cpu_mean * 1e3,
        mean
    );
    mat.teardown(&mut lane);
}

/// One kernel's full M1 measurement: residency, first call, the
/// bitwise verdict against the CPU engine's own logits, and the
/// per-call timing after residency.
fn run_kernel(
    lane: &GpuLane,
    kind: KernelKind,
    head: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
    cpu_logits: &[f32],
    reps: usize,
    cpu_mean: f64,
) {
    println!("--- kernel: {kind:?} ---");
    let t = Instant::now();
    let mat = GpuMatvec::new(lane, head, rows, cols, kind).expect("gpu matvec builds");
    let build_s = t.elapsed().as_secs_f64();
    let plan = mat.plan();
    println!(
        "gpu residency: {} buffers, {} chunks of {} rows ({} MiB windows); build+upload enqueue {:.2} s (enqueue {:.3} s)",
        plan.n_buffers,
        plan.n_chunks,
        plan.rows_per_chunk,
        plan.chunk_bytes / (1024 * 1024),
        build_s,
        mat.upload_enqueue.as_secs_f64()
    );
    println!(
        "vram: {:.2} GB charged of {:.0} GB budget",
        vram_used() as f64 / 1e9,
        VRAM_BUDGET_BYTES as f64 / 1e9
    );

    // First call forces the queued upload to actually land.
    let (gpu_logits, first_wall) = mat.matvec(lane, x).expect("first gpu matvec");
    println!("gpu first call (incl. residency landing): {:.1} ms", first_wall.as_secs_f64() * 1e3);

    // The verdict: bitwise, lane by lane.
    let mut ndiff = 0usize;
    let mut max_abs = 0f32;
    let mut first_diff: Option<usize> = None;
    for (i, (g, c)) in gpu_logits.iter().zip(cpu_logits).enumerate() {
        if g.to_bits() != c.to_bits() {
            ndiff += 1;
            if first_diff.is_none() {
                first_diff = Some(i);
            }
            let d = (g - c).abs();
            if d > max_abs {
                max_abs = d;
            }
        }
    }
    let (gt, gv) = top1(&gpu_logits);
    let (ct, cv) = top1(cpu_logits);
    if ndiff == 0 {
        println!("VERDICT: EXACT — all {rows} logits bitwise identical to the CPU path");
    } else {
        println!(
            "VERDICT: NOT EXACT — {} of {} logits differ (first at lane {:?}, max abs diff {:.6})",
            ndiff, rows, first_diff, max_abs
        );
    }
    println!("GPU top-1: {gt} @ {gv:.4} | CPU top-1: {ct} @ {cv:.4}");

    // Per-call timing after residency.
    let mut times = Vec::new();
    for _ in 0..reps {
        let (_, d) = mat.matvec(lane, x).expect("gpu matvec");
        times.push(d.as_secs_f64() * 1e3);
    }
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mean = times.iter().sum::<f64>() / times.len() as f64;
    println!(
        "gpu matvec per call: mean {:.1} ms, min {:.1} ms, max {:.1} ms over {reps} reps (x upload + dispatch + readback)",
        mean, times[0], times[times.len() - 1]
    );
    println!(
        "head section: CPU {:.1} ms vs GPU {:.1} ms per call",
        cpu_mean * 1e3,
        mean
    );
}
