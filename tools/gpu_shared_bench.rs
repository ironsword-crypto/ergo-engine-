//! gpu_shared_bench — GPU-lane M2 proof for the shared expert:
//! the transposed BF16 matvec (matvec_bf16_t's shape).
//!
//! Loads one MoE layer's REAL shared_up / shared_down matrices
//! through the engine's store, feeds a REAL activation (an
//! engine-dumped hidden state), and compares the GPU's per-slice
//! partials — joined with the CPU path's own join loop — against
//! a CPU replica of matvec_bf16_t, bitwise, through the whole
//! shared block (up → relu² → down). Timings per matrix.
//!
//! Usage: gpu_shared_bench <ckpt_dir> <dump_prefix> <call_idx> [layer] [reps]

use std::time::Instant;

use ergo_engine::config::ErgoConfig;
use ergo_engine::gpu_ash::{AshLane, AshMatvecT};
use ergo_engine::store::{read_exact_direct, Store};

fn read_f32_file(path: &str) -> Vec<f32> {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn read_tensor(store: &mut Store, name: &str) -> Vec<u8> {
    let (file, base, info) = store.locate(name).unwrap_or_else(|e| panic!("locate {name}: {e}"));
    let len = info.byte_len() as usize;
    let mut buf = vec![0u8; len];
    let mut done = 0u64;
    while done < len as u64 {
        let n = ((len as u64 - done) as usize).min(32 * 1024 * 1024);
        read_exact_direct(&file, &mut buf[done as usize..done as usize + n], base + done)
            .expect("tensor read");
        done += n as u64;
    }
    buf
}

/// CPU replica of model::matvec_bf16_t over in-memory bytes:
/// per-slice partials in the CPU's order (input rows ascending
/// within a slice), then the engine's join (partials added in
/// slice order into a zeroed output).
fn matvec_t_replica(
    w: &[u8],
    in_dim: usize,
    out_dim: usize,
    x: &[f32],
    threads: usize,
) -> Vec<f32> {
    let chunk_rows = in_dim.div_ceil(threads.max(1));
    let n_slices = in_dim.div_ceil(chunk_rows);
    let mut partials = vec![vec![0f32; out_dim]; n_slices];
    for (s, part) in partials.iter_mut().enumerate() {
        let i0 = s * chunk_rows;
        let i1 = (i0 + chunk_rows).min(in_dim);
        for i in i0..i1 {
            let xi = x[i];
            let row = &w[i * out_dim * 2..(i + 1) * out_dim * 2];
            for (o, pair) in row.chunks_exact(2).enumerate() {
                let wv = ergo_engine::store::bf16_to_f32(u16::from_le_bytes([pair[0], pair[1]]));
                part[o] += wv * xi;
            }
        }
    }
    let mut out = vec![0f32; out_dim];
    for p in &partials {
        for (o, v) in out.iter_mut().zip(p.iter()) {
            *o += v;
        }
    }
    out
}

/// The engine's join, applied to GPU partials (slice-major flat).
fn join_partials(flat: &[f32], n_slices: usize, out_dim: usize) -> Vec<f32> {
    let mut out = vec![0f32; out_dim];
    for s in 0..n_slices {
        for (o, v) in out.iter_mut().zip(flat[s * out_dim..(s + 1) * out_dim].iter()) {
            *o += v;
        }
    }
    out
}

fn relu2(v: f32) -> f32 {
    let r = v.max(0.0);
    r * r
}

fn verdict(name: &str, gpu: &[f32], cpu: &[f32]) {
    let mut ndiff = 0usize;
    let mut max_abs = 0f32;
    for (g, c) in gpu.iter().zip(cpu) {
        if g.to_bits() != c.to_bits() {
            ndiff += 1;
            let d = (g - c).abs();
            if d > max_abs {
                max_abs = d;
            }
        }
    }
    if ndiff == 0 {
        println!("{name}: EXACT — all {} values bitwise identical", gpu.len());
    } else {
        println!(
            "{name}: NOT EXACT — {} of {} differ, max abs diff {:.6}",
            ndiff,
            gpu.len(),
            max_abs
        );
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 4 {
        eprintln!("usage: gpu_shared_bench <ckpt_dir> <dump_prefix> <call_idx> [layer] [reps]");
        std::process::exit(2);
    }
    let dir = std::path::Path::new(&args[1]);
    let prefix = &args[2];
    let call_idx: usize = args[3].parse().expect("call_idx");
    let layer: usize = args.get(4).map(|s| s.parse().expect("layer")).unwrap_or(1);
    let reps: usize = args.get(5).map(|s| s.parse().expect("reps")).unwrap_or(5);
    let threads = 8usize;

    let cfg_text = std::fs::read_to_string(dir.join("config.json")).expect("config.json");
    let cfg = ErgoConfig::from_json(&cfg_text).expect("config parses");
    let (h_dim, inter) = (cfg.hidden_size, cfg.shared_intermediate_size);
    println!("shared shape: in {h_dim} -> inter {inter} -> out {h_dim}, layer {layer}");

    let mut store = Store::open(dir).expect("store opens");
    let up = read_tensor(&mut store, &format!("layers.{layer}.feed_forward.shared_up_proj"));
    let down = read_tensor(&mut store, &format!("layers.{layer}.feed_forward.shared_down_proj"));
    println!(
        "shared bytes: up {:.1} MB, down {:.1} MB",
        up.len() as f64 / 1e6,
        down.len() as f64 / 1e6
    );
    let x = read_f32_file(&format!("{prefix}.x.{call_idx}"));
    assert_eq!(x.len(), h_dim, "activation width");

    // CPU reference through the whole shared block.
    let t = Instant::now();
    let smid_cpu = matvec_t_replica(&up, h_dim, inter, &x, threads);
    let cpu_up = t.elapsed();
    let smid_act: Vec<f32> = smid_cpu.iter().map(|&v| relu2(v)).collect();
    let t = Instant::now();
    let sy_cpu = matvec_t_replica(&down, inter, h_dim, &smid_act, threads);
    let cpu_down = t.elapsed();
    println!(
        "CPU replica: up {:.1} ms, down {:.1} ms",
        cpu_up.as_secs_f64() * 1e3,
        cpu_down.as_secs_f64() * 1e3
    );

    let mut lane = match AshLane::try_new() {
        Ok(l) => l,
        Err(e) => {
            println!("ASH LANE UNAVAILABLE: {e}");
            std::process::exit(1);
        }
    };
    let slice_rows = h_dim.div_ceil(threads);
    let up_gpu = AshMatvecT::new(&mut lane, &up, h_dim, inter, slice_rows).expect("gpu up builds");
    let down_gpu =
        AshMatvecT::new(&mut lane, &down, inter, h_dim, inter.div_ceil(threads)).expect("gpu down builds");
    println!(
        "gpu residency: up upload {:.1} ms, down upload {:.1} ms",
        up_gpu.upload_wall.as_secs_f64() * 1e3,
        down_gpu.upload_wall.as_secs_f64() * 1e3
    );

    let (p, d_up) = up_gpu.partials(&mut lane, &x).expect("gpu up");
    let smid_gpu = join_partials(&p, h_dim.div_ceil(slice_rows), inter);
    verdict("shared_up (joined)", &smid_gpu, &smid_cpu);
    let smid_act_gpu: Vec<f32> = smid_gpu.iter().map(|&v| relu2(v)).collect();
    let (p2, d_down) = down_gpu.partials(&mut lane, &smid_act_gpu).expect("gpu down");
    let sy_gpu = join_partials(&p2, inter.div_ceil(inter.div_ceil(threads)), h_dim);
    verdict("shared_down (joined)", &sy_gpu, &sy_cpu);
    println!(
        "gpu first calls: up {:.1} ms, down {:.1} ms",
        d_up.as_secs_f64() * 1e3,
        d_down.as_secs_f64() * 1e3
    );

    let mut ups = Vec::new();
    let mut downs = Vec::new();
    for _ in 0..reps {
        let (_, d) = up_gpu.partials(&mut lane, &x).expect("gpu up");
        ups.push(d.as_secs_f64() * 1e3);
        let (_, d) = down_gpu.partials(&mut lane, &smid_act_gpu).expect("gpu down");
        downs.push(d.as_secs_f64() * 1e3);
    }
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
    println!(
        "gpu per call: up {:.1} ms, down {:.1} ms (mean of {reps}); CPU up {:.1} ms, down {:.1} ms",
        mean(&ups),
        mean(&downs),
        cpu_up.as_secs_f64() * 1e3,
        cpu_down.as_secs_f64() * 1e3
    );
    println!(
        "per MoE layer (2 matrices): CPU {:.1} ms vs GPU {:.1} ms; x63 layers: CPU {:.2} s vs GPU {:.2} s per step (compute only, CPU figures exclude the disk fetch the engine also pays)",
        (cpu_up + cpu_down).as_secs_f64() * 1e3,
        mean(&ups) + mean(&downs),
        (cpu_up + cpu_down).as_secs_f64() * 63.0,
        (mean(&ups) + mean(&downs)) * 63.0 / 1e3
    );
    down_gpu.teardown(&mut lane);
    up_gpu.teardown(&mut lane);
}
