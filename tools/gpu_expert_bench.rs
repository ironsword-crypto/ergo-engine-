//! gpu_expert_bench — GPU-lane M3 proof for routed experts:
//! the MXFP4 matvec (model::expert_compute's shape).
//!
//! Loads one routed expert's REAL four byte ranges (up packed +
//! scales, down packed + scales) out of the fused checkpoint
//! tensors through the engine's store, feeds a REAL activation
//! (an engine-dumped hidden state), and compares the GPU's
//! whole-expert output (up → ReLU² → down, one submit) against
//! a CPU replica of expert_compute (threads = 1: the strict
//! per-row chain), bitwise. Timings for both.
//!
//! Usage: gpu_expert_bench <ckpt_dir> <layer> <expert> <x.bin> [reps]

use std::time::Instant;

use ergo_engine::config::ErgoConfig;
use ergo_engine::gpu_ash::{AshExpert, AshLane, Mxfp4Kernel};
use ergo_engine::model::ExpertBytes;
use ergo_engine::store::{read_exact_direct, Store};

fn read_f32_file(path: &str) -> Vec<f32> {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn read_range(store: &mut Store, name: &str, off: u64, len: usize) -> Vec<u8> {
    let (file, base, _info) = store.locate(name).unwrap_or_else(|e| panic!("locate {name}: {e}"));
    let mut buf = vec![0u8; len];
    let mut done = 0u64;
    while done < len as u64 {
        let n = ((len as u64 - done) as usize).min(32 * 1024 * 1024);
        read_exact_direct(&file, &mut buf[done as usize..done as usize + n], base + off + done)
            .expect("tensor read");
        done += n as u64;
    }
    buf
}

fn relu2(v: f32) -> f32 {
    let r = v.max(0.0);
    r * r
}

/// CPU replica of model::expert_compute with threads = 1: the
/// per-row dequant + strict f32 chain, rows ascending.
fn expert_compute_replica(b: &ExpertBytes, x: &[f32], h_dim: usize, inter: usize) -> Vec<f32> {
    let mut row = vec![0f32; h_dim];
    let mut mid = vec![0f32; inter];
    for i in 0..inter {
        let packed_row = &b.up[i * (h_dim / 2)..(i + 1) * (h_dim / 2)];
        let scale_row = &b.up_scale[i * (h_dim / 32)..(i + 1) * (h_dim / 32)];
        for blk in 0..h_dim / 32 {
            let mut out = [0f32; 32];
            ergo_engine::mxfp4::dequantize_block(
                packed_row[blk * 16..(blk + 1) * 16].try_into().unwrap(),
                scale_row[blk],
                &mut out,
            );
            row[blk * 32..(blk + 1) * 32].copy_from_slice(&out);
        }
        let mut acc = 0f32;
        for j in 0..h_dim {
            acc += row[j] * x[j];
        }
        mid[i] = relu2(acc);
    }
    let mut row2 = vec![0f32; inter];
    let mut y = vec![0f32; h_dim];
    for r in 0..h_dim {
        let packed_row = &b.down[r * (inter / 2)..(r + 1) * (inter / 2)];
        let scale_row = &b.down_scale[r * (inter / 32)..(r + 1) * (inter / 32)];
        for blk in 0..inter / 32 {
            let mut out = [0f32; 32];
            ergo_engine::mxfp4::dequantize_block(
                packed_row[blk * 16..(blk + 1) * 16].try_into().unwrap(),
                scale_row[blk],
                &mut out,
            );
            row2[blk * 32..(blk + 1) * 32].copy_from_slice(&out);
        }
        let mut acc = 0f32;
        for j in 0..inter {
            acc += row2[j] * mid[j];
        }
        y[r] = acc;
    }
    y
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 5 {
        eprintln!("usage: gpu_expert_bench <ckpt_dir> <layer> <expert> <x.bin> [reps]");
        std::process::exit(2);
    }
    let dir = std::path::Path::new(&args[1]);
    let layer: usize = args[2].parse().expect("layer");
    let expert: usize = args[3].parse().expect("expert");
    let x_path = &args[4];
    let reps: usize = args.get(5).map(|s| s.parse().expect("reps")).unwrap_or(5);

    let cfg_text = std::fs::read_to_string(dir.join("config.json")).expect("config.json");
    let cfg = ErgoConfig::from_json(&cfg_text).expect("config parses");
    let (h_dim, inter) = (cfg.hidden_size, cfg.moe_intermediate_size);
    println!("expert shape: in {h_dim} -> inter {inter} -> out {h_dim}, layer {layer} expert {expert}");

    let (up_len, up_scale_len, down_len, down_scale_len) = (
        inter * h_dim / 2,
        inter * h_dim / 32,
        h_dim * inter / 2,
        h_dim * inter / 32,
    );
    let e = expert as u64;
    let mut store = Store::open(dir).expect("store opens");
    let up_name = format!("layers.{layer}.feed_forward.up_proj");
    let up_scale_name = format!("layers.{layer}.feed_forward.up_proj_scale");
    let down_name = format!("layers.{layer}.feed_forward.down_proj");
    let down_scale_name = format!("layers.{layer}.feed_forward.down_proj_scale");
    let bytes = ExpertBytes {
        up: read_range(&mut store, &up_name, e * up_len as u64, up_len),
        up_scale: read_range(&mut store, &up_scale_name, e * up_scale_len as u64, up_scale_len),
        down: read_range(&mut store, &down_name, e * down_len as u64, down_len),
        down_scale: read_range(&mut store, &down_scale_name, e * down_scale_len as u64, down_scale_len),
    };
    println!("expert bytes: {:.2} MB total", bytes.byte_len() as f64 / 1e6);

    let x = read_f32_file(x_path);
    assert_eq!(x.len(), h_dim, "activation width");

    let t = Instant::now();
    let y_cpu = expert_compute_replica(&bytes, &x, h_dim, inter);
    let cpu_wall = t.elapsed();
    println!("CPU replica (serial chain): {:.1} ms", cpu_wall.as_secs_f64() * 1e3);

    let mut lane = match AshLane::try_new() {
        Ok(l) => l,
        Err(e) => {
            println!("ASH LANE UNAVAILABLE: {e}");
            std::process::exit(1);
        }
    };
    println!("lane: {}", lane.device_name);
    let kernel = match Mxfp4Kernel::new(&mut lane, h_dim, inter, h_dim) {
        Ok(k) => k,
        Err(e) => {
            println!("KERNEL BUILD FAILED: {e}");
            std::process::exit(1);
        }
    };
    let t = Instant::now();
    let gpu_expert = match AshExpert::new(
        &mut lane,
        &kernel,
        &bytes.up,
        &bytes.up_scale,
        &bytes.down,
        &bytes.down_scale,
        h_dim,
        inter,
    ) {
        Ok(x) => x,
        Err(e) => {
            println!("EXPERT UPLOAD FAILED: {e}");
            std::process::exit(1);
        }
    };
    println!("expert upload: {:.1} ms", t.elapsed().as_secs_f64() * 1e3);

    let mut gpu_times = Vec::new();
    let mut y_gpu = Vec::new();
    for _ in 0..reps {
        let t = Instant::now();
        y_gpu = match gpu_expert.compute(&mut lane, &kernel, &x) {
            Ok(y) => y,
            Err(e) => {
                println!("GPU COMPUTE FAILED: {e}");
                std::process::exit(1);
            }
        };
        gpu_times.push(t.elapsed().as_secs_f64() * 1e3);
    }
    gpu_times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    println!(
        "GPU expert compute: min {:.2} ms, median {:.2} ms over {reps} reps",
        gpu_times[0],
        gpu_times[gpu_times.len() / 2]
    );

    assert_eq!(y_gpu.len(), y_cpu.len());
    let mut diffs = 0usize;
    let mut max_abs = 0f32;
    for (a, b) in y_gpu.iter().zip(y_cpu.iter()) {
        if a.to_bits() != b.to_bits() {
            diffs += 1;
            let d = (a - b).abs();
            if d > max_abs {
                max_abs = d;
            }
        }
    }
    if diffs == 0 {
        println!("VERDICT: EXACT — all {} outputs bitwise identical", y_cpu.len());
    } else {
        println!(
            "VERDICT: NOT EXACT — {diffs} of {} outputs differ, max abs diff {max_abs:e}",
            y_cpu.len()
        );
        std::process::exit(1);
    }
}
