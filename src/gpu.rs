//! The GPU lane (M6 / Phase 4, ordered by the King 2026-12-22):
//! an OPTIONAL Vulkan-compute accelerator beside the complete CPU
//! path. The CPU path stays whole, default, and sufficient alone —
//! nothing in this module is ever required, and every entry point
//! fails soft: no device, wrong device, or a lost device means the
//! caller runs on CPU exactly as before.
//!
//! The lane's contract, per the King's order: it carries traffic
//! only where it reproduces the CPU path BIT-FOR-BIT. The kernels
//! here therefore mirror the CPU kernels' accumulation order
//! exactly — one invocation per output row, elements accumulated
//! in index order, one f32 rounding per multiply and per add,
//! BF16 widened by the same bit shift the CPU uses
//! (`store::bf16_to_f32`). Whether the Vulkan compiler honours
//! that order (no FMA contraction) is an empirical question each
//! kernel must answer on real tensors before it carries traffic;
//! the benches in tools/ are the judges.
//!
//! VRAM discipline: the card is shared with the King's display
//! and his Plex transcoding. Every buffer this module allocates
//! is charged against a hard 12 GiB cap (of the A770's 16 GB);
//! an allocation that would cross the cap is refused, never
//! evicting the King's share. Accounting is printed, never silent.
//!
//! Compiled only under `--features gpu`; the default build is
//! the pure CPU engine, unchanged.

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

/// Hard VRAM cap for the whole lane: 12 GiB of the card's 16 GB.
pub const VRAM_BUDGET_BYTES: u64 = 12 * 1024 * 1024 * 1024;

static VRAM_USED: AtomicU64 = AtomicU64::new(0);

/// Total bytes this process has charged to the VRAM budget.
pub fn vram_used() -> u64 {
    VRAM_USED.load(Ordering::Relaxed)
}

/// Charge `bytes` against the VRAM budget; refuse past the cap.
fn charge_vram(bytes: u64) -> Result<(), String> {
    let mut cur = VRAM_USED.load(Ordering::Relaxed);
    loop {
        let next = cur + bytes;
        if next > VRAM_BUDGET_BYTES {
            return Err(format!(
                "VRAM budget: {bytes} more bytes would take the lane to {:.2} GB of its {:.0} GB cap — refused",
                next as f64 / 1e9,
                VRAM_BUDGET_BYTES as f64 / 1e9
            ));
        }
        match VRAM_USED.compare_exchange_weak(cur, next, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => return Ok(()),
            Err(v) => cur = v,
        }
    }
}

/// Return `bytes` to the VRAM budget (a resident structure was
/// dropped). Saturating: a bookkeeping slip must never underflow
/// the counter and silently inflate the budget.
fn discharge_vram(bytes: u64) {
    let _ = VRAM_USED.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |cur| {
        Some(cur.saturating_sub(bytes))
    });
}

/// Minimal park-based block_on for wgpu's futures (adapter/device
/// requests complete from wgpu's own threads, which unpark us;
/// map futures are driven by explicit device.poll in the readback
/// path instead). Avoids an executor dependency for three calls.
fn block_on<F: std::future::Future>(fut: F) -> F::Output {
    use std::sync::Arc;
    use std::task::{Context, Poll, Wake};
    struct Parker(std::thread::Thread);
    impl Wake for Parker {
        fn wake(self: Arc<Self>) {
            self.0.unpark();
        }
        fn wake_by_ref(self: &Arc<Self>) {
            self.0.unpark();
        }
    }
    let waker = std::task::Waker::from(Arc::new(Parker(std::thread::current())));
    let mut cx = Context::from_waker(&waker);
    let mut fut = Box::pin(fut);
    loop {
        match fut.as_mut().poll(&mut cx) {
            Poll::Ready(v) => return v,
            Poll::Pending => std::thread::park(),
        }
    }
}

/// The opened device: one Arc A770 over Vulkan (ANV), chosen by
/// enumeration — a software adapter (llvmpipe) is NOT a GPU lane
/// and is refused, so a machine with no real card gets the CPU
/// path, never a pretend one.
pub struct GpuLane {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub adapter_name: String,
    pub max_storage_binding: u64,
    pub max_buffer_size: u64,
}

impl GpuLane {
    pub fn try_new() -> Result<GpuLane, String> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN,
            ..Default::default()
        });
        let adapters = instance.enumerate_adapters(wgpu::Backends::VULKAN);
        if adapters.is_empty() {
            return Err("no Vulkan adapters found".to_string());
        }
        let mut chosen = None;
        for a in &adapters {
            let info = a.get_info();
            eprintln!(
                "gpu: adapter seen: {} (vendor {:#06x}, {:?}, {})",
                info.name, info.vendor, info.device_type, info.driver
            );
            if info.device_type == wgpu::DeviceType::DiscreteGpu {
                chosen = Some(a);
                break;
            }
        }
        let adapter = match chosen {
            Some(a) => a,
            None => {
                return Err(
                    "no discrete GPU among the Vulkan adapters — CPU path stands".to_string(),
                )
            }
        };
        let info = adapter.get_info();
        let limits = adapter.limits();
        let max_storage_binding = limits.max_storage_buffer_binding_size as u64;
        let max_buffer_size = limits.max_buffer_size;
        if max_storage_binding < 64 * 1024 * 1024 {
            return Err(format!(
                "adapter max storage binding {max_storage_binding} bytes < the 64 MiB kernel window"
            ));
        }
        if max_buffer_size < 1024 * 1024 * 1024 {
            return Err(format!(
                "adapter max buffer size {max_buffer_size} bytes < the 1 GiB slab plan"
            ));
        }
        let (device, queue) = block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("ergo gpu lane"),
                required_features: wgpu::Features::empty(),
                required_limits: limits,
            },
            None,
        ))
        .map_err(|e| format!("request_device failed: {e}"))?;
        Ok(GpuLane {
            device,
            queue,
            adapter_name: info.name,
            max_storage_binding,
            max_buffer_size,
        })
    }

    /// Create a buffer charged against the VRAM budget.
    fn alloc(
        &self,
        label: &str,
        size: u64,
        usage: wgpu::BufferUsages,
    ) -> Result<wgpu::Buffer, String> {
        charge_vram(size)?;
        Ok(self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size,
            usage,
            mapped_at_creation: false,
        }))
    }

    /// Upload bytes into a buffer in bounded pieces (one giant
    /// write_buffer can strain wgpu's staging ring; 64 MiB pieces
    /// are measured, not guessed, in the M1 bench).
    fn upload(&self, buf: &wgpu::Buffer, bytes: &[u8]) -> Duration {
        let t = Instant::now();
        let mut done = 0usize;
        while done < bytes.len() {
            let n = (bytes.len() - done).min(64 * 1024 * 1024);
            self.queue
                .write_buffer(buf, done as u64, &bytes[done..done + n]);
            done += n;
        }
        // write_buffer is queued, not synchronous: the submit that
        // flushes it is the caller's first real dispatch. The
        // duration returned here is therefore the ENQUEUE cost;
        // the bench measures the true residency cost separately
        // (enqueue + first-dispatch wait).
        t.elapsed()
    }
}

/// The head-projection kernel's window plan: the Vulkan storage
/// binding range on ANV is 128 MiB, so a matvec over a large BF16
/// matrix runs as a sequence of row-chunks, each chunk's weights
/// inside one 64 MiB binding window, all chunks in one submit.
/// Pure arithmetic — unit-tested without a device.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChunkPlan {
    pub rows_per_chunk: usize,
    pub rows_per_buffer: usize,
    pub n_buffers: usize,
    pub n_chunks: usize,
    pub chunk_bytes: u64,
}

pub fn plan_chunks(rows: usize, row_bytes: usize) -> ChunkPlan {
    const WINDOW: u64 = 64 * 1024 * 1024; // binding window budget
    // Per-buffer budget: wgpu caps max_buffer_size at 2 GiB − 1
    // regardless of the device's 4 GiB Vulkan limit (measured on
    // ANV, 2026-12-22), so slabs are 1 GiB — comfortably inside
    // every limit in the chain, at the cost of two extra buffers.
    const SLAB: u64 = 1024 * 1024 * 1024;
    let rows_per_chunk = ((WINDOW / row_bytes as u64) as usize).max(1).min(rows);
    let mut rows_per_buffer = ((SLAB / row_bytes as u64) as usize).max(rows_per_chunk);
    rows_per_buffer -= rows_per_buffer % rows_per_chunk;
    let n_buffers = rows.div_ceil(rows_per_buffer);
    let n_chunks = rows.div_ceil(rows_per_chunk);
    ChunkPlan {
        rows_per_chunk,
        rows_per_buffer,
        n_buffers,
        n_chunks,
        chunk_bytes: rows_per_chunk as u64 * row_bytes as u64,
    }
}

/// One BF16 matrix resident in VRAM, with the matvec pipeline —
/// the M1 kernel. Rows are the unit: invocation `r` computes
/// output row `r` alone, accumulating over columns in order,
/// exactly as `model::matvec_bf16_mem` does on CPU.
pub struct GpuMatvec {
    rows: usize,
    cols: usize,
    plan: ChunkPlan,
    weight_buffers: Vec<wgpu::Buffer>,
    bind_groups: Vec<wgpu::BindGroup>,
    pipeline: wgpu::ComputePipeline,
    x_buffer: wgpu::Buffer,
    out_buffer: wgpu::Buffer,
    staging: wgpu::Buffer,
    params_buffer: wgpu::Buffer,
    param_stride: u64,
    /// Total bytes this structure charged to the VRAM budget;
    /// returned on drop so a long-lived process can build and
    /// retire resident sets without leaking its budget.
    charged: u64,
    /// Enqueue cost of the residency upload (see `upload`).
    pub upload_enqueue: Duration,
}

impl Drop for GpuMatvec {
    fn drop(&mut self) {
        discharge_vram(self.charged);
    }
}

const MATVEC_WGSL: &str = r#"
struct Params {
    out_base_row: u32,
    rows_in_chunk: u32,
    cols: u32,
    words_per_row: u32,
}
@group(0) @binding(0) var<storage, read> weights: array<u32>;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row = gid.x;
    if (row >= params.rows_in_chunk) { return; }
    var acc: f32 = 0.0;
    let base = row * params.words_per_row;
    for (var j: u32 = 0u; j < params.cols; j = j + 1u) {
        let word = weights[base + (j >> 1u)];
        var h: u32 = word >> 16u;
        if ((j & 1u) == 0u) { h = word & 0xffffu; }
        let w = bitcast<f32>(h << 16u);
        acc += w * x[j];
    }
    out[params.out_base_row + row] = acc;
}
"#;

/// Which matvec kernel a resident matrix uses. The two differ
/// ONLY in how the compiler is told to treat the multiply-add:
/// `Wgsl` is the plain WGSL kernel (measured NOT bit-exact on
/// ANV — the compiler contracts into FMA); `Precise` is the GLSL
/// kernel compiled with glslc, whose `precise` accumulator emits
/// SPIR-V NoContraction. Both are kept so the bench can re-render
/// either verdict on demand; production wiring uses whichever
/// one the current M1 record names as exact.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KernelKind {
    Wgsl,
    Precise,
}

/// The compiled precise kernel (shaders/matvec_bf16.glsl, glslc
/// 2026.5 / Vulkan SDK 1.4.370.0; SPIR-V carries 3 NoContraction
/// decorations, verified with spirv-dis).
const MATVEC_SPV: &[u8] = include_bytes!("matvec_bf16.spv");

fn matvec_shader(device: &wgpu::Device, kind: KernelKind) -> wgpu::ShaderModule {
    match kind {
        KernelKind::Wgsl => device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("ergo matvec bf16 (wgsl)"),
            source: wgpu::ShaderSource::Wgsl(MATVEC_WGSL.into()),
        }),
        KernelKind::Precise => {
            let words: Vec<u32> = MATVEC_SPV
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("ergo matvec bf16 (precise glsl)"),
                source: wgpu::ShaderSource::SpirV(std::borrow::Cow::Owned(words)),
            })
        }
    }
}

impl GpuMatvec {
    /// Upload a BF16 matrix (rows × cols, row-major, 2 bytes per
    /// element — the checkpoint's own bytes, unmodified) and build
    /// the pipeline. `lane` must outlive the returned value.
    pub fn new(lane: &GpuLane, weights_bf16: &[u8], rows: usize, cols: usize, kind: KernelKind) -> Result<GpuMatvec, String> {
        if cols % 2 != 0 {
            return Err("matvec kernel wants an even column count".to_string());
        }
        let row_bytes = cols * 2;
        if weights_bf16.len() != rows * row_bytes {
            return Err(format!(
                "weight bytes {} != rows*cols*2 = {}",
                weights_bf16.len(),
                rows * row_bytes
            ));
        }
        let plan = plan_chunks(rows, row_bytes);
        let device = &lane.device;

        let shader = matvec_shader(device, kind);
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ergo matvec bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: true,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("ergo matvec layout"),
            bind_group_layouts: &[&bgl],
            push_constant_ranges: &[],
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("ergo matvec bf16"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: "main",
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        });

        let x_buffer = lane.alloc(
            "ergo matvec x",
            (cols * 4) as u64,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        )?;
        let out_buffer = lane.alloc(
            "ergo matvec out",
            (rows * 4) as u64,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        )?;
        let staging = lane.alloc(
            "ergo matvec staging",
            (rows * 4) as u64,
            wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        )?;

        // One params slot per chunk, padded to the uniform dynamic
        // offset alignment (256 covers ANV; queried stride below
        // uses the adapter's real alignment).
        let align = lane
            .device
            .limits()
            .min_uniform_buffer_offset_alignment as u64;
        let param_stride = 16u64.max(align);
        let params_buffer = lane.alloc(
            "ergo matvec params",
            param_stride * plan.n_chunks as u64,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        )?;
        {
            let mut pdata = vec![0u8; (param_stride * plan.n_chunks as u64) as usize];
            for c in 0..plan.n_chunks {
                let base_row = c * plan.rows_per_chunk;
                let n = plan.rows_per_chunk.min(rows - base_row);
                let vals: [u32; 4] = [
                    base_row as u32,
                    n as u32,
                    cols as u32,
                    (cols / 2) as u32,
                ];
                let off = c * param_stride as usize;
                for (i, v) in vals.iter().enumerate() {
                    pdata[off + i * 4..off + i * 4 + 4].copy_from_slice(&v.to_le_bytes());
                }
            }
            lane.queue.write_buffer(&params_buffer, 0, &pdata);
        }

        let mut weight_buffers = Vec::new();
        let mut bind_groups = Vec::new();
        let mut upload_enqueue = Duration::ZERO;
        for b in 0..plan.n_buffers {
            let row0 = b * plan.rows_per_buffer;
            let nrows = plan.rows_per_buffer.min(rows - row0);
            let byte0 = row0 * row_bytes;
            let byte_len = nrows * row_bytes;
            let buf = lane.alloc(
                "ergo matvec weights",
                byte_len as u64,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            )?;
            upload_enqueue += lane.upload(&buf, &weights_bf16[byte0..byte0 + byte_len]);
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("ergo matvec bg"),
                layout: &bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: &buf,
                            offset: 0,
                            size: std::num::NonZeroU64::new(plan.chunk_bytes),
                        }),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: x_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: out_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: &params_buffer,
                            offset: 0,
                            size: std::num::NonZeroU64::new(16),
                        }),
                    },
                ],
            });
            weight_buffers.push(buf);
            bind_groups.push(bg);
        }

        Ok(GpuMatvec {
            rows,
            cols,
            plan,
            weight_buffers,
            bind_groups,
            pipeline,
            x_buffer,
            out_buffer,
            staging,
            params_buffer,
            param_stride,
            charged: (cols * 4 + rows * 4 * 2) as u64
                + param_stride * plan.n_chunks as u64
                + weights_bf16.len() as u64,
            upload_enqueue,
        })
    }

    /// Run the matvec: out = W · x. Returns the outputs and the
    /// full wall time (x upload + one submit of all chunks +
    /// readback) — the honest per-call cost the CPU section time
    /// must be compared against.
    pub fn matvec(&self, lane: &GpuLane, x: &[f32]) -> Result<(Vec<f32>, Duration), String> {
        if x.len() != self.cols {
            return Err(format!("x has {} elements, kernel wants {}", x.len(), self.cols));
        }
        let t = Instant::now();
        lane.queue
            .write_buffer(&self.x_buffer, 0, bytemuck::cast_slice(x));
        let mut encoder = lane
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("ergo matvec"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("ergo matvec"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            for (b, bg) in self.bind_groups.iter().enumerate() {
                let row0 = b * self.plan.rows_per_buffer;
                let nrows = self.plan.rows_per_buffer.min(self.rows - row0);
                let chunks_here = nrows.div_ceil(self.plan.rows_per_chunk);
                for c in 0..chunks_here {
                    let global_chunk = (row0 / self.plan.rows_per_chunk) + c;
                    let rows_here = self
                        .plan
                        .rows_per_chunk
                        .min(self.rows - (row0 + c * self.plan.rows_per_chunk));
                    pass.set_bind_group(
                        0,
                        bg,
                        &[
                            (c * self.plan.rows_per_chunk * self.cols * 2) as u32,
                            (global_chunk as u64 * self.param_stride) as u32,
                        ],
                    );
                    pass.dispatch_workgroups(rows_here.div_ceil(64) as u32, 1, 1);
                }
            }
        }
        encoder.copy_buffer_to_buffer(
            &self.out_buffer,
            0,
            &self.staging,
            0,
            (self.rows * 4) as u64,
        );
        lane.queue.submit([encoder.finish()]);

        let slice = self.staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        lane.device.poll(wgpu::Maintain::Wait);
        rx.recv()
            .map_err(|_| "readback channel closed".to_string())?
            .map_err(|e| format!("readback map failed: {e:?}"))?;
        let data = slice.get_mapped_range();
        let out: Vec<f32> = bytemuck::cast_slice(&data).to_vec();
        drop(data);
        self.staging.unmap();
        Ok((out, t.elapsed()))
    }

    pub fn plan(&self) -> ChunkPlan {
        self.plan
    }

    /// Silence unused-field lints for handles kept alive by design
    /// (the buffers must outlive every dispatch that names them).
    #[allow(dead_code)]
    fn keepalive(&self) {
        let _ = (&self.weight_buffers, &self.params_buffer);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunk_plan_covers_the_real_head() {
        // The real head: 262,144 rows × 16,384 bytes.
        let p = plan_chunks(262_144, 16_384);
        assert_eq!(p.chunk_bytes, 64 * 1024 * 1024);
        assert_eq!(p.rows_per_chunk, 4096);
        assert_eq!(p.rows_per_buffer, 65_536);
        assert_eq!(p.n_buffers, 4);
        assert_eq!(p.n_chunks, 64);
        // Every row is covered exactly once.
        assert!(p.n_buffers * p.rows_per_buffer >= 262_144);
        assert!(p.n_chunks * p.rows_per_chunk >= 262_144);
    }

    #[test]
    fn chunk_plan_small_matrix_is_one_chunk() {
        let p = plan_chunks(128, 256);
        assert_eq!(p.n_buffers, 1);
        assert_eq!(p.n_chunks, 1);
        assert_eq!(p.rows_per_chunk, 128);
    }

    #[test]
    fn vram_budget_refuses_past_the_cap() {
        // Charge in a child accounting space: use the real static
        // but keep the amounts tiny relative to other tests —
        // charge 1 byte, then ask for the whole budget.
        charge_vram(1).expect("one byte fits");
        let whole = charge_vram(VRAM_BUDGET_BYTES);
        assert!(whole.is_err(), "the full budget on top must refuse");
    }
}
