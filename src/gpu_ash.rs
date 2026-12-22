//! The GPU lane's second foundation: raw Vulkan via `ash`
//! (M6 / Phase 4, M1 second attempt).
//!
//! Why this module exists: the wgpu path (src/gpu.rs) was
//! measured on the real head — its WGSL kernel AND the
//! glslc-compiled `precise` SPIR-V kernel produced BIT-IDENTICAL
//! output to each other, differing from the CPU path in exactly
//! the same 170,449 of 262,144 lanes. Identical wrongness from
//! two different shader sources means the translation layer
//! between them (wgpu's naga: SPIR-V in → IR → SPIR-V out)
//! dropped the NoContraction decorations before ANV ever saw
//! them — naga's IR carries no contraction metadata. The fix is
//! to remove the translation layer: this module hands glslc's
//! SPIR-V to the Vulkan driver exactly as compiled, so the
//! `precise` contract reaches the compiler that must honour it.
//!
//! Same discipline as the wgpu lane: discrete adapter or
//! nothing, 12 GiB VRAM budget charged per allocation, the
//! checkpoint's own BF16 bytes unmodified, per-row sequential
//! accumulation in the shader. Compiled only under
//! `--features gpu`.

use std::ffi::CStr;
use std::time::{Duration, Instant};

use ash::vk;

use crate::gpu::{plan_chunks, ChunkPlan, VRAM_BUDGET_BYTES};

/// The same committed SPIR-V the wgpu path used — the bytes are
/// not the variable under test; the delivery path is.
const MATVEC_SPV: &[u8] = include_bytes!("matvec_bf16.spv");

/// The transposed-matvec kernel (shaders/matvec_t_bf16.glsl,
/// same glslc provenance as MATVEC_SPV).
const MATVEC_T_SPV: &[u8] = include_bytes!("matvec_t_bf16.spv");

fn spv_words_of(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

struct Allocated {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    mapped: Option<*mut std::ffi::c_void>,
    size: u64,
}

/// The opened raw-Vulkan device. Owns everything; Drop tears it
/// down in reverse order. Not Sync (raw handles + mapped
/// pointers) — the lane is used from one thread at a time, like
/// the engine's Forward.
pub struct AshLane {
    _entry: ash::Entry,
    instance: ash::Instance,
    physical: vk::PhysicalDevice,
    device: ash::Device,
    queue: vk::Queue,
    queue_family: u32,
    mem_props: vk::PhysicalDeviceMemoryProperties,
    pub device_name: String,
    pub min_uniform_align: u64,
    vram_charged: u64,
    allocations: Vec<Allocated>,
    command_pool: vk::CommandPool,
}

// The lane is driven from a single thread (the bench, later the
// engine's forward thread); the raw handles never cross threads
// in our wiring.
unsafe impl Send for AshLane {}

impl AshLane {
    pub fn try_new() -> Result<AshLane, String> {
        unsafe {
            let entry = ash::Entry::load()
                .map_err(|e| format!("libvulkan load failed: {e}"))?;
            let app = vk::ApplicationInfo::default()
                .application_name(c"ergo gpu lane")
                .api_version(vk::make_api_version(0, 1, 3, 0));
            let instance = entry
                .create_instance(
                    &vk::InstanceCreateInfo::default().application_info(&app),
                    None,
                )
                .map_err(|e| format!("create_instance failed: {e:?}"))?;
            let devices = instance
                .enumerate_physical_devices()
                .map_err(|e| format!("enumerate devices failed: {e:?}"))?;
            let mut chosen = None;
            for d in devices {
                let props = instance.get_physical_device_properties(d);
                let name = CStr::from_ptr(props.device_name.as_ptr())
                    .to_string_lossy()
                    .into_owned();
                eprintln!(
                    "gpu(ash): device seen: {} ({:?})",
                    name, props.device_type
                );
                if props.device_type == vk::PhysicalDeviceType::DISCRETE_GPU {
                    chosen = Some((d, name));
                    break;
                }
            }
            let (physical, device_name) = match chosen {
                Some(v) => v,
                None => {
                    instance.destroy_instance(None);
                    return Err(
                        "no discrete GPU among the Vulkan devices — CPU path stands"
                            .to_string(),
                    );
                }
            };
            let families = instance.get_physical_device_queue_family_properties(physical);
            let queue_family = families
                .iter()
                .position(|f| f.queue_flags.contains(vk::QueueFlags::COMPUTE))
                .ok_or_else(|| "no compute queue family".to_string())?
                as u32;
            let queue_priorities = [1.0f32];
            let queue_info = vk::DeviceQueueCreateInfo::default()
                .queue_family_index(queue_family)
                .queue_priorities(&queue_priorities);
            let device = instance
                .create_device(
                    physical,
                    &vk::DeviceCreateInfo::default().queue_create_infos(
                        std::slice::from_ref(&queue_info),
                    ),
                    None,
                )
                .map_err(|e| format!("create_device failed: {e:?}"))?;
            let queue = device.get_device_queue(queue_family, 0);
            let mem_props = instance.get_physical_device_memory_properties(physical);
            let limits = instance
                .get_physical_device_properties(physical)
                .limits;
            let command_pool = device
                .create_command_pool(
                    &vk::CommandPoolCreateInfo::default()
                        .queue_family_index(queue_family)
                        .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                    None,
                )
                .map_err(|e| format!("command pool failed: {e:?}"))?;
            Ok(AshLane {
                _entry: entry,
                instance,
                physical,
                device,
                queue,
                queue_family,
                mem_props,
                device_name,
                min_uniform_align: limits.min_uniform_buffer_offset_alignment,
                vram_charged: 0,
                allocations: Vec::new(),
                command_pool,
            })
        }
    }

    fn find_memory_type(&self, type_filter: u32, want: vk::MemoryPropertyFlags) -> Option<u32> {
        for i in 0..self.mem_props.memory_type_count {
            let t = self.mem_props.memory_types[i as usize];
            if (type_filter & (1 << i)) != 0 && t.property_flags.contains(want) {
                return Some(i);
            }
        }
        None
    }

    /// Allocate a buffer. Prefers host-visible device-local
    /// memory (the Arc's ReBAR window) so uploads are plain
    /// memcpy; falls back to plain device-local and reports the
    /// buffer unmapped (caller must stage uploads — the matvec
    /// builder refuses that case rather than growing a staging
    /// path it has not measured).
    fn alloc(
        &mut self,
        size: u64,
        usage: vk::BufferUsageFlags,
        want_host_visible: bool,
    ) -> Result<usize, String> {
        if self.vram_charged + size > VRAM_BUDGET_BYTES {
            return Err(format!(
                "VRAM budget: {} more bytes would cross the {:.0} GB cap — refused",
                size,
                VRAM_BUDGET_BYTES as f64 / 1e9
            ));
        }
        unsafe {
            let buffer = self
                .device
                .create_buffer(
                    &vk::BufferCreateInfo::default().size(size).usage(usage),
                    None,
                )
                .map_err(|e| format!("create_buffer failed: {e:?}"))?;
            let req = self.device.get_buffer_memory_requirements(buffer);
            let want = if want_host_visible {
                vk::MemoryPropertyFlags::DEVICE_LOCAL
                    | vk::MemoryPropertyFlags::HOST_VISIBLE
                    | vk::MemoryPropertyFlags::HOST_COHERENT
            } else {
                vk::MemoryPropertyFlags::DEVICE_LOCAL
            };
            let ty = self
                .find_memory_type(req.memory_type_bits, want)
                .or_else(|| {
                    if want_host_visible {
                        None
                    } else {
                        self.find_memory_type(
                            req.memory_type_bits,
                            vk::MemoryPropertyFlags::empty(),
                        )
                    }
                })
                .ok_or_else(|| "no memory type for buffer".to_string())?;
            let memory = self
                .device
                .allocate_memory(
                    &vk::MemoryAllocateInfo::default()
                        .allocation_size(req.size)
                        .memory_type_index(ty),
                    None,
                )
                .map_err(|e| format!("allocate_memory failed: {e:?}"))?;
            self.device
                .bind_buffer_memory(buffer, memory, 0)
                .map_err(|e| format!("bind_buffer_memory failed: {e:?}"))?;
            let mapped = if want_host_visible {
                let p = self
                    .device
                    .map_memory(memory, 0, req.size, vk::MemoryMapFlags::empty())
                    .map_err(|e| format!("map_memory failed: {e:?}"))?;
                Some(p)
            } else {
                None
            };
            self.vram_charged += req.size;
            self.allocations.push(Allocated {
                buffer,
                memory,
                mapped,
                size: req.size,
            });
            Ok(self.allocations.len() - 1)
        }
    }

    fn buffer(&self, idx: usize) -> vk::Buffer {
        self.allocations[idx].buffer
    }

    /// Total VRAM bytes this lane has charged (driver-rounded
    /// allocation sizes) — the residency planner's gauge.
    pub fn vram_charged(&self) -> u64 {
        self.vram_charged
    }

    fn mapped_slice(&self, idx: usize) -> &mut [u8] {
        let a = &self.allocations[idx];
        let p = a.mapped.expect("buffer mapped");
        unsafe { std::slice::from_raw_parts_mut(p as *mut u8, a.size as usize) }
    }
}

impl Drop for AshLane {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            self.device.destroy_command_pool(self.command_pool, None);
            for a in self.allocations.drain(..) {
                if a.mapped.is_some() {
                    self.device.unmap_memory(a.memory);
                }
                self.device.destroy_buffer(a.buffer, None);
                self.device.free_memory(a.memory, None);
            }
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

/// The head matvec on raw Vulkan: the committed precise SPIR-V,
/// delivered to the driver untranslated.
pub struct AshMatvec {
    rows: usize,
    cols: usize,
    plan: ChunkPlan,
    weight_idx: Vec<usize>,
    x_idx: usize,
    out_idx: usize,
    params_idx: usize,
    param_stride: u64,
    desc_pool: vk::DescriptorPool,
    desc_sets: Vec<vk::DescriptorSet>,
    set_layout: vk::DescriptorSetLayout,
    pipeline: vk::Pipeline,
    pipeline_layout: vk::PipelineLayout,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    pub upload_wall: Duration,
}

impl AshMatvec {
    pub fn new(
        lane: &mut AshLane,
        weights_bf16: &[u8],
        rows: usize,
        cols: usize,
    ) -> Result<AshMatvec, String> {
        if cols % 2 != 0 {
            return Err("matvec kernel wants an even column count".to_string());
        }
        let row_bytes = cols * 2;
        if weights_bf16.len() != rows * row_bytes {
            return Err("weight byte length mismatch".to_string());
        }
        let plan = plan_chunks(rows, row_bytes);
        let device = lane.device.clone();

        let t = Instant::now();
        let mut weight_idx = Vec::new();
        for b in 0..plan.n_buffers {
            let row0 = b * plan.rows_per_buffer;
            let nrows = plan.rows_per_buffer.min(rows - row0);
            let byte0 = row0 * row_bytes;
            let byte_len = nrows * row_bytes;
            let idx = lane.alloc(
                byte_len as u64,
                vk::BufferUsageFlags::STORAGE_BUFFER,
                true,
            )?;
            if lane.allocations[idx].mapped.is_none() {
                return Err(
                    "weight memory is not host-visible (no ReBAR window) — staging path not built"
                        .to_string(),
                );
            }
            lane.mapped_slice(idx)[..byte_len]
                .copy_from_slice(&weights_bf16[byte0..byte0 + byte_len]);
            weight_idx.push(idx);
        }
        let upload_wall = t.elapsed();

        let x_idx = lane.alloc(
            (cols * 4) as u64,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            true,
        )?;
        let out_idx = lane.alloc(
            (rows * 4) as u64,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            true,
        )?;
        let param_stride = 16u64.max(lane.min_uniform_align);
        let params_idx = lane.alloc(
            param_stride * plan.n_chunks as u64,
            vk::BufferUsageFlags::UNIFORM_BUFFER,
            true,
        )?;
        {
            let s = lane.mapped_slice(params_idx);
            for c in 0..plan.n_chunks {
                let base_row = c * plan.rows_per_chunk;
                let n = plan.rows_per_chunk.min(rows - base_row);
                let vals: [u32; 4] = [
                    base_row as u32,
                    n as u32,
                    cols as u32,
                    (cols / 2) as u32,
                ];
                let off = (c as u64 * param_stride) as usize;
                for (i, v) in vals.iter().enumerate() {
                    s[off + i * 4..off + i * 4 + 4].copy_from_slice(&v.to_le_bytes());
                }
            }
        }

        unsafe {
            let bindings = [
                vk::DescriptorSetLayoutBinding::default()
                    .binding(0)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER_DYNAMIC)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(1)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(2)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(3)
                    .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE),
            ];
            let set_layout = device
                .create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                    None,
                )
                .map_err(|e| format!("set layout failed: {e:?}"))?;
            let n_sets = plan.n_buffers as u32;
            let pool_sizes = [
                vk::DescriptorPoolSize::default()
                    .ty(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(2 * n_sets),
                vk::DescriptorPoolSize::default()
                    .ty(vk::DescriptorType::STORAGE_BUFFER_DYNAMIC)
                    .descriptor_count(n_sets),
                vk::DescriptorPoolSize::default()
                    .ty(vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC)
                    .descriptor_count(n_sets),
            ];
            let desc_pool = device
                .create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default()
                        .pool_sizes(&pool_sizes)
                        .max_sets(n_sets),
                    None,
                )
                .map_err(|e| format!("descriptor pool failed: {e:?}"))?;
            let layouts = vec![set_layout; plan.n_buffers];
            let desc_sets = device
                .allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(desc_pool)
                        .set_layouts(&layouts),
                )
                .map_err(|e| format!("descriptor alloc failed: {e:?}"))?;

            for (b, &set) in desc_sets.iter().enumerate() {
                let w_info = vk::DescriptorBufferInfo::default()
                    .buffer(lane.buffer(weight_idx[b]))
                    .offset(0)
                    .range(plan.chunk_bytes);
                let x_info = vk::DescriptorBufferInfo::default()
                    .buffer(lane.buffer(x_idx))
                    .offset(0)
                    .range(vk::WHOLE_SIZE);
                let o_info = vk::DescriptorBufferInfo::default()
                    .buffer(lane.buffer(out_idx))
                    .offset(0)
                    .range(vk::WHOLE_SIZE);
                let p_info = vk::DescriptorBufferInfo::default()
                    .buffer(lane.buffer(params_idx))
                    .offset(0)
                    .range(16);
                let writes = [
                    vk::WriteDescriptorSet::default()
                        .dst_set(set)
                        .dst_binding(0)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER_DYNAMIC)
                        .buffer_info(std::slice::from_ref(&w_info)),
                    vk::WriteDescriptorSet::default()
                        .dst_set(set)
                        .dst_binding(1)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .buffer_info(std::slice::from_ref(&x_info)),
                    vk::WriteDescriptorSet::default()
                        .dst_set(set)
                        .dst_binding(2)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .buffer_info(std::slice::from_ref(&o_info)),
                    vk::WriteDescriptorSet::default()
                        .dst_set(set)
                        .dst_binding(3)
                        .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC)
                        .buffer_info(std::slice::from_ref(&p_info)),
                ];
                device.update_descriptor_sets(&writes, &[]);
            }

            let words = spv_words_of(MATVEC_SPV);
            let shader = device
                .create_shader_module(
                    &vk::ShaderModuleCreateInfo::default().code(&words),
                    None,
                )
                .map_err(|e| format!("shader module failed: {e:?}"))?;
            let pipeline_layout = device
                .create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default()
                        .set_layouts(std::slice::from_ref(&set_layout)),
                    None,
                )
                .map_err(|e| format!("pipeline layout failed: {e:?}"))?;
            let entry = c"main";
            let stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(shader)
                .name(entry);
            let pipeline = device
                .create_compute_pipelines(
                    vk::PipelineCache::null(),
                    &[vk::ComputePipelineCreateInfo::default()
                        .stage(stage)
                        .layout(pipeline_layout)],
                    None,
                )
                .map_err(|_| "compute pipeline failed".to_string())?
                .into_iter()
                .next()
                .ok_or_else(|| "compute pipeline missing".to_string())?;
            device.destroy_shader_module(shader, None);

            let cmds = device
                .allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(lane.command_pool)
                        .level(vk::CommandBufferLevel::PRIMARY)
                        .command_buffer_count(1),
                )
                .map_err(|e| format!("command buffer failed: {e:?}"))?;
            let fence = device
                .create_fence(&vk::FenceCreateInfo::default(), None)
                .map_err(|e| format!("fence failed: {e:?}"))?;

            Ok(AshMatvec {
                rows,
                cols,
                plan,
                weight_idx,
                x_idx,
                out_idx,
                params_idx,
                param_stride,
                desc_pool,
                desc_sets,
                set_layout,
                pipeline,
                pipeline_layout,
                cmd: cmds[0],
                fence,
                upload_wall,
            })
        }
    }

    /// out = W · x, timed wall-to-wall: x memcpy in, one submit,
    /// fence wait, logits memcpy out.
    pub fn matvec(&self, lane: &mut AshLane, x: &[f32]) -> Result<(Vec<f32>, Duration), String> {
        if x.len() != self.cols {
            return Err("x width mismatch".to_string());
        }
        let t = Instant::now();
        {
            let s = lane.mapped_slice(self.x_idx);
            s[..x.len() * 4].copy_from_slice(bytemuck::cast_slice(x));
        }
        let device = lane.device.clone();
        unsafe {
            device
                .reset_command_buffer(self.cmd, vk::CommandBufferResetFlags::empty())
                .map_err(|e| format!("cmd reset failed: {e:?}"))?;
            device
                .begin_command_buffer(
                    self.cmd,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .map_err(|e| format!("cmd begin failed: {e:?}"))?;
            device.cmd_bind_pipeline(self.cmd, vk::PipelineBindPoint::COMPUTE, self.pipeline);
            for (b, &set) in self.desc_sets.iter().enumerate() {
                let row0 = b * self.plan.rows_per_buffer;
                let nrows = self.plan.rows_per_buffer.min(self.rows - row0);
                let chunks_here = nrows.div_ceil(self.plan.rows_per_chunk);
                for c in 0..chunks_here {
                    let global_chunk = (row0 / self.plan.rows_per_chunk) + c;
                    let rows_here = self
                        .plan
                        .rows_per_chunk
                        .min(self.rows - (row0 + c * self.plan.rows_per_chunk));
                    device.cmd_bind_descriptor_sets(
                        self.cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        self.pipeline_layout,
                        0,
                        &[set],
                        &[
                            (c * self.plan.rows_per_chunk * self.cols * 2) as u32,
                            (global_chunk as u64 * self.param_stride) as u32,
                        ],
                    );
                    device.cmd_dispatch(self.cmd, rows_here.div_ceil(64) as u32, 1, 1);
                }
            }
            device
                .end_command_buffer(self.cmd)
                .map_err(|e| format!("cmd end failed: {e:?}"))?;
            device
                .reset_fences(&[self.fence])
                .map_err(|e| format!("fence reset failed: {e:?}"))?;
            device
                .queue_submit(
                    lane.queue,
                    &[vk::SubmitInfo::default()
                        .command_buffers(std::slice::from_ref(&self.cmd))],
                    self.fence,
                )
                .map_err(|e| format!("submit failed: {e:?}"))?;
            device
                .wait_for_fences(&[self.fence], true, u64::MAX)
                .map_err(|e| format!("fence wait failed: {e:?}"))?;
        }
        let s = lane.mapped_slice(self.out_idx);
        let out: Vec<f32> = bytemuck::cast_slice(&s[..self.rows * 4]).to_vec();
        Ok((out, t.elapsed()))
    }

    pub fn plan(&self) -> ChunkPlan {
        self.plan
    }

    pub fn teardown(self, lane: &mut AshLane) {
        unsafe {
            let device = lane.device.clone();
            let _ = device.device_wait_idle();
            device.destroy_fence(self.fence, None);
            device.destroy_pipeline(self.pipeline, None);
            device.destroy_pipeline_layout(self.pipeline_layout, None);
            device.destroy_descriptor_pool(self.desc_pool, None);
            device.destroy_descriptor_set_layout(self.set_layout, None);
            device.free_command_buffers(lane.command_pool, &[self.cmd]);
        }
    }
}

/// The transposed BF16 matvec (the shared expert's shape): W is
/// stored [in_dim, out_dim]; the kernel computes the CPU path's
/// per-slice partials (slice = one CPU thread's input-row chunk)
/// and the caller joins them in slice order with the engine's
/// own join loop. Residency is one buffer per matrix (134 MiB at
/// the real dims — a single storage binding at exactly the ANV
/// range limit).
pub struct AshMatvecT {
    in_dim: usize,
    out_dim: usize,
    n_slices: usize,
    #[allow(dead_code)]
    weights_idx: usize,
    x_idx: usize,
    partials_idx: usize,
    #[allow(dead_code)]
    params_idx: usize,
    desc_pool: vk::DescriptorPool,
    desc_set: vk::DescriptorSet,
    pipeline: vk::Pipeline,
    pipeline_layout: vk::PipelineLayout,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    pub upload_wall: Duration,
}

impl AshMatvecT {
    pub fn new(
        lane: &mut AshLane,
        weights_bf16: &[u8],
        in_dim: usize,
        out_dim: usize,
        slice_rows: usize,
    ) -> Result<AshMatvecT, String> {
        if weights_bf16.len() != in_dim * out_dim * 2 {
            return Err("transposed weight byte length mismatch".to_string());
        }
        if slice_rows == 0 {
            return Err("slice_rows must be positive".to_string());
        }
        let n_slices = in_dim.div_ceil(slice_rows);
        let device = lane.device.clone();

        let t = Instant::now();
        let weights_idx = lane.alloc(
            weights_bf16.len() as u64,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            true,
        )?;
        if lane.allocations[weights_idx].mapped.is_none() {
            return Err("weight memory is not host-visible (no ReBAR window)".to_string());
        }
        lane.mapped_slice(weights_idx).copy_from_slice(weights_bf16);
        let upload_wall = t.elapsed();

        let x_idx = lane.alloc(
            (in_dim * 4) as u64,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            true,
        )?;
        let partials_idx = lane.alloc(
            (n_slices * out_dim * 4) as u64,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            true,
        )?;
        let params_idx = lane.alloc(
            16,
            vk::BufferUsageFlags::UNIFORM_BUFFER,
            true,
        )?;
        {
            let s = lane.mapped_slice(params_idx);
            let vals: [u32; 4] = [
                in_dim as u32,
                out_dim as u32,
                slice_rows as u32,
                n_slices as u32,
            ];
            for (i, v) in vals.iter().enumerate() {
                s[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
        }

        unsafe {
            let bindings = [
                vk::DescriptorSetLayoutBinding::default()
                    .binding(0)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(1)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(2)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(3)
                    .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE),
            ];
            let set_layout = device
                .create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                    None,
                )
                .map_err(|e| format!("set layout (t) failed: {e:?}"))?;
            let pool_sizes = [
                vk::DescriptorPoolSize::default()
                    .ty(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(3),
                vk::DescriptorPoolSize::default()
                    .ty(vk::DescriptorType::UNIFORM_BUFFER)
                    .descriptor_count(1),
            ];
            let desc_pool = device
                .create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default()
                        .pool_sizes(&pool_sizes)
                        .max_sets(1),
                    None,
                )
                .map_err(|e| format!("descriptor pool (t) failed: {e:?}"))?;
            let desc_sets = device
                .allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(desc_pool)
                        .set_layouts(std::slice::from_ref(&set_layout)),
                )
                .map_err(|e| format!("descriptor alloc (t) failed: {e:?}"))?;
            let set = desc_sets[0];
            let mk = |idx: usize| {
                vk::DescriptorBufferInfo::default()
                    .buffer(lane.buffer(idx))
                    .offset(0)
                    .range(vk::WHOLE_SIZE)
            };
            let (w_info, x_info, p_info, u_info) = (
                mk(weights_idx),
                mk(x_idx),
                mk(partials_idx),
                vk::DescriptorBufferInfo::default()
                    .buffer(lane.buffer(params_idx))
                    .offset(0)
                    .range(16),
            );
            let writes = [
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(std::slice::from_ref(&w_info)),
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(1)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(std::slice::from_ref(&x_info)),
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(2)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(std::slice::from_ref(&p_info)),
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(3)
                    .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                    .buffer_info(std::slice::from_ref(&u_info)),
            ];
            device.update_descriptor_sets(&writes, &[]);

            let words = spv_words_of(MATVEC_T_SPV);
            let shader = device
                .create_shader_module(
                    &vk::ShaderModuleCreateInfo::default().code(&words),
                    None,
                )
                .map_err(|e| format!("shader module (t) failed: {e:?}"))?;
            let pipeline_layout = device
                .create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default()
                        .set_layouts(std::slice::from_ref(&set_layout)),
                    None,
                )
                .map_err(|e| format!("pipeline layout (t) failed: {e:?}"))?;
            let entry = c"main";
            let stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(shader)
                .name(entry);
            let pipeline = device
                .create_compute_pipelines(
                    vk::PipelineCache::null(),
                    &[vk::ComputePipelineCreateInfo::default()
                        .stage(stage)
                        .layout(pipeline_layout)],
                    None,
                )
                .map_err(|_| "compute pipeline (t) failed".to_string())?
                .into_iter()
                .next()
                .ok_or_else(|| "compute pipeline (t) missing".to_string())?;
            device.destroy_shader_module(shader, None);
            device.destroy_descriptor_set_layout(set_layout, None);

            let cmds = device
                .allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(lane.command_pool)
                        .level(vk::CommandBufferLevel::PRIMARY)
                        .command_buffer_count(1),
                )
                .map_err(|e| format!("command buffer (t) failed: {e:?}"))?;
            let fence = device
                .create_fence(&vk::FenceCreateInfo::default(), None)
                .map_err(|e| format!("fence (t) failed: {e:?}"))?;

            Ok(AshMatvecT {
                in_dim,
                out_dim,
                n_slices,
                weights_idx,
                x_idx,
                partials_idx,
                params_idx,
                desc_pool,
                pipeline,
                pipeline_layout,
                cmd: cmds[0],
                fence,
                upload_wall,
                desc_set: set,
            })
        }
    }

    /// Compute the per-slice partials for `x` (n_slices × out_dim
    /// f32, slice-major). Timed wall-to-wall.
    pub fn partials(
        &self,
        lane: &mut AshLane,
        x: &[f32],
    ) -> Result<(Vec<f32>, Duration), String> {
        if x.len() != self.in_dim {
            return Err("x width mismatch (t)".to_string());
        }
        let t = Instant::now();
        {
            let s = lane.mapped_slice(self.x_idx);
            s[..x.len() * 4].copy_from_slice(bytemuck::cast_slice(x));
        }
        let device = lane.device.clone();
        unsafe {
            device
                .reset_command_buffer(self.cmd, vk::CommandBufferResetFlags::empty())
                .map_err(|e| format!("cmd reset (t) failed: {e:?}"))?;
            device
                .begin_command_buffer(
                    self.cmd,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .map_err(|e| format!("cmd begin (t) failed: {e:?}"))?;
            device.cmd_bind_pipeline(self.cmd, vk::PipelineBindPoint::COMPUTE, self.pipeline);
            device.cmd_bind_descriptor_sets(
                self.cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.pipeline_layout,
                0,
                &[self.desc_set],
                &[],
            );
            device.cmd_dispatch(
                self.cmd,
                self.out_dim.div_ceil(128) as u32,
                self.n_slices as u32,
                1,
            );
            device
                .end_command_buffer(self.cmd)
                .map_err(|e| format!("cmd end (t) failed: {e:?}"))?;
            device
                .reset_fences(&[self.fence])
                .map_err(|e| format!("fence reset (t) failed: {e:?}"))?;
            device
                .queue_submit(
                    lane.queue,
                    &[vk::SubmitInfo::default()
                        .command_buffers(std::slice::from_ref(&self.cmd))],
                    self.fence,
                )
                .map_err(|e| format!("submit (t) failed: {e:?}"))?;
            device
                .wait_for_fences(&[self.fence], true, u64::MAX)
                .map_err(|e| format!("fence wait (t) failed: {e:?}"))?;
        }
        let s = lane.mapped_slice(self.partials_idx);
        let n = self.n_slices * self.out_dim;
        let out: Vec<f32> = bytemuck::cast_slice(&s[..n * 4]).to_vec();
        Ok((out, t.elapsed()))
    }

    pub fn teardown(self, lane: &mut AshLane) {
        unsafe {
            let device = lane.device.clone();
            let _ = device.device_wait_idle();
            device.destroy_fence(self.fence, None);
            device.destroy_pipeline(self.pipeline, None);
            device.destroy_pipeline_layout(self.pipeline_layout, None);
            device.destroy_descriptor_pool(self.desc_pool, None);
            device.free_command_buffers(lane.command_pool, &[self.cmd]);
        }
    }
}

/// The engine-facing GPU state (M2): one lane holding the
/// output head and a VRAM-budget-bounded prefix of the MoE
/// layers' shared-expert matrices. Construction is fallible at
/// every step and the caller treats any failure as "no lane" —
/// the CPU path runs exactly as before. Residency order is the
/// head first (touched by every token, 100% hit), then shared
/// layers ascending: every shared matrix is also touched by
/// every token, so a resident GB of shared weights removes a
/// full GB of per-step disk traffic — the most traffic-efficient
/// residency the model offers, ahead of any routed expert.
pub struct GpuEngine {
    lane: AshLane,
    head: AshMatvec,
    /// Per MoE layer: Some((up, down)) when resident.
    shared: Vec<Option<(AshMatvecT, AshMatvecT)>>,
    /// M3: the shared MXFP4 kernel (built on first expert) and
    /// the heat-chosen resident routed experts, per layer.
    expert_kernel: Option<Mxfp4Kernel>,
    experts: Vec<std::collections::HashMap<usize, AshExpert>>,
    /// The CPU path's thread count: the shared kernels mirror
    /// matvec_bf16_t's input partition, which is threads-way.
    threads: usize,
}

impl GpuEngine {
    /// Open the lane and upload the head. `head_bytes` are the
    /// checkpoint's own BF16 bytes (the same bytes the RAM pin
    /// holds). Err = no lane; the caller proceeds on CPU.
    pub fn new(head_bytes: &[u8], rows: usize, cols: usize, n_layers: usize, threads: usize) -> Result<GpuEngine, String> {
        let mut lane = AshLane::try_new()?;
        let head = AshMatvec::new(&mut lane, head_bytes, rows, cols)?;
        eprintln!(
            "gpu lane: LIVE on {} — head {:.2} GB resident, {:.2} GB of {:.0} GB VRAM budget used",
            lane.device_name,
            head_bytes.len() as f64 / 1e9,
            lane.vram_charged() as f64 / 1e9,
            VRAM_BUDGET_BYTES as f64 / 1e9
        );
        Ok(GpuEngine {
            lane,
            head,
            shared: (0..n_layers).map(|_| None).collect(),
            expert_kernel: None,
            experts: (0..n_layers).map(|_| std::collections::HashMap::new()).collect(),
            threads: threads.max(1),
        })
    }

    /// Try to make one layer's shared pair resident. Returns
    /// false when the VRAM budget refuses — the natural bound,
    /// not an error: the caller stops asking.
    pub fn add_shared(&mut self, layer: usize, up: &[u8], down: &[u8], in_dim: usize, inter: usize) -> bool {
        let up_m = match AshMatvecT::new(&mut self.lane, up, in_dim, inter, in_dim.div_ceil(self.threads)) {
            Ok(m) => m,
            Err(_) => return false,
        };
        let down_m = match AshMatvecT::new(&mut self.lane, down, inter, in_dim, inter.div_ceil(self.threads)) {
            Ok(m) => m,
            Err(_) => {
                up_m.teardown(&mut self.lane);
                return false;
            }
        };
        self.shared[layer] = Some((up_m, down_m));
        true
    }

    pub fn shared_resident(&self, layer: usize) -> bool {
        self.shared.get(layer).map(|s| s.is_some()).unwrap_or(false)
    }

    pub fn resident_shared_layers(&self) -> usize {
        self.shared.iter().filter(|s| s.is_some()).count()
    }

    /// M3: try to make one routed expert resident. The caller
    /// checks the budget up front (the four ranges plus params);
    /// false means the lane refused — the expert stays on the
    /// CPU fetch path, which is always correct.
    pub fn add_expert(
        &mut self,
        layer: usize,
        e: usize,
        up: &[u8],
        up_scale: &[u8],
        down: &[u8],
        down_scale: &[u8],
        h_dim: usize,
        inter: usize,
    ) -> bool {
        if self.expert_kernel.is_none() {
            match Mxfp4Kernel::new(&mut self.lane, h_dim, inter, h_dim) {
                Ok(k) => self.expert_kernel = Some(k),
                Err(_) => return false,
            }
        }
        let kernel = self.expert_kernel.as_ref().unwrap();
        match AshExpert::new(&mut self.lane, kernel, up, up_scale, down, down_scale, h_dim, inter) {
            Ok(x) => {
                self.experts[layer].insert(e, x);
                true
            }
            Err(_) => false,
        }
    }

    pub fn expert_resident(&self, layer: usize, e: usize) -> bool {
        self.experts.get(layer).map(|m| m.contains_key(&e)).unwrap_or(false)
    }

    pub fn resident_experts(&self) -> usize {
        self.experts.iter().map(|m| m.len()).sum()
    }

    /// GPU y for one resident expert (pre-norm — moe() applies
    /// the per-expert RMSNorm and the routing weight on CPU, in
    /// topk order, exactly as the CPU path does).
    pub fn expert_compute(&mut self, layer: usize, e: usize, x: &[f32]) -> Result<Vec<f32>, String> {
        let kernel = self
            .expert_kernel
            .as_ref()
            .ok_or_else(|| "expert kernel not built".to_string())?;
        let expert = self.experts[layer]
            .get(&e)
            .ok_or_else(|| format!("expert {e} on layer {layer} not resident"))?;
        expert.compute(&mut self.lane, kernel, x)
    }

    pub fn vram_charged(&self) -> u64 {
        self.lane.vram_charged()
    }

    pub fn head_matvec(&mut self, x: &[f32]) -> Result<Vec<f32>, String> {
        let (out, _) = self.head.matvec(&mut self.lane, x)?;
        Ok(out)
    }

    /// Per-slice partials for one resident shared matrix
    /// (`up` selects the pair's first matrix). The caller joins
    /// them in slice order — the engine's own join.
    pub fn shared_partials(&mut self, layer: usize, up: bool, x: &[f32]) -> Result<Vec<f32>, String> {
        let pair = self.shared[layer]
            .as_ref()
            .ok_or_else(|| format!("layer {layer} shared pair not resident"))?;
        let (flat, _) = if up {
            pair.0.partials(&mut self.lane, x)?
        } else {
            pair.1.partials(&mut self.lane, x)?
        };
        Ok(flat)
    }
}

// =====================================================================
// MXFP4 expert lane (M3): on-device dequant + matvec for routed
// experts, mirroring model::expert_compute's per-row f32 chain
// exactly. One thread per output row; the E8M0 scale is built by
// bits in the shader (never exp2), the E2M1 magnitudes are the
// CPU table's exact constants, and `precise` forbids FMA
// contraction — dequant is exact, the chain rounds as the CPU's
// does. The up projection's ReLU² epilogue runs in-kernel; the
// down projection reads the mid buffer directly, so one submit
// computes a whole expert and the mid vector never leaves the
// card. The per-expert RMSNorm and the routing-weight sum stay
// on CPU in moe(), in topk order, untouched.
// =====================================================================

pub const MATVEC_MXFP4_SPV: &[u8] = include_bytes!("matvec_mxfp4.spv");

pub struct Mxfp4Kernel {
    pipeline: vk::Pipeline,
    /// Kept alive for the kernel's whole life: descriptor sets
    /// bind through this layout at dispatch time.
    pipeline_layout: vk::PipelineLayout,
    set_layout: vk::DescriptorSetLayout,
    pool: vk::DescriptorPool,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    x_idx: usize,
    mid_idx: usize,
    out_idx: usize,
    max_in: usize,
    max_out: usize,
}

pub struct Mxfp4Matrix {
    set: vk::DescriptorSet,
    rows: u32,
}

pub struct AshExpert {
    up: Mxfp4Matrix,
    down: Mxfp4Matrix,
}

impl Mxfp4Kernel {
    pub fn new(
        lane: &mut AshLane,
        max_in: usize,
        max_mid: usize,
        max_out: usize,
    ) -> Result<Mxfp4Kernel, String> {
        let device = lane.device.clone();
        let set_layout = unsafe {
            let bindings: Vec<_> = (0..4u32)
                .map(|b| {
                    vk::DescriptorSetLayoutBinding::default()
                        .binding(b)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .descriptor_count(1)
                        .stage_flags(vk::ShaderStageFlags::COMPUTE)
                })
                .chain(std::iter::once(
                    vk::DescriptorSetLayoutBinding::default()
                        .binding(4)
                        .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                        .descriptor_count(1)
                        .stage_flags(vk::ShaderStageFlags::COMPUTE),
                ))
                .collect();
            device
                .create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                    None,
                )
                .map_err(|e| format!("mxfp4 set layout failed: {e:?}"))?
        };
        let pool = unsafe {
            device
                .create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default()
                        .pool_sizes(&[
                            vk::DescriptorPoolSize::default()
                                .ty(vk::DescriptorType::STORAGE_BUFFER)
                                .descriptor_count(4096),
                            vk::DescriptorPoolSize::default()
                                .ty(vk::DescriptorType::UNIFORM_BUFFER)
                                .descriptor_count(1024),
                        ])
                        .max_sets(1024),
                    None,
                )
                .map_err(|e| format!("mxfp4 descriptor pool failed: {e:?}"))?
        };
        let pipeline_layout = unsafe {
            device
                .create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default()
                        .set_layouts(std::slice::from_ref(&set_layout)),
                    None,
                )
                .map_err(|e| format!("mxfp4 pipeline layout failed: {e:?}"))?
        };
        let pipeline = unsafe {
            let words = spv_words_of(MATVEC_MXFP4_SPV);
            let shader = device
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)
                .map_err(|e| format!("mxfp4 shader module failed: {e:?}"))?;
            let entry = std::ffi::CString::new("main").unwrap();
            let stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(shader)
                .name(&entry);
            let made = device.create_compute_pipelines(
                vk::PipelineCache::null(),
                &[vk::ComputePipelineCreateInfo::default()
                    .stage(stage)
                    .layout(pipeline_layout)],
                None,
            );
            device.destroy_shader_module(shader, None);
            made.map_err(|(_, e)| format!("mxfp4 pipeline failed: {e:?}"))?[0]
        };
        let cmd = unsafe {
            device
                .allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(lane.command_pool)
                        .level(vk::CommandBufferLevel::PRIMARY)
                        .command_buffer_count(1),
                )
                .map_err(|e| format!("mxfp4 cmd alloc failed: {e:?}"))?[0]
        };
        let fence = unsafe {
            device
                .create_fence(&vk::FenceCreateInfo::default(), None)
                .map_err(|e| format!("mxfp4 fence failed: {e:?}"))?
        };
        let x_idx = lane.alloc(
            (max_in * 4) as u64,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            true,
        )?;
        let mid_idx = lane.alloc(
            (max_mid * 4) as u64,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            false,
        )?;
        let out_idx = lane.alloc(
            (max_out * 4) as u64,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            true,
        )?;
        if lane.allocations[x_idx].mapped.is_none() || lane.allocations[out_idx].mapped.is_none() {
            return Err("mxfp4 scratch is not host-visible (no ReBAR window)".to_string());
        }
        Ok(Mxfp4Kernel {
            pipeline,
            pipeline_layout,
            set_layout,
            pool,
            cmd,
            fence,
            x_idx,
            mid_idx,
            out_idx,
            max_in,
            max_out,
        })
    }

    fn matrix(
        &self,
        lane: &mut AshLane,
        packed: &[u8],
        scales: &[u8],
        x_buf: vk::Buffer,
        out_buf: vk::Buffer,
        in_dim: u32,
        out_rows: u32,
        relu2: bool,
    ) -> Result<Mxfp4Matrix, String> {
        let device = lane.device.clone();
        let packed_idx = lane.alloc(
            packed.len() as u64,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            true,
        )?;
        if lane.allocations[packed_idx].mapped.is_none() {
            return Err("expert packed memory is not host-visible".to_string());
        }
        lane.mapped_slice(packed_idx).copy_from_slice(packed);
        let scales_idx = lane.alloc(
            scales.len() as u64,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            true,
        )?;
        if lane.allocations[scales_idx].mapped.is_none() {
            return Err("expert scale memory is not host-visible".to_string());
        }
        lane.mapped_slice(scales_idx).copy_from_slice(scales);
        let params_idx = lane.alloc(16, vk::BufferUsageFlags::UNIFORM_BUFFER, true)?;
        {
            let s = lane.mapped_slice(params_idx);
            let vals: [u32; 4] = [in_dim, out_rows, relu2 as u32, in_dim / 8];
            for (i, v) in vals.iter().enumerate() {
                s[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
        }
        let set = unsafe {
            device
                .allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(self.pool)
                        .set_layouts(std::slice::from_ref(&self.set_layout)),
                )
                .map_err(|e| format!("mxfp4 set alloc failed: {e:?}"))?[0]
        };
        let infos = [
            vk::DescriptorBufferInfo::default()
                .buffer(lane.buffer(packed_idx))
                .offset(0)
                .range(packed.len() as u64),
            vk::DescriptorBufferInfo::default()
                .buffer(lane.buffer(scales_idx))
                .offset(0)
                .range(scales.len() as u64),
            vk::DescriptorBufferInfo::default().buffer(x_buf).offset(0).range(vk::WHOLE_SIZE),
            vk::DescriptorBufferInfo::default().buffer(out_buf).offset(0).range(vk::WHOLE_SIZE),
            vk::DescriptorBufferInfo::default()
                .buffer(lane.buffer(params_idx))
                .offset(0)
                .range(16),
        ];
        let types = [
            vk::DescriptorType::STORAGE_BUFFER,
            vk::DescriptorType::STORAGE_BUFFER,
            vk::DescriptorType::STORAGE_BUFFER,
            vk::DescriptorType::STORAGE_BUFFER,
            vk::DescriptorType::UNIFORM_BUFFER,
        ];
        let writes: Vec<_> = infos
            .iter()
            .zip(types.iter())
            .enumerate()
            .map(|(i, (info, ty))| {
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(i as u32)
                    .descriptor_type(*ty)
                    .buffer_info(std::slice::from_ref(info))
            })
            .collect();
        unsafe { device.update_descriptor_sets(&writes, &[]) };
        Ok(Mxfp4Matrix { set, rows: out_rows })
    }
}

impl AshExpert {
    /// Upload one expert's four byte ranges as two GPU matrices
    /// wired through the kernel's x/mid/out scratch.
    pub fn new(
        lane: &mut AshLane,
        kernel: &Mxfp4Kernel,
        up: &[u8],
        up_scale: &[u8],
        down: &[u8],
        down_scale: &[u8],
        h_dim: usize,
        inter: usize,
    ) -> Result<AshExpert, String> {
        let up = kernel.matrix(
            lane,
            up,
            up_scale,
            lane.buffer(kernel.x_idx),
            lane.buffer(kernel.mid_idx),
            h_dim as u32,
            inter as u32,
            true,
        )?;
        let down = kernel.matrix(
            lane,
            down,
            down_scale,
            lane.buffer(kernel.mid_idx),
            lane.buffer(kernel.out_idx),
            inter as u32,
            h_dim as u32,
            false,
        )?;
        Ok(AshExpert { up, down })
    }

    /// y = expert(x) — bitwise the CPU expert_compute result on
    /// the same bytes: up (with ReLU²) into the mid scratch, a
    /// shader-write→read barrier, down into the out scratch, one
    /// submit, then y read back.
    pub fn compute(
        &self,
        lane: &mut AshLane,
        kernel: &Mxfp4Kernel,
        x: &[f32],
    ) -> Result<Vec<f32>, String> {
        if x.len() > kernel.max_in {
            return Err("expert input wider than the kernel scratch".to_string());
        }
        {
            let s = lane.mapped_slice(kernel.x_idx);
            let dst = unsafe {
                std::slice::from_raw_parts_mut(s.as_mut_ptr() as *mut f32, x.len())
            };
            dst.copy_from_slice(x);
        }
        let device = lane.device.clone();
        unsafe {
            let cmd = kernel.cmd;
            device
                .reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                .map_err(|e| format!("mxfp4 cmd reset failed: {e:?}"))?;
            device
                .begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())
                .map_err(|e| format!("mxfp4 cmd begin failed: {e:?}"))?;
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, kernel.pipeline);
            device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                kernel.pipeline_layout,
                0,
                &[self.up.set],
                &[],
            );
            device.cmd_dispatch(cmd, self.up.rows.div_ceil(128), 1, 1);
            let barrier = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ);
            device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[barrier],
                &[],
                &[],
            );
            device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                kernel.pipeline_layout,
                0,
                &[self.down.set],
                &[],
            );
            device.cmd_dispatch(cmd, self.down.rows.div_ceil(128), 1, 1);
            device
                .end_command_buffer(cmd)
                .map_err(|e| format!("mxfp4 cmd end failed: {e:?}"))?;
            device
                .queue_submit(
                    lane.queue,
                    &[vk::SubmitInfo::default().command_buffers(&[cmd])],
                    kernel.fence,
                )
                .map_err(|e| format!("mxfp4 submit failed: {e:?}"))?;
            device
                .wait_for_fences(&[kernel.fence], true, u64::MAX)
                .map_err(|e| format!("mxfp4 wait failed: {e:?}"))?;
            device
                .reset_fences(&[kernel.fence])
                .map_err(|e| format!("mxfp4 fence reset failed: {e:?}"))?;
        }
        let n = self.down.rows as usize;
        if n > kernel.max_out {
            return Err("expert output wider than the kernel scratch".to_string());
        }
        let s = lane.mapped_slice(kernel.out_idx);
        let src = unsafe { std::slice::from_raw_parts(s.as_ptr() as *const f32, n) };
        Ok(src.to_vec())
    }
}
