//! Cross-platform `wgpu` Compute Shader render backend (Metal / Vulkan / DX12).
//!
//! Enabled via `--features gpu`. Executes the linear color-grading stage on GPU
//! compute workgroups and delegates semantic frequency separation / liquify cleanly.

use crate::backend::{RenderBackend, RenderInput};
use crate::cpu::CpuBackend;
use bytemuck::{Pod, Zeroable};
use luminars_core::color::white_balance_gains;
use luminars_core::{LinearImage, LuminarsError, Result};
use wgpu::util::DeviceExt;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ColorUniforms {
    exposure_mult: f32,
    contrast: f32,
    highlights: f32,
    shadows: f32,
    wb_r: f32,
    wb_g: f32,
    wb_b: f32,
    saturation: f32,
    vibrance: f32,
    width: u32,
    height: u32,
    _pad: u32,
}

pub struct WgpuBackend {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    bind_group_layout: wgpu::BindGroupLayout,
}

impl WgpuBackend {
    /// Attempt to initialize a hardware/software `wgpu` compute device.
    pub fn try_new() -> Result<Self> {
        pollster::block_on(Self::try_new_async())
    }

    async fn try_new_async() -> Result<Self> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
                ..Default::default()
            })
            .await
            .map_err(|e| LuminarsError::Render(format!("no wgpu adapter found: {e}")))?;

        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("luminars-wgpu-device"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::downlevel_defaults(),
                memory_hints: wgpu::MemoryHints::Performance,
                ..Default::default()
            })
            .await
            .map_err(|e| LuminarsError::Render(format!("failed to create wgpu device: {e}")))?;

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("color-grade-wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/color_grade.wgsl").into()),
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("color-grade-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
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
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("color-grade-pl"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("color-grade-pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

        Ok(Self {
            device,
            queue,
            pipeline,
            bind_group_layout,
        })
    }

    fn run_color_shader(&self, src: &LinearImage, input: &RenderInput<'_>) -> Result<LinearImage> {
        let color = &input.recipe.color;
        let wb = white_balance_gains(color.temp_offset, color.tint);
        let uniforms = ColorUniforms {
            exposure_mult: 2.0f32.powf(color.exposure),
            contrast: color.contrast,
            highlights: color.highlights,
            shadows: color.shadows,
            wb_r: wb[0],
            wb_g: wb[1],
            wb_b: wb[2],
            saturation: color.saturation,
            vibrance: color.vibrance,
            width: src.width,
            height: src.height,
            _pad: 0,
        };

        let byte_size = (src.pixels.len() * std::mem::size_of::<[f32; 4]>()) as u64;

        let uniform_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("color-uniforms"),
                contents: bytemuck::bytes_of(&uniforms),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let src_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("src-pixels"),
                contents: bytemuck::cast_slice(&src.pixels),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let dst_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("dst-pixels"),
            size: byte_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback-pixels"),
            size: byte_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("color-grade-bg"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: src_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: dst_buf.as_entire_binding(),
                },
            ],
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("color-grade-enc"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("color-grade-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(src.width.div_ceil(16), src.height.div_ceil(16), 1);
        }
        encoder.copy_buffer_to_buffer(&dst_buf, 0, &readback_buf, 0, byte_size);
        self.queue.submit(Some(encoder.finish()));

        let slice = readback_buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv()
            .map_err(|e| LuminarsError::Render(format!("GPU map channel error: {e}")))?
            .map_err(|e| LuminarsError::Render(format!("GPU buffer map error: {e:?}")))?;

        let data = slice
            .get_mapped_range()
            .map_err(|e| LuminarsError::Render(format!("GPU mapped range error: {e}")))?;
        let out_pixels: Vec<[f32; 4]> = bytemuck::cast_slice(&data).to_vec();
        drop(data);
        readback_buf.unmap();

        LinearImage::from_pixels(src.width, src.height, out_pixels)
    }
}

impl RenderBackend for WgpuBackend {
    fn name(&self) -> &'static str {
        "wgpu-compute-linear-f32"
    }

    fn render(&self, input: &RenderInput<'_>) -> Result<LinearImage> {
        input.recipe.validate()?;
        let has_cpu_only_stages = input.lut.is_some()
            || input.recipe.color.skin_tone.hue_shift.abs() > 1e-4
            || input.recipe.color.skin_tone.saturation.abs() > 1e-4
            || input.recipe.color.skin_tone.luminance.abs() > 1e-4
            || input.recipe.retouch.frequency_separation.skin_evenness > 1e-4
            || input.recipe.retouch.auto_blemish_removal.enabled
            || input.recipe.retouch.eye_brighten > 1e-4
            || input.recipe.retouch.teeth_whiten > 1e-4
            || !input.recipe.liquify.is_noop();

        if has_cpu_only_stages {
            // Hybrid path: fall back to full tiled CPU reference until remaining shaders land.
            return CpuBackend.render(input);
        }

        self.run_color_shader(input.image, input)
    }
}
