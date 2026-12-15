//! Cross-platform `wgpu` Compute Shader render backend (Metal / Vulkan / DX12).
//!
//! Shares source mask protection and sparse donor healing with CPU before GPU processing:
//! 1. Stage 1 (`color_grade.wgsl`): Exposure, White Balance, Highlights/Shadows/Whites/Blacks,
//!    Dehaze, Soft Shoulder, Brightness, Contrast, Skin-Protected Vibrance & Saturation,
//!    8-Band HSL Mixer, Skin-Targeted HSL, 3-Way Color Grading, 256-entry Tone Curve LUT,
//!    and `.cube` 3D LUT trilinear sampling.
//! 2. Stage 1b (`detail_enhance.wgsl` + `guided_filter.wgsl` + `box_filter_vec4.wgsl`):
//!    Luminance/Chroma Denoise, Clarity, Texture, and Edge-Masked Sharpening.
//! 3. Stage 2 & 2b (`freq_sep_retouch.wgsl`): Guided Filter Frequency Separation, semantic eye brightening, and teeth whitening.
//! 4. Stage 3 (`liquify.wgsl`): FaceMesh anchor inverse-warp liquify (Catmull-Rom bicubic).
//! 5. Stage 4 (`geometry.wgsl`): Rotate 90, flip, straighten w/ inscribed auto-crop, normalized crop.
//! 6. Stage 5 (`effects.wgsl`): Post-crop Vignette & deterministic PCG32 Film Grain.

use crate::backend::{RenderBackend, RenderInput};
use crate::cpu::PatchRadii;
use crate::portrait::{heal_spots, protected_skin_masks};
use crate::curve::{BakedToneCurve, ResolvedGeometry};
use crate::tiling::plan_tiles;
use bytemuck::{Pod, Zeroable};
use luminars_core::color::white_balance_gains;
use luminars_core::{
    EffectsPipeline, FaceSummary, GeometryPipeline, LinearImage, LiquifyPipeline, LuminarsError,
    Lut3D, MaskBuffer, Recipe, Result,
};
use wgpu::util::DeviceExt;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ColorUniforms {
    exposure_mult: f32,
    brightness: f32,
    contrast: f32,
    highlights: f32,

    shadows: f32,
    whites: f32,
    blacks: f32,
    dehaze: f32,

    wb_r: f32,
    wb_g: f32,
    wb_b: f32,
    saturation: f32,

    vibrance: f32,
    skin_hue_shift: f32,
    skin_saturation: f32,
    skin_luminance: f32,

    lut_strength: f32,
    lut_size: u32,
    has_skin_mask: u32,
    has_hsl: u32,

    has_grading: u32,
    has_curve: u32,
    width: u32,
    height: u32,

    grading_balance: f32,
    lut_skin_protect: f32,
    calib_shadow_tint: f32,
    has_calibration: u32,

    lut_domain_min: [f32; 4],
    lut_domain_max: [f32; 4],

    hsl_bands: [[f32; 4]; 8],

    cg_shadows: [f32; 4],
    cg_midtones: [f32; 4],
    cg_highlights: [f32; 4],

    calib_row0: [f32; 4],
    calib_row1: [f32; 4],
    calib_row2: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct BoxUniforms {
    width: u32,
    height: u32,
    radius: u32,
    axis: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GuidedUniforms {
    width: u32,
    height: u32,
    eps: f32,
    mode: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct DetailUniforms {
    width: u32,
    height: u32,
    mode: u32,
    _pad0: u32,

    param0: f32,
    param1: f32,
    _pad1: f32,
    _pad2: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct RetouchUniforms {
    width: u32,
    height: u32,
    skin_evenness: f32,
    texture_preserve: f32,

    eye_brighten: f32,
    teeth_whiten: f32,
    has_skin_mask: u32,
    has_eye_mask: u32,

    has_teeth_mask: u32,
    fs_enabled: u32,
    mid_tone_smooth: f32,
    creamy_glow: f32,

    dewy_luster: f32,
    skin_finish_enabled: u32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LiquifyUniforms {
    width: u32,
    height: u32,
    face_count: u32,
    background_protect: f32,

    jawline_slim: f32,
    cheekbone_reduce: f32,
    eye_enlarge: f32,
    nose_slim: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuFaceAnchors {
    size_xy: [f32; 4],
    jaw_lr: [f32; 4],
    cheek_lr: [f32; 4],
    eye_lr: [f32; 4],
    nose_lr: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GeometryUniforms {
    src_w: u32,
    src_h: u32,
    out_w: u32,
    out_h: u32,

    crop_x: f32,
    crop_y: f32,
    crop_w: f32,
    crop_h: f32,

    cos_theta: f32,
    sin_theta: f32,
    inv_zoom: f32,
    aspect: f32,

    rot_quadrants: u32,
    flip_h: u32,
    flip_v: u32,
    _pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct EffectsUniforms {
    width: u32,
    height: u32,
    vig_active: u32,
    grain_active: u32,

    vig_amount: f32,
    vig_midpoint: f32,
    vig_feather: f32,
    vig_roundness: f32,

    grain_amount: f32,
    grain_size: f32,
    grain_roughness: f32,
    _pad0: f32,
}

pub struct WgpuBackend {
    device: wgpu::Device,
    queue: wgpu::Queue,
    adapter_name: String,

    color_pipeline: wgpu::ComputePipeline,
    color_bgl: wgpu::BindGroupLayout,

    box_pipeline: wgpu::ComputePipeline,
    box_bgl: wgpu::BindGroupLayout,

    guided_extract_pipeline: wgpu::ComputePipeline,
    guided_prep_pipeline: wgpu::ComputePipeline,
    guided_solve_pipeline: wgpu::ComputePipeline,
    guided_apply_f32_pipeline: wgpu::ComputePipeline,
    guided_apply_lane_pipeline: wgpu::ComputePipeline,
    guided_bgl: wgpu::BindGroupLayout,

    detail_pipeline: wgpu::ComputePipeline,
    detail_bgl: wgpu::BindGroupLayout,

    retouch_pipeline: wgpu::ComputePipeline,
    retouch_bgl: wgpu::BindGroupLayout,

    liquify_pipeline: wgpu::ComputePipeline,
    liquify_bgl: wgpu::BindGroupLayout,

    geometry_pipeline: wgpu::ComputePipeline,
    geometry_bgl: wgpu::BindGroupLayout,

    effects_pipeline: wgpu::ComputePipeline,
    effects_bgl: wgpu::BindGroupLayout,
}

impl WgpuBackend {
    pub fn try_new() -> Result<Self> {
        pollster::block_on(Self::try_new_async())
    }

    pub fn adapter_name(&self) -> &str {
        &self.adapter_name
    }

    async fn try_new_async() -> Result<Self> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = match instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
                ..Default::default()
            })
            .await
        {
            Ok(a) => a,
            Err(_) => instance
                .request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::LowPower,
                    compatible_surface: None,
                    force_fallback_adapter: true,
                    ..Default::default()
                })
                .await
                .map_err(|e| LuminarsError::Render(format!("no wgpu adapter found: {e}")))?,
        };

        let adapter_name = adapter.get_info().name;
        let limits = wgpu::Limits::default().using_resolution(adapter.limits());

        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("luminars-wgpu-device"),
                required_features: wgpu::Features::empty(),
                required_limits: limits,
                memory_hints: wgpu::MemoryHints::Performance,
                ..Default::default()
            })
            .await
            .map_err(|e| LuminarsError::Render(format!("failed to create wgpu device: {e}")))?;

        // 1. Color Grade
        let color_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("color-grade-bgl"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, true),
                storage_entry(5, false),
            ],
        });
        let color_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("color-grade-wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/color_grade.wgsl").into()),
        });
        let color_pipeline =
            create_compute_pipeline(&device, "color-grade", &color_bgl, &color_shader, "main");

        // 2. Separable Box Filter
        let box_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("box-filter-bgl"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, false),
            ],
        });
        let box_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("box-filter-wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/box_filter_vec4.wgsl").into()),
        });
        let box_pipeline =
            create_compute_pipeline(&device, "box-filter", &box_bgl, &box_shader, "main");

        // 3. Guided Filter
        let guided_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("guided-filter-bgl"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, false),
                storage_entry(5, false),
            ],
        });
        let guided_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("guided-filter-wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/guided_filter.wgsl").into()),
        });
        let guided_extract_pipeline = create_compute_pipeline(
            &device,
            "gf-extract",
            &guided_bgl,
            &guided_shader,
            "extract_channel",
        );
        let guided_prep_pipeline = create_compute_pipeline(
            &device,
            "gf-prep",
            &guided_bgl,
            &guided_shader,
            "prep_stats",
        );
        let guided_solve_pipeline = create_compute_pipeline(
            &device,
            "gf-solve",
            &guided_bgl,
            &guided_shader,
            "solve_ab",
        );
        let guided_apply_f32_pipeline = create_compute_pipeline(
            &device,
            "gf-apply-f32",
            &guided_bgl,
            &guided_shader,
            "apply_q_f32",
        );
        let guided_apply_lane_pipeline = create_compute_pipeline(
            &device,
            "gf-apply-lane",
            &guided_bgl,
            &guided_shader,
            "apply_q_lane",
        );

        // 4. Detail Enhance (Denoise / Clarity / Texture / Sharpening)
        let detail_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("detail-bgl"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, false),
            ],
        });
        let detail_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("detail-enhance-wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/detail_enhance.wgsl").into()),
        });
        let detail_pipeline =
            create_compute_pipeline(&device, "detail-enhance", &detail_bgl, &detail_shader, "main");

        // 5. Frequency Separation + Localized Retouch
        let retouch_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("retouch-bgl"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, true),
                storage_entry(5, false),
            ],
        });
        let retouch_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("freq-sep-retouch-wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/freq_sep_retouch.wgsl").into()),
        });
        let retouch_pipeline = create_compute_pipeline(
            &device,
            "freq-sep-retouch",
            &retouch_bgl,
            &retouch_shader,
            "main",
        );

        // 6. Inverse-Warp Liquify
        let liquify_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("liquify-bgl"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, false),
            ],
        });
        let liquify_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("liquify-wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/liquify.wgsl").into()),
        });
        let liquify_pipeline =
            create_compute_pipeline(&device, "liquify", &liquify_bgl, &liquify_shader, "main");

        // 7. Geometry & Framing
        let geometry_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("geometry-bgl"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, false),
            ],
        });
        let geometry_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("geometry-wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/geometry.wgsl").into()),
        });
        let geometry_pipeline =
            create_compute_pipeline(&device, "geometry", &geometry_bgl, &geometry_shader, "main");

        // 8. Post-Crop Effects (Vignette & Grain)
        let effects_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("effects-bgl"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, false),
            ],
        });
        let effects_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("effects-wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/effects.wgsl").into()),
        });
        let effects_pipeline =
            create_compute_pipeline(&device, "effects", &effects_bgl, &effects_shader, "main");

        Ok(Self {
            device,
            queue,
            adapter_name,
            color_pipeline,
            color_bgl,
            box_pipeline,
            box_bgl,
            guided_extract_pipeline,
            guided_prep_pipeline,
            guided_solve_pipeline,
            guided_apply_f32_pipeline,
            guided_apply_lane_pipeline,
            guided_bgl,
            detail_pipeline,
            detail_bgl,
            retouch_pipeline,
            retouch_bgl,
            liquify_pipeline,
            liquify_bgl,
            geometry_pipeline,
            geometry_bgl,
            effects_pipeline,
            effects_bgl,
        })
    }

    fn create_storage_buf(&self, label: &str, bytes: u64, copy_src: bool) -> wgpu::Buffer {
        let mut usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
        if copy_src {
            usage |= wgpu::BufferUsages::COPY_SRC;
        }
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: bytes.max(16),
            usage,
            mapped_at_creation: false,
        })
    }

    fn upload_storage_slice<T: Pod>(&self, label: &str, data: &[T]) -> wgpu::Buffer {
        self.device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytemuck::cast_slice(data),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            })
    }

    fn readback_vec4(&self, buf: &wgpu::Buffer, count: usize) -> Result<Vec<[f32; 4]>> {
        let byte_size = (count * std::mem::size_of::<[f32; 4]>()) as u64;
        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback-vec4"),
            size: byte_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("readback-enc"),
            });
        enc.copy_buffer_to_buffer(buf, 0, &readback, 0, byte_size);
        self.queue.submit(Some(enc.finish()));

        let slice = readback.slice(..);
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
        let out: Vec<[f32; 4]> = bytemuck::cast_slice(&data).to_vec();
        drop(data);
        readback.unmap();
        Ok(out)
    }

    fn dispatch_box_vec4(
        &self,
        enc: &mut wgpu::CommandEncoder,
        src: &wgpu::Buffer,
        tmp: &wgpu::Buffer,
        dst: &wgpu::Buffer,
        width: u32,
        height: u32,
        radius: u32,
    ) {
        let wg_x = width.div_ceil(16);
        let wg_y = height.div_ceil(16);

        let u_h = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("box-u-h"),
            contents: bytemuck::bytes_of(&BoxUniforms {
                width,
                height,
                radius,
                axis: 0,
            }),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let bg_h = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("box-bg-h"),
            layout: &self.box_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: u_h.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: src.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: tmp.as_entire_binding() },
            ],
        });

        let u_v = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("box-u-v"),
            contents: bytemuck::bytes_of(&BoxUniforms {
                width,
                height,
                radius,
                axis: 1,
            }),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let bg_v = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("box-bg-v"),
            layout: &self.box_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: u_v.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: tmp.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: dst.as_entire_binding() },
            ],
        });

        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("box-h"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.box_pipeline);
            pass.set_bind_group(0, &bg_h, &[]);
            pass.dispatch_workgroups(wg_x, wg_y, 1);
        }
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("box-v"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.box_pipeline);
            pass.set_bind_group(0, &bg_v, &[]);
            pass.dispatch_workgroups(wg_x, wg_y, 1);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_guided_step(
        &self,
        enc: &mut wgpu::CommandEncoder,
        pipeline: &wgpu::ComputePipeline,
        width: u32,
        height: u32,
        eps: f32,
        mode: u32,
        rgba_or_stats: &wgpu::Buffer,
        guide_i: &wgpu::Buffer,
        input_p: &wgpu::Buffer,
        out_vec4: &wgpu::Buffer,
        out_f32: &wgpu::Buffer,
    ) {
        let u = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("gf-u"),
            contents: bytemuck::bytes_of(&GuidedUniforms {
                width,
                height,
                eps,
                mode,
            }),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gf-bg"),
            layout: &self.guided_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: u.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: rgba_or_stats.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: guide_i.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: input_p.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: out_vec4.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: out_f32.as_entire_binding() },
            ],
        });
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("gf-step"),
            timestamp_writes: None,
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(width.div_ceil(16), height.div_ceil(16), 1);
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_guided_filter(
        &self,
        enc: &mut wgpu::CommandEncoder,
        width: u32,
        height: u32,
        radius: u32,
        eps: f32,
        clamp_01: bool,
        guide_i: &wgpu::Buffer,
        input_p: &wgpu::Buffer,
        scratch_a: &wgpu::Buffer,
        scratch_b: &wgpu::Buffer,
        scratch_c: &wgpu::Buffer,
        dummy_f32: &wgpu::Buffer,
        out_f32: Option<&wgpu::Buffer>,
        out_lane: Option<(&wgpu::Buffer, u32)>,
    ) {
        self.dispatch_guided_step(
            enc,
            &self.guided_prep_pipeline,
            width,
            height,
            eps,
            0,
            scratch_c,
            guide_i,
            input_p,
            scratch_a,
            dummy_f32,
        );
        self.dispatch_box_vec4(enc, scratch_a, scratch_b, scratch_c, width, height, radius);
        self.dispatch_guided_step(
            enc,
            &self.guided_solve_pipeline,
            width,
            height,
            eps,
            0,
            scratch_c,
            guide_i,
            input_p,
            scratch_a,
            dummy_f32,
        );
        self.dispatch_box_vec4(enc, scratch_a, scratch_b, scratch_c, width, height, radius);

        if let Some(dst_f32) = out_f32 {
            self.dispatch_guided_step(
                enc,
                &self.guided_apply_f32_pipeline,
                width,
                height,
                eps,
                u32::from(clamp_01),
                scratch_c,
                guide_i,
                input_p,
                scratch_a,
                dst_f32,
            );
        }
        if let Some((dst_vec4, lane)) = out_lane {
            let mode = (lane & 3) | if clamp_01 { 4 } else { 0 };
            self.dispatch_guided_step(
                enc,
                &self.guided_apply_lane_pipeline,
                width,
                height,
                eps,
                mode,
                scratch_c,
                guide_i,
                input_p,
                dst_vec4,
                dummy_f32,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_guided_rgb(
        &self,
        enc: &mut wgpu::CommandEncoder,
        width: u32,
        height: u32,
        radius: u32,
        eps: f32,
        src_rgba: &wgpu::Buffer,
        guide_buf: &wgpu::Buffer,
        ch_buf: &wgpu::Buffer,
        scratch_a: &wgpu::Buffer,
        scratch_b: &wgpu::Buffer,
        scratch_c: &wgpu::Buffer,
        dummy_f32: &wgpu::Buffer,
        out_rgb_vec4: &wgpu::Buffer,
    ) {
        self.dispatch_guided_step(
            enc,
            &self.guided_extract_pipeline,
            width,
            height,
            0.0,
            0,
            src_rgba,
            dummy_f32,
            dummy_f32,
            scratch_a,
            guide_buf,
        );
        for (lane, extract_mode) in [(0u32, 1u32), (1u32, 2u32), (2u32, 3u32)] {
            self.dispatch_guided_step(
                enc,
                &self.guided_extract_pipeline,
                width,
                height,
                0.0,
                extract_mode,
                src_rgba,
                dummy_f32,
                dummy_f32,
                scratch_a,
                ch_buf,
            );
            self.dispatch_guided_filter(
                enc,
                width,
                height,
                radius,
                eps,
                true,
                guide_buf,
                ch_buf,
                scratch_a,
                scratch_b,
                scratch_c,
                dummy_f32,
                None,
                Some((out_rgb_vec4, lane)),
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_detail_step(
        &self,
        enc: &mut wgpu::CommandEncoder,
        width: u32,
        height: u32,
        mode: u32,
        param0: f32,
        param1: f32,
        src_buf: &wgpu::Buffer,
        base_buf: &wgpu::Buffer,
        dst_buf: &wgpu::Buffer,
    ) {
        let u = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("detail-u"),
            contents: bytemuck::bytes_of(&DetailUniforms {
                width,
                height,
                mode,
                _pad0: 0,
                param0,
                param1,
                _pad1: 0.0,
                _pad2: 0.0,
            }),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("detail-bg"),
            layout: &self.detail_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: u.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: src_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: base_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: dst_buf.as_entire_binding() },
            ],
        });
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("detail-step"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.detail_pipeline);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(width.div_ceil(16), height.div_ceil(16), 1);
    }

    /// Shared mask and spot preparation, then GPU stages 1 through 2b.
    #[allow(clippy::too_many_arguments)]
    fn render_patch_gpu(
        &self,
        patch: &LinearImage,
        recipe: &Recipe,
        skin_coarse: Option<&MaskBuffer>,
        blemish_mask: Option<&MaskBuffer>,
        eye_coarse: Option<&MaskBuffer>,
        teeth_coarse: Option<&MaskBuffer>,
        lut: Option<&Lut3D>,
        baked_curve: &BakedToneCurve,
        radii: PatchRadii,
    ) -> Result<LinearImage> {
        let w = patch.width;
        let h = patch.height;
        let n = (w as usize) * (h as usize);
        let vec4_bytes = (n * std::mem::size_of::<[f32; 4]>()) as u64;
        let f32_bytes = (n * std::mem::size_of::<f32>()) as u64;

        let skin_masks = skin_coarse
            .map(|m| protected_skin_masks(patch, m, radii.mask_gf_radius))
            .transpose()?;
        let healed = heal_spots(
            patch,
            skin_masks.as_ref().map(|m| &m.skin),
            blemish_mask,
            &recipe.retouch.auto_blemish_removal,
            radii.heal_radius,
        );
        let src_buf = self.upload_storage_slice("patch-src", &healed.pixels);
        let did_heal = matches!(healed, std::borrow::Cow::Owned(_));
        drop(healed);
        let mut ping_buf = self.create_storage_buf("patch-ping", vec4_bytes, true);
        let mut pong_buf = self.create_storage_buf("patch-pong", vec4_bytes, true);
        let dummy_f32 = self.upload_storage_slice("dummy-f32", &[0.0f32; 4]);

        let scratch_a = self.create_storage_buf("gf-scratch-a", vec4_bytes, false);
        let scratch_b = self.create_storage_buf("gf-scratch-b", vec4_bytes, false);
        let scratch_c = self.create_storage_buf("gf-scratch-c", vec4_bytes, false);
        let guide_buf = self.create_storage_buf("gf-guide", f32_bytes, false);
        let ch_buf = self.create_storage_buf("gf-ch", f32_bytes, false);

        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("luminars-patch-enc"),
            });

        let eye_active = recipe.retouch.eye_brighten > 1e-4 && eye_coarse.is_some();
        let teeth_active = recipe.retouch.teeth_whiten > 1e-4 && teeth_coarse.is_some();
        let (skin_f32_buf, masks_vec4_buf) = if let Some(masks) = &skin_masks {
            let packed: Vec<_> = masks
                .skin
                .data
                .iter()
                .zip(&masks.lit.data)
                .map(|(&sw, &sw_lit)| [sw, sw_lit, 0.0, 0.0])
                .collect();
            (
                self.upload_storage_slice("skin-f32", &masks.skin.data),
                self.upload_storage_slice("masks-vec4", &packed),
            )
        } else {
            (
                self.create_storage_buf("skin-f32", f32_bytes, false),
                self.create_storage_buf("masks-vec4", vec4_bytes, false),
            )
        };

        if eye_active || teeth_active {
            // CPU refines eye and mouth masks against the unmodified source.
            let original = did_heal.then(|| self.upload_storage_slice("unhealed", &patch.pixels));
            self.dispatch_guided_step(
                &mut enc,
                &self.guided_extract_pipeline,
                w,
                h,
                0.0,
                0,
                original.as_ref().unwrap_or(&src_buf),
                &dummy_f32,
                &dummy_f32,
                &scratch_a,
                &guide_buf,
            );

            if recipe.retouch.eye_brighten > 1e-4
                && let Some(em) = eye_coarse
            {
                let raw_eye = self.upload_storage_slice("eye-raw", &em.data);
                self.dispatch_guided_filter(
                    &mut enc,
                    w,
                    h,
                    radii.fine_gf_radius as u32,
                    1e-3,
                    true,
                    &guide_buf,
                    &raw_eye,
                    &scratch_a,
                    &scratch_b,
                    &scratch_c,
                    &dummy_f32,
                    None,
                    Some((&masks_vec4_buf, 2)),
                );
            }

            if recipe.retouch.teeth_whiten > 1e-4
                && let Some(tm) = teeth_coarse
            {
                let raw_teeth = self.upload_storage_slice("teeth-raw", &tm.data);
                self.dispatch_guided_filter(
                    &mut enc,
                    w,
                    h,
                    radii.fine_gf_radius as u32,
                    1e-3,
                    true,
                    &guide_buf,
                    &raw_teeth,
                    &scratch_a,
                    &scratch_b,
                    &scratch_c,
                    &dummy_f32,
                    None,
                    Some((&masks_vec4_buf, 3)),
                );
            }
        }

        // ---- Stage 1: Linear Color Grading + 8-Band HSL + Color Grading + Tone Curve + 3D LUT ----
        let color = &recipe.color;
        let wb = white_balance_gains(color.temp_offset, color.tint);
        let (lut_buf, lut_size, dom_min, dom_max) = match lut {
            Some(l) => {
                let padded: Vec<[f32; 4]> = l.table.iter().map(|c| [c[0], c[1], c[2], 0.0]).collect();
                (
                    self.upload_storage_slice("lut-table", &padded),
                    l.size as u32,
                    [l.domain_min[0], l.domain_min[1], l.domain_min[2], 0.0],
                    [l.domain_max[0], l.domain_max[1], l.domain_max[2], 0.0],
                )
            }
            None => (
                self.upload_storage_slice("lut-dummy", &[[0.0f32; 4]; 1]),
                0u32,
                [0.0; 4],
                [1.0; 4],
            ),
        };
        let curve_buf = self.upload_storage_slice("tone-curve-lut", &baked_curve.table);

        let bands = color.hsl.bands_array();
        let mut hsl_bands = [[0.0f32; 4]; 8];
        for i in 0..8 {
            hsl_bands[i] = [bands[i].hue, bands[i].saturation, bands[i].luminance, 0.0];
        }
        let cg = &color.color_grading;
        let cal = &color.calibration;
        let cal_mat = cal.to_linear_matrix();

        let color_uniforms = ColorUniforms {
            exposure_mult: 2.0f32.powf(color.exposure),
            brightness: color.brightness,
            contrast: color.contrast,
            highlights: color.highlights,
            shadows: color.shadows,
            whites: color.whites,
            blacks: color.blacks,
            dehaze: color.dehaze,
            wb_r: wb[0],
            wb_g: wb[1],
            wb_b: wb[2],
            saturation: color.saturation,
            vibrance: color.vibrance,
            skin_hue_shift: color.skin_tone.hue_shift,
            skin_saturation: color.skin_tone.saturation,
            skin_luminance: color.skin_tone.luminance,
            lut_strength: color.lut_strength,
            lut_size,
            has_skin_mask: u32::from(skin_coarse.is_some()),
            has_hsl: u32::from(!color.hsl.is_noop()),
            has_grading: u32::from(!cg.is_noop()),
            has_curve: u32::from(baked_curve.active),
            width: w,
            height: h,
            grading_balance: cg.balance,
            lut_skin_protect: color.lut_skin_protect,
            calib_shadow_tint: cal.shadow_tint,
            has_calibration: u32::from(!cal.is_noop()),
            lut_domain_min: dom_min,
            lut_domain_max: dom_max,
            hsl_bands,
            cg_shadows: [cg.shadows.hue, cg.shadows.saturation, cg.shadows.luminance, 0.0],
            cg_midtones: [cg.midtones.hue, cg.midtones.saturation, cg.midtones.luminance, 0.0],
            cg_highlights: [
                cg.highlights.hue,
                cg.highlights.saturation,
                cg.highlights.luminance,
                0.0,
            ],
            calib_row0: [cal_mat[0][0], cal_mat[0][1], cal_mat[0][2], 0.0],
            calib_row1: [cal_mat[1][0], cal_mat[1][1], cal_mat[1][2], 0.0],
            calib_row2: [cal_mat[2][0], cal_mat[2][1], cal_mat[2][2], 0.0],
        };
        let color_u_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("color-u"),
            contents: bytemuck::bytes_of(&color_uniforms),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let color_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("color-bg"),
            layout: &self.color_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: color_u_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: src_buf.as_entire_binding() },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: if skin_coarse.is_some() {
                        skin_f32_buf.as_entire_binding()
                    } else {
                        dummy_f32.as_entire_binding()
                    },
                },
                wgpu::BindGroupEntry { binding: 3, resource: lut_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: curve_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: ping_buf.as_entire_binding() },
            ],
        });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("color-grade-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.color_pipeline);
            pass.set_bind_group(0, &color_bg, &[]);
            pass.dispatch_workgroups(w.div_ceil(16), h.div_ceil(16), 1);
        }

        // ---- Stage 1b: Detail Pipeline (Denoise, Clarity, Texture, Edge-Masked Sharpening) ----
        let detail = &recipe.detail;
        if !detail.is_noop() {
            let base_vec4 = self.create_storage_buf("detail-base", vec4_bytes, false);

            if detail.denoise.luminance > 1e-4 {
                let eps = 0.004 + detail.denoise.luminance * 0.015;
                self.dispatch_guided_rgb(
                    &mut enc,
                    w,
                    h,
                    radii.denoise_luma_radius as u32,
                    eps,
                    &ping_buf,
                    &guide_buf,
                    &ch_buf,
                    &scratch_a,
                    &scratch_b,
                    &scratch_c,
                    &dummy_f32,
                    &base_vec4,
                );
                self.dispatch_detail_step(
                    &mut enc,
                    w,
                    h,
                    0,
                    detail.denoise.luminance * 0.85,
                    0.0,
                    &ping_buf,
                    &base_vec4,
                    &pong_buf,
                );
                std::mem::swap(&mut ping_buf, &mut pong_buf);
            }

            if detail.denoise.color > 1e-4 {
                // Extract luminance guidance I
                self.dispatch_guided_step(
                    &mut enc,
                    &self.guided_extract_pipeline,
                    w,
                    h,
                    0.0,
                    0,
                    &ping_buf,
                    &dummy_f32,
                    &dummy_f32,
                    &scratch_a,
                    &guide_buf,
                );
                // Smooth opponent R-Y (mode 4 -> lane 0) and B-Y (mode 5 -> lane 1)
                for (lane, mode) in [(0u32, 4u32), (1u32, 5u32)] {
                    self.dispatch_guided_step(
                        &mut enc,
                        &self.guided_extract_pipeline,
                        w,
                        h,
                        0.0,
                        mode,
                        &ping_buf,
                        &dummy_f32,
                        &dummy_f32,
                        &scratch_a,
                        &ch_buf,
                    );
                    self.dispatch_guided_filter(
                        &mut enc,
                        w,
                        h,
                        radii.denoise_color_radius as u32,
                        0.02,
                        true,
                        &guide_buf,
                        &ch_buf,
                        &scratch_a,
                        &scratch_b,
                        &scratch_c,
                        &dummy_f32,
                        None,
                        Some((&base_vec4, lane)),
                    );
                }
                self.dispatch_detail_step(
                    &mut enc,
                    w,
                    h,
                    1,
                    detail.denoise.color,
                    0.0,
                    &ping_buf,
                    &base_vec4,
                    &pong_buf,
                );
                std::mem::swap(&mut ping_buf, &mut pong_buf);
            }

            if detail.clarity.abs() > 1e-4 {
                self.dispatch_guided_rgb(
                    &mut enc,
                    w,
                    h,
                    radii.clarity_radius as u32,
                    0.04,
                    &ping_buf,
                    &guide_buf,
                    &ch_buf,
                    &scratch_a,
                    &scratch_b,
                    &scratch_c,
                    &dummy_f32,
                    &base_vec4,
                );
                self.dispatch_detail_step(
                    &mut enc,
                    w,
                    h,
                    2,
                    detail.clarity * 0.65,
                    0.0,
                    &ping_buf,
                    &base_vec4,
                    &pong_buf,
                );
                std::mem::swap(&mut ping_buf, &mut pong_buf);
            }

            if detail.texture.abs() > 1e-4 {
                self.dispatch_guided_rgb(
                    &mut enc,
                    w,
                    h,
                    radii.texture_radius as u32,
                    0.015,
                    &ping_buf,
                    &guide_buf,
                    &ch_buf,
                    &scratch_a,
                    &scratch_b,
                    &scratch_c,
                    &dummy_f32,
                    &base_vec4,
                );
                self.dispatch_detail_step(
                    &mut enc,
                    w,
                    h,
                    3,
                    detail.texture * 0.55,
                    0.0,
                    &ping_buf,
                    &base_vec4,
                    &pong_buf,
                );
                std::mem::swap(&mut ping_buf, &mut pong_buf);
            }

            if detail.sharpening.amount > 1e-4 {
                self.dispatch_guided_step(
                    &mut enc,
                    &self.guided_extract_pipeline,
                    w,
                    h,
                    0.0,
                    0,
                    &ping_buf,
                    &dummy_f32,
                    &dummy_f32,
                    &scratch_a,
                    &guide_buf,
                );
                self.dispatch_guided_filter(
                    &mut enc,
                    w,
                    h,
                    radii.sharpen_radius as u32,
                    0.05,
                    true,
                    &guide_buf,
                    &guide_buf,
                    &scratch_a,
                    &scratch_b,
                    &scratch_c,
                    &dummy_f32,
                    None,
                    Some((&base_vec4, 0)),
                );
                self.dispatch_detail_step(
                    &mut enc,
                    w,
                    h,
                    4,
                    detail.sharpening.amount * 1.4,
                    detail.sharpening.masking,
                    &ping_buf,
                    &base_vec4,
                    &pong_buf,
                );
                std::mem::swap(&mut ping_buf, &mut pong_buf);
            }
        }

        // ---- Stage 2 & 2b: Frequency Separation + Creamy/Dewy Skin Finish + Eye/Teeth Retouch ----
        let fs_enabled =
            recipe.retouch.frequency_separation.skin_evenness > 1e-4 && skin_masks.is_some();
        let skin_finish_enabled =
            !recipe.retouch.skin_finish.is_noop() && skin_masks.is_some();
        let skin_stage_active = fs_enabled || skin_finish_enabled;
        if skin_stage_active || eye_active || teeth_active {
            let low_rgb_buf = if skin_stage_active {
                self.create_storage_buf("low-rgb", vec4_bytes, false)
            } else {
                self.upload_storage_slice("low-dummy", &[[0.0f32; 4]; 1])
            };
            let even_rgb_buf = if skin_stage_active {
                self.create_storage_buf("even-rgb", vec4_bytes, false)
            } else {
                self.upload_storage_slice("even-dummy", &[[0.0f32; 4]; 1])
            };

            if skin_stage_active {
                let low_ch_buf = self.create_storage_buf("fs-low-ch", f32_bytes, false);

                self.dispatch_guided_step(
                    &mut enc,
                    &self.guided_extract_pipeline,
                    w,
                    h,
                    0.0,
                    0,
                    &ping_buf,
                    &dummy_f32,
                    &dummy_f32,
                    &scratch_a,
                    &guide_buf,
                );

                let fs_r = radii.fs_radius as u32;
                let smooth_radius = (fs_r * 2).min(64);
                for (lane, extract_mode) in [(0u32, 1u32), (1u32, 2u32), (2u32, 3u32)] {
                    self.dispatch_guided_step(
                        &mut enc,
                        &self.guided_extract_pipeline,
                        w,
                        h,
                        0.0,
                        extract_mode,
                        &ping_buf,
                        &dummy_f32,
                        &dummy_f32,
                        &scratch_a,
                        &ch_buf,
                    );
                    self.dispatch_guided_filter(
                        &mut enc,
                        w,
                        h,
                        fs_r,
                        0.015,
                        true,
                        &guide_buf,
                        &ch_buf,
                        &scratch_a,
                        &scratch_b,
                        &scratch_c,
                        &dummy_f32,
                        Some(&low_ch_buf),
                        Some((&low_rgb_buf, lane)),
                    );
                    self.dispatch_guided_filter(
                        &mut enc,
                        w,
                        h,
                        smooth_radius,
                        0.04,
                        true,
                        &guide_buf,
                        &low_ch_buf,
                        &scratch_a,
                        &scratch_b,
                        &scratch_c,
                        &dummy_f32,
                        None,
                        Some((&even_rgb_buf, lane)),
                    );
                }
            }

            let ret_u = RetouchUniforms {
                width: w,
                height: h,
                skin_evenness: recipe.retouch.frequency_separation.skin_evenness,
                texture_preserve: recipe.retouch.frequency_separation.texture_preserve,
                eye_brighten: recipe.retouch.eye_brighten,
                teeth_whiten: recipe.retouch.teeth_whiten,
                has_skin_mask: u32::from(skin_coarse.is_some()),
                has_eye_mask: u32::from(eye_coarse.is_some()),
                has_teeth_mask: u32::from(teeth_coarse.is_some()),
                fs_enabled: u32::from(fs_enabled),
                mid_tone_smooth: recipe.retouch.skin_finish.mid_tone_smooth,
                creamy_glow: recipe.retouch.skin_finish.creamy_glow,
                dewy_luster: recipe.retouch.skin_finish.dewy_luster,
                skin_finish_enabled: u32::from(skin_finish_enabled),
                _pad0: 0,
                _pad1: 0,
            };
            let ret_u_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("retouch-u"),
                contents: bytemuck::bytes_of(&ret_u),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let ret_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("retouch-bg"),
                layout: &self.retouch_bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: ret_u_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: ping_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: low_rgb_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: even_rgb_buf.as_entire_binding() },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: masks_vec4_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry { binding: 5, resource: pong_buf.as_entire_binding() },
                ],
            });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("freq-sep-retouch-pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.retouch_pipeline);
                pass.set_bind_group(0, &ret_bg, &[]);
                pass.dispatch_workgroups(w.div_ceil(16), h.div_ceil(16), 1);
            }
            std::mem::swap(&mut ping_buf, &mut pong_buf);
        }

        self.queue.submit(Some(enc.finish()));
        let pixels = self.readback_vec4(&ping_buf, n)?;
        LinearImage::from_pixels(w, h, pixels)
    }

    fn apply_liquify_gpu(
        &self,
        src: &LinearImage,
        liquify: &LiquifyPipeline,
        faces: &[FaceSummary],
    ) -> Result<LinearImage> {
        let target_faces: Vec<&FaceSummary> = match liquify.target_face_index {
            Some(idx) => faces.iter().filter(|f| f.index == idx).collect(),
            None => faces.iter().collect(),
        };
        if target_faces.is_empty() {
            return Ok(src.clone());
        }

        let gpu_faces: Vec<GpuFaceAnchors> = target_faces
            .iter()
            .map(|face| {
                let cx = face.bbox.x + face.bbox.width * 0.5;
                let cy = face.bbox.y + face.bbox.height * 0.5;
                let fw = face.bbox.width.max(1e-4);
                let fh = face.bbox.height.max(1e-4);
                let y0 = face.bbox.y;

                let jl = find_anchor(face, "jaw_left", [cx - fw * 0.42, y0 + fh * 0.72]);
                let jr = find_anchor(face, "jaw_right", [cx + fw * 0.42, y0 + fh * 0.72]);
                let cl = find_anchor(face, "cheek_left", [cx - fw * 0.46, y0 + fh * 0.50]);
                let cr = find_anchor(face, "cheek_right", [cx + fw * 0.46, y0 + fh * 0.50]);
                let el = find_anchor(face, "left_eye_center", [cx - fw * 0.20, y0 + fh * 0.38]);
                let er = find_anchor(face, "right_eye_center", [cx + fw * 0.20, y0 + fh * 0.38]);
                let nl = find_anchor(face, "nose_left_wing", [cx - fw * 0.11, y0 + fh * 0.58]);
                let nr = find_anchor(face, "nose_right_wing", [cx + fw * 0.11, y0 + fh * 0.58]);

                GpuFaceAnchors {
                    size_xy: [fw, fh, cx, cy],
                    jaw_lr: [jl[0], jl[1], jr[0], jr[1]],
                    cheek_lr: [cl[0], cl[1], cr[0], cr[1]],
                    eye_lr: [el[0], el[1], er[0], er[1]],
                    nose_lr: [nl[0], nl[1], nr[0], nr[1]],
                }
            })
            .collect();

        let w = src.width;
        let h = src.height;
        let n = (w as usize) * (h as usize);
        let byte_size = (n * std::mem::size_of::<[f32; 4]>()) as u64;

        let u_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("liquify-u"),
            contents: bytemuck::bytes_of(&LiquifyUniforms {
                width: w,
                height: h,
                face_count: gpu_faces.len() as u32,
                background_protect: liquify.background_protect.clamp(0.0, 1.0),
                jawline_slim: liquify.jawline_slim,
                cheekbone_reduce: liquify.cheekbone_reduce,
                eye_enlarge: liquify.eye_enlarge,
                nose_slim: liquify.nose_slim,
            }),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let src_buf = self.upload_storage_slice("liquify-src", &src.pixels);
        let faces_buf = self.upload_storage_slice("liquify-faces", &gpu_faces);
        let dst_buf = self.create_storage_buf("liquify-dst", byte_size, true);

        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("liquify-bg"),
            layout: &self.liquify_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: u_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: src_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: faces_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: dst_buf.as_entire_binding() },
            ],
        });

        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("liquify-enc"),
            });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("liquify-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.liquify_pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(w.div_ceil(16), h.div_ceil(16), 1);
        }
        self.queue.submit(Some(enc.finish()));

        let pixels = self.readback_vec4(&dst_buf, n)?;
        LinearImage::from_pixels(w, h, pixels)
    }

    fn apply_geometry_gpu(&self, src: &LinearImage, geom: &GeometryPipeline) -> Result<LinearImage> {
        let rg = ResolvedGeometry::from_recipe(src.width, src.height, geom);
        let rot_w = if rg.rot_quadrants % 2 == 1 {
            src.height as f32
        } else {
            src.width as f32
        };
        let rot_h = if rg.rot_quadrants % 2 == 1 {
            src.width as f32
        } else {
            src.height as f32
        };
        let out_n = (rg.out_w as usize) * (rg.out_h as usize);
        let out_bytes = (out_n * std::mem::size_of::<[f32; 4]>()) as u64;

        let u_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("geom-u"),
            contents: bytemuck::bytes_of(&GeometryUniforms {
                src_w: src.width,
                src_h: src.height,
                out_w: rg.out_w,
                out_h: rg.out_h,
                crop_x: rg.crop_x,
                crop_y: rg.crop_y,
                crop_w: rg.crop_w,
                crop_h: rg.crop_h,
                cos_theta: rg.cos_theta,
                sin_theta: rg.sin_theta,
                inv_zoom: rg.inv_zoom,
                aspect: rot_w / rot_h,
                rot_quadrants: rg.rot_quadrants,
                flip_h: u32::from(rg.flip_h),
                flip_v: u32::from(rg.flip_v),
                _pad0: 0,
            }),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let src_buf = self.upload_storage_slice("geom-src", &src.pixels);
        let dst_buf = self.create_storage_buf("geom-dst", out_bytes, true);

        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("geom-bg"),
            layout: &self.geometry_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: u_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: src_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: dst_buf.as_entire_binding() },
            ],
        });

        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("geom-enc"),
            });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("geom-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.geometry_pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(rg.out_w.div_ceil(16), rg.out_h.div_ceil(16), 1);
        }
        self.queue.submit(Some(enc.finish()));

        let pixels = self.readback_vec4(&dst_buf, out_n)?;
        LinearImage::from_pixels(rg.out_w, rg.out_h, pixels)
    }

    fn apply_effects_gpu(&self, src: &LinearImage, effects: &EffectsPipeline) -> Result<LinearImage> {
        let w = src.width;
        let h = src.height;
        let n = (w as usize) * (h as usize);
        let byte_size = (n * std::mem::size_of::<[f32; 4]>()) as u64;

        let u_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("effects-u"),
            contents: bytemuck::bytes_of(&EffectsUniforms {
                width: w,
                height: h,
                vig_active: u32::from(effects.vignette.amount.abs() > 1e-4),
                grain_active: u32::from(effects.grain.amount > 1e-4),
                vig_amount: effects.vignette.amount,
                vig_midpoint: effects.vignette.midpoint,
                vig_feather: effects.vignette.feather,
                vig_roundness: effects.vignette.roundness,
                grain_amount: effects.grain.amount,
                grain_size: effects.grain.size,
                grain_roughness: effects.grain.roughness,
                _pad0: 0.0,
            }),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let src_buf = self.upload_storage_slice("effects-src", &src.pixels);
        let dst_buf = self.create_storage_buf("effects-dst", byte_size, true);

        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("effects-bg"),
            layout: &self.effects_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: u_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: src_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: dst_buf.as_entire_binding() },
            ],
        });

        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("effects-enc"),
            });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("effects-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.effects_pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(w.div_ceil(16), h.div_ceil(16), 1);
        }
        self.queue.submit(Some(enc.finish()));

        let pixels = self.readback_vec4(&dst_buf, n)?;
        LinearImage::from_pixels(w, h, pixels)
    }
}

impl RenderBackend for WgpuBackend {
    fn name(&self) -> &'static str {
        "wgpu-compute-linear-f32"
    }

    fn render(&self, input: &RenderInput<'_>) -> Result<LinearImage> {
        input.recipe.validate()?;

        let img = input.image;
        let radii = PatchRadii::from_short_edge(img.short_edge(), input.recipe);
        let baked_curve = BakedToneCurve::from_recipe(&input.recipe.color.tone_curve);

        let needs_tiling = img.width > input.options.max_tile_size
            || img.height > input.options.max_tile_size;

        let mut frame = if needs_tiling {
            let mut halo = radii.required_halo(input.recipe);
            if input.recipe.retouch.hair_active() {
                halo += crate::hair::halo(img.short_edge()) as u32;
            }
            let tiles = plan_tiles(img.width, img.height, input.options.max_tile_size, halo);
            let mut dst = LinearImage::new(img.width, img.height)?;

            for tile in tiles {
                let patch = img.extract_region(tile.src_x, tile.src_y, tile.src_w, tile.src_h)?;
                let skin_tile = sample_coarse_mask_for_tile(
                    input.analysis.map(|a| &a.skin_mask),
                    img.width,
                    img.height,
                    tile.src_x,
                    tile.src_y,
                    tile.src_w,
                    tile.src_h,
                );
                let blemish_tile = sample_coarse_mask_for_tile(
                    input.analysis.and_then(|a| a.blemish_mask.as_ref()),
                    img.width,
                    img.height,
                    tile.src_x,
                    tile.src_y,
                    tile.src_w,
                    tile.src_h,
                );
                let eye_tile = if input.recipe.retouch.eye_brighten > 1e-4 {
                    sample_coarse_mask_for_tile(
                        input.analysis.and_then(|a| a.eye_mask.as_ref()),
                        img.width,
                        img.height,
                        tile.src_x,
                        tile.src_y,
                        tile.src_w,
                        tile.src_h,
                    )
                } else {
                    None
                };
                let teeth_tile = if input.recipe.retouch.teeth_whiten > 1e-4 {
                    sample_coarse_mask_for_tile(
                        input.analysis.and_then(|a| a.teeth_mask.as_ref()),
                        img.width,
                        img.height,
                        tile.src_x,
                        tile.src_y,
                        tile.src_w,
                        tile.src_h,
                    )
                } else {
                    None
                };

                let processed = crate::hair::process_patch(input, &patch, tile.src_x, tile.src_y, |src| {
                    self.render_patch_gpu(
                        src,
                        input.recipe,
                        skin_tile.as_ref(),
                        blemish_tile.as_ref(),
                        eye_tile.as_ref(),
                        teeth_tile.as_ref(),
                        input.lut,
                        &baked_curve,
                        radii,
                    )
                })?;

                for dy in 0..tile.dst_h {
                    let src_row = (tile.pad_top + dy) as usize * processed.width as usize;
                    let dst_row = (tile.dst_y + dy) as usize * dst.width as usize;
                    for dx in 0..tile.dst_w {
                        dst.pixels[dst_row + (tile.dst_x + dx) as usize] =
                            processed.pixels[src_row + (tile.pad_left + dx) as usize];
                    }
                }
            }
            dst
        } else {
            let skin_coarse = match input.analysis {
                Some(a) => Some(resize_mask_if_needed(&a.skin_mask, img.width, img.height)?),
                None => None,
            };
            let blemish_mask = match input.analysis.and_then(|a| a.blemish_mask.as_ref()) {
                Some(m) => Some(resize_mask_if_needed(m, img.width, img.height)?),
                None => None,
            };
            let eye_coarse = if input.recipe.retouch.eye_brighten > 1e-4 {
                match input.analysis.and_then(|a| a.eye_mask.as_ref()) {
                    Some(m) => Some(resize_mask_if_needed(m, img.width, img.height)?),
                    None => None,
                }
            } else {
                None
            };
            let teeth_coarse = if input.recipe.retouch.teeth_whiten > 1e-4 {
                match input.analysis.and_then(|a| a.teeth_mask.as_ref()) {
                    Some(m) => Some(resize_mask_if_needed(m, img.width, img.height)?),
                    None => None,
                }
            } else {
                None
            };

            crate::hair::process_patch(input, img, 0, 0, |src| {
                self.render_patch_gpu(
                    src,
                    input.recipe,
                    skin_coarse.as_ref(),
                    blemish_mask.as_ref(),
                    eye_coarse.as_ref(),
                    teeth_coarse.as_ref(),
                    input.lut,
                    &baked_curve,
                    radii,
                )
            })?
        };

        if !input.recipe.liquify.is_noop()
            && let Some(analysis) = input.analysis
            && !analysis.faces.is_empty()
        {
            frame = self.apply_liquify_gpu(&frame, &input.recipe.liquify, &analysis.faces)?;
        }

        if !input.recipe.geometry.is_noop() {
            frame = self.apply_geometry_gpu(&frame, &input.recipe.geometry)?;
        }

        if !input.recipe.effects.is_noop() {
            frame = self.apply_effects_gpu(&frame, &input.recipe.effects)?;
        }

        Ok(frame)
    }
}

fn uniform_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn create_compute_pipeline(
    device: &wgpu::Device,
    label: &str,
    bgl: &wgpu::BindGroupLayout,
    module: &wgpu::ShaderModule,
    entry_point: &str,
) -> wgpu::ComputePipeline {
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(&format!("{label}-pl")),
        bind_group_layouts: &[Some(bgl)],
        immediate_size: 0,
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(&format!("{label}-pipeline")),
        layout: Some(&layout),
        module,
        entry_point: Some(entry_point),
        compilation_options: Default::default(),
        cache: None,
    })
}

fn resize_mask_if_needed(mask: &MaskBuffer, w: u32, h: u32) -> Result<MaskBuffer> {
    if mask.width == w && mask.height == h {
        Ok(mask.clone())
    } else {
        mask.resize_bilinear(w, h)
    }
}

fn sample_coarse_mask_for_tile(
    coarse: Option<&MaskBuffer>,
    full_w: u32,
    full_h: u32,
    src_x: i32,
    src_y: i32,
    tile_w: u32,
    tile_h: u32,
) -> Option<MaskBuffer> {
    let mask = coarse?;
    let sx = mask.width as f32 / full_w as f32;
    let sy = mask.height as f32 / full_h as f32;
    let mut data = Vec::with_capacity((tile_w as usize) * (tile_h as usize));
    for dy in 0..tile_h as i32 {
        let fy = ((src_y + dy) as f32 + 0.5) * sy - 0.5;
        for dx in 0..tile_w as i32 {
            let fx = ((src_x + dx) as f32 + 0.5) * sx - 0.5;
            data.push(mask.sample_bilinear(fx, fy));
        }
    }
    Some(MaskBuffer {
        width: tile_w,
        height: tile_h,
        data,
    })
}

#[inline]
fn find_anchor(face: &FaceSummary, name: &str, fallback: [f32; 2]) -> [f32; 2] {
    face.anchors
        .iter()
        .find(|a| a.name == name)
        .map(|a| [a.position.x, a.position.y])
        .unwrap_or(fallback)
}
