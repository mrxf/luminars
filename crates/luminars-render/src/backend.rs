//! Render backend trait and automatic GPU -> CPU fallback selection.

use crate::cpu::CpuBackend;
use luminars_core::{LinearImage, Lut3D, Recipe, Result};
use luminars_vision::VisionAnalysis;
use std::sync::Arc;

/// Configuration knobs for a render invocation.
#[derive(Debug, Clone, Copy)]
pub struct RenderOptions {
    /// Maximum tile edge in pixels when splitting large images (default: 2048).
    pub max_tile_size: u32,
}

impl Default for RenderOptions {
    fn default() -> Self {
        Self {
            max_tile_size: 2048,
        }
    }
}

/// All inputs required by a [`RenderBackend`] to execute a [`Recipe`].
pub struct RenderInput<'a> {
    pub image: &'a LinearImage,
    pub recipe: &'a Recipe,
    pub analysis: Option<&'a VisionAnalysis>,
    pub lut: Option<&'a Lut3D>,
    pub options: RenderOptions,
}

/// Pluggable pixel execution backend (Rayon CPU reference or `wgpu` GPU Compute Shaders).
pub trait RenderBackend: Send + Sync {
    fn name(&self) -> &'static str;
    fn render(&self, input: &RenderInput<'_>) -> Result<LinearImage>;
}

/// Instantiate the fastest available render backend on this host.
///
/// When compiled with `--features gpu`, probes `wgpu` (Metal / Vulkan / DX12) and
/// transparently falls back to [`CpuBackend`] on headless or GPU-less environments.
pub fn create_best_backend() -> Arc<dyn RenderBackend> {
    #[cfg(feature = "gpu")]
    {
        match crate::gpu::WgpuBackend::try_new() {
            Ok(gpu) => {
                tracing::info!(backend = gpu.name(), "initialized wgpu compute backend");
                return Arc::new(gpu);
            }
            Err(err) => {
                tracing::warn!(error = %err, "wgpu adapter unavailable; falling back to Rayon CPU backend");
            }
        }
    }

    let cpu = CpuBackend::default();
    tracing::info!(backend = cpu.name(), "initialized CPU render backend");
    Arc::new(cpu)
}
