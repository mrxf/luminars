pub mod backend;
pub mod cpu;
pub mod curve;
#[cfg(feature = "gpu")]
pub mod gpu;
mod hair;
pub mod preview;
mod portrait;
pub mod tiling;

pub use backend::{RenderBackend, RenderInput, RenderOptions, create_best_backend};
pub use cpu::CpuBackend;
pub use curve::{BakedToneCurve, ResolvedGeometry};
pub use preview::compose_before_after;
pub use tiling::{TileSpec, plan_tiles};
