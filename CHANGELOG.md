# Changelog

All notable changes to **Luminars** will be documented in this file.
Detailed design context and verification logs for each milestone live in [`docs/iterations/`](docs/iterations/README.md).

## [Unreleased]

### Added
- **Iteration 001** ([docs/iterations/001-architecture-and-foundation.md](docs/iterations/001-architecture-and-foundation.md)):
  - Initialized 5-crate Rust Workspace (`luminars-core`, `luminars-vision`, `luminars-render`, `luminars-service`, `luminars-cli`).
  - Implemented Linear Rec.709 `f32` color space pipeline, CIE XYZ/Lab telemetry, Adobe `.cube` 3D LUT loader, and versioned `Recipe v1` JSON Schema + validator.
  - Implemented O(N) separable Guided Image Filter for proxy-to-full-res edge-aware mask upsampling, built-in heuristic Lab/YCbCr/DoG vision analyzer, and ONNX `ModelRegistry` scaffold.
  - Implemented halo-aware tiled rendering, Rayon linear `f32` CPU pipeline (grading, skin HSL, 3D LUT, edge-preserving frequency separation, inverse-warp liquify), optional `wgpu` WGSL compute shader backend (`--features gpu`), and Before/After preview strip composer.
  - Implemented stateful `LuminarsEngine` with fingerprint-keyed `AssetCache`, parallel `batch_export`, single-binary CLI, and MCP JSON-RPC 2.0 stdio server.
  - Added structured documentation hub (`docs/architecture/`, `docs/api/`, `docs/iterations/`).
