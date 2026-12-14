# Changelog

All notable changes to **Luminars** will be documented in this file.
Detailed design context and verification logs for each milestone live in [`docs/iterations/`](docs/iterations/README.md).

## [Unreleased]

### Added
- **Iteration 007** ([docs/iterations/007-adobe-xmp-and-calibration.md](docs/iterations/007-adobe-xmp-and-calibration.md)):
  - Added native Adobe Lightroom / Camera Raw `.xmp` Preset & Creative Profile importer (`luminars_core::xmp`): decodes embedded 16-bit `crs:RGBTable` 3D LUTs (Adobe Base85 + Zlib + 16-bit wrapping residual grid + sRGB/AdobeRGB/ProPhoto/P3 & Linear/sRGB/1.8 gamma conversion) and maps full Basic, 8-band HSL, Parametric/RGB/Channel Curves, 3-Way Color Grading, Camera Calibration, Detail, Vignette, and Film Grain settings into `Recipe v1`.
  - Added `color.calibration` (neutral-preserving 3×3 linear RGB primary calibration matrix + shadow tint) across `Recipe v1`, `CpuBackend`, and `color_grade.wgsl` with Vulkan GPU vs CPU parity (`Δ < 1e-3`).
  - Upgraded `Lut3D::from_file` and `LuminarsEngine::load_lut_cached` to load `.xmp` Creative Profiles directly as 3D LUTs alongside `.cube`.
  - Exposed `LuminarsEngine::import_xmp` (with automatic sibling UUID companion-profile discovery), `luminars import-xmp` CLI subcommand, and `import_xmp` MCP JSON-RPC 2.0 tool.
- **Iteration 006** ([docs/iterations/006-color-matching.md](docs/iterations/006-color-matching.md)):
  - Merged `fix/portrait-retouch-clarity` (portrait clarity / dark-feature preservation + `portrait_quality` metrics + aligned crop comparison) into `main`.
  - Added dual-engine commercial Color Matching ("大师追色"):
    - **Pure-Rust OkLab Sliced Wasserstein Optimal Transport (Pitié IDT)** with **Dual-Domain Portrait Matching** (separate skin-to-skin and environment-to-environment transfers when both images contain portraits), `preserve_luma`, 3D Laplacian LUT smoothing, and Adobe `.cube` export/resampling.
    - **Neural ONNX Color Match (`--features onnx`)** (`ModelTask::ColorMatchLut`, `adalut_color_match_256.onnx`) supporting Direct 3D LUT predictors, AdaLUT basis-weight predictors, and stylized RGB proxy outputs distilled into regularized 3D LUTs via trilinear residual splatting + 3D Laplacian diffusion.
  - Added `color.lut_skin_protect` across `Recipe v1`, `CpuBackend`, and `color_grade.wgsl` with Vulkan GPU vs CPU parity (`Δ < 1e-3`).
  - Exposed `LuminarsEngine::match_color`, `luminars match-color` CLI subcommand, and `match_color` MCP JSON-RPC 2.0 tool.
- **Iteration 005** ([docs/iterations/005-lightroom-standard-panels.md](docs/iterations/005-lightroom-standard-panels.md)):
  - Added full Lightroom Basic, Color, Detail, Geometry, and Effects controls to `Recipe v1` (100% backward-compatible defaults): `brightness`, `whites`, `blacks`, `dehaze`, 8-band `hsl` mixer, parametric + monotone cubic point `tone_curve` (RGB & R/G/B), 3-way `color_grading` wheels, `detail.{clarity, texture, sharpening, denoise}`, `geometry.{crop, straighten_deg, rotate_90, flip_*}`, and post-crop `effects.{vignette, grain}`.
  - Implemented all new panels across both `CpuBackend` and 8 WGSL Compute Shaders (`detail_enhance.wgsl`, `geometry.wgsl`, `effects.wgsl`, plus upgraded `color_grade.wgsl` & `guided_filter.wgsl`).
  - Expanded Vulkan GPU vs CPU and halo-tiled regression test suite verifying `< 1e-3` parity across all 8 shaders.
- **Iteration 004** ([docs/iterations/004-raw-decoder-rawler.md](docs/iterations/004-raw-decoder-rawler.md)):
  - Added optional pure-Rust camera RAW decoding (`--features raw`) powered by `rawler 0.8` (ARW, CR2, CR3, NEF, DNG, RAF/X-Trans, ORF, RW2, PEF, SRW, 3FR, IIQ).
  - Configured `RawDevelop` to stop prior to sRGB gamma encoding, feeding sensor-calibrated linear Rec.709 `f32` directly into `LinearImage` with full 8-state EXIF orientation handling.
- **Iteration 003** ([docs/iterations/003-wgpu-full-pipeline.md](docs/iterations/003-wgpu-full-pipeline.md)):
  - Completed full 5-shader WGSL Compute Shader GPU pipeline (`color_grade.wgsl`, `box_filter_vec4.wgsl`, `guided_filter.wgsl`, `freq_sep_retouch.wgsl`, `liquify.wgsl`) with zero CPU fallback inside `WgpuBackend`.
  - Implemented halo-aware tiled GPU execution with consistent resolution-independent Guided Filter radii and receptive-field halo sizing across both CPU and GPU backends.
  - Added full-pipeline GPU vs CPU and tiled-GPU pixel-level parity regression test suite (`Δ < 1e-3`).
- **Iteration 002** ([docs/iterations/002-onnx-bisenet-facemesh.md](docs/iterations/002-onnx-bisenet-facemesh.md)):
  - Integrated ONNX Runtime (`ort 2.0.0-rc.15`) behind `onnx`, `onnx-coreml`, `onnx-cuda`, `onnx-directml`, and `onnx-dynamic` Cargo features with automatic fallback to `HeuristicVisionProvider`.
  - Implemented BiSeNet 19-class CelebAMask-HQ preprocessing, numerically-stable Softmax soft-mask decoding (`skin_mask`, `eye_mask`, `teeth_mask`), and Guided Filter edge refinement.
  - Implemented 2-stage ROI-cropped MediaPipe FaceMesh 468-landmark decoding, 3D head pose estimation `(yaw, pitch, roll)`, and 11 canonical semantic liquify anchors.
  - Implemented SHA-256 model integrity verification (`sha2`), `luminars models` CLI command, and `list_models` MCP tool.
  - Wired semantic `eye_brighten`, `teeth_whiten`, FaceMesh anchor-driven liquify, and `nose_slim` into `luminars-render`.
  - Added real ONNX Runtime end-to-end integration test synthesizing opset-13 BiSeNet & FaceMesh models in pure Rust.
- **Iteration 001** ([docs/iterations/001-architecture-and-foundation.md](docs/iterations/001-architecture-and-foundation.md)):
  - Initialized 5-crate Rust Workspace (`luminars-core`, `luminars-vision`, `luminars-render`, `luminars-service`, `luminars-cli`).
  - Implemented Linear Rec.709 `f32` color space pipeline, CIE XYZ/Lab telemetry, Adobe `.cube` 3D LUT loader, and versioned `Recipe v1` JSON Schema + validator.
  - Implemented O(N) separable Guided Image Filter for proxy-to-full-res edge-aware mask upsampling, built-in heuristic Lab/YCbCr/DoG vision analyzer, and ONNX `ModelRegistry` scaffold.
  - Implemented halo-aware tiled rendering, Rayon linear `f32` CPU pipeline (grading, skin HSL, 3D LUT, edge-preserving frequency separation, inverse-warp liquify), optional `wgpu` WGSL compute shader backend (`--features gpu`), and Before/After preview strip composer.
  - Implemented stateful `LuminarsEngine` with fingerprint-keyed `AssetCache`, parallel `batch_export`, single-binary CLI, and MCP JSON-RPC 2.0 stdio server.
  - Added structured documentation hub (`docs/architecture/`, `docs/api/`, `docs/iterations/`).
