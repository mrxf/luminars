# Changelog

All notable changes to **Luminars** will be documented in this file.
Detailed design context and verification logs for each milestone live in [`docs/iterations/`](docs/iterations/README.md).

## [Unreleased]

### Added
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
