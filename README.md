# Luminars

Cross-platform, **AI-native headless photo retouching engine** written in Rust.

Luminars is designed as a deterministic, declarative image-processing backend built for AI Agents (VLMs / LLMs via CLI or MCP):
- **The AI makes aesthetic decisions** by reading quantitative CIE Lab telemetry + visual before/after strips and emitting a versioned JSON `Recipe`.
- **Luminars executes deterministically in linear light** (`f32` RGBA), using proxy-resolution semantic vision analysis upsampled via an O(N) edge-preserving **Guided Filter**, halo-aware tiled rendering for 60MP+ images, and a stateful `AssetCache` for millisecond-scale iterative parameter tuning.

## Workspace Architecture

| Crate | Responsibility |
| --- | --- |
| `luminars-core` | Linear/sRGB/CIE Lab/OkLab/HSL color math, `LinearImage` & `MaskBuffer`, Adobe `.cube` & `.xmp` Creative Profile 3D LUT parser/writer/resampler, Lightroom `.xmp` preset importer, versioned `Recipe` JSON Schema + validator, `ImageInspection` telemetry, optional `rawler` RAW decoder (`--features raw`) |
| `luminars-vision` | Pluggable `VisionProvider` trait (BiSeNet + MediaPipe FaceMesh via `--features onnx` or built-in Lab/YCbCr/DoG analyzer), O(N) separable **Guided Image Filter**, dual-engine **Color Matching** (OkLab Sliced OT + Dual-Domain Portrait + ONNX AdaLUT / Style-Proxy LUT distillation) |
| `luminars-render` | Halo-aware `TileSpec` scheduler (60MP+ safe), Rayon linear `f32` CPU & 8-shader `wgpu` Compute Shader backends (`Δ < 1e-3`) covering full Lightroom Basic/HSL/Curves/Color Grading/Camera Calibration/Detail/Geometry/Effects, skin-protected 3D LUT, clarity-safe Frequency Separation, anchor-driven liquify, and aligned Before/After strip composer |
| `luminars-service` | Stateful `LuminarsEngine` (`inspect_image`, `apply_recipe`, `match_color`, `import_xmp`, `batch_export`), fingerprint-keyed `AssetCache`, `portrait_quality` diagnostics |
| `luminars-cli` | Single binary (`luminars`) providing CLI commands (`inspect`, `apply`, `match-color`, `import-xmp`, `batch`, `schema`, `models`) and a stateful **MCP JSON-RPC 2.0 stdio server** (`luminars mcp`) |

## Quick Start

```bash
# Build & run tests (CPU Rayon backend, zero native GPU/ONNX SDK required)
cargo test --workspace

# Build with ONNX Runtime (BiSeNet + FaceMesh + AdaLUT; add onnx-coreml / onnx-cuda / onnx-directml for HW acceleration)
cargo test --workspace --features onnx

# Build with all optional capabilities enabled: wgpu Compute Shaders + ONNX Runtime + Camera RAW (`rawler`)
cargo test --workspace --features "gpu,onnx,raw"

# Inspect ONNX Runtime & local model catalog status ($LUMINARS_MODEL_DIR or .luminars/models)
cargo run -p luminars-cli --features onnx -- models

# Export the JSON Schema of Recipe (for LLM Structured Outputs)
cargo run -p luminars-cli -- schema

# Inspect an image (emits quantitative Lab / clipping / skin telemetry)
cargo run -p luminars-cli -- inspect path/to/portrait.jpg

# Apply a recipe in fast preview mode with Before | After comparison
cargo run -p luminars-cli -- apply path/to/portrait.jpg \
  --recipe examples/portrait_clean.json \
  --preview --compare \
  --output preview_compare.jpg

# Match color mood from a reference photo ("大师追色"), exporting .cube LUT + Recipe + preview
cargo run -p luminars-cli -- match-color path/to/portrait.jpg \
  --reference path/to/reference_style.jpg \
  --out-lut matched.cube --out-recipe matched.json \
  --preview --compare --output matched_compare.jpg

# Import an Adobe Lightroom / Camera Raw `.xmp` Preset + Creative Profile (embedded 3D LUT)
cargo run -p luminars-cli -- import-xmp path/to/film_preset.xmp \
  --profile path/to/film_profile.xmp --skin-protect 0.45 \
  --out-lut film.cube --out-recipe film_recipe.json \
  --image path/to/portrait.jpg --preview --compare --output film_compare.jpg

# Batch export a shoot at full resolution in parallel
cargo run -p luminars-cli -- batch \
  --recipe examples/portrait_clean.json \
  --out-dir exported/ \
  photo1.jpg photo2.jpg

# Start the MCP stdio server for Claude Code / Cursor / OpenClaw
cargo run -p luminars-cli -- mcp
```

## Documentation & Iteration History

- [Documentation Hub](docs/README.md)
- [Architecture & Engineering Decisions](docs/architecture/overview.md)
- [Recipe v1, CLI & MCP Protocol Specification](docs/api/mcp-and-recipe.md)
- [Iteration History & Roadmap](docs/iterations/README.md)
- [Changelog](CHANGELOG.md)

- [Hair retouching, recipes and model setup](docs/api/hair-retouch.md)
