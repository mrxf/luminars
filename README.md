# Luminars

Cross-platform, **AI-native headless photo retouching engine** written in Rust.

Luminars is designed as a deterministic, declarative image-processing backend built for AI Agents (VLMs / LLMs via CLI or MCP):
- **The AI makes aesthetic decisions** by reading quantitative CIE Lab telemetry + visual before/after strips and emitting a versioned JSON `Recipe`.
- **Luminars executes deterministically in linear light** (`f32` RGBA), using proxy-resolution semantic vision analysis upsampled via an O(N) edge-preserving **Guided Filter**, halo-aware tiled rendering for 60MP+ images, and a stateful `AssetCache` for millisecond-scale iterative parameter tuning.

## Workspace Architecture

| Crate | Responsibility |
| --- | --- |
| `luminars-core` | Linear/sRGB/CIE Lab/HSL color math, `LinearImage` & `MaskBuffer`, Adobe `.cube` 3D LUT loader, versioned `Recipe` JSON Schema + validator, `ImageInspection` telemetry |
| `luminars-vision` | Pluggable `VisionProvider` trait, built-in Lab/YCbCr skin & DoG blemish analyzer, O(N) separable **Guided Image Filter**, ONNX `ModelRegistry` scaffold (BiSeNet / FaceMesh / LaMa) |
| `luminars-render` | Halo-aware `TileSpec` scheduler (60MP+ safe), Rayon linear `f32` CPU reference pipeline (exposure, WB, tonal shaping, skin HSL, 3D LUT, edge-preserving Frequency Separation, inverse-warp liquify), optional `wgpu` Compute Shader backend (`--features gpu`), Before/After strip composer |
| `luminars-service` | Stateful `LuminarsEngine`, fingerprint-keyed `AssetCache` (eliminates repeat decode/inference across AI tweaks), parallel `batch_export` |
| `luminars-cli` | Single binary (`luminars`) providing CLI commands (`inspect`, `apply`, `batch`, `schema`) and a stateful **MCP JSON-RPC 2.0 stdio server** (`luminars mcp`) |

## Quick Start

```bash
# Build & run tests (CPU Rayon backend, zero native GPU/ONNX SDK required)
cargo test --workspace

# Build with ONNX Runtime (BiSeNet + FaceMesh; add onnx-coreml / onnx-cuda / onnx-directml for HW acceleration)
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
