# Iteration 006：合并人像清晰度分支与商业级「大师追色」双引擎（OkLab 最优传输 + Neural ONNX AdaLUT）

- **日期**：2026-12-14
- **状态**：已完成
- **前置基线**：先将用户分支 `fix/portrait-retouch-clarity`（`42a1826`，人像去朦胧/保暗部反差 + `portrait_quality` 评测指标 + `examples/portrait_clear.json`）以 `--no-ff` 合并入 `main`，再基于最新代码实现本迭代。

---

## 1. 迭代目标与设计方案

商业修图中的「追色 / 大师追色」要求不仅把参考图的整体冷暖和胶片氛围迁移过来，还要同时满足：
1. **高色准与无色带**：不能退化成简单的全局均值/方差匹配（Reinhard），需要精准捕捉暗部偏色、中间调主色与高光染色之间的非线性三维分布映射；
2. **商业人像肤色保护**：面对青橙、日系冷调、赛博朋克等强风格参考图时，人物肤色不能发绿、发灰或惨白；
3. **60MP 无损极速执行**：不能把神经网络直出的低分辨率图放大回原图（会造成致命模糊），必须把追色结果烘焙/蒸馏为标准 `33×33×33` Adobe `.cube` 3D LUT + 可二次编辑的 `Recipe JSON`，交由现有 Linear Rec.709 `f32` CPU / 8-Shader WGSL GPU 管线全分辨率执行；
4. **双引擎演进**：既提供零外置模型依赖的纯 Rust 数学金标准，又原生支持 ONNX 神经网络追色模型（AdaLUT / 风格迁移代理蒸馏）。

### 双引擎架构

```
                  Source Photo + Reference Style Photo
                                   │
                 ┌─────────────────┴─────────────────┐
                 ▼                                   ▼
   [Engine B: ONNX Neural Color Match]  [Engine A: Pure-Rust OkLab OT]
   (`--features onnx` + model present)  (Always available, zero external deps)
                 │                                   │
    Auto-detects 3 ONNX paradigms:        16-iter Sliced Wasserstein OT
    1) Direct 3D LUT [1,3,N,N,N]          (Pitié Iterative Distribution Transfer)
    2) AdaLUT Basis Weights [1,K]         in Perceptual OkLab Space
    3) Stylized RGB Proxy [1,3,H,W]       + Dual-Domain Portrait Matching
       ──► Trilinear Splatting +          (Skin-to-Skin & Env-to-Env when
           Ridge + 10-pass 3D Laplacian    both photos contain portraits)
           Distillation into 3D LUT                  │
                 └─────────────────┬─────────────────┘
                                   ▼
           Regularized 33×33×33 Adobe `.cube` 3D LUT
             + Editable `Recipe` (`lut_skin_protect`)
             + Quantitative `ColorStyleSummary`
                                   │
                                   ▼
        CPU / 8-Shader WGSL GPU Linear Render (`Δ < 1e-3`)
```

---

## 2. 核心变更清单

### 2.1 合并 `fix/portrait-retouch-clarity`
- Clean `--no-ff` 合并 `origin/fix/portrait-retouch-clarity`（保留 `crates/luminars-render/src/portrait.rs`、`crates/luminars-service/src/quality.rs`、`examples/portrait_clear.json` 及对齐裁剪对比修复），并在合并后验证全特性测试 `33/33` 通过。

### 2.2 `luminars-core`：OkLab 色彩空间、`.cube` 序列化/重采样/平滑、`lut_skin_protect`
- [color.rs](../../crates/luminars-core/src/color.rs)：新增 Björn Ottosson `linear_rgb_to_oklab`、`oklab_to_linear_rgb`、`srgb_to_oklab`、`oklab_to_srgb` 双向无损变换。
- [io.rs](../../crates/luminars-core/src/io.rs)：为 `Lut3D` 新增 `identity`、`resample`（三线性重采样至任意网格分辨率如 `33³`）、`smooth_lattice`（3D 拉普拉斯网格平滑消除色带）、`to_cube_string`、`write_cube_file`。
- [recipe.rs](../../crates/luminars-core/src/recipe.rs)：在 `ColorPipeline` 新增 `lut_skin_protect: f32`（默认 `0.0`，范围 `[0.0, 1.0]`，100% 向后兼容 `Recipe v1`）。

### 2.3 `luminars-render`：CPU 与 WGSL GPU 双端皮肤色相保护
- [cpu.rs](../../crates/luminars-render/src/cpu.rs)、[gpu.rs](../../crates/luminars-render/src/gpu.rs)、[color_grade.wgsl](../../crates/luminars-render/src/shaders/color_grade.wgsl)：
  - 复用 `ColorUniforms` 原 `_pad0` 槽位下发 `lut_skin_protect`；
  - 当 3D LUT 作用在语义皮肤区域时，按 `1 - 0.85 * skin_weight * lut_skin_protect` 保护原始皮肤色度（防止冷青/洋红风格把人脸染脏），同时按 `1 - 0.35 * skin_weight * lut_skin_protect` 保留更自然的肤色明度过渡；
  - 在 [gpu_parity.rs](../../crates/luminars-render/tests/gpu_parity.rs) 中开启 `lut_skin_protect = 0.65`，验证 Vulkan GPU 与 CPU 单帧及分块渲染像素误差仍满足 `max_d < 1e-3 && mean_d < 1e-4`。

### 2.4 `luminars-vision`：双引擎追色模块与 ONNX 目录扩展
- [color_match.rs](../../crates/luminars-vision/src/color_match.rs)：
  - **Engine A（`oklab-sliced-ot-v1` / `oklab-dual-domain-ot-v1`）**：
    - 在感知均匀的 OkLab 空间执行确定性 16 轮 3D 随机正交投影切片 Wasserstein 最优传输（Pitié IDT，256 分位单调 CDF 映射 + 尾部线性外推）；
    - **双域人像追色（Dual-Domain Portrait Matching）**：当源图与参考图均检测到足够皮肤像素时，分别拟合皮肤域 OT 与环境域 OT，在烘焙 `33³` LUT 时按源图肤色 OkLab 高斯隶属度平滑融合；
    - 支持 `preserve_luma`（控制只追色调还是同时追参考图明暗影调）和 `smooth_iterations`（3D 拉普拉斯去色带）。
  - **Style-Proxy LUT 蒸馏（`distill_lut_from_image_pair`）**：
    - 通过三线性残差散射（trilinear residual splatting）+ 岭回归正则化 + 10 轮 3D 拉普拉斯扩散，将任意低分辨率风格化图像对蒸馏为平滑无色带的 `33³` 3D LUT，让 60MP 原图渲染零神经网络模糊。
  - **Engine B（`#[cfg(feature = "onnx")] pub mod neural`）**：
    - 复用 `onnx::runtime::shared_ort_env()` 单例环境，自动适配双输入（`2×[1,3,H,W]`）、6 通道拼接输入（`[1,6,H,W]`）与单参考图输入；
    - 自动识别并解码 3 种业界主流 ONNX 追色模型输出范式：Direct 3D LUT（`onnx-neural-adalut`）、AdaLUT Basis 权重（`onnx-neural-adalut-basis`）与风格迁移 RGB 代理图蒸馏（`onnx-neural-style-distilled-lut`）。
  - 同步输出参考图量化风格指纹 `ColorStyleSummary`（均值明度、对比度标准差、p02 黑位、p98 白位、平均彩度、高光/阴影偏色色相与强度、参考图皮肤占比）和诊断建议，便于 VLM Agent 进一步二次精调。
- [onnx.rs](../../crates/luminars-vision/src/onnx.rs)：新增 `ModelTask::ColorMatchLut` 及推荐模型清单条目 `adalut_color_match_256.onnx`。

### 2.5 `luminars-service` / `luminars-cli` / MCP Server
- [engine.rs](../../crates/luminars-service/src/engine.rs)：新增 `MatchColorRequest`、`MatchColorResponse` 与 `LuminarsEngine::match_color`（复用 `AssetCache` 与 `luts` 内存缓存，支持一步完成分析 + 导出 `.cube` + 导出 `.json` 配方 + 即时预览/对比渲染）。
- [main.rs](../../crates/luminars-cli/src/main.rs)：新增 `luminars match-color <image> --reference <ref>` 子命令（支持 `--mode`、`--strength`、`--skin-protect`、`--preserve-luma`、`--lut-size`、`--smooth`、`--out-lut`、`--out-recipe`、`--output`、`--preview`、`--compare`）。
- [mcp.rs](../../crates/luminars-cli/src/mcp.rs)：新增 MCP 工具 `match_color`（与 `inspect_image`、`apply_recipe`、`batch_export`、`get_recipe_schema`、`validate_recipe`、`list_models` 共同构成 7 工具闭环）。

---

## 3. 验证结果

- `RUSTFLAGS="-D warnings" cargo test --workspace`：默认特性构建 0 警告，全部单元测试与端到端测试通过。
- `RUSTFLAGS="-D warnings" cargo test --workspace --features "gpu,onnx,raw"`：全特性构建 0 警告，**40/40** 测试全部通过：
  - `luminars-core`（12/12）：含 `oklab_roundtrip`、`cube_serialize_and_resample_roundtrip`。
  - `luminars-render`（11 单元 + 1 Vulkan GPU 回归）：`wgpu_matches_cpu_across_full_pipeline_and_tiling`（含 `lut_skin_protect = 0.65`）单帧与分块均满足 `max_d < 1e-3 && mean_d < 1e-4`。
  - `luminars-vision`（9 单元 + 3 真实 `ort` ONNX E2E）：含 `oklab_sliced_ot_transfers_cool_cinematic_palette_accurately`、`distill_lut_from_image_pair_recovers_nonlinear_style_transform`、`real_ort_neural_adalut_direct_3d_lut_match`、`real_ort_neural_style_proxy_distills_to_3d_lut`。
  - `luminars-service`（1 单元 + 3 E2E）：含 `end_to_end_color_match_exports_cube_recipe_and_renders`（验证双域人像追色、`.cube` 读写、配方 JSON 导出及二次渲染缓存命中）。
- CLI 与 MCP 冒烟检查：`luminars models` 正确列出 4 个推荐模型（含 `adalut-color-match`），MCP `tools/list` 正确返回含 `match_color` 在内的 7 个工具。
