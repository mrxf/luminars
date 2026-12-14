# Iteration 001：方案深度评审与 Rust 基础框架搭建

- **日期**：2026-12-14
- **状态**：已完成（Completed）
- **目标**：对初始 AI 驱动修图引擎方案进行工程可行性评审，补齐核心架构短板，并在 `luminars` 仓库中搭建可编译、可测试、可端到端运行的 Rust 基础框架。

---

## 1. 背景与初始方案评审结论

初始构想参考商业修图软件（像素蛋糕等）的“代理分辨率 CV 小模型推理 + 本地全尺寸渲染”思路，并面向 AI Agent 封装为无头声明式服务。经深入评审，保留其核心方向（声明式 Recipe、代理推理→全尺寸映射、`inspect`/`apply`/`batch` 闭环），并在基础框架中优先解决了 6 个关键工程盲区：

1. **补齐线性色彩工作空间**：明确 `sRGB ↔ Linear Rec.709 f32 ↔ CIE Lab` 转换边界，线性光下做曝光/白平衡/高频细节保留，8-bit 导出加 Bayer 抖动，同时支持 16-bit PNG/TIFF。
2. **引入 Halo-aware Tile 分块渲染**：避免 60MP 原图直接触碰 GPU `max_texture_dimension_2d` 限制及显存 OOM。
3. **参数全面分辨率无关化**：高低频半径采用短边比例 `radius_ratio`，人脸/锚点采用归一化坐标，保证 1200px 预览与 60MP 导出视觉一致。
4. **边缘保持高低频磨皮**：采用 O(N) 可分离 Guided Image Filter 替代普通高斯模糊提取低频与精修皮肤 Mask，消除发丝/下颌边缘光晕。
5. **平滑反向位移场液化**：替代裸人脸 Delaunay 三角网，防止背景直线被拉歪且天然支持无空洞双三次采样。
6. **引入状态化 `AssetCache` 与 CPU/GPU 双后端回退**：消除 AI 多轮调参时的重复解码与重复推理开销，同时保证无 GPU 的 Linux CI / 服务器端可无缝运行。

---

## 2. 本次变更清单

### Workspace 结构（Edition 2024）
- `Cargo.toml` / `.gitignore` / `README.md` / `examples/portrait_clean.json`
- **`crates/luminars-core`**：
  - `color.rs`：IEC sRGB/Linear 互转、CIE XYZ/Lab、HSL、保亮度白平衡增益；
  - `image_buf.rs`：`LinearImage`、`MaskBuffer`、区域平均降采样、Catmull-Rom 双三次采样、4×4 Bayer 抖动编码；
  - `io.rs`：`ImageDecoder`/`ImageEncoder` trait、PNG/JPEG/TIFF/WebP 编解码、Adobe `.cube` 3D LUT 解析与三线性插值；
  - `recipe.rs`：带版本与边界校验的 `Recipe v1` 与 `schemars` 自动 JSON Schema 导出；
  - `inspection.rs`：`ImageInspection`、`FaceSummary`、`LabStats` 结构体。
- **`crates/luminars-vision`**：
  - `traits.rs`：`VisionProvider` trait 与 `VisionAnalysis`；
  - `mask_ops.rs`：O(N) 滑动窗口盒滤波、`guided_filter` 与 `guided_filter_upsample`；
  - `analyzer.rs`：内置 `HeuristicVisionProvider`（YCbCr/Lab 肤色概率 + 引导滤波 + DoG 孤立瑕疵候选检测）与 `build_inspection_report`；
  - `onnx.rs`：`ModelRegistry` 与 `ExecutionProvider` 脚手架（预留 BiSeNet / FaceMesh / LaMa 目录规范）。
- **`crates/luminars-render`**：
  - `tiling.rs`：带 Halo 重叠区的 `plan_tiles` 分块规划器；
  - `backend.rs`：`RenderBackend` trait 与 `create_best_backend`（GPU 自动探测 + CPU 回退）；
  - `cpu.rs`：Rayon 并行线性 `f32` 全管线参考实现（调色、皮肤 HSL、3D LUT、双级引导滤波高低频磨皮、瑕疵抑制、反向位移场液化）；
  - `gpu.rs` & `shaders/color_grade.wgsl`：`--features gpu` 下的 `wgpu 31` Compute Shader 后端；
  - `preview.rs`：`compose_before_after` 左右对比图生成。
- **`crates/luminars-service`**：
  - `cache.rs`：按 `(path, size, mtime)` 指纹索引的线程安全有界 `AssetCache`；
  - `engine.rs`：`LuminarsEngine` 编排 `inspect_image`、`apply_recipe`、`batch_export`；
  - `tests/end_to_end.rs`：合成人像端到端集成测试。
- **`crates/luminars-cli`**：
  - `main.rs`：`luminars` 单二进制 CLI（`inspect`、`apply`、`batch`、`schema`、`mcp`）；
  - `mcp.rs`：标准 MCP JSON-RPC 2.0 stdio 服务实现（暴露 5 个 AI 工具）。

---

## 3. 验证结果

| 验证项 | 命令 | 结果 |
| --- | --- | --- |
| 单元测试 + 端到端集成测试 | `cargo test --workspace` | **12/12 通过**，零警告 |
| `wgpu 31` GPU 后端编译检查 | `cargo check --workspace --features gpu` | **通过**，零错误、零警告 |
| MCP stdio JSON-RPC 冒烟测试 | `luminars mcp` (`initialize` / `tools/list` / `validate_recipe`) | **通过**，返回符合规范的 JSON-RPC 2.0 响应 |

---

## 4. 已知局限与下阶段入口

- 当前 `VisionProvider` 默认为内置启发式实现（无外部模型依赖），尚不能精准输出人脸 468 关键点与眼/牙独立 Mask，下一阶段（Iteration 002）接入 `ort` + BiSeNet / FaceMesh 即可无缝替换。
- `WgpuBackend` 目前已打通线性调色 WGSL Compute Shader，高低频磨皮/3D LUT/液化暂通过混合路径回落至分块 `CpuBackend`，计划在 Iteration 003 完整迁移至 WGSL。
- 相机 RAW 解码（ARW/CR3/NEF/DNG）已预留 `ImageDecoder` trait，待 Iteration 004 接入 `rawler`。
