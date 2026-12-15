# 历史迭代记录（Iterations）

本目录按时间顺序记录 **Luminars** 的每一次核心迭代，涵盖方案评审、架构演进、关键实现与验证结果，方便后续回溯设计上下文与规划里程碑。

## 迭代索引

| 编号 | 日期 | 标题 | 状态 | 核心交付 |
| --- | --- | --- | --- | --- |
| [001](001-architecture-and-foundation.md) | 2026-12-14 | 方案深度评审与 Rust 基础框架搭建 | 已完成 | 5-crate Workspace、线性色彩引擎、O(N) 引导滤波、分块 CPU/GPU 渲染管线、`AssetCache`、CLI 与 MCP Server |
| [002](002-onnx-bisenet-facemesh.md) | 2026-12-14 | 接入 ONNX Runtime (`ort`)、BiSeNet 与 MediaPipe FaceMesh | 已完成 | `OnnxVisionProvider` 两阶段串联推理、19 类语义软 Mask、468 点 3D 姿态与锚点、SHA-256 校验、眼部/牙齿/精准液化联动、`models` / `list_models` |
| [003](003-wgpu-full-pipeline.md) | 2026-12-14 | WGSL Compute Shader 全管线对齐与 GPU/CPU 像素级回归测试 | 已完成 | 5 个 WGSL 计算着色器全覆盖、Halo 分块 GPU 渲染、真实 Vulkan GPU/CPU 像素一致性测试（`Δ < 1e-3`） |
| [004](004-raw-decoder-rawler.md) | 2026-12-14 | 纯 Rust 相机 RAW 线性解码扩展（`rawler`） | 已完成 | 可选 `raw` 特性、跳过 sRGB 直出线性 Rec.709 `f32`、PPG/X-Trans 解马赛克与 8 态 EXIF 方向矫正 |
| [005](005-lightroom-standard-panels.md) | 2026-12-14 | 补齐 Lightroom 标准基础面板全套能力 | 已完成 | `brightness`/`whites`/`blacks`/`dehaze`、8 色 HSL、参数/点曲线、三向色轮、降噪/清晰度/纹理/锐化、几何裁剪拉直、暗角与胶片颗粒（8 套 WGSL 双端 `Δ < 1e-3` 对齐） |
| [006](006-color-matching.md) | 2026-12-14 | 合并人像清晰度分支与商业级「大师追色」双引擎 | 已完成 | 合并 `fix/portrait-retouch-clarity`、OkLab 切片最优传输 + 双域人像追色、`lut_skin_protect` CPU/GPU 对齐、ONNX AdaLUT / 风格代理 3D LUT 蒸馏、`match-color` CLI 与 `match_color` MCP 工具 |
| [007](007-adobe-xmp-and-calibration.md) | 2026-12-14 | 原生 Adobe `.xmp` 预设/内嵌 3D LUT 导入器与相机三原色校准 | 已完成 | `color.calibration`（CPU/WGSL 双端 `Δ < 1e-3`）、Adobe Base85+Zlib `crs:RGBTable` 16-bit 3D LUT 解码与色彩空间转换、`Lut3D::from_file` 直读 `.xmp`、UUID 自动关联、`import-xmp` CLI 与 MCP 工具 |

## 规划中的后续迭代（Roadmap）

- **Iteration 008 — 物理胶片光学特效（Halation / Bloom / 减色法密度）与内置胶片预设库**
  - 在 CPU 与 WGSL 管线增加胶片防晕层红橙光晕（Halation）、高光漫射（Bloom）与三区染料颗粒；
  - 结合 `.xmp` 与 `.cube` 能力构建开箱即用的胶片模拟预设体系（5203 / 富士 NC / 哈苏蓝等）。
- **Iteration 009 — 本地常驻 HTTP / Unix Socket Daemon 服务与 60MP 性能基准**
  - 在 `luminars-service` 之上增加轻量本地常驻服务（`axum`），支持多 Agent / 前端 GUI 共享同一 GPU 上下文与 `AssetCache`；
  - 建立 1200px 预览与 60MP 全尺寸导出的 CPU/GPU 性能 Benchmark 套件，并按需接入 LaMa 瑕疵修复模型。
