# 历史迭代记录（Iterations）

本目录按时间顺序记录 **Luminars** 的每一次核心迭代，涵盖方案评审、架构演进、关键实现与验证结果，方便后续回溯设计上下文与规划里程碑。

## 迭代索引

| 编号 | 日期 | 标题 | 状态 | 核心交付 |
| --- | --- | --- | --- | --- |
| [001](001-architecture-and-foundation.md) | 2026-12-14 | 方案深度评审与 Rust 基础框架搭建 | 已完成 | 5-crate Workspace、线性色彩引擎、O(N) 引导滤波、分块 CPU/GPU 渲染管线、`AssetCache`、CLI 与 MCP Server |
| [002](002-onnx-bisenet-facemesh.md) | 2026-12-14 | 接入 ONNX Runtime (`ort`)、BiSeNet 与 MediaPipe FaceMesh | 已完成 | `OnnxVisionProvider` 两阶段串联推理、19 类语义软 Mask、468 点 3D 姿态与锚点、SHA-256 校验、眼部/牙齿/精准液化联动、`models` / `list_models` |

## 规划中的后续迭代（Roadmap）

- **Iteration 003 — WGSL Compute Shader 全管线对齐与像素级回归测试**
  - 将 3D LUT、肤色定向 HSL、可分离 Guided Filter 高低频磨皮、反向位移场液化移植到 `luminars-render/src/shaders/`；
  - 建立 `WgpuBackend` vs `CpuBackend` 像素级一致性测试基准（误差阈值 `< 1e-3`）与 60MP 性能 Benchmark。
- **Iteration 004 — 相机 RAW 解码与常驻本地 Daemon 服务**
  - 在 `luminars-core` 增加可选 `raw` feature（基于 `rawler` 实现 `ImageDecoder`）；
  - 在 `luminars-service` 之上增加轻量本地 HTTP / Unix Socket Daemon（`axum`），支持多客户端共享 GPU 上下文与 `AssetCache`。
