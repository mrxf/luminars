# Luminars Documentation

欢迎来到 **Luminars** 文档中心。本目录用于长期沉淀项目的架构决策、协议规范与每一次版本迭代的历史记录。

## 目录导航

- **架构与设计**
  - [系统架构与核心工程决策](architecture/overview.md) — 分层设计、线性色彩管线、分块渲染、引导滤波高低频分离、反向位移场液化及状态化缓存设计。
- **接口与协议规范**
  - [Recipe v1、CLI 与 MCP 协议规范](api/mcp-and-recipe.md) — 面向 AI Agent 的 JSON Recipe 字段说明、参数边界、CLI 子命令及 MCP JSON-RPC 2.0 工具契约。
- **历史迭代记录（Iterations）**
  - [迭代目录索引与路线图](iterations/README.md) — 所有历史迭代记录与后续演进规划。
  - [Iteration 001：方案深度评审与 Rust 基础框架搭建](iterations/001-architecture-and-foundation.md)
  - [Iteration 002：接入 ONNX Runtime (`ort`)、BiSeNet 与 MediaPipe FaceMesh](iterations/002-onnx-bisenet-facemesh.md)
  - [Iteration 003：WGSL Compute Shader 全管线对齐与 GPU/CPU 像素级回归测试](iterations/003-wgpu-full-pipeline.md)
  - [Iteration 004：纯 Rust 相机 RAW 线性解码扩展（`rawler`）](iterations/004-raw-decoder-rawler.md)
  - [Iteration 005：补齐 Lightroom 标准基础面板全套能力](iterations/005-lightroom-standard-panels.md)
  - [Iteration 006：合并人像清晰度分支与商业级「大师追色」双引擎](iterations/006-color-matching.md)
  - [Iteration 007：原生 Adobe `.xmp` 预设/内嵌 3D LUT 导入器与相机三原色校准](iterations/007-adobe-xmp-and-calibration.md)

## 维护约定

1. 每次重要功能里程碑或架构变更，均在 `docs/iterations/` 下新增一份编号递增的文档（如 `002-onnx-bisenet-facemesh.md`），记录背景、决策、变更清单、验证结果及遗留问题。
2. 架构级演进同步更新 [architecture/overview.md](architecture/overview.md)，对外工具/Recipe 变更同步更新 [api/mcp-and-recipe.md](api/mcp-and-recipe.md) 与根目录 [CHANGELOG.md](../CHANGELOG.md)。
