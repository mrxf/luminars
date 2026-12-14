# Iteration 002：接入 ONNX Runtime (`ort`)、BiSeNet 与 MediaPipe FaceMesh

- **日期**：2026-12-14
- **状态**：已完成（Completed）
- **目标**：在 `luminars-vision` 中落地生产级 ONNX Runtime（`ort 2.0`）推理管线，完整实现 BiSeNet 19 类语义分割与 MediaPipe FaceMesh 468 点人脸关键点的两阶段串联推理、SHA-256 完整性校验、渲染层眼部/牙齿与精准锚点液化联动，以及 CLI/MCP 模型状态自检能力。

---

## 1. 核心架构与工程亮点

1. **输入布局与分辨率自动探测（Zero-Config ONNX 兼容）**
   - 社区导出的 BiSeNet / FaceMesh ONNX 模型在 `NCHW` 与 `NHWC` 之间常不统一。`OnnxVisionProvider` 加载会话时自动检查 `session.inputs()[0].dtype()` 的张量形状，动态适配 `[1, 3, H, W]` 或 `[1, H, W, 3]` 及实际宽高。
2. **两阶段串联推理（BiSeNet → ROI 裁剪 → FaceMesh）**
   - 传统单阶段整图跑 FaceMesh 在全身/半身人像上精度极差；
   - 本迭代先在代理图上执行 BiSeNet 19 类（CelebAMask-HQ）语义分割，提取精准的皮肤/眼部/牙齿软概率 Mask（Softmax + O(N) 引导滤波贴合边缘），并由面部核心类（`skin + nose + eyes + brows + lips + mouth`）自动计算紧凑人脸框；
   - 再将人脸框按 1.45× 扩展为正方形 `FaceRoiCrop`，裁剪缩放后送入 FaceMesh 468 点模型，最后将关键点反投影回全图归一化坐标 `[0, 1]`，并解算 3D 头部姿态 `(yaw, pitch, roll)` 与 11 个语义液化锚点。
3. **软概率 Mask + 语义精细修饰落地**
   - BiSeNet 避免硬二值 `argmax` 锯齿，输出软概率图经 Guided Filter 精修后直接驱动：
     - `retouch.eye_brighten`：亮度门控保护深色瞳孔与睫毛，仅提亮巩膜与眼神光并轻微淡化红血丝；
     - `retouch.teeth_whiten`：在牙齿区域定向衰减偏黄色相（`15°..80°`）饱和度并温和提亮明度；
     - `liquify.*`（`jawline_slim`、`cheekbone_reduce`、`eye_enlarge`、`nose_slim`）：优先读取 FaceMesh 精确锚点（`jaw_left/right`、`cheek_left/right`、`left/right_eye_center`、`nose_left/right_wing`），无关键点时无缝回退至人脸包围盒比例。
4. **跨平台硬件加速与优雅降级**
   - 提供细粒度 Cargo features：`onnx`、`onnx-coreml`（Apple Neural Engine）、`onnx-directml`（Windows GPU）、`onnx-cuda`（NVIDIA）、`onnx-dynamic`（动态加载系统 DLL/so），并支持环境变量 `LUMINARS_MODEL_DIR` 与 `LUMINARS_ONNX_EP`；
   - 模型加载前支持纯 Rust `sha2` SHA-256 校验；当未启用 `onnx` feature 或本地尚未放置模型文件时，`create_best_vision_provider` 自动平滑回退至内置 `HeuristicVisionProvider`。

---

## 2. 本次变更清单

- **`Cargo.toml`**：新增 workspace 依赖 `ort = "2.0.0-rc.15"`、`ndarray = "0.17"`、`sha2 = "0.11"`。
- **`crates/luminars-vision`**：
  - `src/bisenet.rs`：CelebAMask-HQ 19 类索引枚举、ImageNet 归一化预处理、数值稳定 Softmax 解码、软 Mask 组合与引导滤波精修；
  - `src/facemesh.rs`：468 点规范索引、`FaceRoiCrop` 裁剪与全图反投影、像素/归一化坐标自适应解析、3D 姿态角 `(yaw, pitch, roll)` 估算及 11 个语义锚点提取；
  - `src/onnx.rs`：`compute_file_sha256`、`verify_model_sha256`、`ModelRegistry::inspect_status`、`create_best_vision_provider`，以及 `#[cfg(feature = "onnx")]` 下的完整 `OnnxVisionProvider`（含共享 `ORT_ENV`、`Mutex<Session>` 并发保护与多 EP 调度）；
  - `tests/onnx_e2e.rs`：纯 Rust 构造合法 ONNX Opset 13 Protobuf 模型，执行真实 `ort::session::Session` 两阶段 BiSeNet + FaceMesh 端到端集成测试。
- **`crates/luminars-render`**：
  - `src/cpu.rs`：新增 `PatchMasks` 与 `apply_localized_feature_retouch`（`eye_brighten` / `teeth_whiten`），升级 `apply_liquify` 使用 FaceMesh 语义锚点并补齐 `nose_slim`；新增对应单元测试；
  - `src/gpu.rs`：混合路径回退条件补充 `eye_brighten` / `teeth_whiten`。
- **`crates/luminars-service` & `crates/luminars-cli`**：
  - 透传 `onnx`、`onnx-coreml`、`onnx-cuda`、`onnx-directml`、`onnx-dynamic` features；
  - `LuminarsEngine::with_defaults()` / `with_model_registry()` 自动选择最强 `VisionProvider`，新增 `model_status()`；
  - CLI 新增 `luminars models` 子命令；MCP Server 新增 `list_models` 工具。

---

## 3. 验证结果

| 验证项 | 命令 | 结果 |
| --- | --- | --- |
| 默认 CPU 完整测试集 | `cargo test --workspace` | **18/18 通过**，零警告 |
| ONNX Runtime 真实推理全测试集 | `cargo test --workspace --features onnx` | **19/19 通过**（含 `real_ort_bisenet_and_facemesh_pipeline`），零警告 |
| GPU + ONNX 联合特性编译检查 | `cargo check --workspace --features "gpu,onnx"` | **通过**，零错误、零警告 |
| CLI & MCP 模型状态自检 | `luminars models` & MCP `list_models` | **通过**，返回准确模型路径、EP 与校验状态 |

---

## 4. 下阶段入口

- **Iteration 003**：将 3D LUT、肤色定向 HSL、可分离 Guided Filter 高低频分离与反向位移场液化移植到 `luminars-render/src/shaders/` WGSL Compute Shaders，并与 `CpuBackend` 建立像素级回归测试（$\Delta < 10^{-3}$）。
