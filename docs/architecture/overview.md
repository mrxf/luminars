# Luminars 系统架构与核心工程决策

## 1. 设计目标与职责边界

Luminars 的定位是**跨平台、面向 AI Agent 调度的无头（Headless）商业级修图底层服务**。核心原则如下：

- **审美决策与像素执行解耦**：多模态大模型（VLM/LLM）擅长看图评估与参数编排，但不擅长输出精确像素坐标；Rust 本地引擎负责确定性的像素计算、语义定位与全尺寸无损渲染。
- **声明式状态机（Declarative Recipe）**：所有修图操作收敛为可版本化、可校验、可批复用的 `Recipe` JSON，支持非破坏性多轮迭代。
- **端侧确定性与跨平台单二进制**：纯 Rust Workspace 实现，无需 Python 运行时，支持 macOS（Apple Silicon/Metal）、Windows（DX12/Vulkan）、Linux（Vulkan/无头 CPU）。

---

## 2. 分层 Workspace 架构

```text
+-----------------------------------------------------------------------+
|  luminars-cli  (CLI Subcommands: inspect/apply/batch/schema + MCP)    |
+-----------------------------------------------------------------------+
                                   |
                                   v
+-----------------------------------------------------------------------+
|  luminars-service  (LuminarsEngine + AssetCache + Parallel Batch)     |
+-----------------------------------------------------------------------+
             |                                       |
             v                                       v
+------------------------------+       +--------------------------------+
|       luminars-vision        |       |        luminars-render         |
|  - VisionProvider trait      |       |  - RenderBackend trait         |
|  - Heuristic Lab/YCbCr/DoG   |       |  - Halo-aware Tile Scheduler   |
|  - O(N) Guided Image Filter  |       |  - Rayon CPU Reference (f32)   |
|  - ONNX ModelRegistry hook   |       |  - wgpu WGSL Compute (gpu)     |
+------------------------------+       |  - Before/After Strip Composer |
             |                         +--------------------------------+
             +------------------+--------------------+
                                |
                                v
+-----------------------------------------------------------------------+
|  luminars-core                                                        |
|  - Linear/sRGB/CIE XYZ/CIE Lab/HSL Color Space                        |
|  - LinearImage (f32 RGBA) & MaskBuffer                                |
|  - ImageDecoder/Encoder traits + Adobe .cube 3D LUT                   |
|  - Versioned Recipe Schema (schemars) & ImageInspection Telemetry     |
+-----------------------------------------------------------------------+
```

---

## 3. 关键工程决策（ADR 摘要）

### ADR-001：统一线性光（Linear Rec.709 `f32`）工作空间
- **背景**：在 gamma 编码的 sRGB 空间直接乘曝光系数或做白平衡增益会导致高光偏色与暗部发灰；8-bit 高低频分离的高频层（`src - low + 0.5`）容易产生量化截断。
- **决策**：解码后立即转为线性 `f32` RGBA（`LinearImage`）：
  1. 曝光（$RGB \times 2^{EV}$）、保亮度白平衡、高光/阴影平滑衰减、柔肩高光保护（Soft Shoulder）均在线性光执行；
  2. 对比度、自然饱和度（皮肤保护）、肤色定向 HSL 与 `.cube` 3D LUT 在感知 sRGB 空间执行后转回线性空间；
  3. 高低频分离在线性 `f32` 空间保留带符号高频细节（无 `+0.5` 截断）；
  4. 导出 8-bit 时施加确定性 4×4 Bayer 抖动抑制肤色渐变色带，同时支持 16-bit PNG/TIFF 输出。

### ADR-002：代理分辨率推理 + O(N) 引导滤波上采样
- **背景**：6000 万像素（如 `9504×6336`）原图不可直接送入神经网络，而简单的双线性放大低分辨率 Mask 会导致发丝、睫毛与下颌边缘模糊渗色。
- **决策**：CV 分析固定运行在代理分辨率（长边 512px），输出软概率 Mask 后，在渲染阶段通过 O(N) 滑动窗口实现的 **Guided Image Filter（引导滤波）**，以目标分辨率亮度图为引导图将 Mask 边缘精准贴合到毛发与五官轮廓。

### ADR-003：分辨率无关参数与带 Halo 的 Tile 分块渲染
- **背景**：
  1. 大图尺寸常超过 GPU `max_texture_dimension_2d`（如 `8192`），且整张 60MP 浮点纹理叠加乒乓缓冲易触发显存 OOM；
  2. 写死像素半径的模糊/磨皮会导致 1200px 预览与 60MP 导出效果严重不一致。
- **决策**：
  - 所有空间滤波半径采用相对图像短边比例（如 `radius_ratio`），人脸/锚点采用 `[0, 1]` 归一化坐标；
  - 超过 `max_tile_size`（默认 `2048`）的图像由 `plan_tiles` 切分为带 Halo 重叠区的瓦片（`halo = max(fs_radius * 2, 16)`），逐块渲染并裁剪核心区回写，保证零接缝且显存有界。

### ADR-004：边缘保持高低频磨皮（替代普通高斯模糊）
- **背景**：普通高斯模糊提取低频在明暗强边缘（如脸颊与深色头发交界）会产生发灰光晕（Halo）。
- **决策**：使用基于亮度引导的 Guided Filter 做双级低频提取与均匀化（模拟商业中性灰修图），再按 `texture_preserve` 叠回带符号高频毛孔细节，并严格限制在皮肤 Mask 内部生效。

### ADR-005：平滑反向位移场液化（Inverse Warping）
- **背景**：裸人脸 Delaunay 三角剖分易在脸部外缘产生撕裂或拉歪背景直线（门框/墙线）。
- **决策**：基于归一化人脸区域生成局部高斯衰减的反向位移场（`src = dst + delta`），在影响半径外自然衰减为 0，配合 Catmull-Rom 双三次采样保证无空洞且背景不畸变。

### ADR-006：状态化 `AssetCache` 与 GPU/CPU 双后端回退
- **背景**：AI 调参是高频多轮迭代流程；同时无头 Linux 服务器 / CI 往往缺乏 GPU 驱动。
- **决策**：
  - `LuminarsEngine` 持有按 `(canonical_path, file_len, mtime_ns)` 指纹索引的有界 `AssetCache`，缓存 1200px 线性预览图、代理 CV 分析结果与体检报告，使重复 `apply_recipe` 预览跳过磁盘解码和模型推理；
  - `RenderBackend` 默认提供多线程 Rayon `CpuBackend`（同时作为数学黄金基准），开启 `--features gpu` 后自动探测 `wgpu`（Metal/Vulkan/DX12）并在无可用 Adapter 时透明回退至 CPU。
