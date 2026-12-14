# Iteration 003：WGSL Compute Shader 全管线对齐与 GPU/CPU 像素级回归测试

- **日期**：2026-12-14
- **状态**：已完成（Completed）
- **目标**：将 Luminars 的全部渲染阶段完整移植至跨平台 `wgpu` WGSL Compute Shaders（Metal / Vulkan / DX12），消除混合 CPU 回退路径，补齐 Halo 分块 GPU 调度，并建立 `WgpuBackend` vs `CpuBackend` 像素级一致性回归测试（$\Delta < 10^{-3}$）。

---

## 1. 全管线 5 个 WGSL Compute Shaders

位于 `crates/luminars-render/src/shaders/`：

1. **`color_grade.wgsl`（Stage 1 线性调色与 3D LUT）**
   - 在线性光空间完成曝光（$2^{EV}$）、保亮度白平衡、高光/阴影平滑压控与柔肩保护；
   - 在感知 sRGB 空间完成反差、皮肤保护自然饱和度、基于 `skin_mask` 的肤色定向 HSL 调整，以及 Adobe `.cube` 3D LUT 三线性插值采样。
2. **`box_filter_vec4.wgsl`（可分离 1D 盒滤波）**
   - 对打包后的 `vec4<f32>` 缓冲执行水平/垂直两趟 1D 盒滤波，一次性并行计算 4 通道局部均值。
3. **`guided_filter.wgsl`（GPU 引导滤波与通道打包）**
   - 单模块包含 5 个计算入口：`extract_channel`（亮度/R/G/B 提取）、`prep_stats`（打包 `(I, p, I^2, I*p)`）、`solve_ab`、`apply_q_f32`、`apply_q_lane`；
   - 直接驱动 GPU 端代理 Mask 边缘精修与两级低频层提取，全程零 GPU→CPU 中间回读。
4. **`freq_sep_retouch.wgsl`（Stage 2 & 2b 磨皮与局部精修）**
   - 将 `low_rgb`、`even_rgb` 与 4 路 Mask `(skin, blemish, eye, teeth)` 打包为 `vec4<f32>` 存储缓冲，整段仅占用 5 个 Storage Binding（完全符合 WebGPU 默认 8-binding 上限）；
   - 单趟完成高低频重组、孤立瑕疵抑制、亮度门控眼部提亮与偏黄衰减牙齿美白。
5. **`liquify.wgsl`（Stage 3 锚点反向位移场液化）**
   - 接收任意数量 FaceMesh `GpuFaceAnchors`，计算下颌/颧骨/眼部/鼻翼的高斯衰减反向位移，执行 16-tap Catmull-Rom 双三次采样。

---

## 2. 关键工程修复（由真实 Vulkan 回归测试捕获）

- **分块 Halo 与引导滤波半径一致性**：在运行真实 Mesa Lavapipe Vulkan 像素级对比测试时，发现早期分块路径曾硬编码 `guided_filter` 半径为 `8` 且 `halo` 仅覆盖单级半径（`2 * fs_radius`），导致小图分块与单次渲染产生约 `0.029` 的边界偏差。
- **修复**：在 `cpu.rs` 与 `gpu.rs` 中统一按全图短边计算 `mask_gf_radius` / `fine_gf_radius`，并将分块 `halo` 精确扩展至 `(fs_radius * 4 + mask_gf_radius * 2).max(24)`，使分块渲染与单次渲染在 GPU 上达到 `max_d < 1e-3`、`mean_d < 1e-4` 零接缝一致。

---

## 3. 验证结果

- `cargo test -p luminars-render --features gpu`（真实 Vulkan Lavapipe 计算队列）：
  - `wgpu_matches_cpu_across_full_pipeline_and_tiling`：**通过**（单次 GPU vs CPU 以及 64px 强制分块 GPU vs 单次 GPU 均满足 `max_d < 1e-3 && mean_d < 1e-4`）。
