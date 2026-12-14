# Iteration 005：补齐 Lightroom 标准基础面板全套能力（CPU + WGSL GPU 双端像素级对齐）

- **日期**：2026-12-14
- **状态**：已完成（Completed）
- **目标**：在原有线性调色与人像精修基础上，完整补齐 Lightroom Classic / Camera Raw 标准基础调色、质感细节、几何构图与后期光学效果面板，全部纳入声明式 `Recipe v1` Schema（向后兼容默认值），并实现 `CpuBackend` 与 8 套 WGSL Compute Shader 双端 `< 1e-3` 像素级一致。

---

## 1. 新增能力全景

### 1.1 基础明暗与大气（`color.*`）
- `brightness` (`[-1, +1]`)：感知中间调 Gamma 亮度（锁死纯黑 `0.0` 与纯白 `1.0` 端点，区别于物理曝光倍增）；
- `whites` / `blacks` (`[-1, +1]`)：黑白场端点精细定标；
- `dehaze` (`[-1, +1]`)：暗通道去雾 / 柔雾添加，联动对比度与饱和度恢复。

### 1.2 8 色通道 HSL 混色器（`color.hsl`）
- 覆盖 Lightroom 标准 8 色锚点（Red 0°、Orange 30°、Yellow 60°、Green 120°、Aqua 180°、Blue 240°、Purple 275°、Magenta 315°），相邻色相区间采用余弦平滑过渡并带低饱和度门控（保护中性灰）。

### 1.3 色调曲线（`color.tone_curve`）
- 同时支持 AI 友好的 4 段参数曲线（`highlights` / `lights` / `darks` / `shadows`）与自定义点曲线（`rgb`、`red`、`green`、`blue` 最多 32 个控制点）；
- 使用 Fritsch-Carlson 单调三次 Hermite 插值预烘焙为 256 项 1D LUT（[curve.rs](../../crates/luminars-render/src/curve.rs)），CPU 与 GPU 共享同一张 4 KB 表，保证零过冲与零偏差。

### 1.4 三向分级调色（`color.color_grading`）
- 阴影 / 中间调 / 高光三色轮（`hue`, `saturation`, `luminance`）+ `balance` 平衡滑块，支持电影感分离色调。

### 1.5 质感与细节（`detail.*`）
- `denoise.luminance`：边缘保持引导滤波明度降噪；
- `denoise.color`：线性对手色空间 `(Y, R-Y, B-Y)` 彩色降噪，消除高 ISO 彩噪同时完整保留明度锐度；
- `clarity`：中间调加权中频局部反差；
- `texture`：高频微反差（无边缘光晕）；
- `sharpening`（`amount`, `radius_ratio`, `masking`）：带边缘蒙版的亮度 USM 锐化（高 `masking` 自动保护光滑皮肤与天空）。

### 1.6 几何与构图（`geometry.*`）
- `rotate_90`（无损 90° 倍数旋转）、`flip_horizontal` / `flip_vertical`、`straighten_deg`（`[-45°, +45°]` 水平拉直 + 闭式内接矩形 `auto_crop_straighten` 零黑角）、`crop`（归一化裁剪框），统一经 16-tap Catmull-Rom 双三次采样执行；
- `compose_before_after` 自动对齐裁剪/旋转后的预览对比图尺寸。

### 1.7 裁剪后光学与胶片效果（`effects.*`）
- `vignette`（`amount`, `midpoint`, `feather`, `roundness`）：按裁剪后画幅计算的椭圆形/圆形线性曝光暗角；
- `grain`（`amount`, `size`, `roughness`）：基于确定性 PCG32 整数哈希的中间调加权胶片颗粒，CPU 与 GPU 逐比特一致。

---

## 2. 渲染管线更新（8 套 WGSL Compute Shaders）

- 升级 `color_grade.wgsl`、`guided_filter.wgsl`（增加对手色 `R-Y`/`B-Y` 提取入口）
- 新增 `detail_enhance.wgsl`、`geometry.wgsl`、`effects.wgsl`
- 统一 `PatchRadii` 计算 `clarity` / `denoise` / `fs` 的联合感受野 Halo，保证所有分块渲染无接缝。

---

## 3. 验证结果

| 验证项 | 命令 | 结果 |
| --- | --- | --- |
| 全特性全量测试（GPU + ONNX + RAW） | `cargo test --workspace --features "gpu,onnx,raw"` | **26/26 通过**，零警告（含 8-shader Vulkan 全管线与分块 `Δ < 1e-3` 像素级回归） |
| 默认轻量构建回归测试 | `cargo test --workspace` | **23/23 通过**，零警告 |
