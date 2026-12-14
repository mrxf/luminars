# Iteration 007：原生 Adobe `.xmp` 预设 / 创意配置文件（内嵌 3D LUT）导入器与相机三原色校准

- **日期**：2026-12-14
- **状态**：已完成

---

## 1. 背景与目标

实际摄影与胶片模拟工作流中（富士 NC/Velvia、柯达 5203/Portra、哈苏风格、VSCO/RNI 等），市面上流传最广的并非裸 `.cube` 文件，而是 Adobe Lightroom / Camera Raw 的两类 `.xmp` 文件：
1. **参数预设（`crs:PresetType="Normal"`）**：包含基础影调、8 色 HSL、参数/RGB/分通道点曲线、分离色调/三向色轮、相机三原色校准、锐化、暗角与胶片颗粒，且常通过 `<crs:Look crs:UUID="..." crs:Amount="..."/>` 关联一份外部 Look Profile；
2. **创意配置文件（`crs:PresetType="Look"`）**：通过 `crs:RGBTable` / `crs:Table_<UUID>` 以 **Adobe Base85 + Zlib + 16-bit 残差网格** 的二进制格式内嵌完整高精度 3D LUT（常见 `32³` / `33³`），并附带原色空间（sRGB / Adobe RGB / ProPhoto RGB / Display P3）与伽马（Linear / sRGB / ProPhoto 1.8）尾部元数据。

本迭代让 Luminars 原生打通这两类 `.xmp` 文件，同时补齐 Lightroom 面板中最后一块关键色彩模块——**相机三原色校准（`color.calibration`）**。

---

## 2. 核心变更清单

### 2.1 相机三原色校准（`Recipe v1` + CPU / WGSL 双端 `Δ < 1e-3`）
- [recipe.rs](../../crates/luminars-core/src/recipe.rs)：
  - 新增 [`CameraCalibration`](../../crates/luminars-core/src/recipe.rs)（`shadow_tint`、`red_hue/saturation`、`green_hue/saturation`、`blue_hue/saturation`，均归一化至 `[-1.0, +1.0]`，默认全 0 完全向后兼容 `Recipe v1`）；
  - 实现 [`CameraCalibration::to_linear_matrix`](../../crates/luminars-core/src/recipe.rs)：基于 Rodrigues 公式绕中性灰轴 `(1,1,1)/√3` 旋转各基色并缩放彩度，随后对矩阵每行做归一化（`row_sum = 1.0`），确保中性灰严格不变而三原色平滑偏转。
- [cpu.rs](../../crates/luminars-render/src/cpu.rs)、[gpu.rs](../../crates/luminars-render/src/gpu.rs)、[color_grade.wgsl](../../crates/luminars-render/src/shaders/color_grade.wgsl)：
  - 在线性白平衡之后（Stage 1b）双端一致执行 `3×3` 原色校准矩阵与阴影色调偏移，并在 [gpu_parity.rs](../../crates/luminars-render/tests/gpu_parity.rs) 中启用全 7 项参数验证 Vulkan GPU 与 CPU 单帧/分块像素误差 `< 1e-3`。

### 2.2 原生 Adobe `.xmp` 解析与内嵌 16-bit 3D LUT 解码（`luminars-core`）
- [xmp.rs](../../crates/luminars-core/src/xmp.rs)：
  - **Adobe Base85 + Zlib `RGBTable` 解码器**：支持 `crs:RGBTable` / `crs:Table_<UUID>` 完整解包，按 16-bit wrapping 残差重建绝对 RGB 网格并自动从 Adobe B-fastest 转为标准 `.cube` R-fastest 排布；自动识别尾部原色空间（sRGB / Adobe RGB 1998 / ProPhoto RGB / Display P3）与伽马（Linear / sRGB / ProPhoto 1.8），非 sRGB 配置文件自动重采样转换至标准 sRGB Rec.709 3D LUT。
  - **完整 Lightroom/ACR 参数映射**：将基础曝光/对比度/高光/阴影/白/黑/去雾/自然饱和度/饱和度、8 色×3 通道 HSL、4 段参数曲线 + RGB/R/G/B 点曲线、三向色轮/分离色调、相机校准、清晰度/纹理/锐化/降噪、暗角与胶片颗粒完整映射为合法 `Recipe`。
  - **同目录 UUID 自动关联**：[`find_companion_profile_by_uuid`](../../crates/luminars-core/src/xmp.rs) 自动扫描同目录 `.xmp` 创意配置文件按 `crs:UUID` 联动挂载内嵌 3D LUT，也支持用户显式指定任意外部 `--profile` 进行混搭。
- [io.rs](../../crates/luminars-core/src/io.rs)：新增 [`Lut3D::from_file`](../../crates/luminars-core/src/io.rs)，使 `recipe.color.lut_path` 与 `LuminarsEngine::load_lut_cached` 原生支持直读 `.xmp` 创意配置文件（无需先手动转成 `.cube`）。

### 2.3 服务层、CLI 与 MCP 接入
- [engine.rs](../../crates/luminars-service/src/engine.rs)：新增 `ImportXmpRequest`、`ImportXmpResponse` 与 [`LuminarsEngine::import_xmp`](../../crates/luminars-service/src/engine.rs)，一步支持解析 `.xmp`、关联 Look Profile、导出 `.cube` + `.json` 配方及即时渲染对比预览。
- [main.rs](../../crates/luminars-cli/src/main.rs)：新增 `luminars import-xmp` 子命令。
- [mcp.rs](../../crates/luminars-cli/src/mcp.rs)：新增 `import_xmp` MCP JSON-RPC 2.0 工具（共 8 个工具）。

---

## 3. 验证结果

- `cargo test --workspace`：0 警告，**38/38** 通过。
- `cargo test --workspace --features "gpu,onnx,raw"`：0 警告，**43/43** 通过：
  - `luminars-core`（14/14）：含 `adobe_base85_and_rgb_table_roundtrip`、`parse_lightroom_xmp_preset_maps_all_panels`。
  - `luminars-render`（11 单元 + 1 Vulkan GPU 回归）：开启完整 `CameraCalibration` + `lut_skin_protect`，GPU/CPU 误差 `max_d < 1e-3 && mean_d < 1e-4`。
  - `luminars-service`（1 单元 + 4 E2E）：含 `end_to_end_import_xmp_links_companion_profile_and_renders`（验证 UUID 自动关联、`.cube` 导出、直读 `.xmp` 渲染）。
- **真实商业预设实测**：使用真实下载的 `CP_Fujichrome_Velvia_100.xmp` + `Fuji_Velvia_100F_profile.xmp`（解码出 `32×32×32` sRGB 16-bit 3D LUT）在 `wgpu-compute-linear-f32` Vulkan 后端渲染自然光人像对比图：`portrait_quality` 0 警告，皮肤平均明度稳定（`50.86 -> 51.12`），反转片局部反差由 `8.40` 提升至 `11.26`。
