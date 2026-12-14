# Iteration 004：纯 Rust 相机 RAW 线性解码扩展（`rawler`）

- **日期**：2026-12-14
- **状态**：已完成（Completed）
- **目标**：为 Luminars 增加跨平台、零 C/C++ 外部依赖的相机 RAW 解码能力，直接将相机传感器原始数据解马赛克并校色至线性 Rec.709 `f32` `LinearImage`，保留完整高光动态范围与 EXIF 方向信息。

---

## 1. 设计决策

1. **可选 `raw` Feature 隔离许可证与编译开销**
   - 引入 `rawler 0.8`（来自 dnglab 生态，纯 Rust，LGPL-2.1），通过可选 `--features raw` 透传 `luminars-core/raw → luminars-service/raw → luminars-cli/raw`；
   - 默认构建保持纯 MIT / Apache-2.0 且零 RAW 依赖开销；未启用 `raw` 特性时若传入 `.ARW` / `.CR3` 等文件，会返回明确可操作的 `LuminarsError::RawDecode` 提示。
2. **跳过 sRGB Gamma，直出场景线性 `f32`（Zero Roundtrip）**
   - 配置 `rawler::imgop::develop::RawDevelop::new_with` 执行 `Rescale → Demosaic (PPG/X-Trans) → FujiRotate → CropActiveArea → WhiteBalance → Calibrate (D65 Bradford) → CropDefault`，刻意跳过 `ProcessingStep::SRgb`；
   - 直接输出场景线性 Rec.709 `f32` 写入 `LinearImage`（支持三色、四色及单色传感器），避免 sRGB 编码再解码带来的精度损失与高光截断。
3. **完整 8 种 EXIF Orientation 方向矫正**
   - 根据 `raw_image.orientation` 自动执行 `Rotate90` / `Rotate180` / `Rotate270` / 水平垂直翻转 / 转置，保证竖拍商业人像进入 CV 检测与渲染前方向正确。
4. **支持格式**
   - 覆盖 Sony（`.arw/.srf/.sr2`）、Canon（`.cr2/.cr3/.crw`）、Nikon（`.nef/.nrw`）、Adobe/Leica/ProRAW（`.dng`）、Fujifilm（`.raf` 含 X-Trans）、Olympus（`.orf`）、Panasonic（`.rw2`）、Pentax（`.pef/.ptx`）、Samsung（`.srw`）、Hasselblad（`.3fr/.fff`）、Phase One（`.iiq`）等主流 RAW 后缀。

---

## 2. 本次变更清单

- **`Cargo.toml` / `crates/luminars-{core,service,cli}/Cargo.toml`**：新增 `rawler = "0.8"` 与 `raw` 特性透传。
- **`crates/luminars-core/src/raw.rs`**：实现 `RAW_EXTENSIONS`、`is_raw_path`、`is_raw_enabled`、`decode_raw_linear`、`develop_raw_image_linear`、8 态 `apply_orientation` 与合成 14-bit RGGB Bayer 线性解马赛克单元测试。
- **`crates/luminars-core/src/io.rs` & `error.rs`**：在 `StandardImageIo::decode_path` 自动分流 RAW 文件并新增 `LuminarsError::RawDecode`。

---

## 3. 验证结果

| 验证项 | 命令 | 结果 |
| --- | --- | --- |
| 全特性联合测试（GPU + ONNX + RAW） | `cargo test --workspace --features "gpu,onnx,raw"` | **22/22 通过**，零警告（含真实 Bayer 线性解码、Vulkan 全管线回归与 `ort` 推理） |
| 默认轻量构建回归测试 | `cargo test --workspace` | **19/19 通过**，零警告 |
