# Recipe v1、CLI 与 MCP 协议规范

## 1. 声明式 Recipe v1 结构

可以通过 `luminars schema` 或 MCP 工具 `get_recipe_schema` 获取最新机器可读的完整 JSON Schema（由 `schemars` 从 Rust 结构体自动生成，保证代码与 Schema 零漂移）。

示例参见 [examples/portrait_clean.json](../../examples/portrait_clean.json)。

### 参数范围与含义

| 路径 | 范围 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `schema_version` | `1` | `1` | 配方 Schema 版本号 |
| `color.exposure` | `[-5.0, +5.0]` | `0.0` | 线性光曝光补偿（档位 EV，$2^{EV}$） |
| `color.temp_offset` | `[-2000, +2000]` | `0.0` | 相对色温偏移（负值偏冷去黄，正值偏暖） |
| `color.tint` | `[-1.0, +1.0]` | `0.0` | 绿—洋红色调偏移 |
| `color.contrast` | `[-1.0, +1.0]` | `0.0` | 感知反差 |
| `color.highlights` | `[-1.0, +1.0]` | `0.0` | 高光压暗/提亮 |
| `color.shadows` | `[-1.0, +1.0]` | `0.0` | 阴影提亮/压暗 |
| `color.vibrance` | `[-1.0, +1.0]` | `0.0` | 皮肤保护型自然饱和度 |
| `color.saturation` | `[-1.0, +1.0]` | `0.0` | 全局饱和度 |
| `color.skin_tone.hue_shift` | `[-30.0, +30.0]` | `0.0` | 肤色色相微调（度，负值偏粉红，正值偏黄） |
| `color.skin_tone.saturation` | `[-1.0, +1.0]` | `0.0` | 肤色饱和度 |
| `color.skin_tone.luminance` | `[-1.0, +1.0]` | `0.0` | 肤色明度提亮 |
| `color.lut_path` | 可选路径 | `null` | Adobe `.cube` 3D LUT 文件路径 |
| `color.lut_strength` | `[0.0, 1.0]` | `1.0` | 3D LUT 混合强度 |
| `retouch.auto_blemish_removal.enabled` | `bool` | `false` | 是否启用自动孤立瑕疵抑制 |
| `retouch.auto_blemish_removal.threshold` | `[0.0, 1.0]` | `0.45` | 瑕疵检测灵敏度阈值 |
| `retouch.auto_blemish_removal.strength` | `[0.0, 1.0]` | `0.75` | 瑕疵抑制强度 |
| `retouch.frequency_separation.skin_evenness` | `[0.0, 1.0]` | `0.0` | 低频光影均匀化磨皮强度 |
| `retouch.frequency_separation.texture_preserve` | `[0.0, 1.0]` | `0.85` | 高频毛孔质感保留比例 |
| `retouch.frequency_separation.radius_ratio` | `[0.002, 0.05]` | `0.012` | 相对图像短边的高低频分离半径比例 |
| `liquify.jawline_slim` | `[-1.0, +1.0]` | `0.0` | 下颌线微收 |
| `liquify.cheekbone_reduce` | `[-1.0, +1.0]` | `0.0` | 颧骨柔化 |
| `liquify.eye_enlarge` | `[-0.5, +1.0]` | `0.0` | 眼部微放大 |
| `liquify.nose_slim` | `[-0.5, +1.0]` | `0.0` | 鼻梁微收 |
| `output.jpeg_quality` | `1..=100` | `94` | JPEG 导出质量 |
| `output.bit_depth_16` | `bool` | `false` | PNG/TIFF 导出时是否启用 16-bit 无损精度 |

---

## 2. CLI 子命令

```bash
# 导出 Recipe JSON Schema
luminars schema

# 查看 ONNX Runtime 特性、硬件 EP 配置及本地 BiSeNet/FaceMesh 模型与 SHA-256 状态
luminars models

# 图像定量体检（输出 JSON，含全局/肤色 CIE Lab、溢出比例、瑕疵候选与诊断建议）
luminars inspect photo.jpg

# 应用 Recipe（快速 1200px 预览 + 左右 Before/After 对比图）
luminars apply photo.jpg -r examples/portrait_clean.json -o preview.jpg --preview --compare

# 应用 Recipe（全尺寸无损渲染导出）
luminars apply photo.jpg -r examples/portrait_clean.json -o final.tif

# 同场景并行批量导出
luminars batch -r examples/portrait_clean.json -o ./exported --suffix _retouched img1.jpg img2.jpg

# 启动 MCP JSON-RPC 2.0 stdio 服务（日志走 stderr，stdout 保持纯净 JSON-RPC）
luminars mcp
```

---

## 3. MCP Server（stdio JSON-RPC 2.0）

- 协议版本：`2024-11-05`
- 传输方式：换行分隔的 JSON-RPC 2.0（`stdin`/`stdout`），服务生命周期内常驻同一个 `LuminarsEngine` 实例与 `AssetCache`。

### 暴露的工具列表

| 工具名 | 用途 | 推荐调用时机 |
| --- | --- | --- |
| `inspect_image` | 返回定量 CIE Lab / 溢出 / 肤色体检并预热缓存 | AI 首次接手图片时 |
| `apply_recipe` | 渲染预览（可选对比图）或全尺寸成片 | AI 多轮调参预览与单张导出 |
| `batch_export` | 并行将定稿 Recipe 复刻至整组照片 | 第 1 张精修确认后批量导出 |
| `get_recipe_schema` | 返回 Recipe 完整 JSON Schema | 首次构建结构化输出约束时 |
| `validate_recipe` | 干跑校验候选 Recipe 参数合法性 | 渲染前快速自检 |
| `list_models` | 查询 ONNX Runtime 特性、EP、活跃视觉后端与本地模型 SHA-256 状态 | 诊断当前是否启用 BiSeNet/FaceMesh 精度模式 |

### AI Agent 典型闭环工作流

1. 调用 `inspect_image(image_path)` 获取肤色 `L* / a* / b*`、溢出比例与诊断提示；
2. 结合原图缩略图生成首版 `Recipe`，调用 `apply_recipe(..., preview_mode=true, side_by_side_compare=true)`（命中 `AssetCache`）；
3. 观察前后对比图微调 `exposure` / `temp_offset` / `skin_evenness` / `texture_preserve`，重复第 2 步直至满意；
4. 调用 `apply_recipe(..., preview_mode=false)` 导出单张全尺寸成片，或调用 `batch_export` 批量导出同组照片。
