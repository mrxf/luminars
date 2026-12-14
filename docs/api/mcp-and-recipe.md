# Recipe v1、CLI 与 MCP 协议规范

## 1. 声明式 Recipe v1 结构

可以通过 `luminars schema` 或 MCP 工具 `get_recipe_schema` 获取最新机器可读的完整 JSON Schema（由 `schemars` 从 Rust 结构体自动生成，保证代码与 Schema 零漂移）。

示例参见 [examples/portrait_clean.json](../../examples/portrait_clean.json)。

### 参数范围与含义

| 路径 | 范围 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `schema_version` | `1` | `1` | 配方 Schema 版本号 |
| `color.exposure` | `[-5.0, +5.0]` | `0.0` | 线性光曝光补偿（档位 EV，$2^{EV}$） |
| `color.brightness` | `[-1.0, +1.0]` | `0.0` | 感知中间调亮度（锁死黑白端点） |
| `color.temp_offset` / `tint` | `[-2000, +2000]` / `[-1, +1]` | `0.0` | 保亮度色温与绿—洋红色调偏移 |
| `color.contrast` | `[-1.0, +1.0]` | `0.0` | 感知反差 |
| `color.highlights` / `shadows` | `[-1.0, +1.0]` | `0.0` | 高光压暗/提亮、阴影提亮/压暗 |
| `color.whites` / `blacks` | `[-1.0, +1.0]` | `0.0` | 白场 / 黑场端点调节 |
| `color.dehaze` | `[-1.0, +1.0]` | `0.0` | 大气去雾 / 柔雾添加 |
| `color.vibrance` / `saturation` | `[-1.0, +1.0]` | `0.0` | 皮肤保护自然饱和度与全局饱和度 |
| `color.hsl.{red,orange,yellow,green,aqua,blue,purple,magenta}` | `hue [-30, 30]`, `sat/lum [-1, 1]` | `0.0` | Lightroom 8 色通道独立 HSL 混色器 |
| `color.skin_tone.{hue_shift,saturation,luminance}` | `[-30, 30]` / `[-1, 1]` | `0.0` | 基于语义皮肤 Mask 的肤色定向精调 |
| `color.tone_curve.{highlights,lights,darks,shadows}` | `[-1.0, +1.0]` | `0.0` | 参数化 4 区域色调曲线 |
| `color.tone_curve.{rgb,red,green,blue}` | `[[x, y], ...]` (`<=32` 点) | `[]` | 单调三次样条点曲线（主通道与 R/G/B 分通道） |
| `color.color_grading.{shadows,midtones,highlights}` + `balance` | `hue [0,360]`, `sat [0,1]`, `lum/bal [-1,1]` | `0.0` | 三向色轮分离色调（阴影/中间调/高光） |
| `color.lut_path` / `lut_strength` | 路径 / `[0.0, 1.0]` | `null` / `1.0` | Adobe `.cube` 3D LUT 文件与混合强度 |
| `detail.clarity` / `texture` | `[-1.0, +1.0]` | `0.0` | 清晰度（中频局部反差）与纹理（高频微反差） |
| `detail.sharpening.{amount,radius_ratio,masking}` | `[0,1.5]` / `[0.001,0.015]` / `[0,1]` | `0 / 0.0025 / 0.25` | 边缘蒙版亮度 USM 锐化 |
| `detail.denoise.{luminance,color}` | `[0.0, 1.0]` | `0.0` | 边缘保持明度降噪与对手色彩色降噪 |
| `retouch.auto_blemish_removal.*` | `enabled`, `threshold/strength [0,1]` | `false` | 自动孤立瑕疵抑制 |
| `retouch.frequency_separation.*` | `skin_evenness`, `texture_preserve`, `radius_ratio` | `0 / 0.85 / 0.012` | 引导滤波高低频磨皮（保毛孔） |
| `retouch.eye_brighten` / `teeth_whiten` | `[0.0, 1.0]` | `0.0` | 语义眼部提亮与牙齿美白 |
| `liquify.{jawline_slim,cheekbone_reduce,eye_enlarge,nose_slim}` | `[-1,1]` / `[-0.5,1]` | `0.0` | FaceMesh 锚点驱动平滑液化 |
| `geometry.{crop,straighten_deg,auto_crop_straighten,rotate_90,flip_*}` | `[-45,45]`, `90°` 倍数 | 无变化 | 归一化裁剪、水平拉直自动去黑角、旋转与镜像 |
| `effects.vignette.{amount,midpoint,feather,roundness}` | `amount/round [-1,1]` | `0.0` | 裁剪后椭圆形/圆形光学暗角 |
| `effects.grain.{amount,size,roughness}` | `[0,1]` / `[0.5,3.0]` / `[0,1]` | `0 / 1.0 / 0.5` | 确定性 PCG32 中间调胶片颗粒 |
| `output.{jpeg_quality,bit_depth_16}` | `1..=100` / `bool` | `94` / `false` | 导出质量与 16-bit PNG/TIFF 开关 |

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
