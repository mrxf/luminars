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
| `color.calibration.{shadow_tint,red_*,green_*,blue_*}` | `[-1.0, +1.0]` | `0.0` | 相机三原色校准（保中性灰 3×3 原色旋转矩阵 + 阴影色调） |
| `color.lut_path` / `lut_strength` / `lut_skin_protect` | `.cube`/`.xmp` 路径 / `[0,1]` / `[0,1]` | `null` / `1.0` / `0.0` | Adobe `.cube` 或 `.xmp` 创意配置文件 3D LUT、强度与皮肤保护 |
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

# 查看 ONNX Runtime 特性、硬件 EP 配置及本地 BiSeNet/FaceMesh/AdaLUT 模型与 SHA-256 状态
luminars models

# 图像定量体检（输出 JSON，含全局/肤色 CIE Lab、溢出比例、瑕疵候选与诊断建议）
luminars inspect photo.jpg

# 应用 Recipe（快速 1200px 预览 + 左右 Before/After 对比图）
luminars apply photo.jpg -r examples/portrait_clean.json -o preview.jpg --preview --compare

# 应用 Recipe（全尺寸无损渲染导出）
luminars apply photo.jpg -r examples/portrait_clean.json -o final.tif

# 大师追色：从参考图提取 33³ Adobe .cube 3D LUT + 可编辑 Recipe，并即时渲染对比预览
luminars match-color photo.jpg --reference ref_style.jpg \
  --strength 0.85 --skin-protect 0.60 --preserve-luma 0.25 \
  --out-lut matched.cube --out-recipe matched.json \
  --output matched_compare.jpg --preview --compare

# 导入 Adobe Lightroom / ACR `.xmp` 预设与创意配置文件（自动解码内嵌 16-bit 3D LUT）
luminars import-xmp Fuji_Velvia.xmp --profile Fuji_Velvia_Profile.xmp \
  --skin-protect 0.45 --out-lut velvia.cube --out-recipe velvia.json \
  --image photo.jpg --output velvia_compare.jpg --preview --compare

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
| `match_color` | 从参考图执行商业级追色（ONNX AdaLUT / 风格代理蒸馏或 OkLab 双域最优传输），输出 `.cube` LUT、可编辑 Recipe、参考图风格指纹及可选预览渲染 | 用户提供参考样片希望一键复刻同风格色调时 |
| `import_xmp` | 导入 Adobe Lightroom / ACR `.xmp` 预设与创意配置文件，自动解码内嵌 `crs:RGBTable` 16-bit 3D LUT 并按 UUID 关联配套配置文件，可选导出 `.cube` / `Recipe` 并即时渲染预览 | 用户提供 `.xmp` 胶片预设或 Lightroom 配置文件时 |
| `batch_export` | 并行将定稿 Recipe 复刻至整组照片 | 第 1 张精修确认后批量导出 |
| `get_recipe_schema` | 返回 Recipe 完整 JSON Schema | 首次构建结构化输出约束时 |
| `validate_recipe` | 干跑校验候选 Recipe 参数合法性 | 渲染前快速自检 |
| `list_models` | 查询 ONNX Runtime 特性、EP、活跃视觉后端与本地模型 SHA-256 状态 | 诊断当前是否启用 BiSeNet/FaceMesh/AdaLUT 精度模式 |

### AI Agent 典型闭环工作流

1. 调用 `inspect_image(image_path)` 获取肤色 `L* / a* / b*`、溢出比例与诊断提示；
2. 若用户提供了参考样片，先调用 `match_color(source_path, reference_path, out_lut_path, ...)` 一键烘焙 `.cube` 3D LUT 并得到带 `lut_skin_protect` 的初始 `Recipe` 与参考图风格指纹；
3. 结合原图缩略图微调 `Recipe`，调用 `apply_recipe(..., preview_mode=true, side_by_side_compare=true)`（命中 `AssetCache` 与 `luts` 缓存）；
4. 观察前后对比图与 `portrait_quality` 指标，重复第 3 步直至满意；
5. 调用 `apply_recipe(..., preview_mode=false)` 导出单张全尺寸成片，或调用 `batch_export` 批量导出同组照片。

### 人像修复与检查

[自然光人像示例](../../examples/portrait_clear.json) 包含示例照片的裁剪框。处理其他照片时可删除 `geometry`。沿用 Recipe v1 和现有构建选项。

- 先运行 `inspect` 确认 `vision_backend`。默认 `heuristic-lab-ycbcr-v2` 估计皮肤和暗部，无法准确标注每个器官。启用 `--features onnx` 并提供 `bisenet_face_parsing_512.onnx` 时，19 类分割结果会额外排除眉眼、眼镜、嘴唇和口腔。仅有 FaceMesh 时仍依赖颜色估计。
- `auto_blemish_removal` 在源图上从瑕疵两侧的干净皮肤采样修补。它可以独立开启，缺少可靠样本时跳过。它适合孤立的小斑点，无法保证重建深痘坑或大片疤痕。CPU 与 GPU 共用这一步。
- `skin_evenness` 控制色差均匀化和纹理处理的总强度。大范围明暗结构保留，细节亮度修正有上限。设为 0 可单独测试祛痘。调整曝光时请参考原始肤色，避免多项提亮叠加。
- `apply --compare` 将相同的裁剪、旋转、翻转应用到两侧。CLI 和 MCP 的单张渲染响应包含可选 `portrait_quality`。它在编码前按最长边 512 像素的网格，对齐采样原图和成片，使用同一份原图肤色蒙版。皮肤样本不足、图像过小或发生人脸液化时省略此字段。
- `skin_l_before/after` 是肤色平均 L*，`skin_p95_after` 是成片肤色 L* 的第 95 百分位。`local_contrast_before/after` 是皮肤及其内部边缘相对邻域均值的 L* 均方根差。`dark_feature_lift` 反映皮肤附近偏暗结构的平均 L* 变化，样本不足 12 个时为空。该值不代表精确识别的眼睛或鼻孔。
- 若暗部平均上升超过 4 L*、明显的局部反差降低超过 20%、肤色均值上升超过 7 L* 或第 95 百分位超过 92，检查 `warnings`，再用相同构图核对眼睛、鼻翼、唇线与皮肤细节。阈值用于提醒，不能代替视觉验收。

## 头发精修

去白发、染发、光泽和发丝纹理均为可选的 `retouch` 字段，详见[参数、示例与模型安装](hair-retouch.md)。
