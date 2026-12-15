# 头发精修

## 先看蒙版来源

`inspect` 返回 `vision_backend` 和 `hair_coverage_ratio`。后者是头发蒙版均值，代表占画面的比例，并非白发比例。缺少该字段时，启用头发调整会返回错误，避免把未处理的图当作成片。未启用头发调整的旧配方照常运行。

- 优先使用 SegFormer-B2。没有该模型时可使用 BiSeNet 的 19 类分割，二分类皮肤模型无法提供头发蒙版。
- 缺少分割模型时，内置算法尝试估计单人、正面、深色头发的范围。深色背景、帽子、长发、浅色头发或多人照容易漏选或误选，建议使用语义模型并查看对比图。
- 有分割模型和 ViTMatte-B 时，仅在启用头发参数时处理原图或预览图的边界区域。实际运行抠图后，`apply` 的 `vision_backend` 带有 `+vitmatte-b`。分割结果没有可靠前景或没有待细化的边界时会跳过这一步。

## 使用

在仓库根目录运行。去掉 `--features onnx` 可测试内置算法。

```bash
cargo run --release -p luminars-cli --features onnx -- models
cargo run --release -p luminars-cli --features onnx -- inspect portrait.png
cargo run --release -p luminars-cli --features onnx -- apply portrait.png \
  --recipe examples/hair_gray_repair.json --preview --compare --output check.png
cargo run --release -p luminars-cli --features onnx -- apply portrait.png \
  --recipe examples/hair_chestnut.json --output chestnut.png
```

配方 v1 的四项控制都放在 `retouch` 下，默认强度为零。CLI、MCP 和批处理使用同一份配置。

| 字段 | 取值 | 作用 |
| --- | --- | --- |
| `gray_hair_removal.strength` | 0–1 | 用两侧正常发色重建零散的灰白细发 |
| `gray_hair_removal.threshold` | 0–1，默认 0.42 | 越高越保守，1 关闭。反光被压暗时可先升至 0.6 |
| `hair_recolor.color_srgb` | 3 个 0–255 整数 | 染发色样，如栗棕色 `[128, 74, 50]`，最终颜色随光照变化 |
| `hair_recolor.strength` | 0–1 | 控制染色比例，保留根部阴影和明亮反光 |
| `hair_shine` | −1 至 1 | 减弱或增强大范围光泽 |
| `hair_texture` | −1 至 1 | 减弱或增强发丝局部对比度 |

去白发适合深色发间的零散亮丝。连片白发、外轮廓飞丝和宽亮带会被保守处理，细长反光仍可能误判。建议先单独使用去白发配方，在原尺寸查看发缝、鬓角、眉尾和逆光边缘，再叠加染发。预览缩小后，纤细白发可能已经不可见。

## 安装模型

在独立 Python 环境中准备权重，Rust 运行时无需 Python。权重不随仓库分发。可通过 `LUMINARS_MODEL_DIR` 修改默认目录 `.luminars/models`。

```bash
python3 -m pip install "torch>=2.6,<2.10" "transformers>=4.48,<5" onnx onnxruntime numpy
python3 scripts/prepare_hair_models.py
```

脚本会检查现有文件，下载缺失的解析模型，并把 ViTMatte-B 导出为固定尺寸 ONNX。新导出的 alpha 会与 PyTorch 输出比对。已有权重不会被覆盖。也可用 `--parser-file` 与 `--matte-checkpoint` 指向本地 ONNX 和本地 Hugging Face 目录。

| 文件 | 输入和输出 |
| --- | --- |
| [segformer_b2.onnx](https://github.com/yakhyo/face-parsing#download-weights) | yakhyo 的 19 类人脸解析模型，头发编号 17。输入为 ImageNet 标准化的 RGB，形状为 1×3×512×512。其他训练集可能将 17 映射为不同类别 |
| [vitmatte_b_512.onnx](https://huggingface.co/hustvl/vitmatte-base-composition-1k) | 1×4×512×512，前三通道为映射到 [−1,1] 的 sRGB，第四通道为背景、未知、前景三值图 [0,128,255]/255。输出为单通道 alpha |

## 实现与回归

分割结果缓存在代理分辨率。抠图以重叠块在当前渲染分辨率计算，只改动三值图中的未知带。同尺寸预览复用细化结果。未抠图的低分辨率蒙版在渲染时由亮度引导细化。CPU 和 wgpu 共用 CPU 发丝预处理，在调色、液化和裁切之前完成。

```bash
cargo test --workspace
cargo test -p luminars-vision --features onnx --test onnx_e2e
cargo test -p luminars-render --features gpu --test gpu_parity
```

ONNX 集成测试使用程序生成的固定输出图检查模型选择、张量和边界合成。真实权重效果仍需在人像上检查。
