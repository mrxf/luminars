"""Install and check the two optional ONNX graphs used by Luminars hair edits."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import tempfile
from urllib.request import urlopen

PARSER = "segformer_b2.onnx"
MATTE = "vitmatte_b_512.onnx"
RELEASE = "https://github.com/yakhyo/face-parsing/releases/download/weights/"
CHECKPOINT = "hustvl/vitmatte-base-composition-1k"


def check_graph(path, inputs, channels):
    import numpy as np
    import onnxruntime as ort

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    (image,) = session.get_inputs()
    output = session.run(None, {image.name: inputs})[0]
    if output.shape != (1, channels, 512, 512) or not np.isfinite(output).all():
        raise ValueError(f"Invalid {path.name} output, shape {output.shape}")
    if channels == 1 and (output.min() < -0.001 or output.max() > 1.001):
        raise ValueError("ViTMatte must return alpha, not logits")
    return output


def export_matte(path, checkpoint):
    import numpy as np
    import torch
    from transformers import VitMatteForImageMatting

    class Alpha(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.net = VitMatteForImageMatting.from_pretrained(checkpoint)

        def forward(self, pixel_values):
            return self.net(pixel_values=pixel_values).alphas

    model = Alpha().eval()
    # Fixed shapes avoid tracing a dynamic relative-position graph. The Rust
    # tiler supplies these same normalized RGB and trimap channels.
    x = torch.zeros((1, 4, 512, 512), dtype=torch.float32)
    x[:, :3] = torch.linspace(-1.0, 1.0, 512)
    x[:, 3, :, 212:300] = 128 / 255
    x[:, 3, :, 300:] = 1.0
    with torch.no_grad():
        reference = model(x).numpy()
        torch.onnx.export(
            model, (x,), str(path), input_names=["pixel_values"],
            output_names=["alphas"], opset_version=18, dynamo=False,
        )
    result = check_graph(path, x.numpy(), 1)
    np.testing.assert_allclose(result, reference, rtol=2e-3, atol=1e-3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=Path(os.environ.get(
        "LUMINARS_MODEL_DIR", ".luminars/models")))
    parser.add_argument("--parser-file", type=Path, help="Use a local yakhyo SegFormer-B2 graph")
    parser.add_argument("--matte-checkpoint", default=CHECKPOINT, help="HF model ID or local directory")
    args = parser.parse_args()
    import numpy as np

    args.dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.dir) as tmp:
        for name, channels in [(PARSER, 19), (MATTE, 1)]:
            dst = args.dir / name
            if dst.exists():
                # Never silently overwrite installed weights.
                sample = np.zeros((1, 3 if channels == 19 else 4, 512, 512), np.float32)
                check_graph(dst, sample, channels)
            else:
                candidate = Path(tmp) / name
                if name == PARSER:
                    if args.parser_file:
                        shutil.copyfile(args.parser_file, candidate)
                    else:
                        with urlopen(RELEASE + PARSER, timeout=120) as response, candidate.open("wb") as f:
                            shutil.copyfileobj(response, f)
                    check_graph(candidate, np.zeros((1, 3, 512, 512), np.float32), channels)
                else:
                    export_matte(candidate, args.matte_checkpoint)
                candidate.rename(dst)
            digest = hashlib.sha256()
            with dst.open("rb") as graph:
                for chunk in iter(lambda: graph.read(1024 * 1024), b""):
                    digest.update(chunk)
            print(digest.hexdigest(), dst)


if __name__ == "__main__":
    main()
