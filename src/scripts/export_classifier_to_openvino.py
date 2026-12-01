"""Export the light-signal classifier checkpoint (training/train_cnn.py output) to OpenVINO IR.

IR contract (used by both classifier modes in detection/api.py):
  input  : f32, NCHW 1x3x<image_size>x<image_size>, RGB, pixel values 0..255
           (ImageNet mean/std normalisation is embedded in the IR for resnet18 so that
           gvaclassify and the Python/OpenVINO path feed the same thing)
  output : f32 1x2 probabilities (softmax baked in), order = ("emergency", "other_vehicle")

Example (inside the trainer image, repo root mounted at /app):
  python scripts/export_classifier_to_openvino.py \
      --weights models/trained/cnn-binary-resnet18/best.pt \
      --out-dir models/openvino/cnn-binary-resnet18/FP16 --name cnn-binary-resnet18
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def export_classifier(weights: Path, out_dir: Path, name: str, fp16: bool = True) -> Path:
    import numpy as np
    import openvino as ov
    import torch
    from torch import nn

    from detection.cnn_verifier import CLASSES, build_classifier

    weights = weights.expanduser().resolve()
    if not weights.is_file():
        raise FileNotFoundError(f"Classifier checkpoint not found: {weights}")
    state = torch.load(weights, map_location="cpu", weights_only=True)
    if tuple(state["classes"]) != CLASSES:
        raise ValueError(f"Unexpected classes {state['classes']}, expected {CLASSES}")
    arch = state.get("architecture", "vehicle_cnn")
    size = int(state["image_size"])

    net = build_classifier(arch)
    net.load_state_dict(state["model"])
    net.eval()
    normalise = arch == "resnet18"

    class Wrapper(nn.Module):
        """raw 0..255 RGB -> (x/255 - mean)/std -> net -> softmax."""

        def __init__(self) -> None:
            super().__init__()
            self.net = net
            mean = torch.tensor(IMAGENET_MEAN if normalise else (0.0,) * 3).view(1, 3, 1, 1)
            std = torch.tensor(IMAGENET_STD if normalise else (1.0,) * 3).view(1, 3, 1, 1)
            self.register_buffer("mean", mean)
            self.register_buffer("std", std)

        def forward(self, x):
            return self.net(((x / 255.0) - self.mean) / self.std).softmax(dim=1)

    wrapper = Wrapper().eval()
    example = torch.randint(0, 256, (1, 3, size, size)).float()
    ov_model = ov.convert_model(wrapper, example_input=example, input=[1, 3, size, size])

    ov_model.inputs[0].get_tensor().set_names({"input"})
    ov_model.outputs[0].get_tensor().set_names({"output"})

    out_dir.mkdir(parents=True, exist_ok=True)
    xml = out_dir / f"{name}.xml"
    ov_model.set_rt_info("label", ["model_info", "model_type"])
    ov_model.set_rt_info(" ".join(CLASSES), ["model_info", "labels"])
    ov.save_model(ov_model, str(xml), compress_to_fp16=fp16)

    (out_dir / "labels.txt").write_text("\n".join(CLASSES) + "\n", encoding="utf-8")
    # gvaclassify model-proc: raw RGB, aspect-ratio resize (normalisation is inside the IR).
    (out_dir / f"{name}.json").write_text(json.dumps({
        "json_schema_version": "2.0.0",
        "input_preproc": [{"layer_name": "input", "format": "image", "params": {"resize": "aspect-ratio", "color_space": "RGB"}}],
        "output_postproc": [{"layer_name": "output", "converter": "label", "method": "max", "labels": list(CLASSES)}],
    }, indent=2) + "\n", encoding="utf-8")

    # Parity check against PyTorch on random raw pixels.
    compiled = ov.Core().compile_model(str(xml), "CPU")
    sample = np.random.RandomState(0).randint(0, 256, (4, 3, size, size)).astype(np.float32)
    ref = wrapper(torch.from_numpy(sample)).detach().numpy()
    got = np.concatenate([compiled(sample[i:i + 1])[0] for i in range(4)])
    diff = float(np.abs(ref - got).max())
    print(f"[OK] {xml}  arch={arch} size={size} classes={CLASSES} max|torch-IR|={diff:.2e} (fp16={fp16})")
    if diff > 5e-2:
        raise RuntimeError(f"IR output differs from PyTorch by {diff}")
    return xml


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--name", default="cnn-binary-resnet18")
    p.add_argument("--fp32", action="store_true")
    a = p.parse_args()
    export_classifier(a.weights, a.out_dir, a.name, fp16=not a.fp32)


if __name__ == "__main__":
    main()
