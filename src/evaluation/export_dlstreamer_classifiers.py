"""Export the two ROI classifiers with the U8 input required by DL Streamer."""

import argparse
import json
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import openvino as ov
import torch

SRC = Path(__file__).resolve().parents[1]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from detection.cnn_verifier import CLASSES, CNNVerifier


class InputNormalization(torch.nn.Module):
    def __init__(self, verifier: CNNVerifier) -> None:
        super().__init__()
        self.classifier = verifier.model
        normalize = verifier.transform.architecture == "resnet18"
        mean = (0.485, 0.456, 0.406) if normalize else (0.0, 0.0, 0.0)
        std = (0.229, 0.224, 0.225) if normalize else (1.0, 1.0, 1.0)
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.classifier((image.float() / 255.0 - self.mean) / self.std)


def export(checkpoint: Path, folder: Path) -> None:
    verifier = CNNVerifier(checkpoint, torch.device("cpu"))
    wrapper = InputNormalization(verifier).eval()
    size = verifier.transform.size
    sample = torch.randint(0, 256, (1, 3, size, size), dtype=torch.uint8)
    with torch.inference_mode():
        expected = wrapper(sample).numpy()
    model = ov.convert_model(wrapper, example_input=sample, input=[sample.shape])
    model.input().get_tensor().set_names({"data"})
    folder.mkdir()
    xml = folder / "model.xml"
    ov.save_model(model, xml, compress_to_fp16=False)
    compiled = ov.Core().compile_model(xml, "CPU", {"INFERENCE_PRECISION_HINT": "f32"})
    np.testing.assert_allclose(compiled([sample.numpy()])[0], expected, atol=1e-4, rtol=1e-4)
    config = {
        "json_schema_version": "2.2.0",
        "input_preproc": [{
            "format": "image", "layer_name": "data", "precision": "U8",
            "params": {"color_space": "RGB", "resize": "aspect-ratio"},
        }],
        "output_postproc": [{"converter": "label", "method": "softmax", "labels": list(CLASSES)}],
    }
    (folder / "model-proc.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cnn", type=Path, required=True)
    parser.add_argument("--resnet18", type=Path, required=True)
    parser.add_argument("--yolo-ir", type=Path, required=True, help="Directory containing yolo11s.xml and yolo11s.bin")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.is_symlink():
        parser.error(f"Output already exists: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".dls-", dir=args.output.parent) as temp:
        models = Path(temp) / "models"
        models.mkdir()
        shutil.copytree(args.yolo_ir, models / "yolo11s")
        export(args.cnn, models / "cnn")
        export(args.resnet18, models / "resnet18")
        models.rename(args.output)
    print(f"DL Streamer models saved to {args.output}")


if __name__ == "__main__":
    main()
