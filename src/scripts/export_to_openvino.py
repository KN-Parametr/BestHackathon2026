"""Lokalny eksport modelu YOLO11 (.pt) do OpenVINO IR gotowego pod Intel DL Streamer.

Przykład użycia (po otrzymaniu wag od kolegi):
  python src/scripts/export_to_openvino.py \
      --weights src/models/pt/vehicles.pt \
      --out-dir src/models/ov \
      --imgsz 640
"""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil


def export_yolo11_for_dlstreamer(
    weights_path: Path,
    output_dir: Path,
    imgsz: int = 640,
    fp16: bool = True,
    int8: bool = False,
    calib_data: Path | None = None,
    canonical_names: bool = False,
) -> tuple[Path, Path]:
    import openvino as ov
    from ultralytics import YOLO

    weights_resolved = weights_path.expanduser().resolve()
    if not weights_resolved.is_file():
        raise FileNotFoundError(f"Nie znaleziono lokalnych wag .pt: {weights_resolved}")

    output_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(weights_resolved))
    class_names = [str(model.names[i]) for i in sorted(model.names.keys())]

    # canonical_names: <stem>.xml/.bin + labels.txt (układ oczekiwany przez src/configs/*.yaml)
    labels_name = "labels.txt" if canonical_names else f"{weights_resolved.stem}_labels.txt"
    labels_path = output_dir / labels_name
    labels_path.write_text("\n".join(class_names) + "\n", encoding="utf-8")

    export_kwargs: dict = {
        "format": "openvino",
        "imgsz": imgsz,
        "dynamic": False,
        "nms": False,
    }
    if int8:
        if calib_data is None:
            raise ValueError("Kwantyzacja INT8 wymaga podania --data <sciezka_do_dataset.yaml>.")
        export_kwargs["int8"] = True
        export_kwargs["data"] = str(calib_data.expanduser().resolve())
    elif fp16:
        export_kwargs["half"] = True

    exported_dir = Path(model.export(**export_kwargs))
    raw_xml = exported_dir / f"{weights_resolved.stem}.xml"

    # Wstrzyknięcie rt_info wymaganego przez wtyczkę gvadetect w Intel DL Streamerze
    core = ov.Core()
    ov_model = core.read_model(str(raw_xml))
    if not ov_model.has_rt_info(["model_info", "model_type"]):
        ov_model.set_rt_info("yolo_v11", ["model_info", "model_type"])
    ov_model.set_rt_info(" ".join(class_names), ["model_info", "labels"])

    if int8:
        precision_tag = "int8"
        compress_fp16 = False
    elif fp16:
        precision_tag = "fp16"
        compress_fp16 = True
    else:
        precision_tag = "fp32"
        compress_fp16 = False

    xml_name = (
        f"{weights_resolved.stem}.xml"
        if canonical_names
        else f"{weights_resolved.stem}_{precision_tag}.xml"
    )
    final_xml = output_dir / xml_name
    ov.save_model(ov_model, str(final_xml), compress_to_fp16=compress_fp16)

    if exported_dir.exists() and exported_dir.resolve() != output_dir.resolve():
        shutil.rmtree(exported_dir)

    print(f"[OK] Lokalny model OpenVINO IR : {final_xml}")
    print(f"[OK] Towarzyszący plik wag     : {final_xml.with_suffix('.bin')}")
    print(f"[OK] Plik etykiet klas         : {labels_path} -> {class_names}")
    return final_xml, labels_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Eksport lokalnego modelu YOLO11 (.pt) do OpenVINO IR pod Intel DL Streamer"
    )
    parser.add_argument("--weights", type=Path, required=True, help="Ścieżka do pliku .pt")
    parser.add_argument(
        "--out-dir", type=Path, default=Path("src/models/ov"), help="Katalog wyjściowy OpenVINO IR"
    )
    parser.add_argument("--imgsz", type=int, default=640, help="Rozdzielczość wejściowa (np. 640, 256)")
    parser.add_argument("--fp32", action="store_true", help="Zapisz w FP32 zamiast domyślnego FP16")
    parser.add_argument("--int8", action="store_true", help="Włącz kwantyzację INT8 (NNCF)")
    parser.add_argument("--data", type=Path, default=None, help="Plik dataset.yaml do kalibracji INT8")
    parser.add_argument(
        "--canonical-names",
        action="store_true",
        help="Zapisz <stem>.xml/.bin i labels.txt (nazwy z src/configs/*.yaml)",
    )
    args = parser.parse_args()

    export_yolo11_for_dlstreamer(
        weights_path=args.weights,
        output_dir=args.out_dir,
        imgsz=args.imgsz,
        fp16=not args.fp32,
        int8=args.int8,
        calib_data=args.data,
        canonical_names=args.canonical_names,
    )


if __name__ == "__main__":
    main()
