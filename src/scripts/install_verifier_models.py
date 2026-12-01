"""Przygotowuje lokalne klasyfikatory ROI (ResNet-18 i VehicleCNN) w OpenVINO IR FP16 pod Intel DL Streamer.

Czyta modele z paczki kolegi (src/models/pt/local-ai-models*/openvino/), kompresuje wagi do FP16
w gitignorowanym katalogu src/models/openvino/ oraz zapisuje poprawione pliki model-proc.json
z wymaganym przez Intel DL Streamer `"precision": "U8"` dla wejścia obrazowego.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import openvino as ov


def _find_default_source(models_pt_dir: Path) -> Path:
    candidates = sorted(models_pt_dir.glob("local-ai-models*"))
    for cand in candidates:
        if (cand / "openvino" / "resnet18" / "model.xml").is_file():
            return cand / "openvino"
    raise FileNotFoundError(
        f"Nie znaleziono rozpakowanej paczki local-ai-models* z openvino/resnet18 w {models_pt_dir}"
    )


def _fix_model_proc(raw_proc: dict) -> dict:
    """Naprawia `precision` z FP32 na U8 (wymóg Intel DL Streamer dla format='image')."""
    fixed = json.loads(json.dumps(raw_proc))
    for item in fixed.get("input_preproc", []):
        if item.get("format") == "image":
            item["precision"] = "U8"
    return fixed


def install_verifier(
    src_xml: Path,
    src_proc: Path,
    dst_dir: Path,
    *,
    compress_fp16: bool = True,
) -> tuple[Path, Path]:
    if not src_xml.is_file():
        raise FileNotFoundError(f"Brak modelu źródłowego OpenVINO XML: {src_xml}")
    if not src_proc.is_file():
        raise FileNotFoundError(f"Brak pliku model-proc.json: {src_proc}")

    dst_dir.mkdir(parents=True, exist_ok=True)
    dst_xml = dst_dir / "model.xml"
    dst_proc = dst_dir / "model-proc.json"

    core = ov.Core()
    ov_model = core.read_model(str(src_xml))
    ov.save_model(ov_model, str(dst_xml), compress_to_fp16=compress_fp16)

    raw_proc = json.loads(src_proc.read_text(encoding="utf-8"))
    fixed_proc = _fix_model_proc(raw_proc)
    dst_proc.write_text(json.dumps(fixed_proc, indent=2) + "\n", encoding="utf-8")

    bin_mb = dst_xml.with_suffix(".bin").stat().st_size / (1024 * 1024)
    print(f"[OK] Zainstalowano: {dst_xml} ({bin_mb:.2f} MB) + {dst_proc} (precision=U8)")
    return dst_xml, dst_proc


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Instalacja lokalnych klasyfikatorów ROI (ResNet-18 / CNN) w OpenVINO FP16"
    )
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=None,
        help="Ścieżka do katalogu openvino/ z paczki kolegi (domyślnie auto-wykrywane w /app/models/pt/)",
    )
    parser.add_argument(
        "--out-root",
        type=Path,
        default=Path("/app/models/openvino"),
        help="Docelowy katalog główny lokalnych modeli OpenVINO IR",
    )
    args = parser.parse_args()

    src_root = args.source_dir or _find_default_source(Path("/app/models/pt"))
    print(f"[INFO] Źródło modeli kolegi: {src_root}")

    install_verifier(
        src_xml=src_root / "resnet18" / "model.xml",
        src_proc=src_root / "resnet18" / "model-proc.json",
        dst_dir=args.out_root / "resnet18-verifier" / "FP16",
        compress_fp16=True,
    )
    install_verifier(
        src_xml=src_root / "cnn" / "model.xml",
        src_proc=src_root / "cnn" / "model-proc.json",
        dst_dir=args.out_root / "cnn-verifier" / "FP16",
        compress_fp16=True,
    )


if __name__ == "__main__":
    main()
