#!/usr/bin/env bash
# Eksportuje lokalny plik .pt (np. od kolegi) lub bazowy model zastępczy YOLO11
# do lokalnego OpenVINO IR (FP16, statyczne [1,3,640,640]) wewnątrz kontenera dlstreamer.
#
# Przykłady wewnątrz kontenera `dlstreamer`:
#   bash /app/scripts/download_placeholder_yolo.sh /app/models/pt/yolo11n-best.pt
#   bash /app/scripts/download_placeholder_yolo.sh yolo11s

set -euo pipefail

MODEL_ARG="${1:-yolo11s}"
IMGSZ="${2:-640}"
BASE_OUT="${MODELS_PATH:-/app/models/openvino}"

VENV_DIR="/tmp/dls_exporter_venv"
if [ ! -x "${VENV_DIR}/bin/python" ]; then
  python3 -m venv --system-site-packages "${VENV_DIR}"
  "${VENV_DIR}/bin/pip" install --no-cache-dir --default-timeout=180 --retries=5 \
    --extra-index-url https://download.pytorch.org/whl/cpu \
    torch==2.13.0 torchvision ultralytics==8.4.57 huggingface_hub
fi

if [ -f "${MODEL_ARG}" ]; then
  STEM="$(basename "${MODEL_ARG}" .pt)"
  OUT_DIR="${BASE_OUT}/${STEM}/FP16"
  mkdir -p "${OUT_DIR}"
  "${VENV_DIR}/bin/python" - "${MODEL_ARG}" "${OUT_DIR}" "${IMGSZ}" << 'PY'
import shutil, sys
from pathlib import Path
import openvino as ov
from ultralytics import YOLO

pt_path = Path(sys.argv[1]).resolve()
out_dir = Path(sys.argv[2]).resolve()
imgsz = int(sys.argv[3])

model = YOLO(str(pt_path))
class_names = [str(model.names[i]) for i in sorted(model.names.keys())]
exported_dir = Path(model.export(format="openvino", imgsz=imgsz, dynamic=False, half=True, nms=False))
raw_xml = exported_dir / f"{pt_path.stem}.xml"

core = ov.Core()
ov_model = core.read_model(str(raw_xml))
if not ov_model.has_rt_info(["model_info", "model_type"]):
    ov_model.set_rt_info("yolo_v11", ["model_info", "model_type"])
ov_model.set_rt_info(" ".join(class_names), ["model_info", "labels"])

final_xml = out_dir / f"{pt_path.stem}.xml"
ov.save_model(ov_model, str(final_xml), compress_to_fp16=True)
(out_dir / "labels.txt").write_text("\n".join(class_names) + "\n", encoding="utf-8")
if (exported_dir / "metadata.yaml").is_file():
    shutil.copy2(exported_dir / "metadata.yaml", out_dir / "metadata.yaml")
shutil.rmtree(exported_dir, ignore_errors=True)
print(f"[OK] Wyeksportowano lokalny model: {final_xml} (klasy: {class_names})")
PY
  ls -lh "${OUT_DIR}"
  exit 0
fi

OUT_DIR="${BASE_OUT}/public/${MODEL_ARG}/FP16"
if [ -f "${OUT_DIR}/${MODEL_ARG}.xml" ] && [ -f "${OUT_DIR}/${MODEL_ARG}.bin" ]; then
  echo "[OK] Lokalny model już istnieje: ${OUT_DIR}/${MODEL_ARG}.xml"
  exit 0
fi

mkdir -p "${OUT_DIR}"
"${VENV_DIR}/bin/python" \
  /opt/intel/dlstreamer/scripts/download_models/download_ultralytics_models.py \
  --model "${MODEL_ARG}" \
  --half \
  --outdir "${OUT_DIR}"

echo "[OK] Zapisano lokalny model OpenVINO IR w: ${OUT_DIR}"
ls -lh "${OUT_DIR}"
