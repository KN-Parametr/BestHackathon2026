#!/usr/bin/env bash
# Pobiera i eksportuje lokalny model zastępczy YOLO11 (OpenVINO IR FP16)
# przy użyciu oficjalnego skryptu Intel DL Streamer wewnątrz kontenera.
#
# Użycie wewnątrz kontenera `dlstreamer`:
#   bash /app/scripts/download_placeholder_yolo.sh yolo11s
#   bash /app/scripts/download_placeholder_yolo.sh yolo11n

set -euo pipefail

MODEL_NAME="${1:-yolo11s}"
OUT_DIR="${MODELS_PATH:-/app/models/ov}/public/${MODEL_NAME}/FP16"

if [ -f "${OUT_DIR}/${MODEL_NAME}.xml" ] && [ -f "${OUT_DIR}/${MODEL_NAME}.bin" ]; then
  echo "[OK] Lokalny model już istnieje: ${OUT_DIR}/${MODEL_NAME}.xml"
  exit 0
fi

VENV_DIR="/tmp/dls_exporter_venv"
if [ ! -x "${VENV_DIR}/bin/python" ]; then
  python3 -m venv --system-site-packages "${VENV_DIR}"
  "${VENV_DIR}/bin/pip" install --no-cache-dir --default-timeout=180 --retries=5 \
    --extra-index-url https://download.pytorch.org/whl/cpu \
    torch==2.13.0 torchvision ultralytics==8.4.57 huggingface_hub
fi

mkdir -p "${OUT_DIR}"
"${VENV_DIR}/bin/python" \
  /opt/intel/dlstreamer/scripts/download_models/download_ultralytics_models.py \
  --model "${MODEL_NAME}" \
  --half \
  --outdir "${OUT_DIR}"

echo "[OK] Zapisano lokalny model OpenVINO IR w: ${OUT_DIR}"
ls -lh "${OUT_DIR}"
