#!/usr/bin/env bash
# Intel iGPU + NPU launcher dla BestHackathon2026 (Docker Compose).
# Automatycznie wykrywa /dev/dri (iGPU), /dev/accel (NPU) oraz numeryczne GID-y
# na hoście Linux, aby kontener (uid 1000) miał bezproblemowy dostęp do sprzętu.
#
# Użycie:
#   ./scripts/run_intel.sh check                      # weryfikuje iGPU/NPU + OpenVINO + kompilację YOLO11s
#   ./scripts/run_intel.sh up                         # startuje cały stack (frontend + backend na iGPU)
#   PIPELINE_DEVICE=NPU ./scripts/run_intel.sh up     # startuje z YOLO11s na Intel NPU
#   PIPELINE_DEVICE=AUTO ./scripts/run_intel.sh up    # OpenVINO AUTO (NPU/GPU/CPU)
#   PIPELINE_DEVICE=MULTI:GPU,NPU ./scripts/run_intel.sh up
#   ./scripts/run_intel.sh benchmark <plik.mp4>       # porównuje FPS na GPU, NPU i CPU
#   ./scripts/run_intel.sh down                       # zatrzymuje kontenery
#   ./scripts/run_intel.sh logs                       # podgląd logów backendu

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

COMPOSE_FILES=(-f compose.yaml)

if [[ -d /dev/dri ]]; then
    COMPOSE_FILES+=(-f compose.intel.yaml)

    # Pobierz dokładne numeryczne GID-y urządzeń hosta (niezależnie od /etc/group wewnątrz kontenera!)
    RENDER_DEV="$(ls /dev/dri/renderD* 2>/dev/null | head -n 1 || true)"
    CARD_DEV="$(ls /dev/dri/card* 2>/dev/null | head -n 1 || true)"

    if [[ -n "$RENDER_DEV" ]]; then
        export RENDER_GID="$(stat -c '%g' "$RENDER_DEV")"
    else
        export RENDER_GID="$(getent group render 2>/dev/null | cut -d: -f3 || echo 109)"
    fi
    if [[ -n "$CARD_DEV" ]]; then
        export VIDEO_GID="$(stat -c '%g' "$CARD_DEV")"
    else
        export VIDEO_GID="$(getent group video 2>/dev/null | cut -d: -f3 || echo 44)"
    fi
    echo "[Intel] Wykryto /dev/dri (RENDER_GID=${RENDER_GID}, VIDEO_GID=${VIDEO_GID})"
else
    echo "[Intel] UWAGA: brak /dev/dri na hoście — uruchomienie w trybie CPU."
fi

if [[ -d /dev/accel ]]; then
    COMPOSE_FILES+=(-f compose.intel-npu.yaml)
    ACCEL_DEV="$(ls /dev/accel/accel* 2>/dev/null | head -n 1 || true)"
    if [[ -n "$ACCEL_DEV" ]]; then
        export ACCEL_GID="$(stat -c '%g' "$ACCEL_DEV")"
    else
        export ACCEL_GID="${RENDER_GID:-109}"
    fi
    echo "[Intel] Wykryto /dev/accel (Intel NPU, ACCEL_GID=${ACCEL_GID})"
else
    echo "[Intel] Brak /dev/accel (NPU niedostępne na tym hoście — pomijam compose.intel-npu.yaml)."
fi

CMD="${1:-up}"
shift || true

case "$CMD" in
    check)
        echo "[Intel] Uruchamiam diagnostykę OpenVINO + DL Streamer w kontenerze..."
        docker compose "${COMPOSE_FILES[@]}" --profile dev run --rm dlstreamer \
            python3 /app/scripts/check_intel_devices.py
        ;;
    up)
        echo "[Intel] Startuję stack (PIPELINE_CONFIG=${PIPELINE_CONFIG:-/app/configs/prod_intel.yaml}, PIPELINE_DEVICE=${PIPELINE_DEVICE:-GPU})..."
        docker compose "${COMPOSE_FILES[@]}" up -d --build "$@"
        echo "[Intel] Gotowe! Frontend: http://localhost:${FRONTEND_PORT:-8080}"
        echo "[Intel] Logi backendu: ./scripts/run_intel.sh logs"
        ;;
    down)
        docker compose "${COMPOSE_FILES[@]}" down "$@"
        ;;
    logs)
        docker compose "${COMPOSE_FILES[@]}" logs -f backend "$@"
        ;;
    shell)
        docker compose "${COMPOSE_FILES[@]}" --profile dev run --rm dlstreamer bash
        ;;
    benchmark)
        VIDEO_ARG="${1:-}"
        if [[ -z "$VIDEO_ARG" ]]; then
            echo "Użycie: ./scripts/run_intel.sh benchmark /data/sample_videos/policja1.mp4" >&2
            exit 1
        fi
        # Jeśli podano ścieżkę hosta ./data/..., zmapuj automatycznie na /data/...
        if [[ "$VIDEO_ARG" == data/* ]]; then
            VIDEO_ARG="/${VIDEO_ARG}"
        elif [[ "$VIDEO_ARG" == ./data/* ]]; then
            VIDEO_ARG="/${VIDEO_ARG#./}"
        fi
        docker compose "${COMPOSE_FILES[@]}" --profile dev run --rm dlstreamer bash -c "
            set -e
            DEVS=\$(python3 -c 'import openvino as ov; print(\" \".join(d for d in (\"GPU\", \"NPU\", \"CPU\") if d in ov.Core().available_devices))')
            echo \"[Benchmark] Testowane urządzenia: \$DEVS na pliku: $VIDEO_ARG\"
            for dev in \$DEVS; do
                echo \"=== DEVICE=\$dev ===\"
                python3 /app/main.py \
                    --config /app/configs/prod_intel.yaml \
                    --device \"\$dev\" \
                    --input \"$VIDEO_ARG\" \
                    --benchmark | grep -E 'FpsCounter\(overall|Całkowity czas' || true
            done
        "
        ;;
    *)
        echo "Nieznana komenda: $CMD" >&2
        echo "Dostępne: check | up | down | logs | shell | benchmark <video.mp4>" >&2
        exit 1
        ;;
esac
