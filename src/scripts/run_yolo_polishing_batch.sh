#!/usr/bin/env bash
# Run the two YOLO variants on each MP4 and save side-by-side comparisons.
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
if (( $# > 2 )); then
    echo "Usage: EMERGENCY_RELEASE_SECONDS=3 bash src/scripts/run_yolo_polishing_batch.sh [model.xml] [clip-directory]" >&2
    exit 2
fi
model=${1:-/tmp/local-ai-stream-test.KNOJqH/dls-models/yolo11s/yolo11s.xml}
clips=${2:-"$root/data/ambulance_clips"}
release_seconds=${EMERGENCY_RELEASE_SECONDS:-3}
if [[ ! $release_seconds =~ ^([0-9]+([.][0-9]+)?|[.][0-9]+)$ ]]; then
    echo "EMERGENCY_RELEASE_SECONDS must be a nonnegative number." >&2
    exit 2
fi
if [[ $model != *.xml || ! -s $model || ! -s ${model%.xml}.bin ]]; then
    echo "Provide a local OpenVINO XML file with a matching BIN: $model" >&2
    exit 2
fi
shopt -s nullglob
videos=("$clips"/*.mp4)
if (( ${#videos[@]} == 0 )); then
    echo "No MP4 files found in $clips" >&2
    exit 2
fi
model_dir=$(cd -- "$(dirname -- "$model")" && pwd)
clips=$(cd -- "$clips" && pwd)
mkdir -p "$root/outputs"
run=$(mktemp -d "$root/outputs/yolo-polishing-all.XXXXXX")
printf 'Output directory: %s\n' "$run"

docker run --rm --entrypoint bash -e PYTHONPATH=/app:/opt/intel/dlstreamer/python \
    -v "$root/src:/app:ro" -v "$clips:/clips:ro" -v "$model_dir:/model:ro" \
    -v "$run:/outputs" -w /app intel/dlstreamer:latest -ec '
    if test -f /opt/intel/dlstreamer/scripts/setup_dls_env.sh; then
        source /opt/intel/dlstreamer/scripts/setup_dls_env.sh
    fi
    status=0
    for clip in /clips/*.mp4; do
        name=$(basename "$clip" .mp4)
        dir="/outputs/$name"
        mkdir -p "$dir"
        echo "Processing $name"
        args=(--input "$clip" --model "/model/$1" --threshold 0.25 --display-threshold 0.50)
        if python3 -m yolo_polishing.run_video "${args[@]}" --output "$dir/yolo.mp4" > "$dir/yolo.log" 2>&1 &&
           python3 -m yolo_polishing.run_video "${args[@]}" --class-memory --hold-box-seconds 0.20 \
               --emergency-release-seconds "$2" \
               --output "$dir/yolo-memory.mp4" > "$dir/yolo-memory.log" 2>&1 &&
           ffmpeg -v error -n -i "$dir/yolo.mp4" -i "$dir/yolo-memory.mp4" \
               -filter_complex "[0:v][1:v]hstack=inputs=2[v]" -map "[v]" -an \
               -c:v libx264 -preset fast -crf 20 -pix_fmt yuv420p -movflags +faststart \
               "$dir/porownanie.mp4" > "$dir/porownanie.log" 2>&1; then
            echo "Completed $name"
        else
            echo "Failed $name. Check the logs in its output directory." >&2
            status=1
        fi
    done
    exit "$status"
' bash "$(basename -- "$model")" "$release_seconds"
