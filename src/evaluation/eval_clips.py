"""Evaluate the full pipeline on labelled dashcam clips: TTAL, false-positive rate, recall, FPS.

Run inside the DL Streamer image (needs GStreamer + models), e.g.:
    python -m evaluation.eval_clips --clips-dir /data/clips --labels evaluation/clips.yaml \
        --config configs/pipeline.yaml --flash-mode off --flash-mode gate

``clips.yaml`` is a flat mapping  ``<clip file name>: <first frame with visible flashing lights | null>``
(null = no flashing emergency vehicle in the clip: no vehicle, lights off, distracting lights ...):

    ambulance_flashing.mp4: 112
    ambulance_lights_off.mp4: null
    night_street_lights.mp4: null

Per clip it reports (per --flash-mode, so ``off`` vs ``gate`` can be compared on identical clips):
    ttal_ms      time from the first flash frame to the first emergency_active frame (positive clips)
    recall       share of frames from the first flash on that are emergency_active (positive clips)
    fp_rate      share of emergency_active frames in negative clips
    fps          mean whole-pipeline FPS reported by the pipeline (last value of each clip)
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import sys
import threading
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC_DIR))

from detection.api import iter_analysis  # noqa: E402
from detection.config import _load_yaml_file, load_pipeline_config  # noqa: E402


def evaluate_clip(path: Path, first_flash: int | None, config_path: Path, flash_mode: str) -> dict:
    cfg = load_pipeline_config(config_path)
    if flash_mode != cfg.flash.mode:
        # iter_analysis loads the config itself, so hand it a patched copy through a temp YAML override.
        import tempfile

        text = config_path.read_text(encoding="utf-8")
        text += f'\nflash:\n  mode: "{flash_mode}"\n' if "\nflash:" not in text else text.replace(
            f'mode: "{cfg.flash.mode}"', f'mode: "{flash_mode}"', 1)
        tmp = Path(tempfile.mkdtemp()) / "eval.yaml"
        tmp.write_text(text, encoding="utf-8")
        config_path = tmp

    frames = active = fp_frames = pos_frames = pos_active = 0
    first_active_ts = first_flash_ts = None
    fps = 0.0
    for out in iter_analysis(str(path), str(config_path), threading.Event()):
        frames += 1
        fps = out.pipeline_fps
        is_active = out.result["emergency_active"]
        active += is_active
        if first_flash is not None and out.frame_id == first_flash:
            first_flash_ts = out.timestamp_ms
        if first_flash is None:
            fp_frames += is_active
        elif out.frame_id >= first_flash:
            pos_frames += 1
            pos_active += is_active
            if is_active and first_active_ts is None:
                first_active_ts = out.timestamp_ms
    ttal = None
    if first_flash is not None and first_active_ts is not None and first_flash_ts is not None:
        ttal = round(first_active_ts - first_flash_ts, 1)
    return {
        "clip": path.name, "flash_mode": flash_mode, "frames": frames,
        "positive": first_flash is not None,
        "ttal_ms": ttal,
        "recall": round(pos_active / pos_frames, 3) if pos_frames else None,
        "fp_rate": round(fp_frames / frames, 4) if first_flash is None and frames else None,
        "fps": round(fps, 1),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clips-dir", type=Path, required=True)
    ap.add_argument("--labels", type=Path, default=SRC_DIR / "evaluation" / "clips.yaml")
    ap.add_argument("--config", type=Path, default=SRC_DIR / "configs" / "pipeline.yaml")
    ap.add_argument("--flash-mode", action="append", choices=("off", "gate"), help="repeatable; default: config value")
    ap.add_argument("--csv", type=Path, help="write the result table here")
    args = ap.parse_args()

    labels = _load_yaml_file(args.labels)
    modes = args.flash_mode or [load_pipeline_config(args.config).flash.mode]
    rows = []
    for name, first_flash in labels.items():
        clip = args.clips_dir / name
        if not clip.is_file():
            print(f"SKIP {name}: not found in {args.clips_dir}", file=sys.stderr)
            continue
        for mode in modes:
            row = evaluate_clip(clip, None if first_flash in (None, "null") else int(first_flash), args.config, mode)
            rows.append(row)
            print(row, flush=True)
    if args.csv and rows:
        with args.csv.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    return 0 if rows else 1


if __name__ == "__main__":
    raise SystemExit(main())
