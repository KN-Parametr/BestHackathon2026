# YOLO11s hard-negative fine-tuning

The experiment starts from the binary YOLO11s checkpoint trained on EVdet. The
class order is `0 other_vehicle`, `1 emergency_vehicle`. Existing data, YOLO
checkpoints and the DL Streamer pipeline stay intact. Use the existing
`trainer` service with NVIDIA CUDA.

From the repository root:

```bash
docker compose run --rm -T -v "$PWD/data:/data:ro" --entrypoint python trainer \
  -m fine_tuning all --run fine_tuning/runs/road-v1
```

Replace `all` with `fetch`, `mine`, `prepare`, `train` or `evaluate` to run a
stage independently. Use the same run path. Completed mining results are reused
per video. An interrupted video is mined again. For interrupted training, run
`train` with `--resume` and the same run path. Resume starts at the last complete
epoch saved by Ultralytics. Pass `--config` with a copy of `config.yaml` and a fresh
run path to compare configurations. `max_new_fraction` optionally caps added
training images relative to the original training split (default 0.15).
Use `--sources` with a separate copy of the source manifest to mine other clips.

## Data and review

The source manifest assigns entire recordings to splits. It records authors,
licenses and source pages. Project copies were previously resized and transcoded
as described in their respective `data/*/SOURCES.txt` files. Downloaded originals
are cached in the run; previews and comparison videos are derived from those
sources. Retain attribution and the applicable license when sharing derivatives.

Mining inspects frames over time, ranks high-scoring emergency detections in
each frame, associates detections by IoU, and limits near-duplicate frames and
samples per track. The binary checkpoint proposes boxes. A COCO detector
corroborates vehicle localization. Both project classifiers vote on class.
A frame enters the automatic training pool only if at least one emergency
prediction is corrected to ordinary and all proposed vehicle boxes are covered
by detector agreement and classifier consensus. Unmatched detections and
disagreements go to `mined/<source>/review/`. Each case includes the full frame,
proposed boxes, all model scores and an annotated preview. Agreement is a
quality filter. Two detectors can still overlook the same vehicle.

Optional visual review uses a `review.json` in the run directory. Each entry
provides `source`, case `id`, its `fingerprint` from the saved metadata, and a
`labels` array matching proposal order (0, 1 or null for a verified non-object).
Check the entire original frame for visible vehicle coverage before approving.
Use only training recordings. The recorded pilot decisions are in
`pilot_review.json`; copy that file into the matching run as `review.json`
before `prepare` to reproduce those decisions. Review fingerprints prevent applying
the decisions to different frames.

Preparation validates YOLO labels and stages independent copies of the files.
It preserves the original EVdet splits and adds accepted examples to train only.
Exact image hashes protect all staged splits; perceptual hashes reduce similar
mined frames. Byte-identical recordings cannot cross splits.

## Evaluation

`report.json` compares the original and fine-tuned checkpoint on identical
EVdet splits. Precision, recall, F1, FP, FN and the confusion matrix use score
0.50 and IoU 0.50 by default. Rows represent ground truth; columns represent
predictions. Ordinary-vehicle FPR is the fraction of all annotated ordinary
vehicles matched to an emergency prediction. Ultralytics calculates AP over a
score sweep using candidate confidence 0.001. A split passes only when emergency
false positives drop and emergency recall drops by at most two percentage points.

The test recordings produce side-by-side videos, one event inventory per clip,
and a peak-confidence preview for each track that emitted at least one emergency
prediction. For false alarms per minute, review those previews alongside the
full comparison video and save `video_audit.json` as
`{clip_id: {model: {track_id: "ordinary" | "emergency" | "background" | "unknown"}}}`.
Rerun `evaluate` to compute the audited rates. If any events are ambiguous,
the report shows a range, with all ambiguous events counted as true at the
lower bound and false at the upper bound. Track fragmentation can count one
vehicle more than once.
Recall on EVdet is measured against labeled objects. The video inventory covers
emitted events, so it cannot estimate video recall.

See [the pilot report](PILOT.md) for the actual measurements and limitations.

## Variant with more ordinary vehicles

`more_ordinary.yaml` starts from the original balanced YOLO11s checkpoint
and targets twice as many ordinary-vehicle annotations as emergency-vehicle
annotations. It adds validated ordinary-only images from the existing EVdet
training pool. Exact matches against all original splits and near-duplicates
among added frames are skipped. Either the original or the pilot checkpoint
can veto a frame if it detects an emergency candidate. This reduces the risk
of reinforcing missing emergency labels. The EVdet validation and test
images are kept identical. Evaluation compares all three checkpoints.

```bash
docker compose run --rm -T -v "$PWD/data:/data:ro" --entrypoint bash trainer -ec '
  for stage in prepare train evaluate; do
    python -m fine_tuning "$stage" --config fine_tuning/more_ordinary.yaml \
      --run fine_tuning/runs/more-ordinary-screened
  done
'
```

In the local screened run, 395 additional training images brought the
counts to 4,062 ordinary and 2,031 emergency annotations. After 12 epochs,
test emergency false positives dropped from 540 to 273 at score 0.50.
Test emergency recall changed from 66.31% to 65.26%. Validation recall
dropped by 2.13 percentage points and exceeded the 2-point guard, so this
checkpoint is an experiment rather than a replacement for the deployed model.

## Compare the three checkpoints on video

From the repository root, run:

```bash
python3 src/scripts/compare_yolo_video.py
```

The script exports the three local binary checkpoints to FP16 OpenVINO and
runs the same five project clips in Intel DL Streamer. It uses fourteen profiles:
three raw YOLO models, the same three with class memory, two stronger emergency
label/box retention presets and two strobe verification windows (2 and 8 seconds)
for both the more-ordinary model and the fine-tuned pilot (profiles 07–14).
The retention presets keep the emergency label for up to 8 seconds of
conflicting class evidence. A missed box is held for 0.2 or 0.5 seconds.

Each profile under `outputs/mega-porownanie.*` includes five annotated videos
and five side-by-side comparisons. The baseline comparisons show the source
on the left. Other comparisons show raw balanced YOLO on the left. All
profiles use a YOLO confidence threshold of 0.50 by default. Strobe profiles
also apply their own verification rules and write per-frame JSONL plus
summary counts in `lights-summary.csv`. Those counts describe what the
pipeline emitted.

Use `--clips ambulance_clips/dunedin.mp4` for a one-clip check or
`--resume outputs/mega-porownanie.<suffix>` to continue a previous run.
