# HackathonBest2026

## Download datasets

Run these commands from the repository root, next to `compose.yaml`.

1. Create a local file named `.env` with `cp -n .env.example .env`.
2. Open `.env` and paste your private Roboflow API key immediately after
   `ROBOFLOW_API_KEY=`. The repository ignores `.env`.
3. Run the downloader and choose **2** for the three Roboflow versions.

```bash
docker compose run --build --rm --env-from-file .env trainer python dataset/download_dataset.py
```

Choose **1** to download EVdet through Git LFS or **0** to exit. To download
both EVdet and the Roboflow datasets, run the menu twice. EVdet can be downloaded
without a key by omitting `--env-from-file .env`. Roboflow exports YOLOv8 labels
for Shikha v2, IDK v12, and Detection Cars v4.

Completed datasets are saved under `src/dataset/raw/` on the host. Rerunning the
script verifies the local files and skips intact downloads. Interrupted downloads
can be retried with the same command.

## Check and prepare datasets

Run these commands from the repository root:

```bash
docker compose run --build --rm trainer python dataset/check_dataset.py
docker compose run --rm trainer python dataset/prepare_dataset.py
docker compose run --rm trainer python -m pytest dataset/test_dataset.py
```

The checker writes `src/dataset/processed/dataset_report.json` and exits with
status 1 when it finds validation issues, cross-split duplicates, or no datasets.
Use `--report PATH` to save a new report alongside an existing one.

In the preparation menu, choose **1** for EVdet, **2** for all downloaded
datasets with explicit class mappings, or **0** to exit. The four-class dataset
is written to `src/dataset/processed/yolo/`. Use `--output PATH` for another
run when that directory already exists. Both scripts accept `--raw PATH` to
inspect a different source directory.

Duplicate detection uses exact decoded RGB pixels, including across sources.
When duplicates occur in different splits, preparation keeps test first, then
validation, then train. Existing split assignments and bounding-box coordinates
are preserved. Images with missing labels or unmapped classes (such as IDK's
`Siren_On`) are skipped. Explicitly empty label files are kept.

## Prepare and train the balanced variants

Prepare either variant after downloading EVdet and any desired Roboflow sources.

```bash
docker compose run --rm trainer python dataset/prepare_multiclass_dataset.py --seed 42
docker compose run --rm trainer python dataset/prepare_binary_dataset.py --seed 42
```

Multiclass uses IDs `0=other_vehicle`, `1=ambulance`, `2=police`, and
`3=fire_truck`. Binary maps all three emergency classes to
`1=emergency_vehicle`, with `0=other_vehicle`. The scripts report annotation
counts and select whole training images to maximize the balanced class counts.
The final counts may differ when several classes share one image.
Existing validation and test splits are kept
after deduplication. If a split is missing, its images are held out from train.
Exact pixel duplicates and Roboflow variants with the same original filename
within one source are reduced to one image, prioritizing test and validation.

Roboflow images without an explicit ordinary-vehicle box are excluded by
default. Detection Cars v4 labels only emergency vehicles, so its images require
`--allow-partial-labels` and are eligible for training only. This flag can
increase coverage of rare emergency classes, but ordinary vehicles in these
images may still be unlabeled. Even where an ordinary-vehicle box is present,
the source may have missed other vehicles. EVdet remains the primary source
for ordinary vehicles. Original files and existing outputs are preserved.
Use `--output PATH` to prepare a new revision.

After downloading the pretrained weights as below, run the corresponding YOLO
training command and choose a model:

```bash
docker compose run --rm trainer python training/train_yolo.py --data dataset/processed/multiclass/data.yaml --epochs 50
docker compose run --rm trainer python training/train_yolo.py --data dataset/processed/binary/data.yaml --epochs 50
```

Add `--smoke-test` and omit `--epochs 50` for a one-epoch check. The legacy
`dataset/processed/yolo/data.yaml` remains the default for existing workflows.

## Prepare CNN ROI datasets

Run from the repository root after preparing a four-class YOLO dataset:

```bash
docker compose run --rm trainer python dataset/prepare_cnn_dataset.py --seed 42 --min-size 16 --undersample
```

By default the script reads `dataset/processed/yolo/data.yaml`. To use the
alternative four-class dataset and generate only the binary crops, run:

```bash
docker compose run --rm trainer python dataset/prepare_cnn_dataset.py --data dataset/processed/multiclass/data.yaml --variant binary --undersample
```

Both variants use four-class source labels so the binary training set can
include ambulances, police vehicles and fire trucks. Outputs are
`src/dataset/processed/cnn_multiclass/` and `src/dataset/processed/cnn_binary/`.
Each contains `train/`, `val/`, and `test/` class folders, plus `stats.json`
and a `preview.png` contact sheet. Crops are saved as PNG at their original
pixel dimensions. `--margin` expands the crop by the given pixels on each side.

`--undersample` balances training crops only and distributes binary emergency
crops across the three subtypes as evenly as availability allows. Existing
split assignments are preserved. Identical images and cross-split duplicate
crops are resolved in test, validation, then train order. Use `--output PATH`
to generate a new dataset without replacing an existing one.

The ROI helpers in `src/detection/roi.py` convert normalized YOLO coordinates
and return NumPy views clipped to the image. Run their unit tests with:

```bash
docker compose run --rm trainer python -m pytest detection/test_roi.py
```

## Download models and fine-tune YOLO

From the repository root, use the trainer with access to an NVIDIA CUDA GPU:

```bash
docker compose run --build --rm trainer python scripts/download_models.py
docker compose run --rm trainer python training/train_yolo.py
```

The downloader verifies the SHA-256 of the official YOLO11n/s and YOLO26n/s
checkpoints and stores them in `src/models/pretrained/`. Training uses the
four-class `src/dataset/processed/yolo/data.yaml`. Menu option **5** trains
the four models sequentially with the same splits and settings.

Defaults are in `src/training/config.yaml`. Override them with flags such as
`--epochs 30 --batch 4 --device 0` or see `--help` for the full list.
For a short GPU smoke test, choose a model after running:

```bash
docker compose run --rm trainer python training/train_yolo.py --smoke-test
```

Smoke tests run one epoch with up to 32 images per split from train and
validation. Each run has its own directory under `src/models/trained/` with
Ultralytics checkpoints, plots, `args.yaml`, `results.csv`, and a
`training_summary.json` with elapsed time and final validation metrics.

Choose **6** to resume an interrupted run in its original directory. Select an
available `weights/last.pt` or pass its container path with `--checkpoint`.
Resume restores the optimizer state and saved training schedule. Supported
overrides are `--device`, `--batch`, `--imgsz`, `--workers`, `--patience`,
and `--plots` / `--no-plots`.

## Train and evaluate the YOLO + CNN cascade

Prepare `cnn_binary` using the ROI instructions above. From the repository
root, train the CNN on ROI crops:

```bash
docker compose run --rm trainer python training/train_cnn.py --epochs 15
```

To fine-tune ResNet-18 from torchvision's ImageNet weights on the same crops:

```bash
docker compose run --rm trainer python training/train_cnn.py --architecture resnet18 --epochs 15
```

ResNet-18 uses ImageNet normalization and saves to a separate
`cnn-binary-resnet18-*` run directory. The evaluator reads the architecture
from the checkpoint.

The script selects the checkpoint with the highest emergency-class F1 on CNN
validation. It prints the `best.pt` path and writes `history.json` in the same
run directory. For a short check, use `--epochs 1 --limit-per-class 32`.
The CNN uses aspect-preserving 128×128 input with padding by default.

The comparison below selects the newest CNN run. The YOLO path shown is the
existing binary YOLO11s experiment in this workspace.

```bash
CNN_RUN=$(ls -td src/models/trained/cnn-binary-* | head -n 1)
docker compose run --rm trainer python evaluation/evaluate_yolo_cnn.py \
  --yolo models/trained/yolo11s-q8rlrb9r/weights/best.pt \
  --cnn "${CNN_RUN#src/}/best.pt"
```

Evaluation uses the binary YOLO test split by default and checks it against the
source images used for CNN training and validation. YOLO proposes emergency
detections and the CNN only filters these same candidates. With the default
thresholds (`--yolo-conf 0.25 --cnn-conf 0.5 --iou 0.5`), the report compares
emergency precision, recall, F1, false positives and misses at that operating
point. Reports are saved under `src/results/yolo_cnn/`. Use `--limit 24` for
a quick execution check.

## Export and quantize models for OpenVINO

Rebuild the trainer to install Intel NNCF, then select an experiment by its
training run name. Option **a** processes all listed runs.

```bash
docker compose build trainer
docker compose run --rm trainer python optimization/export_openvino.py
docker compose run --rm trainer python optimization/quantize_model.py --calibration-images 500 --seed 42
```

For a host without NVIDIA container support, run the same scripts in the built
trainer image without requesting a GPU. For example:

```bash
docker run --rm -it -v "$PWD/src:/app" "$(docker compose config --images)" python optimization/quantize_model.py
```

Exports use the run's `weights/best.pt` and default to static NCHW
`[1, 3, 640, 640]`. Use `--imgsz` to change the square input size or
`--batch` to change FP32/FP16 batching. INT8 uses batch 1 and a seeded sample
of prepared EVdet training images. The sampled paths are saved in
`calibration.json`. Export and runtime verification run on CPU.

Each run has its own directory under
`src/models/openvino/<architecture>/<precision>/<run>/`, with OpenVINO XML
and BIN files, the Ultralytics metadata and model configuration, and labels
for DL Streamer. Use a DL Streamer release with support for the selected YOLO
architecture. Existing exports are skipped unless you pass `--overwrite`.

JSON reports are stored in `src/results/optimization/`. Model size is XML
plus BIN in decimal MB. Compression is the matching FP32 size divided by the
variant size. When the matching FP32 export is missing, a temporary FP32
baseline is measured from the same checkpoint and input shape.

## Compare three Intel DL Streamer video pipelines

Put an MP4 named `input.mp4` in `data/` and set `BUNDLE` to the unpacked
model bundle. Export the classifiers with U8 input and normalization in
the graph, as required by the DL Streamer image used for this test:

```bash
BUNDLE=/absolute/path/to/model-bundle
mkdir -p outputs
docker compose run --rm -T -v "$BUNDLE:/bundle:ro" -v "$PWD/outputs:/outputs" trainer \
  python evaluation/export_dlstreamer_classifiers.py \
  --cnn /bundle/weights/cnn.pt --resnet18 /bundle/weights/resnet18.pt \
  --yolo-ir /bundle/openvino/yolo11s --output /outputs/dls-models
```

Run all three variants on the same MP4:

```bash
MODELS="$PWD/outputs/dls-models"
docker run --rm --entrypoint bash -v "$PWD/src:/app:ro" -v "$MODELS:/models:ro" \
  -v "$PWD/data:/data:ro" -v "$PWD/outputs:/outputs" intel/dlstreamer:latest -c '
    if test -f /opt/intel/dlstreamer/scripts/setup_dls_env.sh; then
      source /opt/intel/dlstreamer/scripts/setup_dls_env.sh
    fi
    python3 /app/evaluation/compare_dlstreamer.py --input /data/input.mp4 --models /models --output /outputs
  '
```

The test processes the same video on CPU with YOLO alone, YOLO + VehicleCNN
and YOLO + ResNet-18. Each variant saves an annotated MP4, per-frame JSONL
metadata and a log. The summary counts emergency proposals, classifier
decisions and wall-clock time including decode and encode. YOLO-only uses
the detector's own labels. In the other variants the classifier assigns the
final class to every detected vehicle, including vehicles YOLO labeled as
ordinary. Red boxes mark emergency vehicles and green boxes mark ordinary
vehicles. Gray boxes have no classification result. The report counts
ordinary-to-emergency and emergency-to-ordinary changes separately.
JSONL preserves the original proposals and classifier decisions.
