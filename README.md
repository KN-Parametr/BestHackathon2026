# HackathonBest2026

## Run the demo

Prerequisites: Docker with Compose v2 on an x86-64 Intel host (CPU is enough;
iGPU/NPU optional). On Apple Silicon the backend runs under amd64 emulation,
which is only good for a functional check. Model weights are not in git.

1. **Models.** The configs expect OpenVINO IR at
   `src/models/openvino/yolo11s-binary-best/FP16/` with the files
   `yolo11s-binary-best.xml`, `yolo11s-binary-best.bin` and `labels.txt`
   (class `emergency_vehicle`). Copy them from the USB drive, or export from
   `src/models/pt/yolo11s-binary-best.pt`. The export script writes
   `<name>_fp16.xml/.bin` and `<name>_labels.txt` into `--out-dir`, so export
   and rename as below (run from the repository root; the trainer needs an
   NVIDIA GPU, otherwise run the script on any machine with `ultralytics` and
   `openvino` installed from inside `src/`):

   ```bash
   docker compose run --rm trainer python scripts/export_to_openvino.py \
     --weights models/pt/yolo11s-binary-best.pt \
     --out-dir models/openvino/yolo11s-binary-best/FP16 --imgsz 640
   cd src/models/openvino/yolo11s-binary-best/FP16
   mv yolo11s-binary-best_fp16.xml yolo11s-binary-best.xml
   mv yolo11s-binary-best_fp16.bin yolo11s-binary-best.bin
   mv yolo11s-binary-best_labels.txt labels.txt
   ```

   `./src` is mounted read-only into the backend at `/app`, so anything under
   `src/models/` is picked up without rebuilding. Weights are never baked into
   images.
2. **Configure (optional).** `cp -n .env.example .env` and adjust.
3. **Start.**

   ```bash
   docker compose up --build
   ```

   The frontend starts after the backend reports healthy (`GET /health`).
4. **Open** <http://localhost:8080>, upload an MP4 and press *Start analyzing*.
   Uploads live in the `uploads` volume, outputs in `./outputs`.

### iGPU / NPU

The default config (`/app/configs/stage_strobe.yaml`) runs on CPU. For Intel
iGPU or NPU:

1. In `compose.yaml`, uncomment the `devices:` (`/dev/dri`, and `/dev/accel`
   for the NPU) and `group_add:` (`render`, `video`) lines of the `backend`
   service. Only do this on a host where these device nodes exist
   (`ls /dev/dri /dev/accel`).
2. Set `PIPELINE_CONFIG=/app/configs/prod_intel.yaml` in `.env` (it selects
   `GPU` for YOLO; the classifier there is disabled and targets `NPU` when
   enabled).
3. `docker compose up --build`.

Device access was not tested in this repository without Intel hardware.

### Troubleshooting

- `docker compose logs backend` shows model errors; a missing `.xml`/`labels.txt`
  means step 1 was not completed.
- Backend stays unhealthy: the first start can take up to about a minute;
  to reach it directly publish port 8000 (commented `ports:` in `compose.yaml`).
- `no such file or directory: /dev/dri`: the device mapping is enabled on a
  host without that device. Comment it out.
- Permission denied on `/dev/dri`: use the numeric GIDs from
  `getent group render video` in `group_add`.
- Large uploads: nginx allows 2 GB; the backend limit is `MAX_UPLOAD_MB`.
- Other services: `trainer` (profile `train`) and `dlstreamer` (profile `dev`)
  are not started by `docker compose up`.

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

## YOLO class memory on video

The `yolo_polishing` module runs the binary YOLO detector in Intel DL Streamer.
It can save an annotated MP4 or show a local GStreamer window with `--display`.
Use a YOLO IR whose labels are `other_vehicle` and `emergency_vehicle`.

From the repository root, set `MODEL_DIR` to the directory containing the
detector's XML and BIN and run the same clip twice:

```bash
MODEL_DIR=/tmp/local-ai-stream-test.KNOJqH/dls-models/yolo11s
mkdir -p outputs
RUN=$(mktemp -d "$PWD/outputs/yolo-polishing.XXXXXX")
docker run --rm --entrypoint bash -e PYTHONPATH=/app:/opt/intel/dlstreamer/python \
  -v "$PWD/src:/app:ro" -v "$PWD/data:/data:ro" -v "$MODEL_DIR:/model:ro" \
  -v "$RUN:/outputs" -w /app intel/dlstreamer:latest -ec '
    if test -f /opt/intel/dlstreamer/scripts/setup_dls_env.sh; then
      source /opt/intel/dlstreamer/scripts/setup_dls_env.sh
    fi
    args=(--input /data/ambulance_clips/poznan.mp4 --model /model/yolo11s.xml
          --threshold 0.25 --display-threshold 0.50)
    python3 -m yolo_polishing.run_video "${args[@]}" --output /outputs/yolo.mp4
    python3 -m yolo_polishing.run_video "${args[@]}" --class-memory \
      --hold-box-seconds 0.20 --output /outputs/yolo-memory.mp4
  '
```

Open the films in `$RUN`. Replace the model path if the temporary export is
no longer available.

- `--threshold` controls which detections enter the pipeline.
  `--display-threshold` controls which boxes are drawn.
- `--class-memory-seconds` (1.0) determines when the current class is established.
  A competing class must persist for `--switch-seconds` (0.25) before then,
  and for `--locked-switch-seconds` (0.75) once established.
- `--switch-confidence` (0.80) and `--override-seconds` (0.20) let sustained
  high-confidence observations change the class faster when the regular rules apply.
- `--emergency-release-seconds` (3.0) requires uninterrupted ordinary
  detections for that duration before clearing an emergency label on the same
  track. High-confidence ordinary detections also wait the full duration.
  Set it to zero to use the regular switching rules in both directions.
- `--track-timeout` (0.50) keeps the class available through a short detection gap.
  Optional `--hold-box-seconds` draws the last known box during the gap and
  marks it as held. It defaults to zero.
- `--match-iou` (0.30) controls spatial association. A large displacement or
  occlusion can cause a vehicle to receive a new ID.

Percentages next to boxes are the latest YOLO detection scores. The class
shown with memory can differ from the latest raw class.
