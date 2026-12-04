# Emergency Vehicle Detection

**BEST Hackathon 2026 · Intel Edge AI Challenge**

This prototype, built during the BEST hackathon, identifies emergency vehicles in road footage and analyzes visible flashing lights. Upload an MP4 to the web app to watch the original video alongside the annotated stream.

[Demo](#demo) · [Quick start](#quick-start) · [Technology](#technology) · [Datasets](#datasets) · [Training](#training)

## Demo

[![Edinburgh detection showing the ambulance box and the lightbar region](docs/media/edinburgh-detection.jpg)](docs/media/edinburgh-demo.mp4)

**Edinburgh, Scotland.** The red box marks the ambulance. The cyan box highlights the lightbar region used to analyze flashes.

[Watch or download the annotated Edinburgh demo (MP4, 11 seconds)](docs/media/edinburgh-demo.mp4)

![Poznań detection showing an ambulance in red and an ordinary vehicle in green](docs/media/poznan-detection.jpg)

**Poznań, Poland.** A separate YOLO experiment shows how the class-memory overlay distinguishes the ambulance from another vehicle in the scene.

The demo video and stills are adaptations of Kevin.B’s footage. Changes include resizing, adding detection overlays, removing audio from the Edinburgh clip, and extracting stills. The media in `docs/media/` are distributed under CC BY-SA 4.0. [Edinburgh source](https://commons.wikimedia.org/wiki/File:Ambulance_responding_sirens_in_Edinburgh_(2019).webm) · [Poznań source](https://commons.wikimedia.org/wiki/File:Ambulance_responding_sirens,_in_Poznan_(2019).webm) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)

## Quick start

Run commands from the repository root. The full demo requires Docker with Compose v2 and an x86-64 host. The default pipeline runs on CPU. Apple Silicon uses amd64 emulation for the backend and is suitable for a functional check.

1. **Install the model.** Copy the team’s OpenVINO FP16 model artifacts into the directory below. Model weights are provided separately from Git.

   ```text
   src/models/openvino/yolo11s-binary-best/FP16/
   ├── yolo11s-binary-best.xml
   ├── yolo11s-binary-best.bin
   └── labels.txt
   ```

   If you have the team’s `yolo11s-binary-best.pt` checkpoint, put it in `src/models/pt/` and export it with the trainer. The Compose trainer requests an NVIDIA GPU. For a local CPU export, install Ultralytics and OpenVINO, enter `src/`, and run the same Python command directly.

   ```bash
   docker compose run --build --rm trainer python scripts/export_to_openvino.py \
     --weights models/pt/yolo11s-binary-best.pt \
     --out-dir models/openvino/yolo11s-binary-best/FP16 --imgsz 640 --canonical-names
   ```

2. **Start the app.**

   ```bash
   docker compose up --build
   ```

3. **Analyze a video.** Open <http://localhost:8080>, upload a source MP4, and press **Start analyzing**. The app streams the processed frames and detection metadata as the video is analyzed.

For an interface and upload check without model weights, use `PIPELINE_ADAPTER=passthrough docker compose up --build`. Passthrough streams the source frames without detections.

### Intel iGPU

To run YOLO on an Intel iGPU:

1. In `compose.yaml`, enable the `/dev/dri` device mapping and the
   `render` and `video` groups for the backend.
2. Set `PIPELINE_CONFIG=/app/configs/prod_intel.yaml` in `.env`. This profile
   runs YOLO on the iGPU and leaves the optional CNN verifier disabled. If you
   enable the verifier on the NPU, also map `/dev/accel`.
3. `docker compose up --build`.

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

## Technology

| Layer | Technologies | Responsibilities |
| --- | --- | --- |
| Web app | React, TypeScript, Vite, Tailwind CSS | MP4 upload, side-by-side video, detection overlay |
| API | Python, FastAPI, WebSockets, nginx | Upload storage, analysis sessions, JPEG frames and JSON events |
| Video inference | GStreamer, Intel DL Streamer, OpenVINO, YOLO11s | Decode video, classify vehicles, track objects and run CPU inference by default |
| Temporal analysis | Class memory, light intensity analysis | Stabilize track labels and look for periodic flashes in the vehicle’s roof region |
| Training and optimization | Ultralytics, PyTorch, torchvision, OpenVINO, NNCF | Train YOLO and optional CNN verifiers, export FP16 and calibrate INT8 |

The default [pipeline configuration](src/configs/stage_strobe.yaml) uses the binary classes `other_vehicle` and `emergency_vehicle`. The strobe stage analyzes blue and red light changes on candidate vehicles. The optional CNN cascade can filter YOLO candidates using cropped vehicle regions. The [backend reference](backend/README.md) documents the API and streaming contract.

## Datasets

| Dataset | Version | Role |
| --- | --- | --- |
| [EVdet](https://github.com/PeterLoukas/Autonomous-Vehicle-Detection) | Git LFS | Primary source, including ordinary vehicles |
| Shikha Emergency Vehicle | Roboflow v2 | Additional labeled examples for vehicle detection |
| IDK Emergency Vehicles | Roboflow v12 | Additional examples with explicit class mapping during preparation |
| Detection Cars | Roboflow v4 | Ambulance, police and fire truck annotations; opt-in for balanced training |

### Download datasets

Run these commands from the repository root, next to `compose.yaml`. The
Compose examples use the trainer with NVIDIA GPU access.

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

For download only on a host without CUDA, install Git LFS and `tqdm` in a
local Python environment, then run `python3 src/dataset/download_dataset.py`.
For Roboflow, provide `ROBOFLOW_API_KEY` in that process's environment.

### Check and prepare datasets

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

## Training

### Prepare and train the balanced variants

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

After [downloading the pretrained weights](#download-models-and-fine-tune-yolo), run the corresponding YOLO
training command and choose a model:

```bash
docker compose run --rm trainer python training/train_yolo.py --data dataset/processed/multiclass/data.yaml --epochs 50
docker compose run --rm trainer python training/train_yolo.py --data dataset/processed/binary/data.yaml --epochs 50
```

Add `--smoke-test` and omit `--epochs 50` for a one-epoch check. The legacy
`dataset/processed/yolo/data.yaml` remains the default for existing workflows.

### Prepare CNN ROI datasets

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

### Download models and fine-tune YOLO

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

### Train and evaluate the YOLO + CNN cascade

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

The comparison below selects the newest CNN run. Replace
`<binary-yolo-run>` with your binary YOLO training run directory name.

```bash
CNN_RUN=$(ls -td src/models/trained/cnn-binary-* | head -n 1)
docker compose run --rm trainer python evaluation/evaluate_yolo_cnn.py \
  --yolo "models/trained/<binary-yolo-run>/weights/best.pt" \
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
docker build -t besthackathon-trainer ./src
docker run --rm -it -v "$PWD/src:/app" besthackathon-trainer python optimization/quantize_model.py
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
Use a YOLO IR whose labels are `other_vehicle` and `emergency_vehicle`. Save an unannotated [Poznań source clip](https://commons.wikimedia.org/wiki/File:Ambulance_responding_sirens,_in_Poznan_(2019).webm) as `data/ambulance_clips/poznan.mp4` after converting it to MP4, or substitute your own input.

From the repository root, set `MODEL_DIR` to the directory containing the
detector's XML and BIN and run the same clip twice:

```bash
MODEL_DIR="$PWD/src/models/openvino/yolo11s-binary-best/FP16"
mkdir -p outputs
RUN=$(mktemp -d "$PWD/outputs/yolo-polishing.XXXXXX")
docker run --rm --entrypoint bash -e PYTHONPATH=/app:/opt/intel/dlstreamer/python \
  -v "$PWD/src:/app:ro" -v "$PWD/data:/data:ro" -v "$MODEL_DIR:/model:ro" \
  -v "$RUN:/outputs" -w /app intel/dlstreamer:latest -ec '
    if test -f /opt/intel/dlstreamer/scripts/setup_dls_env.sh; then
      source /opt/intel/dlstreamer/scripts/setup_dls_env.sh
    fi
    args=(--input /data/ambulance_clips/poznan.mp4 --model /model/yolo11s-binary-best.xml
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
