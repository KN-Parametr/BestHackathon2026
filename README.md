# HackathonBest2026

## Download datasets

Run from the repository root to open the download menu in the training container.

```bash
docker compose run --build --rm -e ROBOFLOW_API_KEY trainer python dataset/download_dataset.py
```

Choose **1** for EVdet, **2** for all three datasets, or **0** to exit.
Export `ROBOFLOW_API_KEY` in your shell before downloading new Roboflow datasets.
EVdet is public and uses Git LFS. Roboflow versions are downloaded as YOLOv8
exports and kept as published, including any transformations applied upstream.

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
