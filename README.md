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
