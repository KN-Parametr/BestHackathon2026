# Backend

FastAPI service. A client uploads an MP4 over HTTP (`POST /videos`) and then analyses it over a WebSocket (`/ws/stream`),
which streams per-frame JSON plus an annotated JPEG. Starting from an absolute path is still supported. Two frame sources, selected by `PIPELINE`:

- `opencv` (default): plain OpenCV decoder (`app/pipeline/opencv_pipeline.py`), no detector. Works on any machine.
- `dlstreamer`: Intel DL Streamer pipeline (`app/pipeline/gst_pipeline.py`) with the teammates' YOLO detector from
  `src/detection` plus `gvatrack`, read through an `appsink`. **Implemented but never run**: it needs the Intel
  machine and the model files, and only the parts that do not need GStreamer are unit-tested.

The flashing-light stage is still a stub that never confirms, so `emergency_active` is always `false` and `vehicles`
is always empty, even with YOLO running. The WebSocket protocol, per-vehicle decision logic, annotation and metrics
are implemented and tested.

## Run
Locally with OpenCV only (needs Python with `pip install -r requirements.txt`):

    uvicorn app.main:app --port 8000

In Docker with DL Streamer (from the repo root; the base image is `intel/dlstreamer:${DLSTREAMER_TAG}`, default
`latest` like the teammates' setup, pin a tag after the first successful run):

    docker compose up --build backend
    curl localhost:8000/health

`./src` is mounted read-only at `/app` and `PYTHONPATH` includes it, so `detection.config` / `detection.builder` and the
YAML configs are reused, not copied. No video folder has to be mounted: uploads go to the named volume `evd-uploads`
(mounted at `/uploads`, `UPLOAD_DIR=/uploads`). Only for path mode, uncomment the optional bind mount in
`compose.yaml` and mount the folder at the same path the client sends in `start`. For iGPU / NPU uncomment the `devices:` lines of the `backend` service in
`compose.yaml` (the container runs as root so the device nodes are readable).

Tests: `pip install -r requirements-dev.txt && pytest` (or `docker compose run --rm backend pytest`).
They need neither GStreamer nor model files. The video tests write a tiny MP4 with the `mp4v` encoder and are skipped if
the local OpenCV build has no such encoder.

## Settings (environment variables)
| Variable | Default | Meaning |
|---|---|---|
| `PIPELINE` | `opencv` | `opencv` or `dlstreamer` (compose sets `dlstreamer`) |
| `DETECTOR_CONFIG` | `/app/configs/stage_a_trained.yaml` | teammates' detector YAML |
| `DEVICE` | from the YAML | overrides the device: `CPU`, `GPU`, `NPU`, `AUTO` |
| `DETECT_THRESHOLD` | from the YAML | overrides the YOLO threshold (0-1) |
| `SHOW_RAW_DETECTIONS` | `false` | debug overlay: also draw every YOLO detection (blue, with label and track id). The JSON still lists only confirmed vehicles |
| `UPLOAD_DIR` | `/tmp/evd-uploads` | where uploads are stored as `<video_id>.mp4`; created on startup (compose: `/uploads`, a named volume) |
| `UPLOAD_TTL_HOURS` | `6` | stored `.mp4` / `.mp4.part` files older than this are deleted on startup and before each upload |
| `MAX_UPLOAD_MB` | `2048` | upload size cap; larger bodies get 413 `too_large` and the partial file is deleted |
| `CORS_ORIGINS` | `*` | comma-separated allowed origins for the HTTP endpoints; `*` is acceptable only because the service is local-only |
| `CANDIDATE_CLASSES` | `["ambulance","police","fire_truck"]` | JSON list of YOLO labels forwarded to the flashing-light stage |

Pre-processing: `appsink` frames must be readable from Python, so when the YAML leaves `pre_process_backend` empty the
backend uses `opencv` (the teammates' builder would pick `va-surface-sharing` on GPU). Inference still runs on the chosen
device. Whether this works and how fast it is on the Intel GPU/NPU is **unverified**; set `pre_process_backend`
explicitly in a YAML to try something else.

Pipeline errors reaching the client: `dlstreamer_unavailable` (no `gi`/`gstgva`, missing element, or `detection`
package not importable), `model_not_found` (missing `.xml`/`.bin`/labels), `detector_config_invalid`, `unreadable`,
`pipeline_failed`.

## Placing the trained model (Intel machine)
The model files are git-ignored (`*.pt`, `*.bin`, `src/models/openvino/`), so copy them to every machine by hand.

1. Find the `.pt` on the pendrive and copy it to `src/models/pt/`, renamed to exactly `yolo11n-best.pt` (the YAML
   configs expect that name; create the folder if needed).
2. Export it inside the DL Streamer container:

       docker compose run --rm dlstreamer bash /app/scripts/download_placeholder_yolo.sh /app/models/pt/yolo11n-best.pt

3. Expected output: `src/models/openvino/yolo11n-best/FP16/yolo11n-best.xml`, `yolo11n-best.bin` and `labels.txt`.
4. Check `labels.txt`. If the classes differ from `ambulance`, `police`, `fire_truck`, `other_vehicle`, set
   `CANDIDATE_CLASSES` accordingly.

If the pendrive already holds an OpenVINO folder (`.xml`, `.bin`, `labels.txt`), copy it to
`src/models/openvino/yolo11n-best/FP16/` and skip steps 1-2. Check the model with the teammates' tool:
`docker compose run --rm dlstreamer python main.py --input /data/test.mp4 --dry-run`.

## Verified vs not verified
- Verified (unit tests on macOS, no GStreamer): pipeline selection, pipeline description string, region conversion,
  BGRx stride handling, `dlstreamer_unavailable` / `model_not_found` errors, raw-detection overlay, the rest of the backend.
- Not verified: the Docker image build, `docker compose up backend`, the `gstgva` calls (`regions()`, `rect()`,
  `object_id()`), the `gvatrack` property value (`tracking-type=short-term-imageless`), stride from the buffer size,
  frame pacing / drop reporting with the appsink, `opencv` pre-processing with GPU/NPU inference, which devices work,
  and any FPS number.

## Upload endpoints
- `POST /videos`: body is the raw file bytes (`Content-Type: video/mp4`, optional `X-Filename`; no multipart). Streamed to
  disk in chunks, never held in memory. The first bytes must contain an MP4 `ftyp` box at offset 4.
  `201 {"video_id":"<32 hex>","size_bytes":n}`. Errors, as top-level `{"code","message"}`: `empty_video` (400),
  `unsupported_format` (415), `too_large` (413). A rejected upload leaves no file behind.
- `DELETE /videos/{video_id}`: `204`, or `404` (`not_found`) for an unknown or malformed id.
- Flow: `POST /videos` -> take `video_id` -> WebSocket `start` with that id -> optionally `DELETE` when done. Files that
  are never deleted expire after `UPLOAD_TTL_HOURS`.
- Upload validation checks the container signature only; a corrupt MP4 is reported later by the pipeline (`unreadable` /
  `empty_video`) when the WebSocket `start` opens it.

## WebSocket `/ws/stream` (proposal, pending agreement with the frontend)
Client: `{"type":"start","video_id":"<32 hex>"}` or `{"type":"start","path":"/abs/clip.mp4"}` (exactly one, otherwise
`bad_message`; a malformed `video_id` is also `bad_message`; an unknown one is `file_not_found` followed by `status ended`),
and `{"type":"stop"}`. Outgoing messages are serialized, so a frame's JSON text is always immediately followed by its JPEG.
Server, per frame: text `{"type":"frame","frame_id","pts_ms","width","height","pipeline_fps","dropped_frames","result":{"emergency_active","vehicles":[{"confidence","box_2d"}]}}`
then one binary annotated JPEG. Also `{"type":"status","state":"started|ended|stopped"}` and
`{"type":"error","code","message"}` (always followed by `status ended`). The socket stays open after a video ends.
`pipeline_fps` counts frames that completed decode through WebSocket send (about 1 s window).
`dropped_frames` = frames skipped by the pipeline (inferred from timestamps) + frames dropped from the bounded send queue.
