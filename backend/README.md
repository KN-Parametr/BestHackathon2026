# Backend (FastAPI)

Serves the Electron/React frontend (which calls `/api/*`; the proxy strips `/api`, so routes here have no prefix).

## Run locally
```
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/uvicorn app.main:app --port 8000
.venv/bin/python -m pytest
```
Default adapter is `passthrough`: it decodes and shows FPS but performs **NO detection** (always
`{"emergency_active": false, "vehicles": []}`). It exists to wire up and demo the frontend until the ml-pipeline API lands.

## Endpoints
- `GET /health`
- `POST /videos` (multipart `file`, .mp4) -> `{video_id,width,height,fps,frame_count}`; 4xx `{detail}` on error (415 type, 413 size, 400 unreadable/empty)
- `POST /sessions {video_id}` -> `{session_id}` (404 unknown video)
- `DELETE /sessions/{id}` -> 204 (404 if unknown or already deleted); cancels the pipeline
- `WS /sessions/{id}/stream` -> `frame` envelopes (see `frontend/src/shared/contract.ts`), then `end` or `error`.
  A slow client makes the bounded queue drop the oldest unsent frames; `pipeline_fps` is measured in the backend over
  adapter + validation + JPEG encoding.

## Environment
| Var | Default | Meaning |
|---|---|---|
| `UPLOAD_DIR` | `./uploads` | where uploads are stored |
| `MAX_UPLOAD_MB` | `2048` | upload size limit |
| `JPEG_QUALITY` | `80` | 1-100 |
| `QUEUE_SIZE` | `4` | max unsent frames per session |
| `PIPELINE_ADAPTER` | `passthrough` | `passthrough` or `dlstreamer` |
| `PIPELINE_CONFIG` | unset | path to a `src/configs/*.yaml`, passed to the adapter |
| `PIPELINE_SRC_PATH` | unset | dir added to `sys.path` (the repo's `src/`) |
| `CORS_ORIGINS` | empty | comma-separated origins for dev without the proxy |
| `MAX_SESSIONS` | `64` | registry cap |

## Adapter interface (for ml-pipeline)
`app/adapters/base.py`: `PipelineAdapter.iter_analysis(mp4_path, cancel_event) -> Iterator[FrameOutput]` with
`FrameOutput(frame_id, timestamp_ms, annotated_frame (HxWx3 uint8 BGR, source size), result (challenge dict), pipeline_fps)`.
`DlStreamerAdapter` lazily calls the proposed `detection.api.iter_analysis(video_path, config_path, cancel_event)`, a blocking
generator yielding `(frame_id, timestamp_ms, annotated_frame, result, pipeline_fps)` in frame order and honouring
`cancel_event`. The backend validates every result (emergency_active == bool(vehicles), confidence in [0,1], box within frame).
