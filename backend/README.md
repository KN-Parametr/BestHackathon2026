# Backend

FastAPI service with a WebSocket endpoint (`/ws/stream`) that accepts an MP4 path and streams per-frame JSON plus an
annotated JPEG. The frame source is a plain OpenCV decoder (`app/pipeline/opencv_pipeline.py`): it reads the file in
order, paces to the source FPS and skips frames when the consumer falls behind (reported as dropped). **There is still no
detector** (YOLO is not integrated) **and the flashing-light stage is a stub** that never confirms, so
`emergency_active` is always `false` and `vehicles` is always empty. The WebSocket protocol, per-vehicle decision
logic, annotation and metrics are implemented and tested.

## Run
Locally (needs Python with `pip install -r requirements.txt`):

    uvicorn app.main:app --port 8000

Docker is optional: `VIDEO_DIR=/path/to/videos docker compose up backend`.
Tests: `pip install -r requirements-dev.txt && pytest` (or `docker compose run --rm backend pytest`).
The tests write a tiny MP4 with the `mp4v` encoder; they are skipped if the local OpenCV build has no such encoder.

## WebSocket `/ws/stream` (proposal, pending agreement with the frontend)
Client: `{"type":"start","path":"/abs/clip.mp4"}`, `{"type":"stop"}`.
Server, per frame: text `{"type":"frame","frame_id","pts_ms","width","height","pipeline_fps","dropped_frames","result":{"emergency_active","vehicles":[{"confidence","box_2d"}]}}`
then one binary annotated JPEG. Also `{"type":"status","state":"started|ended|stopped"}` and
`{"type":"error","code","message"}` (always followed by `status ended`). The socket stays open after a video ends.
`pipeline_fps` counts frames that completed decode through WebSocket send (about 1 s window).
`dropped_frames` = frames skipped by the pipeline (inferred from timestamps) + frames dropped from the bounded send queue.
