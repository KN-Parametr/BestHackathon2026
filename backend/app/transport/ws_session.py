"""One WebSocket session. Transport only: it moves FramePipeline output to the client.

Per frame the server sends a JSON text message (FrameMessage) followed by one binary JPEG message. A session
runs at most one video at a time; the socket stays open after a video ends so the client can start another.
"""

import asyncio
import json
import logging
import threading
from dataclasses import dataclass
from typing import Callable

from fastapi import WebSocket, WebSocketDisconnect
from pydantic import ValidationError

from app.config import Settings
from app.pipeline.annotate import annotate_jpeg
from app.pipeline.decision import Decider
from app.pipeline.light_stage import FlashingLightAdapter
from app.pipeline.metrics import PipelineMetrics
from app.pipeline.types import FramePipeline, PipelineError
from app.storage.uploads import UploadStore
from app.schemas import (ClientMessage, ErrorMessage, FrameMessage, FrameResult, StartMessage, StatusMessage,
                         StopMessage)

log = logging.getLogger(__name__)

PipelineFactory = Callable[[str, Settings], FramePipeline]
AdapterFactory = Callable[[], FlashingLightAdapter]


@dataclass
class _OutFrame:
    frame_id: int
    pts_ms: float
    width: int
    height: int
    pipeline_fps: float
    result: FrameResult
    jpeg: bytes


@dataclass
class _End:
    error: PipelineError | None = None


class _Halt:
    """Tells the sender to exit without sending anything more."""


class _Run:
    def __init__(self, queue_size: int, window: float):
        self.queue: asyncio.Queue = asyncio.Queue(maxsize=queue_size)
        self.metrics = PipelineMetrics(window)
        self.stop_event = threading.Event()
        self.pipeline: FramePipeline | None = None
        self.worker: threading.Thread | None = None
        self.sender: asyncio.Task | None = None


class StreamSession:
    def __init__(self, websocket: WebSocket, settings: Settings, pipeline_factory: PipelineFactory,
                 adapter_factory: AdapterFactory, store: UploadStore):
        self._store = store
        # Serializes outgoing messages: a frame's JSON and its JPEG must never have another message between them.
        self._send_lock = asyncio.Lock()
        self._ws = websocket
        self._settings = settings
        self._pipeline_factory = pipeline_factory
        self._adapter_factory = adapter_factory
        self._run: _Run | None = None

    async def serve(self) -> None:
        await self._ws.accept()
        try:
            while True:
                await self._handle(await self._ws.receive_text())
        except WebSocketDisconnect:
            pass
        finally:
            await self._shutdown_run()  # never leave a pipeline running after the client is gone

    async def _handle(self, raw: str) -> None:
        try:
            message = ClientMessage.validate_python(json.loads(raw))
        except (ValueError, ValidationError):
            await self._send_error("bad_message", 'Expected {"type":"start","video_id":...} or {"type":"start","path":...} (exactly one) or {"type":"stop"}')
            return
        if isinstance(message, StartMessage):
            await self._start(message)
        elif isinstance(message, StopMessage):
            await self._stop()

    async def _start(self, message: StartMessage) -> None:
        if self._run is not None and not self._run.sender.done():
            await self._send_error("already_running", "A video is already being processed; send stop first")
            return
        await self._shutdown_run()  # reap a finished previous run
        if message.video_id is not None:
            stored = self._store.path_for(message.video_id)
            if stored is None or not stored.is_file():
                await self._send_error("file_not_found", f"Unknown video_id: {message.video_id}")
                await self._send(StatusMessage(state="ended"))
                return
            path = str(stored)
        else:
            path = message.path
        run = _Run(self._settings.queue_size, self._settings.fps_window_seconds)
        try:
            run.pipeline = self._pipeline_factory(path, self._settings)
        except PipelineError as error:
            await self._send_error(error.code, error.message)
            await self._send(StatusMessage(state="ended"))
            return
        except Exception:
            log.exception("pipeline construction failed")
            await self._send_error("pipeline_failed", "Pipeline could not be created")
            await self._send(StatusMessage(state="ended"))
            return
        self._run = run
        loop = asyncio.get_running_loop()
        run.sender = asyncio.create_task(self._send_loop(run))
        run.worker = threading.Thread(target=self._work, args=(run, loop), name="pipeline-worker", daemon=True)
        await self._send(StatusMessage(state="started"))
        run.worker.start()

    async def _stop(self) -> None:
        if self._run is None:
            await self._send(StatusMessage(state="stopped"))
            return
        await self._shutdown_run()
        await self._send(StatusMessage(state="stopped"))

    async def _shutdown_run(self) -> None:
        run, self._run = self._run, None
        if run is None:
            return
        run.stop_event.set()
        if run.pipeline is not None:
            run.pipeline.stop()
        # Drop queued frames so nothing stale is sent after stop, then let the sender finish its current pair.
        while not run.queue.empty():
            run.queue.get_nowait()
        run.queue.put_nowait(_Halt())
        if run.sender is not None:
            try:
                await run.sender
            except Exception:
                pass  # the socket is already gone
        if run.worker is not None:
            await asyncio.to_thread(run.worker.join, 10)
            if run.worker.is_alive():
                log.error("pipeline worker did not stop within 10 s")

    # Worker thread: decode/detect (inside the pipeline), light stage, decision, annotation, JPEG.
    def _work(self, run: _Run, loop: asyncio.AbstractEventLoop) -> None:
        end = _End()
        try:
            decider = Decider(self._settings, self._adapter_factory())
            frame_id = 0
            for frame in run.pipeline.frames():
                if run.stop_event.is_set():
                    return
                run.metrics.add_dropped(frame.dropped_before)
                result = decider.process(frame)
                fps = run.metrics.fps()
                raw = frame.regions if self._settings.show_raw_detections else None
                jpeg = annotate_jpeg(frame.image, result, fps, self._settings.jpeg_quality, raw)
                self._post(run, loop, _OutFrame(frame_id, frame.pts_ms, frame.width, frame.height, fps, result, jpeg))
                frame_id += 1
            if frame_id == 0 and not run.stop_event.is_set():
                end = _End(PipelineError("empty_video", "The video produced no frames"))
        except PipelineError as error:
            end = _End(error)
        except Exception:
            log.exception("pipeline failed")
            end = _End(PipelineError("pipeline_failed", "Inference pipeline failed; see backend logs"))
        if not run.stop_event.is_set():
            self._post(run, loop, end)

    def _post(self, run: _Run, loop: asyncio.AbstractEventLoop, item) -> None:
        try:
            loop.call_soon_threadsafe(self._enqueue, run, item)
        except RuntimeError:
            pass  # event loop closed

    @staticmethod
    def _enqueue(run: _Run, item) -> None:
        if run.stop_event.is_set():
            return
        if run.queue.full():  # slow client: drop the oldest frame and count it
            dropped = run.queue.get_nowait()
            if isinstance(dropped, _OutFrame):
                run.metrics.add_dropped(1)
        run.queue.put_nowait(item)

    async def _send_loop(self, run: _Run) -> None:
        while True:
            item = await run.queue.get()
            if isinstance(item, _Halt):
                return
            if isinstance(item, _End):
                if item.error is not None:
                    await self._send_error(item.error.code, item.error.message)
                await self._send(StatusMessage(state="ended"))
                return
            message = FrameMessage(
                frame_id=item.frame_id, pts_ms=item.pts_ms, width=item.width, height=item.height,
                pipeline_fps=item.pipeline_fps, dropped_frames=run.metrics.dropped, result=item.result)
            async with self._send_lock:
                await self._ws.send_text(message.model_dump_json())
                await self._ws.send_bytes(item.jpeg)
            run.metrics.tick()  # the frame has now completed the whole path, including delivery

    async def _send(self, message) -> None:
        async with self._send_lock:
            await self._ws.send_text(message.model_dump_json())

    async def _send_error(self, code: str, message: str) -> None:
        await self._send(ErrorMessage(code=code, message=message))
