"""WebSocket transport: runs the adapter in a worker thread and pumps envelopes to the client."""
from __future__ import annotations

import asyncio
import logging
import threading
import time
from collections import deque

from fastapi import WebSocket, WebSocketDisconnect

from .adapters.base import PipelineAdapter
from .config import Settings
from .schemas import EndEnvelope, ErrorEnvelope, FrameEnvelope
from .serialization import build_envelope
from .sessions import Session

log = logging.getLogger(__name__)


def _producer(session: Session, adapter: PipelineAdapter, settings: Settings) -> None:
    """Worker thread: decode -> inference -> annotate (adapter) -> validate (+ JPEG if needed) (here).

    pipeline_fps is NOT set here; the sender stamps it when each frame is actually delivered.
    """
    try:
        for out in adapter.iter_analysis(session.path, session.cancel, session.info):
            if session.cancel.is_set():
                break
            session.queue.put_frame(build_envelope(out, 0.0, settings.jpeg_quality))
        # A user cancel (DELETE) or a normal finish both end the stream cleanly.
        session.queue.put_final(EndEnvelope())
    except Exception as exc:  # noqa: BLE001 - any failure must reach the client
        if session.cancel.is_set():  # a failure caused by the user's own cancel is not an error
            session.queue.put_final(EndEnvelope())
            return
        log.exception("Pipeline failed")
        session.queue.put_final(ErrorEnvelope(message=str(exc) or exc.__class__.__name__))


async def stream_session(ws: WebSocket, session: Session | None, adapter: PipelineAdapter, settings: Settings) -> bool:
    """Serve one stream. Returns True when this call ran the session (so the caller can remove it)."""
    await ws.accept()
    if session is None:
        await ws.send_json(ErrorEnvelope(message="Unknown session").model_dump())
        await ws.close(code=1008)
        return False
    if session.started:
        await ws.send_json(ErrorEnvelope(message="Session already streaming").model_dump())
        await ws.close(code=1008)
        return False
    session.started = True

    thread = threading.Thread(target=_producer, args=(session, adapter, settings), daemon=True, name="pipeline")
    thread.start()

    async def watch_disconnect() -> None:
        try:
            while True:
                await ws.receive_text()
        except (WebSocketDisconnect, RuntimeError):
            pass
        session.cancel.set()

    stamps: deque[float] = deque(maxlen=30)
    stamps.append(time.perf_counter())
    watcher = asyncio.create_task(watch_disconnect())
    try:
        while not watcher.done():
            item = await asyncio.to_thread(session.queue.get, 0.25)
            if item is None:
                continue
            if isinstance(item, FrameEnvelope):
                # Whole-path FPS: frames delivered per second over the last 30 sends, measured
                # here at send time (decode -> inference -> annotate -> validate -> delivery).
                now = time.perf_counter()
                item.pipeline_fps = len(stamps) / (now - stamps[0]) if now > stamps[0] else 0.0
                stamps.append(now)
            await ws.send_text(item.model_dump_json(exclude_none=True))
            if not isinstance(item, FrameEnvelope):
                break
        await ws.close()
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        session.cancel.set()  # stops the pipeline if the client went away or we are done
        session.finished = True
        watcher.cancel()
        await asyncio.to_thread(thread.join, 5.0)
        if session.queue.dropped:
            log.info("Session %s dropped %d frames for a slow client", session.session_id, session.queue.dropped)
    return True
