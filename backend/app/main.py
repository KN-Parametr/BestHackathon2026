"""FastAPI app. Run: uvicorn app.main:app"""
from __future__ import annotations

import logging

from fastapi import FastAPI, File, HTTPException, UploadFile, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response

from .adapters import create_adapter
from .config import Settings, get_settings
from .schemas import Health, SessionCreate, SessionCreated, VideoInfo
from .sessions import RegistryFull, SessionRegistry
from .storage import load_video_info, save_upload, video_path
from .transport import stream_session

logging.basicConfig(level=logging.INFO)


def create_app(settings: Settings | None = None, adapter=None) -> FastAPI:
    settings = settings or get_settings()
    adapter = adapter or create_adapter(settings)
    registry = SessionRegistry(settings.max_sessions, settings.queue_size)
    app = FastAPI(title="Emergency vehicle detection backend")
    app.state.settings, app.state.adapter, app.state.registry = settings, adapter, registry

    if settings.cors_origin_list:
        app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origin_list,
                           allow_methods=["*"], allow_headers=["*"])

    @app.get("/health", response_model=Health)
    def health() -> Health:
        return Health(adapter=adapter.name)

    @app.post("/videos", response_model=VideoInfo)
    async def upload_video(file: UploadFile = File(...)) -> VideoInfo:
        return await save_upload(file, settings.upload_dir, settings.max_upload_bytes)

    @app.post("/sessions", response_model=SessionCreated)
    def create_session(body: SessionCreate) -> SessionCreated:
        path = video_path(settings.upload_dir, body.video_id)
        if path is None:
            raise HTTPException(404, "Unknown video_id")
        info = load_video_info(settings.upload_dir, body.video_id)
        try:
            session = registry.create(body.video_id, str(path), info)
        except RegistryFull as exc:
            raise HTTPException(503, str(exc)) from exc
        return SessionCreated(session_id=session.session_id)

    @app.delete("/sessions/{session_id}", status_code=204)
    def delete_session(session_id: str) -> Response:
        if not registry.cancel(session_id):
            raise HTTPException(404, "Unknown session")
        return Response(status_code=204)

    @app.websocket("/sessions/{session_id}/stream")
    async def stream(ws: WebSocket, session_id: str) -> None:
        session = registry.get(session_id)
        ran = await stream_session(ws, session, adapter, settings)
        if ran:  # finished (end/error/disconnect): the session is single-use, free its slot
            registry.remove(session_id)

    return app


app = create_app()
