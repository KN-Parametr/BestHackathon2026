"""FastAPI entry point: GET /health, POST/DELETE /videos and WS /ws/stream."""

from fastapi import FastAPI, WebSocket
from fastapi.middleware.cors import CORSMiddleware

from app.config import Settings
from app.pipeline.light_stage import StubAdapter
from app.pipeline.video_input import create_pipeline
from app.storage.uploads import UploadStore
from app.transport.http_upload import build_router
from app.transport.ws_session import AdapterFactory, PipelineFactory, StreamSession


def create_app(
    settings: Settings | None = None,
    pipeline_factory: PipelineFactory = create_pipeline,
    adapter_factory: AdapterFactory = StubAdapter,  # swap for the teammate's model once its interface is agreed
) -> FastAPI:
    settings = settings or Settings()
    app = FastAPI(title="Emergency vehicle detection backend")
    origins = [o.strip() for o in settings.cors_origins.split(",") if o.strip()]
    app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["*"], allow_headers=["*"])

    store = UploadStore(settings.upload_dir, settings.upload_ttl_hours)  # creates the folder
    store.cleanup_expired()
    app.include_router(build_router(store, settings.max_upload_mb * 1024 * 1024))

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.websocket("/ws/stream")
    async def stream(websocket: WebSocket) -> None:
        await StreamSession(websocket, settings, pipeline_factory, adapter_factory, store).serve()

    return app


app = create_app()
