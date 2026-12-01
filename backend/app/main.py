"""FastAPI entry point: GET /health and WS /ws/stream."""

from fastapi import FastAPI, WebSocket

from app.config import Settings
from app.pipeline.light_stage import StubAdapter
from app.pipeline.video_input import create_pipeline
from app.transport.ws_session import AdapterFactory, PipelineFactory, StreamSession


def create_app(
    settings: Settings | None = None,
    pipeline_factory: PipelineFactory = create_pipeline,
    adapter_factory: AdapterFactory = StubAdapter,  # swap for the teammate's model once its interface is agreed
) -> FastAPI:
    settings = settings or Settings()
    app = FastAPI(title="Emergency vehicle detection backend")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.websocket("/ws/stream")
    async def stream(websocket: WebSocket) -> None:
        await StreamSession(websocket, settings, pipeline_factory, adapter_factory).serve()

    return app


app = create_app()
