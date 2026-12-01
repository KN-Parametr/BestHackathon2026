"""HTTP endpoints for video upload: POST /videos (raw body) and DELETE /videos/{video_id}."""

import asyncio
import logging

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel

from app.storage.uploads import UploadStore

log = logging.getLogger(__name__)


class UploadResponse(BaseModel):
    video_id: str
    size_bytes: int


class ErrorBody(BaseModel):
    code: str
    message: str


def _error(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"code": code, "message": message})


def _is_mp4(head: bytes) -> bool:
    return len(head) >= 8 and head[4:8] == b"ftyp"


def build_router(store: UploadStore, max_bytes: int) -> APIRouter:
    router = APIRouter()

    @router.post("/videos", status_code=201, response_model=UploadResponse,
                 responses={400: {"model": ErrorBody}, 413: {"model": ErrorBody}, 415: {"model": ErrorBody}})
    async def upload(request: Request):
        declared = request.headers.get("content-length")
        if declared and declared.isdigit() and int(declared) > max_bytes:
            return _error(413, "too_large", f"Upload exceeds the {max_bytes} byte limit")
        await asyncio.to_thread(store.cleanup_expired)
        video_id = store.new_id()
        temp, final = store.temp_path_for(video_id), store.path_for(video_id)
        size, head = 0, b""
        failure: JSONResponse | None = None
        try:
            with temp.open("wb") as out:
                async for chunk in request.stream():
                    if not chunk:
                        continue
                    if len(head) < 8:
                        head = (head + chunk)[:8]
                        if len(head) >= 8 and not _is_mp4(head):
                            failure = _error(415, "unsupported_format", "Body is not an MP4 file (no ftyp box)")
                            break
                    size += len(chunk)
                    if size > max_bytes:
                        failure = _error(413, "too_large", f"Upload exceeds the {max_bytes} byte limit")
                        break
                    out.write(chunk)
            if failure is None:
                if size == 0:
                    failure = _error(400, "empty_video", "Request body is empty")
                elif not _is_mp4(head):
                    failure = _error(415, "unsupported_format", "Body is not an MP4 file (no ftyp box)")
            if failure is None:
                temp.replace(final)
                return UploadResponse(video_id=video_id, size_bytes=size)
            return failure
        finally:
            temp.unlink(missing_ok=True)  # on success it was renamed; on any failure or disconnect nothing is left

    @router.delete("/videos/{video_id}", status_code=204,
                   responses={404: {"model": ErrorBody}})
    async def delete(video_id: str):
        path = store.path_for(video_id)
        if path is None or not path.is_file():
            return _error(404, "not_found", "Unknown video_id")
        path.unlink(missing_ok=True)
        return Response(status_code=204)

    return router
