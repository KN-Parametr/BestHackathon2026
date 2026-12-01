import type { FrameResult } from '../../../shared/contract'

/**
 * Backend client boundary. The FastAPI <-> Electron transport (HTTP/WebSocket/stream format,
 * frame synchronization, backpressure) is still an open team decision, so nothing is
 * implemented here yet. UI components depend only on this interface.
 */
export interface BackendClient {
  /** Starts processing the MP4 at `path`; rejects with a readable error on failure. */
  start(path: string, handlers: BackendHandlers): Promise<void>
  stop(): void
}

export interface BackendHandlers {
  onResult: (result: FrameResult) => void
  /** Whole-pipeline FPS, not model-only FPS. */
  onFps: (fps: number) => void
  onError: (message: string) => void
  onEnd: () => void
}
