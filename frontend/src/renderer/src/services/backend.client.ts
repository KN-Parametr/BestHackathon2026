import { parseFrameResult, type FrameResult } from '../../../shared/contract'

/**
 * Backend client boundary. UI code depends only on these types; the WebSocket protocol
 * (see backend/app/schemas.py) lives entirely in this module.
 */
export type BackendStatus = 'started' | 'ended' | 'stopped'

export interface AnalysisFrame {
  frameId: number
  result: FrameResult
  /** Whole-pipeline FPS, not model-only FPS. */
  fps: number
  droppedFrames: number
  width: number
  height: number
  /** Object URL of the annotated JPEG; the receiver owns it and must revoke it. */
  imageUrl: string
}

export interface BackendHandlers {
  onStatus: (status: BackendStatus) => void
  onFrame: (frame: AnalysisFrame) => void
  onError: (message: string) => void
}

export interface BackendClient {
  /** Opens a connection and asks the backend to analyze the uploaded video `videoId`. */
  start(videoId: string, handlers: BackendHandlers): void
  /** Stops the analysis and closes the connection. Safe to call at any time. */
  stop(): void
}

const BACKEND_WS_URL: string =
  import.meta.env.VITE_BACKEND_WS_URL ?? 'ws://localhost:8000/ws/stream'

interface PendingFrame {
  frameId: number
  result: FrameResult
  fps: number
  droppedFrames: number
  width: number
  height: number
}

const isRecord = (v: unknown): v is Record<string, unknown> => typeof v === 'object' && v !== null
const num = (v: unknown, fallback = 0): number =>
  typeof v === 'number' && Number.isFinite(v) ? v : fallback

export function createBackendClient(url: string = BACKEND_WS_URL): BackendClient {
  let socket: WebSocket | null = null

  const close = (): void => {
    const s = socket
    socket = null
    if (!s) return
    s.onopen = s.onmessage = s.onerror = s.onclose = null
    if (s.readyState === WebSocket.OPEN || s.readyState === WebSocket.CONNECTING) s.close()
  }

  return {
    start(videoId, handlers): void {
      close()
      let ws: WebSocket
      try {
        ws = new WebSocket(url)
      } catch {
        handlers.onError('Invalid backend address')
        return
      }
      ws.binaryType = 'blob'
      socket = ws
      let pending: PendingFrame | null = null
      let finished = false

      const fail = (message: string): void => {
        if (finished) return
        finished = true
        close()
        handlers.onError(message)
      }

      ws.onopen = (): void => {
        ws.send(JSON.stringify({ type: 'start', video_id: videoId }))
      }

      ws.onmessage = (event: MessageEvent): void => {
        if (typeof event.data !== 'string') {
          const meta = pending
          pending = null
          if (!meta || !(event.data instanceof Blob)) return
          handlers.onFrame({ ...meta, imageUrl: URL.createObjectURL(event.data) })
          return
        }

        let msg: unknown
        try {
          msg = JSON.parse(event.data)
        } catch {
          console.error('Backend sent invalid JSON')
          return
        }
        if (!isRecord(msg)) return

        if (msg.type === 'frame') {
          pending = null
          const result = parseFrameResult(msg.result)
          if (!result) {
            console.error('Backend frame result violates the contract; frame skipped', msg.frame_id)
            return
          }
          pending = {
            frameId: num(msg.frame_id),
            result,
            fps: num(msg.pipeline_fps),
            droppedFrames: num(msg.dropped_frames),
            width: num(msg.width),
            height: num(msg.height)
          }
        } else if (msg.type === 'status') {
          if (msg.state === 'started') handlers.onStatus('started')
          else if (msg.state === 'ended' || msg.state === 'stopped') {
            finished = true
            close()
            handlers.onStatus(msg.state)
          }
        } else if (msg.type === 'error') {
          // The backend follows an error with status "ended"; keep the socket until then.
          handlers.onError(typeof msg.message === 'string' ? msg.message : 'Backend error')
        }
      }

      ws.onerror = (): void => {
        // A close event always follows; report there.
      }

      ws.onclose = (): void => {
        fail('Backend disconnected')
      }
    },

    stop(): void {
      const s = socket
      if (s && s.readyState === WebSocket.OPEN) {
        try {
          s.send(JSON.stringify({ type: 'stop' }))
        } catch {
          // closing anyway
        }
      }
      close()
    }
  }
}
