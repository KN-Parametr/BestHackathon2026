import {
  parseFrameEnvelope,
  parseSessionId,
  parseUploadedVideo,
  type FrameResult,
  type UploadedVideo
} from '@/shared/contract'

/** All backend transport lives here. UI code never touches fetch or WebSocket directly. */
const API_BASE = '/api'

export interface FrameMeta {
  frameId: number
  timestampMs: number
  width: number
  height: number
  /** Ready-to-use `data:image/jpeg;base64,...` URL of the annotated frame. */
  imageUrl: string
}

export interface BackendClient {
  /** Uploads an MP4 with progress (0..100); rejects with a readable error on failure. */
  upload(file: File, onProgress: (percent: number) => void): Promise<UploadedVideo>
  /** Creates a session for an uploaded video and streams results; rejects if it cannot start. */
  start(videoId: string, handlers: BackendHandlers): Promise<void>
  /** Closes the stream and deletes the session. Handlers are not called afterwards. */
  stop(): void
}

export interface BackendHandlers {
  onFrame: (frame: FrameMeta) => void
  onResult: (result: FrameResult) => void
  /** Whole-pipeline FPS, not model-only FPS. */
  onFps: (fps: number) => void
  onError: (message: string) => void
  onEnd: () => void
}

const UNREACHABLE = 'Cannot reach the backend. Is it running?'

async function errorFromResponse(res: Response, fallback: string): Promise<Error> {
  let detail = ''
  try {
    const body: unknown = await res.json()
    const d = (body as { detail?: unknown } | null)?.detail
    if (typeof d === 'string') detail = d
    else if (Array.isArray(d)) detail = d.map((e) => (e as { msg?: string }).msg ?? '').join('; ')
  } catch {
    // body is not JSON
  }
  return new Error(detail ? `${fallback}: ${detail}` : `${fallback} (HTTP ${res.status})`)
}

function wsUrl(sessionId: string): string {
  const scheme = window.location.protocol === 'https:' ? 'wss' : 'ws'
  return `${scheme}://${window.location.host}${API_BASE}/sessions/${encodeURIComponent(sessionId)}/stream`
}

interface ActiveSession {
  closed: boolean
  socket: WebSocket | null
  sessionId: string | null
}

export function createBackendClient(): BackendClient {
  let active: ActiveSession | null = null

  const closeSession = (s: ActiveSession): void => {
    if (s.closed) return
    s.closed = true
    s.socket?.close()
    if (s.sessionId) {
      // Best effort: the backend also cleans up when the socket closes.
      fetch(`${API_BASE}/sessions/${encodeURIComponent(s.sessionId)}`, { method: 'DELETE' }).catch(
        () => undefined
      )
    }
  }

  return {
    upload(file, onProgress) {
      return new Promise<UploadedVideo>((resolve, reject) => {
        const xhr = new XMLHttpRequest()
        xhr.open('POST', `${API_BASE}/videos`)
        xhr.responseType = 'json'
        xhr.upload.onprogress = (e) => {
          if (e.lengthComputable) onProgress(Math.round((e.loaded / e.total) * 100))
        }
        xhr.onerror = () => reject(new Error(UNREACHABLE))
        xhr.ontimeout = () => reject(new Error('Upload timed out'))
        xhr.onload = () => {
          if (xhr.status >= 200 && xhr.status < 300) {
            const video = parseUploadedVideo(xhr.response)
            if (video) resolve(video)
            else reject(new Error('Backend returned an invalid upload response'))
            return
          }
          const d = (xhr.response as { detail?: unknown } | null)?.detail
          const detail = typeof d === 'string' ? `: ${d}` : ''
          reject(new Error(`Upload failed${detail} (HTTP ${xhr.status})`))
        }
        const form = new FormData()
        form.append('file', file)
        xhr.send(form)
      })
    },

    async start(videoId, handlers) {
      if (active) closeSession(active)
      const session: ActiveSession = { closed: false, socket: null, sessionId: null }
      active = session

      let res: Response
      try {
        res = await fetch(`${API_BASE}/sessions`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ video_id: videoId })
        })
      } catch {
        throw new Error(UNREACHABLE)
      }
      if (!res.ok) throw await errorFromResponse(res, 'Could not start analysis')
      const sessionId = parseSessionId(await res.json().catch(() => null))
      if (!sessionId) throw new Error('Backend returned an invalid session response')
      session.sessionId = sessionId
      if (session.closed) {
        // stop() was called while the session was being created
        closeSession({ ...session, closed: false })
        throw new Error('Cancelled')
      }

      await new Promise<void>((resolve, reject) => {
        const socket = new WebSocket(wsUrl(sessionId))
        session.socket = socket
        let opened = false
        let finished = false

        const finish = (cb: () => void): void => {
          if (finished || session.closed) return
          finished = true
          cb()
          closeSession(session)
        }

        socket.onopen = () => {
          opened = true
          resolve()
        }
        socket.onmessage = (event) => {
          if (session.closed || finished) return
          let parsed: unknown
          try {
            parsed = typeof event.data === 'string' ? JSON.parse(event.data) : null
          } catch {
            parsed = null
          }
          const msg = parseFrameEnvelope(parsed)
          if (!msg) {
            finish(() => handlers.onError('Received an invalid message from the backend'))
            return
          }
          if (msg.type === 'frame') {
            handlers.onFrame({
              frameId: msg.frame_id,
              timestampMs: msg.timestamp_ms,
              width: msg.width,
              height: msg.height,
              imageUrl: `data:image/jpeg;base64,${msg.image}`
            })
            handlers.onResult(msg.result)
            handlers.onFps(msg.pipeline_fps)
          } else if (msg.type === 'end') {
            finish(handlers.onEnd)
          } else {
            finish(() => handlers.onError(msg.message))
          }
        }
        socket.onerror = () => {
          if (!opened) {
            session.closed = true
            reject(new Error(UNREACHABLE))
          }
        }
        socket.onclose = () => {
          if (!opened) {
            session.closed = true
            reject(new Error(UNREACHABLE))
            return
          }
          finish(() => handlers.onError('Connection to the backend was lost'))
        }
      })
    },

    stop() {
      if (active) closeSession(active)
      active = null
    }
  }
}
