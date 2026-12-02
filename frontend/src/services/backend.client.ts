import {
  parseEnvelope,
  parseHealth,
  parseSessionCreated,
  parseVideoInfo,
  type FrameEnvelope,
  type Health,
  type SessionCreated,
  type VideoInfo
} from '@/shared/contract'

/** Relative base URL: proxied by nginx in Docker and by the Vite dev server locally. */
const API_BASE = '/api'

/** Error carrying a message that is safe to show to the user. */
export class BackendError extends Error {}

export interface StreamHandlers {
  /** Called for every valid frame envelope (image, whole-pipeline FPS and result). */
  onFrame: (frame: FrameEnvelope) => void
  onError: (message: string) => void
  onEnd: () => void
}

export interface StreamHandle {
  close: () => void
}

/** Extracts FastAPI's `detail` (string or validation list) from an error body. */
function detailOf(body: unknown, fallback: string): string {
  if (typeof body === 'object' && body !== null && 'detail' in body) {
    const detail = (body as { detail: unknown }).detail
    if (typeof detail === 'string') return detail
    if (Array.isArray(detail)) {
      const msgs = detail
        .map((d) => (typeof d === 'object' && d && 'msg' in d ? String(d.msg) : ''))
        .filter(Boolean)
      if (msgs.length) return msgs.join('; ')
    }
  }
  return fallback
}

function parseJson(text: string): unknown {
  try {
    return JSON.parse(text)
  } catch {
    return null
  }
}

/** Uploads an MP4 with progress. Resolves with the stored video's metadata. */
export function uploadVideo(
  file: File,
  onProgress: (percent: number) => void,
  signal?: AbortSignal
): Promise<VideoInfo> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest()
    xhr.open('POST', `${API_BASE}/videos`)
    xhr.responseType = 'text'

    xhr.upload.onprogress = (e) => {
      if (e.lengthComputable) onProgress(Math.round((e.loaded / e.total) * 100))
    }
    xhr.onload = () => {
      const body = parseJson(xhr.responseText)
      if (xhr.status >= 200 && xhr.status < 300) {
        const info = parseVideoInfo(body)
        if (info) resolve(info)
        else reject(new BackendError('Upload failed: unexpected response from the backend'))
      } else if (xhr.status === 502 || xhr.status === 503 || xhr.status === 504) {
        reject(new BackendError('Backend is unreachable'))
      } else {
        reject(new BackendError(detailOf(body, `Upload failed (HTTP ${xhr.status})`)))
      }
    }
    xhr.onerror = () => reject(new BackendError('Backend is unreachable'))
    xhr.onabort = () => reject(new DOMException('Upload cancelled', 'AbortError'))
    signal?.addEventListener('abort', () => xhr.abort(), { once: true })

    const form = new FormData()
    form.append('file', file)
    xhr.send(form)
  })
}

async function request(path: string, init?: RequestInit): Promise<Response> {
  try {
    return await fetch(`${API_BASE}${path}`, init)
  } catch {
    throw new BackendError('Backend is unreachable')
  }
}

export async function createSession(videoId: string): Promise<SessionCreated> {
  const res = await request('/sessions', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ video_id: videoId })
  })
  const body = parseJson(await res.text())
  if (!res.ok) {
    if (res.status >= 502 && res.status <= 504) throw new BackendError('Backend is unreachable')
    throw new BackendError(detailOf(body, `Could not start analysis (HTTP ${res.status})`))
  }
  const session = parseSessionCreated(body)
  if (!session) throw new BackendError('Unexpected response from the backend')
  return session
}

/** Stops a session on the backend (DELETE /sessions/{id}). Best effort: never throws. */
export async function stopSession(sessionId: string): Promise<void> {
  try {
    await fetch(`${API_BASE}/sessions/${encodeURIComponent(sessionId)}`, { method: 'DELETE' })
  } catch {
    // The socket is closed by the caller anyway.
  }
}

export async function getHealth(): Promise<Health> {
  const res = await request('/health')
  if (!res.ok) throw new BackendError(`Backend unhealthy (HTTP ${res.status})`)
  const health = parseHealth(parseJson(await res.text()))
  if (!health) throw new BackendError('Unexpected health response')
  return health
}

/** Opens the frame stream. Exactly one of onEnd / onError fires, unless close() was called. */
export function openStream(sessionId: string, handlers: StreamHandlers): StreamHandle {
  const scheme = location.protocol === 'https:' ? 'wss' : 'ws'
  const ws = new WebSocket(
    `${scheme}://${location.host}${API_BASE}/sessions/${encodeURIComponent(sessionId)}/stream`
  )
  let finished = false

  const finish = (fn: () => void): void => {
    if (finished) return
    finished = true
    fn()
  }

  ws.onmessage = (event) => {
    if (finished) return
    const envelope = parseEnvelope(event.data)
    if (!envelope) {
      finish(() => {
        handlers.onError('Received an invalid message from the backend')
        ws.close()
      })
      return
    }
    if (envelope.type === 'frame') handlers.onFrame(envelope)
    else if (envelope.type === 'end')
      finish(() => {
        handlers.onEnd()
        ws.close()
      })
    else
      finish(() => {
        handlers.onError(envelope.message)
        ws.close()
      })
  }
  ws.onerror = () => finish(() => handlers.onError('Connection to the backend failed'))
  ws.onclose = () => finish(() => handlers.onError('Connection to the backend was lost'))

  return {
    close: () => {
      finished = true
      ws.close()
    }
  }
}
