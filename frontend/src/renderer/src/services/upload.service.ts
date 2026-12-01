/**
 * Video upload boundary: derives the HTTP base from the WebSocket URL and talks to the
 * backend's `/videos` endpoints (POST upload, DELETE). UI code only sees these functions.
 */
const BACKEND_WS_URL: string =
  import.meta.env.VITE_BACKEND_WS_URL ?? 'ws://localhost:8000/ws/stream'

/** ws -> http, wss -> https, path dropped. Falls back to the default local backend. */
export function getHttpBase(wsUrl: string = BACKEND_WS_URL): string {
  try {
    const url = new URL(wsUrl)
    url.protocol = url.protocol === 'wss:' ? 'https:' : 'http:'
    return url.origin
  } catch {
    return 'http://localhost:8000'
  }
}

export interface UploadHandle {
  /** Resolves with the server-side video id; rejects with an Error carrying a user message. */
  promise: Promise<string>
  /** Aborts the request; the promise then rejects with an AbortError-named Error. */
  abort: () => void
}

export const isAbort = (e: unknown): boolean => e instanceof Error && e.name === 'AbortError'

const abortError = (): Error => {
  const e = new Error('Upload cancelled')
  e.name = 'AbortError'
  return e
}

const isRecord = (v: unknown): v is Record<string, unknown> => typeof v === 'object' && v !== null

/** Reads the picked file (media:// URL) into a Blob, then uploads it with progress reporting. */
export function uploadVideo(
  mediaUrl: string,
  filename: string,
  onProgress: (percent: number) => void
): UploadHandle {
  const xhr = new XMLHttpRequest()
  const controller = new AbortController()
  let cancelled = false

  const promise = (async (): Promise<string> => {
    let blob: Blob
    try {
      const res = await fetch(mediaUrl, { signal: controller.signal })
      if (!res.ok) throw new Error()
      blob = await res.blob()
    } catch {
      if (cancelled) throw abortError()
      throw new Error('Could not read the selected video file')
    }
    if (cancelled) throw abortError()

    return new Promise<string>((resolve, reject) => {
      xhr.open('POST', `${getHttpBase()}/videos`)
      xhr.setRequestHeader('Content-Type', 'video/mp4')
      // Header values must be latin-1 safe.
      xhr.setRequestHeader('X-Filename', encodeURIComponent(filename))
      xhr.responseType = 'text'

      xhr.upload.onprogress = (e: ProgressEvent): void => {
        if (e.lengthComputable && e.total > 0) {
          onProgress(Math.min(100, Math.round((e.loaded / e.total) * 100)))
        }
      }
      xhr.onload = (): void => {
        let body: unknown = null
        try {
          body = JSON.parse(xhr.responseText)
        } catch {
          // handled below
        }
        if (xhr.status === 201 && isRecord(body) && typeof body.video_id === 'string') {
          resolve(body.video_id)
          return
        }
        const message =
          isRecord(body) && typeof body.message === 'string'
            ? body.message
            : `Upload failed (HTTP ${xhr.status})`
        reject(new Error(message))
      }
      xhr.onerror = (): void => reject(new Error('Could not reach the backend to upload the video'))
      xhr.ontimeout = (): void => reject(new Error('Upload timed out'))
      xhr.onabort = (): void => reject(abortError())
      xhr.send(blob)
    })
  })()

  return {
    promise,
    abort: (): void => {
      cancelled = true
      controller.abort()
      xhr.abort()
    }
  }
}

/** Best-effort removal of an uploaded copy; failures are ignored. */
export async function deleteVideo(videoId: string): Promise<void> {
  try {
    await fetch(`${getHttpBase()}/videos/${encodeURIComponent(videoId)}`, { method: 'DELETE' })
  } catch {
    // ignorable by contract
  }
}
