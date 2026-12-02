import { useCallback, useEffect, useRef, useState } from 'react'
import {
  createSession,
  openStream,
  stopSession,
  type StreamHandle
} from '@/services/backend.client'
import { EMPTY_RESULT, type FrameResult } from '@/shared/contract'

export type DetectionStatus = 'idle' | 'connecting' | 'running' | 'ended' | 'error'

export interface UseDetection {
  status: DetectionStatus
  result: FrameResult
  fps: number | null
  /** Base64 JPEG (no prefix) of the latest annotated frame, or null. */
  image: string | null
  error: string | null
  start: (videoId: string) => Promise<void>
  stop: () => void
  /** Drops all results and returns to idle (new file selected). */
  reset: () => void
}

export function useDetection(): UseDetection {
  const [status, setStatus] = useState<DetectionStatus>('idle')
  const [result, setResult] = useState<FrameResult>(EMPTY_RESULT)
  const [fps, setFps] = useState<number | null>(null)
  const [image, setImage] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  const streamRef = useRef<StreamHandle | null>(null)
  const sessionRef = useRef<string | null>(null)
  // Incremented on every start/stop so that late async results are ignored.
  const runRef = useRef(0)

  const clearResults = useCallback(() => {
    setResult(EMPTY_RESULT)
    setFps(null)
    setImage(null)
  }, [])

  const teardown = useCallback(() => {
    runRef.current += 1
    streamRef.current?.close()
    streamRef.current = null
    const id = sessionRef.current
    sessionRef.current = null
    if (id) void stopSession(id)
  }, [])

  const fail = useCallback(
    (message: string) => {
      teardown()
      clearResults()
      setError(message)
      setStatus('error')
    },
    [teardown, clearResults]
  )

  const start = useCallback(
    async (videoId: string) => {
      teardown()
      clearResults()
      setError(null)
      setStatus('connecting')
      const run = runRef.current
      try {
        const { session_id } = await createSession(videoId)
        if (run !== runRef.current) {
          void stopSession(session_id)
          return
        }
        sessionRef.current = session_id
        streamRef.current = openStream(session_id, {
          onFrame: (frame) => {
            if (run !== runRef.current) return
            setStatus('running')
            setImage(frame.image)
            setFps(frame.pipeline_fps)
            setResult(frame.result)
          },
          onError: (message) => {
            if (run === runRef.current) fail(message)
          },
          onEnd: () => {
            if (run !== runRef.current) return
            teardown()
            clearResults()
            setStatus('ended')
          }
        })
      } catch (err) {
        if (run === runRef.current) {
          fail(err instanceof Error ? err.message : 'Could not start analysis')
        }
      }
    },
    [teardown, clearResults, fail]
  )

  const stop = useCallback(() => {
    teardown()
    clearResults()
    setError(null)
    setStatus('idle')
  }, [teardown, clearResults])

  const reset = stop

  useEffect(() => teardown, [teardown])

  return { status, result, fps, image, error, start, stop, reset }
}
