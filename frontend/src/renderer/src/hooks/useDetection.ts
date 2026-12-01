import { useCallback, useEffect, useRef, useState } from 'react'
import { createBackendClient, type BackendClient } from '@renderer/services/backend.client'
import { EMPTY_RESULT, type FrameResult } from '../../../shared/contract'

export type DetectionState = 'idle' | 'connecting' | 'live' | 'ended' | 'error'

export interface Detection {
  state: DetectionState
  result: FrameResult
  fps: number | null
  frameUrl: string | null
  error: string | null
  start: (videoId: string) => void
  stop: () => void
}

/** Analysis controller: owns the backend connection and never leaves stale results behind. */
export function useDetection(): Detection {
  const [state, setState] = useState<DetectionState>('idle')
  const [result, setResult] = useState<FrameResult>(EMPTY_RESULT)
  const [fps, setFps] = useState<number | null>(null)
  const [frameUrl, setFrameUrl] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  const clientRef = useRef<BackendClient | null>(null)
  const urlRef = useRef<string | null>(null)

  const replaceUrl = useCallback((next: string | null): void => {
    if (urlRef.current) URL.revokeObjectURL(urlRef.current)
    urlRef.current = next
    setFrameUrl(next)
  }, [])

  const clearOutput = useCallback((): void => {
    replaceUrl(null)
    setResult(EMPTY_RESULT)
    setFps(null)
  }, [replaceUrl])

  const stop = useCallback((): void => {
    clientRef.current?.stop()
    clientRef.current = null
    clearOutput()
    setError(null)
    setState('idle')
  }, [clearOutput])

  const start = useCallback(
    (videoId: string): void => {
      clientRef.current?.stop()
      clearOutput()
      setError(null)
      setState('connecting')

      const client = createBackendClient()
      clientRef.current = client
      const current = (): boolean => clientRef.current === client

      client.start(videoId, {
        onStatus: (status) => {
          if (!current()) return
          if (status === 'started') {
            setState('live')
          } else {
            clearOutput()
            // An error that preceded "ended" must stay visible.
            setState((prev) => (prev === 'error' ? prev : status === 'stopped' ? 'idle' : 'ended'))
          }
        },
        onFrame: (frame) => {
          if (!current()) {
            URL.revokeObjectURL(frame.imageUrl)
            return
          }
          replaceUrl(frame.imageUrl)
          setResult(frame.result)
          setFps(frame.fps)
          setState('live')
        },
        onError: (message) => {
          if (!current()) return
          clearOutput()
          setError(message)
          setState('error')
        }
      })
    },
    [clearOutput, replaceUrl]
  )

  useEffect(
    () => () => {
      clientRef.current?.stop()
      clientRef.current = null
      if (urlRef.current) URL.revokeObjectURL(urlRef.current)
      urlRef.current = null
    },
    []
  )

  return { state, result, fps, frameUrl, error, start, stop }
}
