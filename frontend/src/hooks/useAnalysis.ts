import { useCallback, useEffect, useRef, useState } from 'react'
import { toast } from 'sonner'
import { createBackendClient, type FrameMeta } from '@/services/backend.client'
import { EMPTY_RESULT, type FrameResult, type UploadedVideo } from '@/shared/contract'

export type Phase = 'idle' | 'uploading' | 'ready' | 'starting' | 'running'

export interface Analysis {
  phase: Phase
  fileName: string | null
  uploadProgress: number
  video: UploadedVideo | null
  frame: FrameMeta | null
  result: FrameResult
  fps: number | null
  upload: (file: File) => void
  start: () => void
  stop: () => void
}

interface Latest {
  frame: FrameMeta | null
  result: FrameResult
  fps: number | null
}

const isMp4 = (file: File): boolean =>
  file.type === 'video/mp4' || (file.type === '' && file.name.toLowerCase().endsWith('.mp4'))

const message = (e: unknown): string => (e instanceof Error ? e.message : String(e))

export function useAnalysis(): Analysis {
  const [client] = useState(createBackendClient)
  const [phase, setPhase] = useState<Phase>('idle')
  const [fileName, setFileName] = useState<string | null>(null)
  const [uploadProgress, setUploadProgress] = useState(0)
  const [video, setVideo] = useState<UploadedVideo | null>(null)
  const [latest, setLatest] = useState<Latest>({ frame: null, result: EMPTY_RESULT, fps: null })

  // Frames can arrive faster than React should render: keep only the newest one per animation frame.
  const pending = useRef<Latest | null>(null)
  const raf = useRef<number | null>(null)
  // Incremented on every stop/start/new upload so late callbacks of an older run are ignored.
  const generation = useRef(0)

  const cancelPending = useCallback(() => {
    pending.current = null
    if (raf.current !== null) cancelAnimationFrame(raf.current)
    raf.current = null
  }, [])

  const clearResults = useCallback(() => {
    cancelPending()
    setLatest({ frame: null, result: EMPTY_RESULT, fps: null })
  }, [cancelPending])

  useEffect(
    () => () => {
      cancelPending()
      client.stop()
    },
    [client, cancelPending]
  )

  const upload = useCallback(
    (file: File) => {
      if (!isMp4(file)) {
        toast.error('Wrong file type', { description: 'Please choose an MP4 video (.mp4).' })
        return
      }
      client.stop()
      const gen = ++generation.current
      clearResults()
      setVideo(null)
      setFileName(file.name)
      setUploadProgress(0)
      setPhase('uploading')

      client
        .upload(file, (p) => {
          if (gen === generation.current) setUploadProgress(p)
        })
        .then((uploaded) => {
          if (gen !== generation.current) return
          setVideo(uploaded)
          setUploadProgress(100)
          setPhase('ready')
          toast.success('Upload complete', { description: file.name })
        })
        .catch((e: unknown) => {
          if (gen !== generation.current) return
          setFileName(null)
          setPhase('idle')
          toast.error('Upload failed', { description: message(e) })
        })
    },
    [client, clearResults]
  )

  const finishRun = useCallback(() => {
    clearResults()
    setPhase('ready')
  }, [clearResults])

  const start = useCallback(() => {
    if (!video) return
    const gen = ++generation.current
    clearResults()
    setPhase('starting')

    const alive = (): boolean => gen === generation.current
    const flush = (): void => {
      raf.current = null
      const p = pending.current
      pending.current = null
      if (p && alive()) setLatest(p)
    }
    const queue = (patch: Partial<Latest>): void => {
      if (!alive()) return
      pending.current = {
        ...(pending.current ?? { frame: null, result: EMPTY_RESULT, fps: null }),
        ...patch
      }
      if (raf.current === null) raf.current = requestAnimationFrame(flush)
    }

    // A frame, its result and its FPS arrive together and are merged into one render.
    client
      .start(video.video_id, {
        onFrame: (frame) => queue({ frame }),
        onResult: (result) => queue({ result }),
        onFps: (fps) => queue({ fps }),
        onError: (msg) => {
          if (!alive()) return
          finishRun()
          toast.error('Analysis error', { description: msg })
        },
        onEnd: () => {
          if (!alive()) return
          finishRun()
          toast.info('Analysis finished')
        }
      })
      .then(() => {
        if (alive()) setPhase('running')
      })
      .catch((e: unknown) => {
        if (!alive()) return
        finishRun()
        toast.error('Could not start analysis', { description: message(e) })
      })
  }, [client, video, clearResults, finishRun])

  const stop = useCallback(() => {
    generation.current++
    client.stop()
    clearResults()
    setPhase(video ? 'ready' : 'idle')
  }, [client, video, clearResults])

  const { frame, result, fps } = latest
  return { phase, fileName, uploadProgress, video, frame, result, fps, upload, start, stop }
}
