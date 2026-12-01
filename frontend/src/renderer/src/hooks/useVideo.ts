import { useCallback, useEffect, useRef, useState } from 'react'
import { pickVideo } from '@renderer/services/video.service'
import {
  deleteVideo,
  isAbort,
  uploadVideo,
  type UploadHandle
} from '@renderer/services/upload.service'
import type { PickedVideo } from '../../../shared/api'

export type UploadState =
  | { status: 'idle' }
  | { status: 'uploading'; percent: number }
  | { status: 'ready'; videoId: string }
  | { status: 'error'; message: string }

export interface VideoController {
  video: PickedVideo | null
  upload: UploadState
  /** Picks a file and uploads it. `beforeReplace` runs first (e.g. stop analysis) once a file is chosen. */
  pickVideo: (beforeReplace?: () => void) => Promise<void>
}

/** Owns the picked video and its backend upload; ignores late events from replaced uploads. */
export function useVideo(): VideoController {
  const [video, setVideo] = useState<PickedVideo | null>(null)
  const [upload, setUpload] = useState<UploadState>({ status: 'idle' })
  const handleRef = useRef<UploadHandle | null>(null)
  const videoIdRef = useRef<string | null>(null)

  const discardCurrent = useCallback((): void => {
    handleRef.current?.abort()
    handleRef.current = null
    const old = videoIdRef.current
    videoIdRef.current = null
    if (old) void deleteVideo(old)
  }, [])

  const pick = useCallback(
    async (beforeReplace?: () => void): Promise<void> => {
      const picked = await pickVideo()
      if (!picked) return
      beforeReplace?.()
      discardCurrent()
      setVideo(picked)
      setUpload({ status: 'uploading', percent: 0 })

      const name = picked.path.split(/[\\/]/).pop() ?? 'video.mp4'
      const handle = uploadVideo(picked.url, name, (percent) => {
        if (handleRef.current === handle) setUpload({ status: 'uploading', percent })
      })
      handleRef.current = handle

      try {
        const videoId = await handle.promise
        if (handleRef.current !== handle) {
          void deleteVideo(videoId)
          return
        }
        handleRef.current = null
        videoIdRef.current = videoId
        setUpload({ status: 'ready', videoId })
      } catch (e) {
        if (handleRef.current !== handle || isAbort(e)) return
        handleRef.current = null
        setUpload({
          status: 'error',
          message: e instanceof Error ? e.message : 'Upload failed'
        })
      }
    },
    [discardCurrent]
  )

  useEffect(() => () => handleRef.current?.abort(), [])

  return { video, upload, pickVideo: pick }
}
