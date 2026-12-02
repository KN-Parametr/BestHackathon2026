import { useCallback, useEffect, useRef, useState } from 'react'
import { uploadVideo } from '@/services/backend.client'
import type { VideoInfo } from '@/shared/contract'

export interface UseVideo {
  /** Object URL for the local preview, or null. */
  previewUrl: string | null
  fileName: string | null
  /** Set once the backend accepted the upload. */
  videoInfo: VideoInfo | null
  uploading: boolean
  progress: number
  error: string | null
  /** Opens the native file picker. */
  pickFile: () => void
  /** Props for the hidden <input type="file">. */
  inputProps: {
    ref: React.RefObject<HTMLInputElement | null>
    type: 'file'
    accept: string
    className: string
    onChange: (e: React.ChangeEvent<HTMLInputElement>) => void
  }
}

/**
 * Picks an MP4, previews it locally and uploads it. `onNewFile` fires before a new file is
 * processed so that results of the previous one can be cleared.
 */
export function useVideo(onNewFile: () => void): UseVideo {
  const inputRef = useRef<HTMLInputElement>(null)
  const abortRef = useRef<AbortController | null>(null)
  const [previewUrl, setPreviewUrl] = useState<string | null>(null)
  const [fileName, setFileName] = useState<string | null>(null)
  const [videoInfo, setVideoInfo] = useState<VideoInfo | null>(null)
  const [uploading, setUploading] = useState(false)
  const [progress, setProgress] = useState(0)
  const [error, setError] = useState<string | null>(null)

  // Revoke the previous preview URL when it is replaced or on unmount.
  useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl)
    }
  }, [previewUrl])

  // Abort an in-flight upload only on unmount. This must not depend on previewUrl:
  // picking a file changes previewUrl and would otherwise abort the new upload.
  useEffect(() => {
    return () => abortRef.current?.abort()
  }, [])

  const onChange = useCallback(
    (e: React.ChangeEvent<HTMLInputElement>) => {
      const file = e.target.files?.[0]
      e.target.value = '' // allow re-selecting the same file
      if (!file) return

      abortRef.current?.abort()
      onNewFile()
      setVideoInfo(null)
      setProgress(0)
      setError(null)

      const isMp4 = file.type === 'video/mp4' || file.name.toLowerCase().endsWith('.mp4')
      if (!isMp4) {
        setPreviewUrl(null)
        setFileName(null)
        setError('Wrong file type: please select an MP4 video')
        return
      }

      setPreviewUrl(URL.createObjectURL(file))
      setFileName(file.name)
      setUploading(true)

      const controller = new AbortController()
      abortRef.current = controller
      uploadVideo(file, setProgress, controller.signal)
        .then((info) => {
          if (controller.signal.aborted) return
          setVideoInfo(info)
          setProgress(100)
        })
        .catch((err: unknown) => {
          if (controller.signal.aborted) return
          const message = err instanceof Error ? err.message : 'Upload failed'
          setError(message)
        })
        .finally(() => {
          if (abortRef.current === controller) setUploading(false)
        })
    },
    [onNewFile]
  )

  const pickFile = useCallback(() => inputRef.current?.click(), [])

  return {
    previewUrl,
    fileName,
    videoInfo,
    uploading,
    progress,
    error,
    pickFile,
    inputProps: { ref: inputRef, type: 'file', accept: 'video/mp4', className: 'hidden', onChange }
  }
}
