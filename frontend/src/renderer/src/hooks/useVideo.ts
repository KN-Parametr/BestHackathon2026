import { useState } from 'react'
import { pickVideo } from '@renderer/services/video.service'
import type { PickedVideo } from '../../../shared/api'

export function useVideo(): { video: PickedVideo | null; pickVideo: () => Promise<void> } {
  const [video, setVideo] = useState<PickedVideo | null>(null)

  const pick = async (): Promise<void> => {
    const picked = await pickVideo()
    if (picked) setVideo(picked)
  }

  return { video, pickVideo: pick }
}
