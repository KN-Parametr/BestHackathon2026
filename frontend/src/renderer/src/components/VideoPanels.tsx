import { useEffect, useRef } from 'react'
import { Card, CardContent, CardHeader, CardTitle } from '@renderer/components/ui/card'
import { Skeleton } from '@renderer/components/ui/skeleton'
import type { DetectionState } from '@renderer/hooks/useDetection'
import type { PickedVideo } from '../../../shared/api'

interface VideoPanelsProps {
  video: PickedVideo | null
  /** Plays the original video from the start while true, pauses it otherwise. */
  playing: boolean
  state: DetectionState
  frameUrl: string | null
  error: string | null
}

// Both panels share the available height equally, so the page never needs to scroll.
// Each video is as tall as its panel allows and keeps a 16:9 ratio.
const panelClass = 'min-h-0 flex-1 gap-2 rounded-2xl border-0 py-3 shadow-none'
const frameClass = 'aspect-video h-full max-w-full rounded-xl'

function placeholderText(state: DetectionState, error: string | null): string {
  switch (state) {
    case 'connecting':
      return 'Connecting to backend…'
    case 'live':
      return 'Waiting for the first frame…'
    case 'ended':
      return 'Analysis finished'
    case 'error':
      return error ?? 'Analysis failed'
    default:
      return 'Press Start analysis to stream annotated frames'
  }
}

export function VideoPanels({
  video,
  playing,
  state,
  frameUrl,
  error
}: VideoPanelsProps): React.JSX.Element {
  const videoRef = useRef<HTMLVideoElement>(null)

  useEffect(() => {
    const el = videoRef.current
    if (!el) return
    if (playing) {
      el.currentTime = 0
      el.play().catch(() => undefined)
    } else {
      el.pause()
    }
  }, [playing])

  return (
    <div className="flex min-h-0 flex-1 flex-col gap-3">
      <Card className={panelClass}>
        <CardHeader className="px-4">
          <CardTitle className="text-sm font-semibold">Original</CardTitle>
        </CardHeader>
        <CardContent className="flex min-h-0 flex-1 justify-center px-4">
          {video ? (
            <video
              ref={videoRef}
              key={video.url}
              src={video.url}
              controls
              className={`${frameClass} bg-black object-contain`}
            />
          ) : (
            <div
              className={`${frameClass} text-muted-foreground flex items-center justify-center border border-dashed text-sm`}
            >
              Select an MP4 file to start
            </div>
          )}
        </CardContent>
      </Card>

      <Card className={panelClass}>
        <CardHeader className="px-4">
          <CardTitle className="text-sm font-semibold">Annotated (YOLO)</CardTitle>
        </CardHeader>
        <CardContent className="flex min-h-0 flex-1 justify-center px-4">
          {frameUrl ? (
            <img
              src={frameUrl}
              alt="Annotated video frame"
              className={`${frameClass} bg-black object-contain`}
            />
          ) : (
            <div className={`${frameClass} relative overflow-hidden border border-dashed`}>
              <Skeleton className="absolute inset-0 rounded-none" />
              <p
                className={`absolute inset-0 flex items-center justify-center px-4 text-center text-sm ${state === 'error' ? 'text-destructive' : 'text-muted-foreground'}`}
              >
                {placeholderText(state, error)}
              </p>
            </div>
          )}
        </CardContent>
      </Card>
    </div>
  )
}
