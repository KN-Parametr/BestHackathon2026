import { Badge } from '@/components/ui/badge'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card'
import { Skeleton } from '@/components/ui/skeleton'
import type { DetectionStatus } from '@/hooks/useDetection'

interface VideoPanelsProps {
  previewUrl: string | null
  /** Base64 JPEG (no prefix) of the latest annotated frame. Boxes are already burned in. */
  image: string | null
  fps: number | null
  emergency: boolean
  status: DetectionStatus
}

// Both panels share the available height equally, so the page never needs to scroll.
// Each video is as tall as its panel allows and keeps a 16:9 ratio.
const panelClass = 'min-h-0 flex-1 gap-2 rounded-2xl border-0 py-3 shadow-none'
const frameClass = 'aspect-video h-full max-w-full rounded-xl'

const placeholders: Record<DetectionStatus, string> = {
  idle: 'Annotated stream will appear here once analysis starts',
  connecting: 'Connecting to the backend…',
  running: 'Waiting for the first frame…',
  ended: 'Analysis finished',
  error: 'Analysis stopped because of an error'
}

export function VideoPanels({
  previewUrl,
  image,
  fps,
  emergency,
  status
}: VideoPanelsProps): React.JSX.Element {
  return (
    <div className="flex min-h-0 flex-1 flex-col gap-3">
      <Card className={panelClass}>
        <CardHeader className="px-4">
          <CardTitle className="text-sm font-semibold">Original</CardTitle>
        </CardHeader>
        <CardContent className="flex min-h-0 flex-1 justify-center px-4">
          {previewUrl ? (
            <video
              key={previewUrl}
              src={previewUrl}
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
          <CardTitle className="text-sm font-semibold">Annotated</CardTitle>
        </CardHeader>
        <CardContent className="flex min-h-0 flex-1 justify-center px-4">
          {image ? (
            <div className={`${frameClass} relative overflow-hidden bg-black`}>
              <img
                src={`data:image/jpeg;base64,${image}`}
                alt="Annotated frame"
                className="h-full w-full object-contain"
              />
              <div className="absolute top-2 left-2 flex gap-2">
                <Badge variant={emergency ? 'destructive' : 'secondary'}>
                  {emergency ? 'Emergency active' : 'No emergency'}
                </Badge>
                <Badge variant="secondary">
                  {fps !== null ? `${fps.toFixed(1)} FPS` : '– FPS'}
                </Badge>
              </div>
            </div>
          ) : (
            <div className={`${frameClass} relative overflow-hidden border border-dashed`}>
              <Skeleton className="absolute inset-0 rounded-none" />
              <p className="text-muted-foreground absolute inset-0 flex items-center justify-center px-4 text-center text-sm">
                {placeholders[status]}
              </p>
            </div>
          )}
        </CardContent>
      </Card>
    </div>
  )
}
