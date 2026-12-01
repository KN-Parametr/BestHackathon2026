import { Card, CardContent, CardHeader, CardTitle } from '@renderer/components/ui/card'
import { Skeleton } from '@renderer/components/ui/skeleton'
import type { PickedVideo } from '../../../shared/api'

interface VideoPanelsProps {
  video: PickedVideo | null
}

// Both panels share the available height equally, so the page never needs to scroll.
// Each video is as tall as its panel allows and keeps a 16:9 ratio.
const panelClass = 'min-h-0 flex-1 gap-2 rounded-2xl border-0 py-3 shadow-none'
const frameClass = 'aspect-video h-full max-w-full rounded-xl'

export function VideoPanels({ video }: VideoPanelsProps): React.JSX.Element {
  return (
    <div className="flex min-h-0 flex-1 flex-col gap-3">
      <Card className={panelClass}>
        <CardHeader className="px-4">
          <CardTitle className="text-sm font-semibold">Original</CardTitle>
        </CardHeader>
        <CardContent className="flex min-h-0 flex-1 justify-center px-4">
          {video ? (
            <video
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
          {/* TODO: render the annotated stream once the backend transport is agreed. */}
          <div className={`${frameClass} relative overflow-hidden border border-dashed`}>
            <Skeleton className="absolute inset-0 rounded-none" />
            <p className="text-muted-foreground absolute inset-0 flex items-center justify-center px-4 text-center text-sm">
              Annotated stream will appear here once the backend is connected
            </p>
          </div>
        </CardContent>
      </Card>
    </div>
  )
}
