import { Card, CardContent, CardHeader, CardTitle } from '@renderer/components/ui/card'
import { Skeleton } from '@renderer/components/ui/skeleton'
import type { PickedVideo } from '../../../shared/api'

interface VideoPanelsProps {
  video: PickedVideo | null
}

export function VideoPanels({ video }: VideoPanelsProps): React.JSX.Element {
  return (
    <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
      <Card>
        <CardHeader>
          <CardTitle>Original</CardTitle>
        </CardHeader>
        <CardContent>
          {video ? (
            <video
              key={video.url}
              src={video.url}
              controls
              className="aspect-video w-full rounded-md bg-black object-contain"
            />
          ) : (
            <div className="text-muted-foreground flex aspect-video items-center justify-center rounded-md border border-dashed text-sm">
              Select an MP4 file to start
            </div>
          )}
        </CardContent>
      </Card>

      <Card>
        <CardHeader>
          <CardTitle>Annotated (YOLO)</CardTitle>
        </CardHeader>
        <CardContent>
          {/* TODO: render the annotated stream once the backend transport is agreed. */}
          <div className="relative aspect-video overflow-hidden rounded-md border border-dashed">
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
