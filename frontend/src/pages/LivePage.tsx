import { AlertCircle } from 'lucide-react'
import { AppSidebar } from '@/components/AppSidebar'
import { VideoPanels } from '@/components/VideoPanels'
import { Alert, AlertDescription, AlertTitle } from '@/components/ui/alert'
import { SidebarInset } from '@/components/ui/sidebar'
import { useBackendHealth } from '@/hooks/useBackendHealth'
import { useDetection } from '@/hooks/useDetection'
import { useVideo } from '@/hooks/useVideo'

export function LivePage(): React.JSX.Element {
  const detection = useDetection()
  const video = useVideo(detection.reset)
  const backend = useBackendHealth()

  const error = video.error ?? detection.error

  return (
    <>
      <AppSidebar video={video} detection={detection} backend={backend} />
      <SidebarInset className="min-h-0 overflow-hidden">
        <div className="flex h-full min-h-0 flex-col gap-3 p-4">
          {error && (
            <Alert variant="destructive">
              <AlertCircle />
              <AlertTitle>Error</AlertTitle>
              <AlertDescription>{error}</AlertDescription>
            </Alert>
          )}
          <VideoPanels
            previewUrl={video.previewUrl}
            image={detection.image}
            fps={detection.fps}
            emergency={detection.result.emergency_active}
            status={detection.status}
          />
        </div>
      </SidebarInset>
    </>
  )
}
