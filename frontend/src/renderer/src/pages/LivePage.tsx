import { AppSidebar } from '@renderer/components/AppSidebar'
import { VideoPanels } from '@renderer/components/VideoPanels'
import { SidebarInset } from '@renderer/components/ui/sidebar'
import { useDetection } from '@renderer/hooks/useDetection'
import { useVideo } from '@renderer/hooks/useVideo'

export function LivePage(): React.JSX.Element {
  const { video, pickVideo } = useVideo()
  const { result, fps } = useDetection()

  return (
    <>
      <AppSidebar video={video} result={result} fps={fps} onPickVideo={pickVideo} />
      <SidebarInset className="min-h-0 overflow-hidden">
        <div className="flex h-full min-h-0 flex-col p-4">
          <VideoPanels video={video} />
        </div>
      </SidebarInset>
    </>
  )
}
