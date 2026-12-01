import { useState } from 'react'
import { AppSidebar } from '@renderer/components/app-sidebar'
import { VideoPanels } from '@renderer/components/video-panels'
import { Separator } from '@renderer/components/ui/separator'
import { SidebarInset, SidebarProvider, SidebarTrigger } from '@renderer/components/ui/sidebar'
import { TooltipProvider } from '@renderer/components/ui/tooltip'
import type { PickedVideo } from '../../shared/api'
import { EMPTY_RESULT, type FrameResult } from '../../shared/contract'

function App(): React.JSX.Element {
  const [video, setVideo] = useState<PickedVideo | null>(null)
  // Results and FPS stay empty until a backend client is wired in; never show stale values.
  const result: FrameResult = EMPTY_RESULT
  const fps: number | null = null

  const pickVideo = async (): Promise<void> => {
    const picked = await window.api.pickVideo()
    if (picked) setVideo(picked)
  }

  return (
    <TooltipProvider>
      <SidebarProvider>
        <AppSidebar video={video} result={result} fps={fps} onPickVideo={pickVideo} />
        <SidebarInset>
          <header className="flex h-12 items-center gap-2 border-b px-4">
            <SidebarTrigger />
            <Separator orientation="vertical" className="h-4" />
            <span className="text-sm font-medium">Live view</span>
          </header>
          <div className="p-4">
            <VideoPanels video={video} />
          </div>
        </SidebarInset>
      </SidebarProvider>
    </TooltipProvider>
  )
}

export default App
