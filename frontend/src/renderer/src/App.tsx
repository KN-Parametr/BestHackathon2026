import { useState } from 'react'
import { AppSidebar } from '@renderer/components/app-sidebar'
import { VideoPanels } from '@renderer/components/video-panels'
import { SidebarInset, SidebarProvider } from '@renderer/components/ui/sidebar'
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
      <SidebarProvider className="h-svh min-h-0 overflow-hidden">
        <AppSidebar video={video} result={result} fps={fps} onPickVideo={pickVideo} />
        <SidebarInset className="min-h-0 overflow-hidden">
          <div className="flex h-full min-h-0 flex-col p-4">
            <VideoPanels video={video} />
          </div>
        </SidebarInset>
      </SidebarProvider>
    </TooltipProvider>
  )
}

export default App
