import { AppSidebar } from '@renderer/components/AppSidebar'
import { VideoPanels } from '@renderer/components/VideoPanels'
import { SidebarInset } from '@renderer/components/ui/sidebar'
import { useDetection } from '@renderer/hooks/useDetection'
import { useVideo } from '@renderer/hooks/useVideo'

export function LivePage(): React.JSX.Element {
  const { video, pickVideo } = useVideo()
  const { state, result, fps, frameUrl, error, start, stop } = useDetection()

  const handlePick = async (): Promise<void> => {
    // A different video must never be analyzed against the old stream.
    if (state === 'connecting' || state === 'live') stop()
    await pickVideo()
  }

  return (
    <>
      <AppSidebar
        video={video}
        result={result}
        fps={fps}
        state={state}
        error={error}
        onPickVideo={handlePick}
        onStart={() => video && start(video.path)}
        onStop={stop}
      />
      <SidebarInset className="min-h-0 overflow-hidden">
        <div className="flex h-full min-h-0 flex-col p-4">
          <VideoPanels
            video={video}
            playing={state === 'live'}
            state={state}
            frameUrl={frameUrl}
            error={error}
          />
        </div>
      </SidebarInset>
    </>
  )
}
