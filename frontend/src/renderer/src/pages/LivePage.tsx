import { AppSidebar } from '@renderer/components/AppSidebar'
import { VideoPanels } from '@renderer/components/VideoPanels'
import { SidebarInset } from '@renderer/components/ui/sidebar'
import { useDetection } from '@renderer/hooks/useDetection'
import { useVideo } from '@renderer/hooks/useVideo'

export function LivePage(): React.JSX.Element {
  const { video, upload, pickVideo } = useVideo()
  const { state, result, fps, frameUrl, error, start, stop } = useDetection()

  const handlePick = (): Promise<void> =>
    // A different video must never be analyzed against the old stream.
    pickVideo(() => {
      if (state === 'connecting' || state === 'live') stop()
    })

  return (
    <>
      <AppSidebar
        video={video}
        upload={upload}
        result={result}
        fps={fps}
        state={state}
        error={error}
        onPickVideo={handlePick}
        onStart={() => upload.status === 'ready' && start(upload.videoId)}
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
