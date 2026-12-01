import { Film, Loader2, Play, Square } from 'lucide-react'
import { ThemeSwitch } from '@renderer/components/ThemeSwitch'
import { Badge } from '@renderer/components/ui/badge'
import { Button } from '@renderer/components/ui/button'
import {
  Sidebar,
  SidebarContent,
  SidebarFooter,
  SidebarGroup,
  SidebarGroupContent,
  SidebarGroupLabel,
  SidebarHeader
} from '@renderer/components/ui/sidebar'
import { Progress } from '@renderer/components/ui/progress'
import { Tooltip, TooltipContent, TooltipTrigger } from '@renderer/components/ui/tooltip'
import type { DetectionState } from '@renderer/hooks/useDetection'
import type { UploadState } from '@renderer/hooks/useVideo'
import type { PickedVideo } from '../../../shared/api'
import type { FrameResult } from '../../../shared/contract'

interface AppSidebarProps {
  video: PickedVideo | null
  upload: UploadState
  result: FrameResult
  fps: number | null
  state: DetectionState
  error: string | null
  onPickVideo: () => void
  onStart: () => void
  onStop: () => void
}

const BACKEND_LABEL: Record<DetectionState, string> = {
  idle: 'Not connected',
  connecting: 'Connecting',
  live: 'Live',
  ended: 'Ended',
  error: 'Error'
}

export function AppSidebar({
  video,
  upload,
  result,
  fps,
  state,
  error,
  onPickVideo,
  onStart,
  onStop
}: AppSidebarProps): React.JSX.Element {
  const fileName = video?.path.split(/[\\/]/).pop()

  return (
    <Sidebar collapsible="none" className="h-full w-64 border-r">
      <SidebarHeader>
        <h1 className="px-2 py-1 text-lg font-semibold tracking-tight">
          Emergency Vehicle Detection
        </h1>
      </SidebarHeader>

      <SidebarContent className="overflow-hidden">
        <SidebarGroup>
          <SidebarGroupLabel>Video</SidebarGroupLabel>
          <SidebarGroupContent className="flex flex-col gap-2 px-2">
            <Button onClick={onPickVideo}>
              <Film />
              Select MP4
            </Button>
            {video && fileName ? (
              <Tooltip>
                <TooltipTrigger asChild>
                  <p className="text-muted-foreground truncate text-sm">{fileName}</p>
                </TooltipTrigger>
                <TooltipContent side="right">{video.path}</TooltipContent>
              </Tooltip>
            ) : (
              <p className="text-muted-foreground text-sm">No video selected</p>
            )}
            {upload.status === 'uploading' && (
              <div className="flex flex-col gap-1">
                <Progress value={upload.percent} />
                <p className="text-muted-foreground text-sm">Uploading… {upload.percent}%</p>
              </div>
            )}
            {state === 'live' ? (
              <Button variant="destructive" onClick={onStop}>
                <Square />
                Stop analysis
              </Button>
            ) : state === 'connecting' ? (
              <Button variant="destructive" onClick={onStop}>
                <Loader2 className="animate-spin" />
                Connecting…
              </Button>
            ) : (
              <Button disabled={upload.status !== 'ready'} onClick={onStart}>
                <Play />
                Start analysis
              </Button>
            )}
            {upload.status === 'error' && (
              <p className="text-destructive/80 text-sm">{upload.message}</p>
            )}
            {error && <p className="text-destructive/80 text-sm">{error}</p>}
          </SidebarGroupContent>
        </SidebarGroup>

        <SidebarGroup>
          <SidebarGroupLabel>Detection</SidebarGroupLabel>
          <SidebarGroupContent className="flex flex-col gap-2 px-2">
            <div className="flex items-center justify-between text-sm">
              <span>Status</span>
              <Badge variant={result.emergency_active ? 'destructive' : 'secondary'}>
                {result.emergency_active ? 'Emergency active' : 'No emergency'}
              </Badge>
            </div>
            <div className="flex items-center justify-between text-sm">
              <span>Vehicles</span>
              <Badge variant="secondary">{result.vehicles.length}</Badge>
            </div>
            <div className="flex items-center justify-between text-sm">
              <span>Pipeline FPS</span>
              <Badge variant="secondary">{fps ?? '–'}</Badge>
            </div>
          </SidebarGroupContent>
        </SidebarGroup>
      </SidebarContent>

      <SidebarFooter>
        <div className="flex flex-col gap-3 px-2">
          <div className="flex items-center justify-between text-sm">
            <span>Backend</span>
            <Badge variant={state === 'error' ? 'destructive' : 'secondary'}>
              {BACKEND_LABEL[state]}
            </Badge>
          </div>
          <div className="flex items-center justify-between text-sm">
            <span>Theme</span>
            <ThemeSwitch />
          </div>
        </div>
      </SidebarFooter>
    </Sidebar>
  )
}
