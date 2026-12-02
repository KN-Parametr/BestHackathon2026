import { Film, Play, Square } from 'lucide-react'
import { ThemeSwitch } from '@/components/ThemeSwitch'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Progress } from '@/components/ui/progress'
import {
  Sidebar,
  SidebarContent,
  SidebarFooter,
  SidebarGroup,
  SidebarGroupContent,
  SidebarGroupLabel,
  SidebarHeader
} from '@/components/ui/sidebar'
import { Tooltip, TooltipContent, TooltipTrigger } from '@/components/ui/tooltip'
import type { BackendHealth } from '@/hooks/useBackendHealth'
import type { DetectionStatus, UseDetection } from '@/hooks/useDetection'
import type { UseVideo } from '@/hooks/useVideo'

interface AppSidebarProps {
  video: UseVideo
  detection: UseDetection
  backend: BackendHealth
}

const statusLabel: Record<DetectionStatus, string> = {
  idle: 'Idle',
  connecting: 'Connecting',
  running: 'Running',
  ended: 'Finished',
  error: 'Error'
}

const fmtBox = (b: number[]): string => `[${b.map((n) => Math.round(n)).join(', ')}]`

export function AppSidebar({ video, detection, backend }: AppSidebarProps): React.JSX.Element {
  const { status, result, fps } = detection
  const busy = status === 'connecting' || status === 'running'
  const canStart = video.videoInfo !== null && !video.uploading && !busy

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
            <input {...video.inputProps} />
            <Button onClick={video.pickFile} disabled={video.uploading || busy}>
              <Film />
              Upload MP4
            </Button>
            {video.fileName ? (
              <Tooltip>
                <TooltipTrigger asChild>
                  <p className="text-muted-foreground truncate text-sm">{video.fileName}</p>
                </TooltipTrigger>
                <TooltipContent side="right">{video.fileName}</TooltipContent>
              </Tooltip>
            ) : (
              <p className="text-muted-foreground text-sm">No video selected</p>
            )}
            {(video.uploading || video.videoInfo) && (
              <div className="flex flex-col gap-1">
                <Progress value={video.progress} />
                <p className="text-muted-foreground text-xs">
                  {video.uploading ? `Uploading… ${video.progress}%` : 'Uploaded'}
                </p>
              </div>
            )}
            {busy ? (
              <Button variant="destructive" onClick={detection.stop}>
                <Square />
                Stop
              </Button>
            ) : (
              <Button
                disabled={!canStart}
                onClick={() => video.videoInfo && void detection.start(video.videoInfo.video_id)}
              >
                <Play />
                Start analyzing
              </Button>
            )}
          </SidebarGroupContent>
        </SidebarGroup>

        <SidebarGroup className="min-h-0 flex-1">
          <SidebarGroupLabel>Detection</SidebarGroupLabel>
          <SidebarGroupContent className="flex min-h-0 flex-col gap-2 px-2">
            <div className="flex items-center justify-between text-sm">
              <span>Status</span>
              <Badge variant={status === 'error' ? 'destructive' : 'secondary'}>
                {statusLabel[status]}
              </Badge>
            </div>
            <div className="flex items-center justify-between text-sm">
              <span>Emergency</span>
              <Badge variant={result.emergency_active ? 'destructive' : 'secondary'}>
                {result.emergency_active ? 'Emergency active' : 'No emergency'}
              </Badge>
            </div>
            <div className="flex items-center justify-between text-sm">
              <span>Pipeline FPS</span>
              <Badge variant="secondary">{fps !== null ? fps.toFixed(1) : '–'}</Badge>
            </div>
            <div className="flex items-center justify-between text-sm">
              <span>Vehicles</span>
              <Badge variant="secondary">{result.vehicles.length}</Badge>
            </div>
            <ul className="flex min-h-0 flex-col gap-1 overflow-y-auto text-xs">
              {result.vehicles.map((v, i) => (
                <li key={i} className="bg-muted rounded-lg px-2 py-1">
                  <div className="font-medium">
                    Vehicle {i + 1} · {Math.round(v.confidence * 100)}%
                  </div>
                  <div className="text-muted-foreground">box {fmtBox(v.box_2d)}</div>
                  {v.lightbar_box_2d && (
                    <div className="text-muted-foreground">
                      lightbar {fmtBox(v.lightbar_box_2d)}
                    </div>
                  )}
                </li>
              ))}
            </ul>
          </SidebarGroupContent>
        </SidebarGroup>
      </SidebarContent>

      <SidebarFooter>
        <div className="flex flex-col gap-3 px-2">
          <div className="flex items-center justify-between text-sm">
            <span>Backend</span>
            <Badge variant={backend.state === 'down' ? 'destructive' : 'secondary'}>
              {backend.state === 'up'
                ? `Connected (${backend.adapter})`
                : backend.state === 'down'
                  ? 'Unreachable'
                  : 'Checking…'}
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
