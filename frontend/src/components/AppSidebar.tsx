import { useRef } from 'react'
import { Loader2, Play, Square, Upload } from 'lucide-react'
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
import type { Analysis } from '@/hooks/useAnalysis'

const STATUS_LABEL: Record<Analysis['phase'], string> = {
  idle: 'No video',
  uploading: 'Uploading',
  ready: 'Ready',
  starting: 'Starting',
  running: 'Analyzing'
}

export function AppSidebar({ analysis }: { analysis: Analysis }): React.JSX.Element {
  const { phase, fileName, uploadProgress, video, result, fps, upload, start, stop } = analysis
  const inputRef = useRef<HTMLInputElement>(null)
  const analyzing = phase === 'starting' || phase === 'running'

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
            <input
              ref={inputRef}
              type="file"
              accept="video/mp4"
              className="hidden"
              onChange={(e) => {
                const file = e.target.files?.[0]
                e.target.value = '' // allow re-selecting the same file
                if (file) upload(file)
              }}
            />
            <Button disabled={phase === 'uploading'} onClick={() => inputRef.current?.click()}>
              {phase === 'uploading' ? <Loader2 className="animate-spin" /> : <Upload />}
              Upload MP4
            </Button>
            <p className="text-muted-foreground truncate text-sm" title={fileName ?? undefined}>
              {fileName ?? 'No video selected'}
            </p>
            {phase === 'uploading' && (
              <div className="flex flex-col gap-1">
                <Progress value={uploadProgress} aria-label="Upload progress" />
                <span className="text-muted-foreground text-xs">{uploadProgress}%</span>
              </div>
            )}
            {video && phase !== 'uploading' && (
              <p className="text-muted-foreground text-xs">
                {video.width}x{video.height} · {Math.round(video.fps * 10) / 10} fps ·{' '}
                {video.frame_count} frames
              </p>
            )}

            {analyzing ? (
              <Button variant="destructive" onClick={stop}>
                <Square />
                Stop
              </Button>
            ) : (
              <Button disabled={phase !== 'ready'} onClick={start}>
                <Play />
                Start analyzing
              </Button>
            )}
          </SidebarGroupContent>
        </SidebarGroup>

        <SidebarGroup>
          <SidebarGroupLabel>Detection</SidebarGroupLabel>
          <SidebarGroupContent className="flex flex-col gap-2 px-2">
            <div className="flex items-center justify-between text-sm">
              <span>Status</span>
              <Badge variant="secondary">{STATUS_LABEL[phase]}</Badge>
            </div>
            <div className="flex items-center justify-between text-sm">
              <span>Emergency</span>
              <Badge variant={result.emergency_active ? 'destructive' : 'secondary'}>
                {result.emergency_active ? 'Active' : 'None'}
              </Badge>
            </div>
            <div className="flex items-center justify-between text-sm">
              <span>Pipeline FPS</span>
              <Badge variant="secondary">{fps === null ? '–' : fps.toFixed(1)}</Badge>
            </div>
          </SidebarGroupContent>
        </SidebarGroup>
      </SidebarContent>

      <SidebarFooter>
        <div className="flex items-center justify-between px-2 text-sm">
          <span>Theme</span>
          <ThemeSwitch />
        </div>
      </SidebarFooter>
    </Sidebar>
  )
}
