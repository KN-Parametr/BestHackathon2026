import { Siren } from 'lucide-react'
import { Alert, AlertDescription, AlertTitle } from '@/components/ui/alert'
import { Badge } from '@/components/ui/badge'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card'
import type { Analysis } from '@/hooks/useAnalysis'

const EMPTY_TEXT: Record<Analysis['phase'], string> = {
  idle: 'Upload an MP4 file to start',
  uploading: 'Uploading video...',
  ready: 'Press "Start analyzing" to begin',
  starting: 'Connecting to the backend...',
  running: 'Waiting for the first frame...'
}

export function AnalysisPanel({ analysis }: { analysis: Analysis }): React.JSX.Element {
  const { phase, frame, result, fps } = analysis
  const active = result.emergency_active

  return (
    <div className="flex h-full min-h-0 flex-col gap-3">
      {frame && (
        <Alert
          variant={active ? 'destructive' : 'default'}
          className={active ? 'border-destructive bg-destructive/10' : ''}
          role="status"
        >
          <Siren />
          <AlertTitle className="text-base font-semibold">
            {active ? 'EMERGENCY VEHICLE ACTIVE' : 'No active emergency vehicle'}
          </AlertTitle>
          <AlertDescription>
            {active
              ? `${result.vehicles.length} vehicle${result.vehicles.length === 1 ? '' : 's'} with flashing lights`
              : 'Monitoring the stream'}
          </AlertDescription>
        </Alert>
      )}

      <Card className="min-h-0 flex-1 gap-2 rounded-2xl border-0 py-3 shadow-none">
        <CardHeader className="flex flex-row items-center justify-between px-4">
          <CardTitle className="text-sm font-semibold">Annotated stream</CardTitle>
          {frame && (
            <div className="flex items-center gap-2 text-xs">
              <Badge variant="secondary">Frame {frame.frameId}</Badge>
              <Badge variant="secondary">Pipeline {fps === null ? '–' : fps.toFixed(1)} FPS</Badge>
            </div>
          )}
        </CardHeader>
        <CardContent className="flex min-h-0 flex-1 items-center justify-center px-4">
          {frame ? (
            <img
              src={frame.imageUrl}
              alt={`Annotated frame ${frame.frameId}`}
              className="max-h-full max-w-full rounded-xl bg-black object-contain"
            />
          ) : (
            <div className="text-muted-foreground flex aspect-video h-full max-w-full items-center justify-center rounded-xl border border-dashed px-4 text-center text-sm">
              {EMPTY_TEXT[phase]}
            </div>
          )}
        </CardContent>
      </Card>

      {frame && (
        <Card className="max-h-40 shrink-0 gap-2 overflow-auto rounded-2xl border-0 py-3 shadow-none">
          <CardHeader className="px-4">
            <CardTitle className="text-sm font-semibold">Active emergency vehicles</CardTitle>
          </CardHeader>
          <CardContent className="px-4">
            {result.vehicles.length === 0 ? (
              <p className="text-muted-foreground text-sm">None detected in this frame</p>
            ) : (
              <ul className="flex flex-col gap-1 text-sm">
                {result.vehicles.map((v, i) => (
                  <li key={i} className="flex items-center justify-between gap-2">
                    <span className="font-mono text-xs">[{v.box_2d.join(', ')}]</span>
                    <Badge variant="destructive">{Math.round(v.confidence * 100)}%</Badge>
                  </li>
                ))}
              </ul>
            )}
          </CardContent>
        </Card>
      )}
    </div>
  )
}
