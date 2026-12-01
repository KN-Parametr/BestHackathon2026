/**
 * Per-frame result object, exactly as specified by the challenge (see .claude/AGENTS.md).
 * Do not change keys or meanings without agreement with the team.
 */
export interface Vehicle {
  /** 0..1 */
  confidence: number
  /** [x_min, y_min, x_max, y_max] in pixels of the original video frame */
  box_2d: [number, number, number, number]
  /** Optional stretch goal: flashing lightbar region, same convention as box_2d */
  lightbar_box_2d?: [number, number, number, number]
}

export interface FrameResult {
  emergency_active: boolean
  vehicles: Vehicle[]
}

export const EMPTY_RESULT: FrameResult = { emergency_active: false, vehicles: [] }

const isBox = (v: unknown): v is [number, number, number, number] =>
  Array.isArray(v) && v.length === 4 && v.every((n) => typeof n === 'number' && Number.isFinite(n))

/** Validates untrusted backend data at the boundary. Returns null if it violates the contract. */
export function parseFrameResult(data: unknown): FrameResult | null {
  if (typeof data !== 'object' || data === null) return null
  const { emergency_active, vehicles } = data as Record<string, unknown>
  if (typeof emergency_active !== 'boolean' || !Array.isArray(vehicles)) return null
  if (emergency_active !== vehicles.length > 0) return null

  for (const v of vehicles) {
    if (typeof v !== 'object' || v === null) return null
    const { confidence, box_2d, lightbar_box_2d } = v as Record<string, unknown>
    if (typeof confidence !== 'number' || confidence < 0 || confidence > 1) return null
    if (!isBox(box_2d) || box_2d[0] < 0 || box_2d[1] < 0) return null
    if (box_2d[0] >= box_2d[2] || box_2d[1] >= box_2d[3]) return null
    if (lightbar_box_2d !== undefined && !isBox(lightbar_box_2d)) return null
  }
  return { emergency_active, vehicles: vehicles as Vehicle[] }
}

/* ------------------------------------------------------------------------------------------
 * Transport envelope (WebSocket), see .claude/AGENTS.md section 5. The challenge object above is
 * wrapped, never modified. Keep in sync with backend/ when the envelope changes.
 * ---------------------------------------------------------------------------------------- */

export interface FrameEnvelope {
  type: 'frame'
  frame_id: number
  timestamp_ms: number
  /** Source frame dimensions in pixels (the coordinate space of box_2d). */
  width: number
  height: number
  /** Whole-pipeline FPS. */
  pipeline_fps: number
  /** Base64-encoded JPEG of the annotated frame (no data: prefix). */
  image: string
  result: FrameResult
}

export interface EndEnvelope {
  type: 'end'
}

export interface ErrorEnvelope {
  type: 'error'
  message: string
}

export type Envelope = FrameEnvelope | EndEnvelope | ErrorEnvelope

const isNonNegativeNumber = (v: unknown): v is number =>
  typeof v === 'number' && Number.isFinite(v) && v >= 0

/** Validates one untrusted WebSocket message (already JSON-parsed). Returns null if invalid. */
export function parseFrameEnvelope(data: unknown): Envelope | null {
  if (typeof data !== 'object' || data === null) return null
  const msg = data as Record<string, unknown>

  switch (msg.type) {
    case 'end':
      return { type: 'end' }
    case 'error':
      return {
        type: 'error',
        message: typeof msg.message === 'string' && msg.message ? msg.message : 'Pipeline error'
      }
    case 'frame': {
      const { frame_id, timestamp_ms, width, height, pipeline_fps, image } = msg
      if (!Number.isInteger(frame_id) || (frame_id as number) < 0) return null
      if (!isNonNegativeNumber(timestamp_ms) || !isNonNegativeNumber(pipeline_fps)) return null
      if (!Number.isInteger(width) || (width as number) <= 0) return null
      if (!Number.isInteger(height) || (height as number) <= 0) return null
      if (typeof image !== 'string' || image.length === 0) return null
      const result = parseFrameResult(msg.result)
      if (!result) return null
      return {
        type: 'frame',
        frame_id: frame_id as number,
        timestamp_ms,
        width: width as number,
        height: height as number,
        pipeline_fps,
        image,
        result
      }
    }
    default:
      return null
  }
}

/** Response of POST /api/videos. */
export interface UploadedVideo {
  video_id: string
  width: number
  height: number
  fps: number
  frame_count: number
}

export function parseUploadedVideo(data: unknown): UploadedVideo | null {
  if (typeof data !== 'object' || data === null) return null
  const { video_id, width, height, fps, frame_count } = data as Record<string, unknown>
  if (typeof video_id !== 'string' || video_id === '') return null
  if (!isNonNegativeNumber(width) || !isNonNegativeNumber(height)) return null
  if (!isNonNegativeNumber(fps) || !isNonNegativeNumber(frame_count)) return null
  return { video_id, width, height, fps, frame_count }
}

/** Response of POST /api/sessions. */
export function parseSessionId(data: unknown): string | null {
  if (typeof data !== 'object' || data === null) return null
  const id = (data as Record<string, unknown>).session_id
  return typeof id === 'string' && id !== '' ? id : null
}
