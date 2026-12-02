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

/** A box with non-negative origin and min < max on both axes. */
const isValidBox = (v: unknown): v is [number, number, number, number] =>
  isBox(v) && v[0] >= 0 && v[1] >= 0 && v[0] < v[2] && v[1] < v[3]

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
    if (!isValidBox(box_2d)) return null
    if (lightbar_box_2d !== undefined && !isValidBox(lightbar_box_2d)) return null
  }
  return { emergency_active, vehicles: vehicles as Vehicle[] }
}

/** Response of POST /api/videos. */
export interface VideoInfo {
  video_id: string
  width: number
  height: number
  fps: number
  frame_count: number
}

/** Response of POST /api/sessions. */
export interface SessionCreated {
  session_id: string
}

/** Response of GET /api/health. */
export interface Health {
  status: string
  adapter: string
}

/** WebSocket envelope wrapping the (unmodified) challenge object. */
export interface FrameEnvelope {
  type: 'frame'
  frame_id: number
  timestamp_ms: number
  width: number
  height: number
  pipeline_fps: number
  /** Base64 JPEG without a data: prefix. */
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

const isNum = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v)

/** Validates a raw WebSocket text message. Returns null if it is not a valid envelope. */
export function parseEnvelope(raw: unknown): Envelope | null {
  let data: unknown = raw
  if (typeof raw === 'string') {
    try {
      data = JSON.parse(raw)
    } catch {
      return null
    }
  }
  if (typeof data !== 'object' || data === null) return null
  const d = data as Record<string, unknown>

  switch (d.type) {
    case 'end':
      return { type: 'end' }
    case 'error':
      return { type: 'error', message: typeof d.message === 'string' ? d.message : 'Unknown error' }
    case 'frame': {
      const result = parseFrameResult(d.result)
      if (
        !result ||
        !isNum(d.frame_id) ||
        !isNum(d.timestamp_ms) ||
        !isNum(d.width) ||
        !isNum(d.height) ||
        !isNum(d.pipeline_fps) ||
        typeof d.image !== 'string' ||
        d.image.length === 0
      ) {
        return null
      }
      return {
        type: 'frame',
        frame_id: d.frame_id,
        timestamp_ms: d.timestamp_ms,
        width: d.width,
        height: d.height,
        pipeline_fps: d.pipeline_fps,
        image: d.image,
        result
      }
    }
    default:
      return null
  }
}

export function parseVideoInfo(data: unknown): VideoInfo | null {
  if (typeof data !== 'object' || data === null) return null
  const d = data as Record<string, unknown>
  if (typeof d.video_id !== 'string' || !d.video_id) return null
  if (!isNum(d.width) || !isNum(d.height) || !isNum(d.fps) || !isNum(d.frame_count)) return null
  return {
    video_id: d.video_id,
    width: d.width,
    height: d.height,
    fps: d.fps,
    frame_count: d.frame_count
  }
}

export function parseSessionCreated(data: unknown): SessionCreated | null {
  if (typeof data !== 'object' || data === null) return null
  const id = (data as Record<string, unknown>).session_id
  return typeof id === 'string' && id ? { session_id: id } : null
}

export function parseHealth(data: unknown): Health | null {
  if (typeof data !== 'object' || data === null) return null
  const d = data as Record<string, unknown>
  if (typeof d.status !== 'string') return null
  return { status: d.status, adapter: typeof d.adapter === 'string' ? d.adapter : '' }
}
