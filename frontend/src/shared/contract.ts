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
