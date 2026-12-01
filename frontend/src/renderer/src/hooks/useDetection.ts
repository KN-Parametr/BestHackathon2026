import { EMPTY_RESULT, type FrameResult } from '../../../shared/contract'

/**
 * Results and FPS stay empty until a backend client is wired in; never show stale values.
 */
export function useDetection(): { result: FrameResult; fps: number | null } {
  return { result: EMPTY_RESULT, fps: null }
}
