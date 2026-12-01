import type { PickedVideo } from '../../../shared/api'

/** Opens the native file dialog; resolves to the chosen MP4 or null if cancelled. */
export function pickVideo(): Promise<PickedVideo | null> {
  return window.api.pickVideo()
}
