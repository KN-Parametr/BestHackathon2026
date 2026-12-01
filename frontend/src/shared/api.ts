export interface PickedVideo {
  /** Local file path, to be sent to the backend. */
  path: string
  /** URL the renderer can play in a <video> element. */
  url: string
}

/** Minimal API exposed by the preload script to the renderer. */
export interface DesktopApi {
  /** Opens a native file dialog; resolves to the chosen MP4 or null if cancelled. */
  pickVideo: () => Promise<PickedVideo | null>
}

export const IPC_PICK_VIDEO = 'video:pick'
export const MEDIA_SCHEME = 'media'
