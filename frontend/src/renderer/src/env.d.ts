/// <reference types="vite/client" />

interface ImportMetaEnv {
  /** WebSocket URL of the backend stream endpoint. */
  readonly VITE_BACKEND_WS_URL?: string
}

interface ImportMeta {
  readonly env: ImportMetaEnv
}
