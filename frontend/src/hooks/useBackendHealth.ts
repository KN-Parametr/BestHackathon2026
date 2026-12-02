import { useEffect, useState } from 'react'
import { getHealth } from '@/services/backend.client'

export type BackendHealth = { state: 'checking' | 'down' } | { state: 'up'; adapter: string }

/** Polls GET /api/health so the sidebar can show whether the backend is reachable. */
export function useBackendHealth(intervalMs = 5000): BackendHealth {
  const [health, setHealth] = useState<BackendHealth>({ state: 'checking' })

  useEffect(() => {
    let cancelled = false
    const check = (): void => {
      getHealth()
        .then((h) => {
          if (!cancelled)
            setHealth(h.status === 'ok' ? { state: 'up', adapter: h.adapter } : { state: 'down' })
        })
        .catch(() => {
          if (!cancelled) setHealth({ state: 'down' })
        })
    }
    check()
    const id = setInterval(check, intervalMs)
    return () => {
      cancelled = true
      clearInterval(id)
    }
  }, [intervalMs])

  return health
}
