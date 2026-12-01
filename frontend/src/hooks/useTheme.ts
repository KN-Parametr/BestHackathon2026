import { useCallback, useEffect, useState } from 'react'
import {
  applyTheme,
  readInitialTheme,
  resolveTheme,
  saveTheme,
  watchSystemTheme,
  type Theme
} from '@/services/theme.service'

export type { Theme }

// Apply before the first render to avoid a flash of the wrong theme.
applyTheme(readInitialTheme())

export function useTheme(): {
  theme: Theme
  resolvedTheme: 'light' | 'dark'
  setTheme: (theme: Theme) => void
} {
  const [theme, setThemeState] = useState<Theme>(readInitialTheme)
  const [resolvedTheme, setResolved] = useState(() => resolveTheme(readInitialTheme()))

  useEffect(() => {
    const sync = (): void => {
      applyTheme(theme)
      setResolved(resolveTheme(theme))
    }
    sync()
    return theme === 'system' ? watchSystemTheme(sync) : undefined
  }, [theme])

  const setTheme = useCallback((next: Theme) => {
    saveTheme(next)
    setThemeState(next)
  }, [])

  return { theme, resolvedTheme, setTheme }
}
