import { useCallback, useEffect, useState } from 'react'
import {
  applyTheme,
  readInitialTheme,
  saveTheme,
  type Theme
} from '@renderer/services/theme.service'

export type { Theme }

// Apply before the first render to avoid a flash of the wrong theme.
applyTheme(readInitialTheme())

export function useTheme(): { theme: Theme; setTheme: (theme: Theme) => void } {
  const [theme, setThemeState] = useState<Theme>(readInitialTheme)

  useEffect(() => {
    applyTheme(theme)
  }, [theme])

  const setTheme = useCallback((next: Theme) => {
    saveTheme(next)
    setThemeState(next)
  }, [])

  return { theme, setTheme }
}
