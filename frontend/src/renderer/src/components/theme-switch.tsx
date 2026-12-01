import { Moon, Sun } from 'lucide-react'
import { Switch } from '@renderer/components/ui/switch'
import { useTheme } from '@renderer/hooks/use-theme'

export function ThemeSwitch(): React.JSX.Element {
  const { theme, setTheme } = useTheme()

  return (
    <div className="text-muted-foreground flex items-center gap-2">
      <Sun className="size-4" aria-hidden />
      <Switch
        checked={theme === 'dark'}
        onCheckedChange={(checked) => setTheme(checked ? 'dark' : 'light')}
        aria-label="Dark theme"
      />
      <Moon className="size-4" aria-hidden />
    </div>
  )
}
