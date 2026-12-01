import { SidebarProvider } from '@renderer/components/ui/sidebar'
import { TooltipProvider } from '@renderer/components/ui/tooltip'
import { LivePage } from '@renderer/pages/LivePage'

function App(): React.JSX.Element {
  return (
    <TooltipProvider>
      <SidebarProvider className="h-svh min-h-0 overflow-hidden">
        <LivePage />
      </SidebarProvider>
    </TooltipProvider>
  )
}

export default App
