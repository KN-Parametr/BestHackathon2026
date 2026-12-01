import { SidebarProvider } from '@/components/ui/sidebar'
import { Toaster } from '@/components/ui/sonner'
import { TooltipProvider } from '@/components/ui/tooltip'
import { LivePage } from '@/pages/LivePage'

function App(): React.JSX.Element {
  return (
    <TooltipProvider>
      <SidebarProvider className="h-svh min-h-0 overflow-hidden">
        <LivePage />
      </SidebarProvider>
      <Toaster richColors />
    </TooltipProvider>
  )
}

export default App
