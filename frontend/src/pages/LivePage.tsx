import { AnalysisPanel } from '@/components/AnalysisPanel'
import { AppSidebar } from '@/components/AppSidebar'
import { SidebarInset } from '@/components/ui/sidebar'
import { useAnalysis } from '@/hooks/useAnalysis'

export function LivePage(): React.JSX.Element {
  const analysis = useAnalysis()

  return (
    <>
      <AppSidebar analysis={analysis} />
      <SidebarInset className="min-h-0 overflow-hidden">
        <div className="h-full min-h-0 p-4">
          <AnalysisPanel analysis={analysis} />
        </div>
      </SidebarInset>
    </>
  )
}
