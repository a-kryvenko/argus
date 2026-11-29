import type { Metadata } from 'next';
import WorkspaceShell from '@/components/WorkspaceShell';
import GicRiskView from '@/components/gic/GicRiskView';
import '@/app/dashboard/dashboard.css';

export const metadata: Metadata = {
  title: 'GIC risk',
  description: 'Geomagnetically induced current for a reference line near Nurmijärvi and live observations from European magnetometers.',
};

export default function GicPublicPage() {
  return <WorkspaceShell section="GIC risk" contentId="gic-content">
    <div className="dashboard dark dashboard-pane">
      <main id="gic-content" className="dashboard-content">
        <GicRiskView endpoint="/risk/gic" />
      </main>
    </div>
  </WorkspaceShell>;
}
