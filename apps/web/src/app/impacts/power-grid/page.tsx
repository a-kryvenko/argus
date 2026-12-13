import type { Metadata } from 'next';
import WorkspaceShell from '@/components/WorkspaceShell';
import GicRiskView from '@/components/gic/GicRiskView';
import Link from 'next/link';
import { PageFooter } from '@/components/ui/Page';
import '@/app/dashboard/dashboard.css';

export const metadata: Metadata = {
  title: 'Power grid',
  description: 'Geomagnetically induced current for a reference line in western Montana and live magnetometer observations.',
};

export default function GicPublicPage() {
  return <WorkspaceShell section="Power grid" contentId="gic-content">
    <div className="dashboard dark dashboard-pane">
      <main id="gic-content" className="dashboard-content">
        <GicRiskView endpoint="/risk/gic" />
        <PageFooter>
          <Link href="/dashboard/risk/gic">Track your own line in the dashboard</Link>
          <a href="/api/v1/docs">API documentation</a>
        </PageFooter>
      </main>
    </div>
  </WorkspaceShell>;
}
