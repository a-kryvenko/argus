import type { Metadata } from 'next';
import GicRiskView from '@/components/gic/GicRiskView';
import Link from 'next/link';
import { PageFooter } from '@/components/ui/Page';
import '@/app/dashboard/dashboard.css';

export const metadata: Metadata = {
  title: 'Power grid',
  description: 'Geomagnetically induced current for a reference line in western Montana and live magnetometer observations.',
};

export default function GicPublicPage() {
  return (
    <div className="dashboard dark dashboard-pane">
      <main className="dashboard-content">
        <GicRiskView endpoint="/risk/gic" />
        <PageFooter>
          <Link href="/access">Add power-grid GIC to your workspace</Link>
          <a href="/api/v1/docs">API documentation</a>
        </PageFooter>
      </main>
    </div>
  );
}
