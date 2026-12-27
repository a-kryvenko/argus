'use client';
import Link from 'next/link';
import { PageFooter } from '@/components/ui/Page';
import '@/app/dashboard/dashboard.css';
import GicRiskView from './GicRiskView';

/** The public reference example, on the live site and in the replay. */
export default function GicExample() {
  return (
    <div className="dashboard dashboard-pane">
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
