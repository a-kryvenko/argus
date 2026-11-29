import type { Metadata } from 'next';
import WorkspaceShell from '@/components/WorkspaceShell';
import styles from '@/components/forecast.module.css';
import DragRiskView from './DragRiskView';

export const metadata: Metadata = {
  title: 'Orbital drag risk',
  description: 'See a 24-hour orbital drag assessment for a reference satellite using the latest Argus atmospheric density release.',
};

export default function DragRiskPage() {
  return <WorkspaceShell section="Drag risk" contentId="drag-risk-content">
    <main id="drag-risk-content" className={styles.page}>
      <DragRiskView />
    </main>
  </WorkspaceShell>;
}
