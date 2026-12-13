import type { Metadata } from 'next';
import WorkspaceShell from '@/components/WorkspaceShell';
import { Page } from '@/components/ui/Page';
import DragRiskView from './DragRiskView';

export const metadata: Metadata = {
  title: 'Satellite drag',
  description: 'See a 24-hour orbital drag assessment for a reference satellite using the latest Argus atmospheric density release.',
};

export default function DragRiskPage() {
  return <WorkspaceShell section="Satellite drag" contentId="drag-risk-content">
    <Page id="drag-risk-content">
      <DragRiskView />
    </Page>
  </WorkspaceShell>;
}
