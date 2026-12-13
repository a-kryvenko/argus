import WorkspaceShell from '../components/WorkspaceShell';
import { Page, PageAction, PageHeader } from '../components/ui/Page';

export default function NotFound() {
  return <WorkspaceShell section="Page not found" contentId="not-found-content">
    <Page id="not-found-content">
      <PageHeader title="Page not found" description="This address does not match an available page."
        actions={<PageAction href="/">Return to overview</PageAction>} />
    </Page>
  </WorkspaceShell>;
}
