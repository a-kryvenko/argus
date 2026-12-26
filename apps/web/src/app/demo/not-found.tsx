import WorkspaceShell from '../../components/WorkspaceShell';
import NotFound from '../not-found';

// SiteShell leaves the replay without a menu, and a missing replay page has no workspace of its own.
export default function DemoNotFound() {
  return <WorkspaceShell><NotFound /></WorkspaceShell>;
}
