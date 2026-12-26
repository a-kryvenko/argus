'use client';
import Link from 'next/link';
import { usePathname, useRouter } from 'next/navigation';
import { Fragment, useEffect, useState } from 'react';
import { Orbit } from 'lucide-react';
import { Button } from '@/app/dashboard/_components/ui/button';
import { ApiError } from '../../lib/http';
import { PageFooter } from '../../components/ui/Page';
import { dashboardRequest, useSession, useSetSession, type User } from './session';
import { Message, Pending } from './_components/presentation';
import { dashboardLinks, roleName } from './navigation';
import './dashboard.css';

const unavailable = 'The dashboard service is not responding. Try again in a moment.';

/** Lets only a signed-in user reach the dashboard pages. The menu around them belongs to WorkspaceShell. */
export default function DashboardShell({ children }: { children: React.ReactNode }) {
  const pathname = usePathname().replace(/\/$/, '');
  const router = useRouter();
  const login = pathname === '/dashboard/login';
  const user = useSession();
  const setUser = useSetSession();
  const [error, setError] = useState('');
  const [attempt, setAttempt] = useState(0);
  useEffect(() => {
    if (login) return;
    let disposed = false;
    const refresh = () => dashboardRequest<User>('/me').then(value => {
      if (!disposed) { setUser(value); setError(''); }
    }).catch((e: unknown) => {
      if (disposed) return;
      // Only a 401 means signed out. Any other failure is the service: a signed-in user keeps the
      // current page (and any unsaved edits) with an inline message, and the next check retries.
      if (e instanceof ApiError && e.status === 401) { setUser(null); router.replace('/dashboard/login'); }
      else setError(unavailable);
    });
    void refresh();
    const timer = window.setInterval(refresh, 60000);
    window.addEventListener('focus', refresh);
    return () => { disposed = true; window.clearInterval(timer); window.removeEventListener('focus', refresh); };
  }, [login, pathname, router, attempt, setUser]);
  const current = dashboardLinks.find(link => link.href === pathname);
  return <div className="dashboard dark dashboard-pane">
    <div id="dashboard-portals" />
    {login ? children : !user ? <main className="dashboard-pending">
      <Orbit className="size-8 text-primary" />
      {error ? <><Message>{error}</Message>
        <div className="flex gap-3">
          <Button onClick={() => { setError(''); setAttempt(value => value + 1); }}>Try again</Button>
          <Button asChild variant="outline"><Link href="/dashboard/login">Sign in again</Link></Button>
        </div></> : <Pending label="Opening your workspace…" />}
    </main> : <main className="dashboard-content">
      {error && <Message>{error}</Message>}
      {current?.permission && !user.permissions.includes(current.permission) ? <Message>You do not have access to this section.</Message>
        // Another account must not inherit data the page loaded for the previous one.
        : <Fragment key={user.id}>{children}</Fragment>}
      <PageFooter note={`ARGUS Sunwatch · ${roleName(user.groups)} workspace · all times UTC`} />
    </main>}
  </div>;
}
