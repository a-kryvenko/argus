'use client';
import Link from 'next/link';
import { usePathname, useRouter } from 'next/navigation';
import { useEffect, useState } from 'react';
import { Orbit } from 'lucide-react';
import { Button } from '@/app/dashboard/_components/ui/button';
import { ApiError } from '../../lib/http';
import WorkspaceShell from '../../components/WorkspaceShell';
import { PageFooter } from '../../components/ui/Page';
import { dashboardRequest, SessionContext, type User } from './session';
import { Message, Pending } from './_components/presentation';
import { dashboardLinks, navigation } from './navigation';
import './dashboard.css';

const unavailable = 'The dashboard service is not responding. Try again in a moment.';

export default function DashboardShell({ children }: { children: React.ReactNode }) {
  const pathname = usePathname().replace(/\/$/, '');
  const router = useRouter();
  const login = pathname === '/dashboard/login';
  const [user, setUser] = useState<User | null>(null);
  const [error, setError] = useState('');
  const [signingOut, setSigningOut] = useState(false);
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
  }, [login, pathname, router, attempt]);
  async function logout() {
    setSigningOut(true);
    try {
      await dashboardRequest('/logout', 'POST');
      setUser(null);
      router.replace('/dashboard/login');
    } catch (e) { setError(e instanceof Error ? e.message : 'Could not sign out'); }
    finally { setSigningOut(false); }
  }
  const current = dashboardLinks.find(link => link.href === pathname);
  const account = !login && user ? { username: user.username, role: user.groups.includes('admins') ? 'Administrator' : 'Member', signingOut, logout } : undefined;
  const groups = !login && user ? navigation
    .map(group => ({
      ...group,
      items: group.items.filter(item => !item.permission || user.permissions.includes(item.permission)),
    }))
    .filter(group => group.items.length > 0) : [];
  return <SessionContext value={login ? null : user}>
    <WorkspaceShell section={login ? 'Sign in' : current?.title ?? 'Dashboard'} contentId="dashboard-content" navigationGroups={groups} account={account}>
      <div className="dashboard dark dashboard-pane">
        <div id="dashboard-portals" />
        {login ? children : !user ? <main id="dashboard-content" className="dashboard-pending">
          <Orbit className="size-8 text-primary" />
          {error ? <><Message>{error}</Message>
            <div className="flex gap-3">
              <Button onClick={() => { setError(''); setAttempt(value => value + 1); }}>Try again</Button>
              <Button asChild variant="outline"><Link href="/dashboard/login">Sign in again</Link></Button>
            </div></> : <Pending label="Opening your workspace…" />}
        </main> : <main id="dashboard-content" className="dashboard-content">
          {error && <Message>{error}</Message>}
          {current?.permission && !user.permissions.includes(current.permission) ? <Message>You do not have access to this section.</Message> : children}
          <PageFooter note={`ARGUS Sunwatch · ${account?.role} workspace · all times UTC`} />
        </main>}
      </div>
    </WorkspaceShell>
  </SessionContext>;
}
