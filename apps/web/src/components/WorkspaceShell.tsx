'use client';
import { useEffect, useRef, useState, type ReactNode } from 'react';
import Link from 'next/link';
import { usePathname, useRouter } from 'next/navigation';
import { BookOpen, ChevronRight, CircleHelp, Menu, LogOut, Play, Scale, ShieldCheck } from 'lucide-react';
import { permittedNavigation, roleName } from '../app/dashboard/navigation';
import { dashboardRequest, useSession, useSetSession, type User } from '../app/dashboard/session';
import { useDemo } from '../app/demo/_components/DemoContext';
import { breadcrumbs, pageTitle } from './breadcrumbs';
import { demoNavigation, impactsNavigation, isActivePath, primaryNavigation, spaceWeatherNavigation } from './navigation';
import styles from './workspace.module.css';

function Account({ user }: { user: User }) {
  const router = useRouter();
  const setUser = useSetSession();
  const [signingOut, setSigningOut] = useState(false);
  const [error, setError] = useState('');
  async function logout() {
    setSigningOut(true);
    setError('');
    try {
      await dashboardRequest('/logout', 'POST');
      setUser(null);
      router.replace('/dashboard/login');
    } catch (e) { setError(e instanceof Error ? e.message : 'Could not sign out'); }
    finally { setSigningOut(false); }
  }
  return <details className={styles.account}>
    <summary role="button" aria-label="Account menu" title={user.username}><ShieldCheck size={16} aria-hidden="true" /><span>{user.username}<small>{roleName(user.groups)}</small></span></summary>
    <button aria-label={signingOut ? 'Signing out…' : 'Sign out'} disabled={signingOut} onClick={logout}><LogOut size={14} aria-hidden="true" /><span>{signingOut ? 'Signing out…' : 'Sign out'}</span></button>
    {error && <p className={styles.accountError} role="alert">{error}</p>}
  </details>;
}

export default function WorkspaceShell({ children }: { children: ReactNode }) {
  const pathname = usePathname();
  const demo = useDemo();
  const user = useSession();
  const hrefFor = (href: string) => demo ? demo.href(href) : href;
  const currentPath = demo?.sectionPath ?? pathname;
  const dashboard = pathname === '/dashboard' || pathname.startsWith('/dashboard/');
  const client = dashboard && pathname !== '/dashboard/login' ? user : null;
  // The dashboard leads with the client's own groups; public pages and the replay show the impact examples.
  const items = dashboard ? [] : demo ? demoNavigation : primaryNavigation;
  const groups = dashboard ? [...(client ? permittedNavigation(client.permissions) : []), spaceWeatherNavigation] : [impactsNavigation];
  const trail = breadcrumbs(currentPath);
  // On narrow screens the sidebar is a drawer. It belongs to the path it was opened on,
  // so any navigation (link, back button) closes it without an effect.
  const [drawerPath, setDrawerPath] = useState<string | null>(null);
  const drawerOpen = drawerPath === pathname;
  const sidebar = useRef<HTMLElement>(null);
  const menuButton = useRef<HTMLButtonElement>(null);
  const closeDrawer = (returnFocus = false) => {
    setDrawerPath(null);
    if (returnFocus) menuButton.current?.focus();
  };
  useEffect(() => {
    if (!drawerOpen) return;
    const links = sidebar.current;
    (links?.querySelector<HTMLElement>('a[aria-current="page"]') ?? links?.querySelector<HTMLElement>('a'))?.focus();
  }, [drawerOpen]);
  useEffect(() => {
    if (!drawerOpen) return;
    const onKey = (event: KeyboardEvent) => {
      if (event.key !== 'Escape') return;
      setDrawerPath(null);
      menuButton.current?.focus();
    };
    document.addEventListener('keydown', onKey);
    return () => document.removeEventListener('keydown', onKey);
  }, [drawerOpen]);
  return <div className={styles.workspace} data-demo={!!demo} data-drawer-open={drawerOpen} onMouseDownCapture={event => {
    if (event.button === 0 && event.target instanceof Element && event.target.closest('.recharts-wrapper, [data-chart]')) event.preventDefault();
  }}>
    <a className={styles.skipLink} href="#content">Skip to {pageTitle(currentPath).toLowerCase()}</a>
    {drawerOpen && <div className={styles.backdrop} aria-hidden="true" onClick={() => closeDrawer(true)} />}
    <aside ref={sidebar} id="workspace-navigation" className={styles.sidebar} aria-label="Workspace navigation"
      onClick={event => { if (event.target instanceof Element && event.target.closest('a')) closeDrawer(); }}
      // Content behind the backdrop must not receive focus, so tabbing out of the drawer closes it.
      onBlur={event => {
        const next = event.relatedTarget;
        if (drawerOpen && next instanceof Node && !sidebar.current?.contains(next) && next !== menuButton.current) closeDrawer();
      }}>
      <Link className={styles.brand} href={hrefFor('/')} aria-label="Argus SunWatch home"><span>ARGUS<small>SUNWATCH</small></span></Link>
      {items.length > 0 && <nav className={styles.navigation} aria-label="Main navigation">
        {items.map(({ href, title }) => {
          const active = isActivePath(currentPath, href);
          return <Link href={hrefFor(href)} key={href} aria-current={active ? 'page' : undefined}>
            <span>{title}</span>{active && <span className={styles.navMarker} />}
          </Link>;
        })}
      </nav>}
      {groups.length > 0 && <div className={styles.secondaryNavigation}>{groups.map(group => <div key={group.title}>
        <div className={styles.navLabel}>{group.title}</div>
        <nav className={styles.navigation} aria-label={group.title}>
          {group.items.map(({ href, title }) => {
            const active = dashboard ? pathname === href : isActivePath(currentPath, href);
            return <Link href={hrefFor(href)} key={href} aria-current={active ? 'page' : undefined}>
              <span>{title}</span>{active && <span className={styles.navMarker} />}
            </Link>;
          })}
        </nav>
      </div>)}</div>}
      {!demo && <div className={styles.sidebarBottom}>
        <div className={styles.navLabel}>RESOURCES</div>
        <nav className={styles.navigation} aria-label="Resources">
          {!dashboard && <Link href="/demo" aria-label="Storm replay" title="Storm replay"><Play size={17} strokeWidth={1.5} aria-hidden="true" /><span>Storm replay</span></Link>}
          <Link href="/help" aria-label="Methodology" title="Methodology" aria-current={pathname === "/help" ? "page" : undefined}><CircleHelp size={17} strokeWidth={1.5} aria-hidden="true" /><span>Methodology</span></Link>
          <a href="/api/v1/docs" aria-label="API documentation" title="API documentation"><BookOpen size={17} strokeWidth={1.5} aria-hidden="true" /><span>API documentation</span></a>
          <Link href="/terms-of-service" aria-label="Terms of service" title="Terms of service" aria-current={pathname === "/terms-of-service" ? "page" : undefined}><Scale size={17} strokeWidth={1.5} aria-hidden="true" /><span>Terms of service</span></Link>
        </nav>
        {client && <Account user={client} />}
      </div>}
    </aside>
    <div className={styles.workspaceMain}>
      <header className={styles.commandBar}>
        <button ref={menuButton} type="button" className={styles.menuButton} aria-controls="workspace-navigation" aria-expanded={drawerOpen}
          onClick={() => setDrawerPath(drawerOpen ? null : pathname)}><Menu size={16} aria-hidden="true" />Menu</button>
        <Link className={styles.mobileBrand} href={hrefFor('/')} aria-label="Argus SunWatch home">ARGUS</Link>
        <nav className={styles.breadcrumb} aria-label="Breadcrumb">
          <ol>{trail.map((item, index) => <li key={index}>
            {index > 0 && <ChevronRight size={12} aria-hidden="true" />}
            {item.href ? <Link href={hrefFor(item.href)}>{item.label}</Link>
              : <span aria-current={index === trail.length - 1 ? 'page' : undefined}>{item.label}</span>}
          </li>)}</ol>
        </nav>
        {!demo && !dashboard && <div className={styles.accountLinks}>
          {user ? <Link className={styles.accessLink} href="/dashboard">Dashboard</Link> : <>
            <Link className={styles.signInLink} href="/dashboard">Sign in</Link>
            <Link className={styles.accessLink} href="/access">Get access</Link>
          </>}
        </div>}
      </header>
      <div id="content">{children}</div>
    </div>
  </div>;
}
