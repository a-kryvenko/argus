import { dashboardLinks } from '../app/dashboard/navigation';
import { productsBySlug } from '../forecast/products';
import { impactsNavigation, primaryNavigation } from './navigation';

export type Breadcrumb = { label: string; href?: string };

const dashboardSection = { href: '/dashboard', title: 'Dashboard' };

const pageTitles: Record<string, string> = {
  ...Object.fromEntries([...primaryNavigation, ...impactsNavigation.items, ...dashboardLinks].map(({ href, title }) => [href, title])),
  '/conditions/solar-events': 'Solar events',
  '/dashboard/login': 'Sign in',
  '/dashboard/register': 'Create account',
  '/dashboard/reset-password': 'Reset password',
  '/dashboard/confirm-email': 'Confirm email',
  '/dashboard/unsubscribe': 'Stop emails',
  '/access': 'Client access',
  '/help': 'Methodology',
  '/terms-of-service': 'Terms of service',
};

const productAt = (path: string) => {
  const [group, slug] = path.split('/').filter(Boolean);
  return group === 'conditions' && slug ? productsBySlug[slug] : undefined;
};

/** The shell stays mounted between pages, so it names the current page from its path. */
export function pageTitle(path: string): string {
  return productAt(path)?.title ?? pageTitles[path] ?? 'Page not found';
}

export function breadcrumbs(path: string): Breadcrumb[] {
  if (path === '/') return [{ label: 'Argus' }];
  const result: Breadcrumb[] = [{ label: 'Argus', href: '/' }];
  const title = pageTitle(path);
  const [group, slug, tab] = path.split('/').filter(Boolean);
  if (group === 'impacts') return [...result, { label: impactsNavigation.title }, { label: title }];
  const parent = [...primaryNavigation, dashboardSection].find(item => item.href === `/${group}`);
  if (!parent) return [...result, { label: title }];
  if (!slug) return [...result, { label: parent.title }];
  result.push({ label: parent.title, href: parent.href });
  if (!productAt(path) || tab !== 'accuracy') return [...result, { label: title }];
  return [...result, { label: title, href: `/conditions/${slug}` }, { label: 'Accuracy' }];
}
