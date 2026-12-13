import { productsBySlug } from '../forecast/products';
import { impactsNavigation, primaryNavigation } from './navigation';

export type Breadcrumb = { label: string; href?: string };

const dashboardSection = { href: '/dashboard', title: 'Dashboard' };

export function breadcrumbs(path: string, section: string): Breadcrumb[] {
  if (path === '/') return [{ label: 'Argus' }];
  const result: Breadcrumb[] = [{ label: 'Argus', href: '/' }];
  const [group, slug, tab] = path.split('/').filter(Boolean);
  if (group === 'impacts') {
    const item = impactsNavigation.items.find(candidate => candidate.href === path);
    return [...result, { label: impactsNavigation.title }, { label: item?.title ?? section }];
  }
  const parent = [...primaryNavigation, dashboardSection].find(item => item.href === `/${group}`);
  if (!parent) return [...result, { label: section }];
  if (!slug) return [...result, { label: parent.title }];
  result.push({ label: parent.title, href: parent.href });
  const product = group === 'forecasts' ? productsBySlug[slug] : undefined;
  if (!product) return [...result, { label: section }];
  if (tab !== 'accuracy') return [...result, { label: product.title }];
  return [...result, { label: product.title, href: `/forecasts/${slug}` }, { label: 'Accuracy' }];
}
