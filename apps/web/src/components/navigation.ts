import type { MenuIconName } from './MenuIcon';

export type NavigationItem = { href: string; title: string; icon: MenuIconName };
export type NavigationGroup = { title: string; items: NavigationItem[] };

export const primaryNavigation: NavigationItem[] = [
  { href: '/', title: 'Now', icon: 'now' },
  { href: '/conditions', title: 'Conditions & forecast', icon: 'conditions' },
  { href: '/aurora', title: 'Aurora', icon: 'aurora' },
  { href: '/accuracy', title: 'Accuracy', icon: 'accuracy' },
];

// Reference examples of client assessments; /impacts itself has no page.
export const impactsNavigation: NavigationGroup = {
  title: 'Impacts',
  items: [
    { href: '/impacts/satellite-drag', title: 'Satellite drag', icon: 'satellite' },
    { href: '/impacts/power-grid', title: 'Power grid', icon: 'powerGrid' },
  ],
};

// The historical replay has no accuracy pages, because it shows each hour as it was.
export const demoNavigation: NavigationItem[] = primaryNavigation.filter(item => item.href !== '/accuracy');

// For a signed-in client the public pages follow the client's own sections as one group.
export const spaceWeatherNavigation: NavigationGroup = { title: 'Space weather', items: primaryNavigation };

export function isActivePath(currentPath: string, href: string) {
  return currentPath === href || (href !== '/' && currentPath.startsWith(`${href}/`));
}
