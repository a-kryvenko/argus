export type NavigationItem = { href: string; title: string };
export type NavigationGroup = { title: string; items: NavigationItem[] };

export const primaryNavigation: NavigationItem[] = [
  { href: '/', title: 'Now' },
  { href: '/conditions', title: 'Conditions & forecast' },
  { href: '/aurora', title: 'Aurora' },
  { href: '/accuracy', title: 'Accuracy' },
];

// Reference examples of client assessments; /impacts itself has no page.
export const impactsNavigation: NavigationGroup = {
  title: 'Impacts',
  items: [
    { href: '/impacts/satellite-drag', title: 'Satellite drag' },
    { href: '/impacts/power-grid', title: 'Power grid' },
  ],
};

// The historical replay has no accuracy pages, because it shows each hour as it was, and no aurora page.
export const demoNavigation: NavigationItem[] = primaryNavigation.filter(item => item.href !== '/accuracy' && item.href !== '/aurora');

// For a signed-in client the public pages follow the client's own sections as one group.
export const spaceWeatherNavigation: NavigationGroup = { title: 'Space weather', items: primaryNavigation };

export function isActivePath(currentPath: string, href: string) {
  return currentPath === href || (href !== '/' && currentPath.startsWith(`${href}/`));
}
