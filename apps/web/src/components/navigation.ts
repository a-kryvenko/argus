export type NavigationItem = { href: string; title: string };
export type NavigationGroup = { title: string; items: NavigationItem[] };

export const primaryNavigation: NavigationItem[] = [
  { href: '/', title: 'Now' },
  { href: '/observations', title: 'Observations' },
  { href: '/forecasts', title: 'Forecasts' },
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

// The historical replay has no observation history or accuracy pages: it shows each hour as it was.
export const demoNavigation: NavigationItem[] = primaryNavigation.filter(item => item.href === '/' || item.href === '/forecasts');

// For a signed-in client the public pages follow the client's own sections as one group.
export const spaceWeatherNavigation: NavigationGroup = { title: 'Space weather', items: primaryNavigation };

export function isActivePath(currentPath: string, href: string) {
  return currentPath === href || (href !== '/' && currentPath.startsWith(`${href}/`));
}
