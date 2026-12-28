import type { ReactNode } from 'react';

const solid = { fill: 'currentColor', stroke: 'none' };

// The site's own menu set: 24px grid, 2px outline, square line ends.
const icons = {
  now: <><circle cx="12" cy="12" r="4" /><path d="M12 4.8V1.6M17.09 6.91l2.26-2.26M19.2 12h3.2M17.09 17.09l2.26 2.26M12 19.2v3.2M6.91 17.09l-2.26 2.26M4.8 12H1.6M6.91 6.91L4.65 4.65" /></>,
  conditions: <path d="M4 3v16a1 1 0 0 0 1 1h16M7.5 16l4-5.5 3.5 3M16 12.1l1.5-2.2M18.6 8.3l1.5-2.2" />,
  aurora: <><path d="M3 13c3-3.5 6-3.5 9-1s6 2.5 9-1M3 19c3-3.5 6-3.5 9-1s6 2.5 9-1" /><path {...solid} d="M17 1l1.3 3.2 3.2 1.3-3.2 1.3L17 10l-1.3-3.2-3.2-1.3 3.2-1.3z" /></>,
  accuracy: <path d="M20.6 9.3A9 9 0 1 1 16.5 4.2M7.5 11.5l4 4 10-10" />,
  satellite: <><path d="M9 5h6v6H9zM6.5 8H9M15 8h2.5M2.5 21c5.5-5 13.5-5 19 0" /><path {...solid} d="M1 4h6v8H1zM17 4h6v8h-6z" /></>,
  powerGrid: <path d="M10 3h4l3.5 18M10 3L6.5 21M3 11V8h18v3M8.3 13.5l8.7 5.8M15.7 13.5L7 19.3" />,
  dashboard: <path d="M4 4h6v8H4zM14 4h6v4h-6zM14 12h6v8h-6zM4 16h6v4H4z" />,
  settings: <><path strokeLinejoin="round" d="M9.49 5.79l.24-2.91h4.54l.24 2.91 1.61.93 2.64-1.25 2.28 3.94-2.41 1.66v1.86l2.41 1.66-2.28 3.94-2.64-1.25-1.61.93-.24 2.91H9.73l-.24-2.91-1.61-.93-2.64 1.25-2.28-3.94 2.41-1.66v-1.86L2.96 9.41l2.28-3.94 2.64 1.25z" /><circle cx="12" cy="12" r="2.6" /></>,
  users: <><circle cx="9" cy="8" r="3" /><path d="M3 19v-1.5c0-2.4 3-4 6-4s6 1.6 6 4V19zM15 5.1a3 3 0 0 1 0 5.8M17.5 14c2.1.7 3.5 1.9 3.5 3.5V19h-3" /></>,
  replay: <><path d="M10.5 6H12a7.5 7.5 0 1 1-7.5 7.5M13.5 2.2L9.7 6l3.8 3.8" /><path {...solid} d="M10 10.2v6.6l5.2-3.3z" /></>,
  methodology: <path d="M12 7c-2.4-1.5-5.4-2-9-2v13c3.6 0 6.6.5 9 2 2.4-1.5 5.4-2 9-2V5c-3.6 0-6.6.5-9 2zv13" />,
  api: <path d="M7.5 6.5L2 12l5.5 5.5M16.5 6.5L22 12l-5.5 5.5M14 4l-4 16" />,
  terms: <path d="M14 3H6a1 1 0 0 0-1 1v16a1 1 0 0 0 1 1h12a1 1 0 0 0 1-1V8zM13.5 3v5.5H19M8 13h8M8 17h8" />,
  account: <><circle cx="12" cy="12" r="9" /><circle cx="12" cy="10" r="3" /><path d="M5.8 18.3c1.5-1.8 3.7-2.8 6.2-2.8s4.7 1 6.2 2.8" /></>,
  signOut: <path d="M12 4H5a1 1 0 0 0-1 1v14a1 1 0 0 0 1 1h7M9 12h11M16 7.5l4.5 4.5-4.5 4.5" />,
  menu: <path d="M3 6h18M3 12h18M3 18h18" />,
} satisfies Record<string, ReactNode>;

export type MenuIconName = keyof typeof icons;

/** Decorative: the control around it carries the accessible name. */
export default function MenuIcon({ name, size = 20 }: { name: MenuIconName; size?: number }) {
  return <svg viewBox="0 0 24 24" width={size} height={size} fill="none" stroke="currentColor" strokeWidth={2} aria-hidden="true">{icons[name]}</svg>;
}
