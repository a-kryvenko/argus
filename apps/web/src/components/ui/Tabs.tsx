import Link from 'next/link';
import styles from './page.module.css';

export type TabLink = { href: string; label: string; current: boolean };

// Tabs that switch between pages, so they are links with aria-current rather than an ARIA tablist.
export function TabLinks({ label, items }: { label: string; items: TabLink[] }) {
  return <nav className={styles.tabs} aria-label={label}>
    {items.map(item => <Link key={item.href} href={item.href} aria-current={item.current ? 'page' : undefined}>{item.label}</Link>)}
  </nav>;
}
