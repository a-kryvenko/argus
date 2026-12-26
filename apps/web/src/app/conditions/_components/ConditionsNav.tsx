import Link from 'next/link';
import { productGroups, products } from '@/forecast/products';
import styles from './conditions.module.css';

const pages = productGroups.flatMap(group => [
  ...(group.key === 'solar-activity' ? [{ href: '/conditions/solar-events', title: 'Solar events' }] : []),
  ...products.filter(product => product.group === group.key).map(product => ({ href: `/conditions/${product.slug}`, title: product.title })),
]);

/** Moves between the detailed pages in Sun-to-Earth order without returning to the overview. */
export default function ConditionsNav({ current }: { current: string }) {
  return <nav className={styles.products} aria-label="Conditions">
    {pages.map(({ href, title }) => <Link key={href} href={href} aria-current={href === current ? 'page' : undefined}>{title}</Link>)}
  </nav>;
}
