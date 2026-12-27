'use client';
import Link from 'next/link';
import { useDemo, useSiteHref } from '@/app/demo/_components/DemoContext';
import { productGroups, products } from '@/forecast/products';
import styles from './conditions.module.css';

const pages = productGroups.flatMap(group => [
  ...(group.key === 'solar-activity' ? [{ href: '/conditions/solar-events', title: 'Solar events' }] : []),
  ...products.filter(product => product.group === group.key).map(product => ({ href: `/conditions/${product.slug}`, title: product.title })),
]);

/** Moves between the detailed pages in Sun-to-Earth order without returning to the overview. */
export default function ConditionsNav({ current }: { current: string }) {
  const demo = useDemo();
  const hrefFor = useSiteHref();
  return <nav className={styles.products} aria-label="Conditions">
    {pages.filter(({ href }) => !demo || demo.has(href)).map(({ href, title }) => <Link key={href} href={hrefFor(href)} aria-current={href === current ? 'page' : undefined}>{title}</Link>)}
  </nav>;
}
