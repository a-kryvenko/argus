import Link from 'next/link';
import { ArrowUpRight } from 'lucide-react';
import { productGroups, products, type ProductConfig } from '@/forecast/products';
import styles from './forecast.module.css';

/**
 * The replay's products from the Sun to Earth. Its archive has no measurements before the
 * simulated time, so it lists the archived forecasts instead of a common timeline.
 */
export default function ProductCatalog({ href, available }: {
  href: (path: string) => string;
  available: (product: ProductConfig) => boolean;
}) {
  const card = (path: string, title: string, description: string) =>
    <Link className={styles.productCard} href={href(path)} key={path}>
      <h3>{title}</h3><p>{description}</p>
      <div className={styles.productCardFooter}><span>Explore forecast</span><ArrowUpRight size={15} aria-hidden="true" /></div>
    </Link>;
  return productGroups.map(group => <section className={styles.catalogGroup} aria-labelledby={`group-${group.key}`} key={group.key}>
    <h2 id={`group-${group.key}`}>{group.title}</h2>
    <p>{group.description}</p>
    <div className={styles.catalogGrid}>
      {group.key === 'solar-activity' && card('/conditions/solar-events', 'Solar events',
        'When coronal mass ejections will reach Earth and how fast the solar wind will be on impact.')}
      {products.filter(product => product.group === group.key && available(product))
        .map(product => card(`/conditions/${product.slug}`, product.title, product.description))}
    </div>
  </section>);
}
