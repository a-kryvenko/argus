import type { ReactNode } from 'react';
import Link from 'next/link';
import { ArrowUpRight } from 'lucide-react';
import { productGroups, products, type ProductConfig } from '@/forecast/products';
import styles from './forecast.module.css';

/**
 * Forecast products grouped from the Sun to Earth. The live site adds each product's current
 * outlook; the replay maps links to its simulated hour and lists only archived products.
 */
export default function ProductCatalog({ href = path => path, available = () => true, headline, solarEventsHeadline }: {
  href?: (path: string) => string;
  available?: (product: ProductConfig) => boolean;
  headline?: (product: ProductConfig) => ReactNode;
  solarEventsHeadline?: ReactNode;
}) {
  const card = (path: string, title: string, description: string, outlook: ReactNode) =>
    <Link className={styles.productCard} href={href(path)} key={path}>
      <h3>{title}</h3><p>{description}</p>
      {outlook}
      <div className={styles.productCardFooter}><span>Explore forecast</span><ArrowUpRight size={15} aria-hidden="true" /></div>
    </Link>;
  return productGroups.map(group => <section className={styles.catalogGroup} aria-labelledby={`group-${group.key}`} key={group.key}>
    <h2 id={`group-${group.key}`}>{group.title}</h2>
    <p>{group.description}</p>
    <div className={styles.catalogGrid}>
      {group.key === 'solar-activity' && card('/forecasts/solar-events', 'Solar events',
        'When coronal mass ejections will reach Earth and how fast the solar wind will be on impact.', solarEventsHeadline)}
      {products.filter(product => product.group === group.key && available(product))
        .map(product => card(`/forecasts/${product.slug}`, product.title, product.description, headline?.(product)))}
    </div>
  </section>);
}
