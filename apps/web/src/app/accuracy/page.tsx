import Link from 'next/link';
import { ArrowUpRight } from 'lucide-react';
import { Page, PageAction, PageFooter, PageHeader } from '@/components/ui/Page';
import { productGroups, products } from '@/forecast/products';
import WorkspaceShell from '@/components/WorkspaceShell';
import AccuracyHeadline from './_components/AccuracyHeadline';
import styles from '@/components/forecast.module.css';

export const metadata = { title: 'Accuracy', description: 'How well each Argus forecast matched what was later observed.' };
export default function Accuracy() {
  return <WorkspaceShell section="Accuracy" contentId="metrics-content">
    <Page id="metrics-content">
      <PageHeader title="Accuracy" description="How well each forecast matched what was later observed. Every score below comes from forecasts compared with measurements, not from the model's own estimate."
        actions={<PageAction href="https://github.com/a-kryvenko/argus/tree/master/docs/accuracy" external>Accuracy comparison report</PageAction>} />
      {productGroups.map(group => <section className={styles.catalogGroup} aria-labelledby={`accuracy-${group.key}`} key={group.key}>
        <h2 id={`accuracy-${group.key}`}>{group.title}</h2>
        <div className={styles.catalogGrid}>{products.filter(product => product.group === group.key).map(product =>
          <Link className={styles.productCard} href={`/forecasts/${product.slug}/accuracy`} key={product.slug}>
            <h3>{product.title}</h3>
            <AccuracyHeadline product={product} className={styles.productHeadline} />
            <div className={styles.productCardFooter}><span>Explore accuracy</span><ArrowUpRight size={15} aria-hidden="true" /></div>
          </Link>)}</div>
      </section>)}
      <p className={styles.footerNote}><Link href="/help#metrics">How accuracy is measured</Link>. Scores and evaluated lead times depend on each model release.</p>
      <PageFooter />
    </Page>
  </WorkspaceShell>;
}
