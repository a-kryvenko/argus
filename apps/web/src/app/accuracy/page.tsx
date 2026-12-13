import Link from 'next/link';
import { ArrowRight } from 'lucide-react';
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
      {/* One list in Sun-to-Earth order, so products compare row by row. */}
      <ul className={styles.accuracyList} aria-label="Accuracy by product">
        {productGroups.flatMap(group => products.filter(product => product.group === group.key).map(product => <li key={product.slug}>
          <Link href={`/forecasts/${product.slug}/accuracy`}>
            <div><small>{group.title}</small><h2>{product.title}</h2></div>
            <AccuracyHeadline product={product} className={styles.accuracySummary} />
            <span className={styles.accuracyMore}>Details<ArrowRight size={14} aria-hidden="true" /></span>
          </Link>
        </li>))}
      </ul>
      <p className={styles.footerNote}><Link href="/help#metrics">How accuracy is measured</Link>. Scores and evaluated lead times depend on each model release.</p>
      <PageFooter />
    </Page>
  </WorkspaceShell>;
}
