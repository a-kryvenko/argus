import ProductCatalog from '@/components/ProductCatalog';
import ProductHeadline, { SolarEventsHeadline } from '@/components/ProductHeadline';
import WorkspaceShell from '@/components/WorkspaceShell';
import { Page, PageFooter, PageHeader } from '@/components/ui/Page';
import styles from '@/components/forecast.module.css';

export const metadata = { title: 'Forecasts' };

export default function Forecasts() {
  return <WorkspaceShell section="Forecasts">
    <Page id="forecast-content">
      <PageHeader title="Forecasts" description="Outlooks from solar activity through the solar wind to geomagnetic conditions at Earth." />
      <ProductCatalog headline={product => <ProductHeadline product={product} className={styles.productHeadline} />}
        solarEventsHeadline={<SolarEventsHeadline className={styles.productHeadline} />} />
      <p className={styles.footerNote}>Data availability and forecast horizon depend on the published release. Units and supported variables are fixed for each product.</p>
      <PageFooter />
    </Page>
  </WorkspaceShell>;
}
