'use client';
import { useResource } from '@/hooks/useResource';
import type { Forecast } from '@/forecast/types';
import { productApiPath, type ProductConfig } from '@/forecast/products';
import WorkspaceShell from '@/components/WorkspaceShell';
import ForecastBoard from '@/components/ForecastBoard';
import ProductTabs from '@/components/ProductTabs';
import ProductSummary from '@/components/ProductSummary';
import { Page, PageFooter, PageHeader } from '@/components/ui/Page';

export default function ForecastProduct({ product }: { product: ProductConfig }) {
  const resource = useResource<Forecast>(productApiPath(product));
  return <WorkspaceShell section={product.title}>
    <Page id="forecast-content">
      <PageHeader title={product.title}
        description={<ProductSummary product={product} forecast={resource.data} />} />
      <ProductTabs product={product} current="forecast" />
      <ForecastBoard key={product.slug} product={product} resource={resource} />
      <PageFooter note="Published forecast · all times UTC" />
    </Page>
  </WorkspaceShell>;
}
