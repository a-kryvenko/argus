'use client';
import { useMemo, useState } from 'react';
import ForecastBoard from '@/components/ForecastBoard';
import ProductSummary from '@/components/ProductSummary';
import ProductTabs from '@/components/ProductTabs';
import { Page, PageFooter, PageHeader } from '@/components/ui/Page';
import { remainingForecast } from '@/forecast/layers';
import { productApiPath, type ProductConfig } from '@/forecast/products';
import type { Forecast } from '@/forecast/types';
import { useClock } from '@/hooks/useClock';
import { useLiveQuery } from '@/hooks/useLiveQuery';
import { useObservationHistory } from '@/hooks/useObservationHistory';
import { useResource } from '@/hooks/useResource';
import type { Summary } from '@/observations/observations';
import { DEFAULT_HOURS } from '@/timeline/PeriodControls';
import { HOUR } from '@/timeline/timeline';
import ConditionsNav from './ConditionsNav';

export default function ConditionProduct({ product }: { product: ProductConfig }) {
  const now = useClock();
  const [pastHours, setPastHours] = useState(DEFAULT_HOURS);
  const resource = useResource<Forecast>(productApiPath(product));
  const observed = product.variables.map(variable => variable.observed);
  const history = useObservationHistory(observed, pastHours, now);
  const snapshot = useLiveQuery<Summary>(`/observations?observations=${observed.join(',')}`);
  const hour = now === undefined ? undefined : Math.floor(now / HOUR) * HOUR;
  // The outlook sentence describes what is still ahead, not hours that have already passed.
  const remaining = useMemo(() => resource.data && hour !== undefined ? remainingForecast(resource.data, hour) : null, [resource.data, hour]);
  return <Page>
    <PageHeader title={product.title} description={<ProductSummary product={product} forecast={remaining} />} />
    <ConditionsNav current={`/conditions/${product.slug}`} />
    <ProductTabs product={product} current="forecast" />
    <ForecastBoard key={product.slug} product={product} resource={resource} now={now}
      measured={{ pastHours, onPastHours: setPastHours, history, snapshot: { ...snapshot, now } }} />
    <PageFooter note={snapshot.archived ? 'Historical replay · all times UTC' : 'Operational measurements and published forecasts · all times UTC'} />
  </Page>;
}
