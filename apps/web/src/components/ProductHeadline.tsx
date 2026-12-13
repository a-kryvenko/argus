'use client';
import { useResource } from '@/hooks/useResource';
import { forecastHeadline, nextCmeArrival, type CmeArrival } from '@/forecast/outlook';
import { formatShortTime } from '@/forecast/format';
import { productApiPath, type ProductConfig } from '@/forecast/products';
import type { Forecast } from '@/forecast/types';

/** The product's current outlook in one sentence, read from its latest release. */
export default function ProductHeadline({ product, className }: { product: ProductConfig; className?: string }) {
  const { data, error } = useResource<Forecast>(productApiPath(product));
  const text = data ? forecastHeadline(data, product.headline) ?? 'No outlook values in the latest release.'
    : error ? 'Outlook unavailable.' : 'Loading outlook…';
  return <p className={className} data-loaded={!!data}>{text}</p>;
}

/** The next predicted CME arrival in one sentence. */
export function SolarEventsHeadline({ className }: { className?: string }) {
  const { data, error } = useResource<{ issue_time: string; events: CmeArrival[] }>('/forecasts/solar-wind-events');
  const arrival = data && nextCmeArrival(data.events, data.issue_time);
  const text = !data ? (error ? 'Outlook unavailable.' : 'Loading outlook…')
    : arrival?.arrival_at ? `Next CME arrival ${formatShortTime(arrival.arrival_at)}${arrival.glancing_blow ? ', glancing blow' : ''}.`
      : 'No CME arrivals expected in the current model runs.';
  return <p className={className} data-loaded={!!data}>{text}</p>;
}
