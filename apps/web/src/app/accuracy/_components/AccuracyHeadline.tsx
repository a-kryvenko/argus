'use client';
import { useResource } from '@/hooks/useResource';
import { productApiPath, type ProductConfig } from '@/forecast/products';
import type { ForecastMetrics } from '@/app/accuracy/_lib/types';
import { accuracyHeadline } from '../_lib/transform';

export function accuracySummary(metrics: ForecastMetrics, product: ProductConfig): string {
  const headline = accuracyHeadline(metrics, product.headline, product.variables)
    ?? (metrics.fast_bt_evaluation ? 'Evaluated on an archive replay of fast magnetic-field updates.' : 'No lead-time scores in the published evaluation.');
  return metrics.evaluation?.period ? `${headline} Evaluated ${metrics.evaluation.period}.` : headline;
}

/** The product's accuracy evidence in one or two sentences, for catalog cards. */
export default function AccuracyHeadline({ product, className }: { product: ProductConfig; className?: string }) {
  const { data, error } = useResource<ForecastMetrics>(productApiPath(product, '/metrics'));
  const text = data ? accuracySummary(data, product) : error ? 'Accuracy not yet published.' : 'Loading accuracy…';
  return <p className={className} data-loaded={!!data}>{text}</p>;
}
