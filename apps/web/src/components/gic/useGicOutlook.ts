'use client';
import { useLiveQuery } from '@/hooks/useLiveQuery';
import { useClock } from '@/hooks/useClock';
import type { Forecast } from '@/forecast/types';
import { buildGicOutlook, type GicOutlook } from './gicOutlook';
import referenceRiskModel from '../../../../../configs/models/gic-reference-line-v1.json';

export type GicEndpoint = '/risk/gic' | '/dashboard/risk/gic';

/**
 * The GIC snapshot and its outlook. The server's published outlook wins; without one (or when the
 * snapshot fails) the outlook is computed in the browser from the geomagnetic forecast.
 */
export function useGicOutlook<T extends { outlook?: GicOutlook | null }>(endpoint: GicEndpoint) {
  const snapshot = useLiveQuery<T>(endpoint);
  // The replay's snapshots always carry the outlook of their hour.
  const published = snapshot.failed ? undefined : snapshot.data?.outlook;
  const needsForecast = !published && (snapshot.data !== undefined || snapshot.failed);
  const geomagnetic = useLiveQuery<Forecast>(needsForecast ? '/forecasts/geomagnetic-activity' : null);
  const now = useClock();
  return { snapshot, outlook: published ?? buildGicOutlook(now, geomagnetic, referenceRiskModel) };
}
