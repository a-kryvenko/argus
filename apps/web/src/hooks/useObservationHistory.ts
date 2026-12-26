'use client';
import { useMemo } from 'react';
import type { ObservationHistory } from '@/observations/history';
import { HOUR } from '@/timeline/timeline';
import { useLiveQuery, type QueryResult } from './useLiveQuery';

/** Hourly history of the last `hours` complete UTC hours. `now` is undefined until the browser's clock is known. */
export function useObservationHistory(keys: string[], hours: number, now: number | undefined): QueryResult<ObservationHistory> {
  const hour = now === undefined ? undefined : Math.floor(now / HOUR) * HOUR;
  const range = useMemo(() => hour === undefined ? undefined : {
    from: new Date(hour - hours * HOUR).toISOString(),
    to: new Date(hour).toISOString(),
  }, [hour, hours]);
  return useLiveQuery<ObservationHistory>(range ? `/observations/history?observations=${keys.join(',')}` : null, range);
}
