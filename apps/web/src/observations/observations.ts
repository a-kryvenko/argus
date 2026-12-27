import type { QueryResult } from '@/hooks/useLiveQuery';

type SummaryPoint = {
  value: number | null;
  quality?: 'missing' | 'flagged';
  source_product?: string;
  observed_at?: string;
  interval_start?: string;
  interval_end?: string;
};
export type Summary = Partial<Record<string, SummaryPoint | null>>;
export type LiveSnapshot = QueryResult<Summary> & { now?: number };

/** What the overview pages show. They share one request, so its order must not differ between them. */
export const OVERVIEW_KEYS = ['v', 'n', 'bz', 'bt', 'kp', 'dst', 'f10_7'];

const geomagneticDelays: Record<string, number> = { kp: 4, ap: 4, dst: 2 };
const dailyFlux = ['f10_7', 's10', 'm10', 'y10'];

/** Seconds after which a value counts as delayed, measured from the end of its interval. */
export function delayedAfter(key: string, archived = false): number {
  if (dailyFlux.includes(key)) return 48 * 3600;
  // The replay's archive has one solar wind value per hour.
  return key in geomagneticDelays ? geomagneticDelays[key] * 3600 : archived ? 2 * 3600 : 600;
}

export type Measurement = {
  point: SummaryPoint | null | undefined;
  /** When the value was measured, or when its interval began. */
  measuredAt: string | undefined;
  usable: boolean;
  status: string;
};

// A successful refresh does not make an old or provider-flagged sample usable.
export function measurement(key: string, snapshot: LiveSnapshot): Measurement {
  const point = snapshot.data?.[key];
  const now = snapshot.now ?? snapshot.receivedAt;
  const endedAt = point?.interval_end ?? point?.observed_at;
  const stale = endedAt != null && now != null && now - Date.parse(endedAt) > delayedAfter(key, snapshot.archived) * 1000;
  const outdated = snapshot.now != null && snapshot.receivedAt != null && snapshot.now - snapshot.receivedAt > 120_000;
  const flagged = point?.quality === 'flagged';
  const missing = point?.value == null || point.quality === 'missing';
  const status = !snapshot.data ? snapshot.failed ? 'Unavailable' : 'Loading' : missing ? 'No data' : flagged ? 'Flagged' :
    stale ? 'Delayed' : outdated ? 'Old snapshot' : 'Recent';
  return { point, measuredAt: point?.observed_at ?? point?.interval_start, usable: !missing && !flagged && !stale && !outdated, status };
}
