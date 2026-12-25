import type { Metric } from './solarWind';
import type { IndexMetric } from './geomagnetic';
import type { LiveSnapshot } from './useLiveQuery';
import { chartColor } from '@/components/chartTheme';
import { variables } from '@/lib/variables';

export type Selection = Metric | IndexMetric | 'f10_7';
const shortLabels: Partial<Record<Selection, string>> = { bt: 'Total field Bt', kp: 'Kp', f10_7: 'F10.7' };
// Bz and Bt share a chart, so they take distinct series colors.
const [blue, gold, teal, violet, coral] = chartColor.series;
export const metricColors: Record<Selection, string> = {
  v: blue, n: violet, bz: teal, bt: gold, bx: blue, by: coral,
  t: coral, kp: blue, dst: teal, f10_7: gold,
};
export const selections: Selection[] = ['v', 'n', 'bz', 'bt', 'kp', 'dst', 'bx', 'by', 't', 'f10_7'];
export function isWind(metric: Selection): metric is Metric { return metric !== 'kp' && metric !== 'dst' && metric !== 'f10_7'; }
export function definition(metric: Selection) {
  const { label, unit, frame } = variables[metric];
  // Kp is dimensionless, so readings are shown without "index".
  return { label: shortLabels[metric] ?? label, unit: metric === 'kp' ? '' : unit, frame };
}
export function number(value: number | null | undefined, digits = 1) {
  return value == null || !Number.isFinite(value) ? '—' : value.toLocaleString('en-US', { maximumFractionDigits: digits });
}
export function stamp(value: string | number | undefined) {
  return value === undefined ? '—' : new Date(value).toISOString().replace('T', ' ').slice(0, 16);
}

// A successful refresh does not make an old or provider-flagged sample usable.
export function measurement(metric: Selection, snapshot: LiveSnapshot) {
  const point = snapshot.data?.[metric];
  const staleAfter = metric === 'f10_7' ? 172800 : isWind(metric) ? 600 : metric === 'kp' ? 14400 : 7200;
  const series = point ? { stale_after_seconds: staleAfter } : undefined;
  const now = snapshot.now ?? snapshot.receivedAt;
  const measuredAt = point && ('observed_at' in point ? point.observed_at : point.interval_end);
  const age = measuredAt && now != null ? Math.max(0, (now - Date.parse(measuredAt)) / 1000) : null;
  const stale = age != null && age > staleAfter;
  const outdated = snapshot.now && snapshot.receivedAt ? snapshot.now - snapshot.receivedAt > 120000 : false;
  const flagged = point?.quality === 'flagged';
  const missing = point?.value == null || point.quality === 'missing';
  const usable = !missing && !flagged && !stale && !outdated;
  const status = !snapshot.data ? snapshot.failed ? 'Unavailable' : 'Loading' : missing ? 'No data' : flagged ? 'Flagged' :
    stale ? 'Delayed' : outdated ? 'Old snapshot' : 'Recent';
  return { series, point, age, stale, outdated, flagged, missing, usable, status };
}
