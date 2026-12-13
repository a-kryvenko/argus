import type { Coverage } from './HistoryCoverage';
export type Metric = 'bx' | 'by' | 'bz' | 'bt' | 'v' | 'n' | 't';
// Fixed public API units and frames; descriptions need not travel with every poll.
export const windUnits: Record<Metric, string> = { bx: 'nT', by: 'nT', bz: 'nT', bt: 'nT', v: 'km/s', n: 'cm⁻³', t: 'K' };
export const windCoordinates: Partial<Record<Metric, string>> = { bx: 'GSM', by: 'GSM', bz: 'GSM' };
export type Sample = {
  observed_at: string;
  received_at?: string;
  value: number | null;
  quality?: 'missing' | 'flagged';
  source_product?: string;
};
export type Latest = {
  generated_at: string;
  series: Record<Metric, {
    stale_after_seconds: number;
    latest: Sample | null;
    age_seconds: number | null;
    status: 'missing' | 'stale' | 'fresh';
  }>;
};
export type History = {
  resolution_seconds: number;
  from: string;
  to: string;
  series: Partial<Record<Metric, { points: Sample[]; coverage: Coverage }>>;
};
export type ChartPoint = { time: number } & Partial<Record<Metric, number | null>>;

// Break a line at the first missing hour without removing other metrics at that hour.
export function chartPoints(history: History, metrics: Metric[]): ChartPoint[] {
  const step = history.resolution_seconds * 1000;
  const rows = new Map<number, ChartPoint>();
  for (const metric of metrics) {
    let previous: number | undefined;
    for (const point of history.series[metric]?.points ?? []) {
      const time = Date.parse(point.observed_at);
      if (previous !== undefined && time - previous > step) {
        const missing = previous + step;
        const gap = rows.get(missing) ?? { time: missing };
        gap[metric] = null;
        rows.set(missing, gap);
      }
      const row = rows.get(time) ?? { time };
      row[metric] = point.quality === 'flagged' ? null : point.value;
      rows.set(time, row);
      previous = time;
    }
  }
  return [...rows.values()].sort((a, b) => a.time - b.time);
}
