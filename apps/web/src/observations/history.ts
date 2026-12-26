import type { Reading } from '@/timeline/timeline';

export type Coverage = {
  expected_slots: number; usable_slots: number; missing_slots: number; invalid_slots: number;
  percent: number | null; resolution_seconds: number;
  gaps: { from: string; to: string; reason: 'missing' | 'invalid' | 'partial'; slots: number }[];
};
/** Solar wind and solar flux samples carry `observed_at`; geomagnetic indices carry `interval_start`. */
type HistoryPoint = { observed_at?: string; interval_start?: string; value: number | null; quality?: 'missing' | 'flagged' };
export type ObservationHistory = {
  from: string;
  to: string;
  series: Partial<Record<string, { points: HistoryPoint[]; coverage: Coverage }>>;
};

/** Hourly values of one quantity. Provider-flagged values are unusable, so they count as missing. */
export function historyReadings(history: ObservationHistory | undefined, key: string): Reading[] {
  return (history?.series[key]?.points ?? []).map(point => ({
    time: Date.parse(point.observed_at ?? point.interval_start ?? ''),
    value: point.quality === 'flagged' ? null : point.value,
  }));
}
