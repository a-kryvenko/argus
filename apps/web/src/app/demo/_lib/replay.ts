import type { GicOutlook } from '@/components/gic/gicOutlook';
import type { Forecast } from '@/forecast/types';
import type { DragAssessment } from '../../impacts/satellite-drag/DragRiskView';

export type DemoObservation = { time: string; values: Record<string, number | null> };
type ReplayOffsets = readonly [number, number];
export const REPLAY_OFFSETS: ReplayOffsets = [-96, 72];

export type DemoEventReport = {
  issue_time: string;
  events: Array<{ event_id: string; status: string; available_at: string; arrival_at: string | null }>;
  cme_speed?: Forecast['cme_speed'];
};
export type DemoL1Front = {
  front_time: string;
  trigger_time: string;
  available_at: string;
  estimated_arrival: string;
  receipt_delay_minutes: number;
  update_issued_at?: string;
};

export type DemoIssue = {
  as_of: string;
  forecast?: Forecast | null;
  actuals?: DemoObservation[];
  observations?: Record<string, { value: number; observed_at: string }>;
  solar_events?: DemoEventReport | null;
  assessment?: DragAssessment | null;
  l1_front?: DemoL1Front | null;
  gic?: { outlook: GicOutlook; currentA: number | null; currentAt: string | null };
  /** Releases behind the Now page's outlook; only the Now section carries them. */
  outlook?: { geomagnetic: Forecast | null; speed: Forecast | null };
};

export type DemoEvent = {
  id: string;
  name: string;
  starts_at: string;
  description: string;
  generated_at: string;
  replay_offsets: ReplayOffsets;
  pages: string[];
};

export type DemoPageBundle = {
  event: DemoEvent;
  events: Pick<DemoEvent, 'id' | 'name'>[];
  product?: string;
  initialIssue: { offset: number; data: DemoIssue } | null;
};

export function parseOffset(value: string | null, [start, end] = REPLAY_OFFSETS): number {
  if (value === null || !/^-?\d+$/.test(value)) return start;
  return Math.min(end, Math.max(start, Number(value)));
}

export function replayTime(bundle: Pick<DemoPageBundle, 'event'>, offset: number): number {
  return Date.parse(bundle.event.starts_at) + offset * 3600000;
}

export function countdown(offset: number): string {
  return offset === 0 ? 'T0 · Event begins' : offset < 0 ? `T−${Math.abs(offset)} h · Until event` : `T+${offset} h · Since event`;
}

export function demoHref(path: string, event: string, offset?: number): string {
  const base = `/demo/${event}${path === '/' ? '' : path}`;
  return offset === undefined ? base : `${base}?offset=${offset}`;
}

export function comparisonRows(forecast: Forecast, observations: DemoObservation[], variable: string, now: number) {
  const actuals = new Map(observations.map(row => [Date.parse(row.time), row.values[variable]]));
  const rows = new Map<number, { time: string; low: number | null; median: number | null; high: number | null;
    actual: number | null; cmeNominal?: number; cmeEarly?: number; cmeLate?: number;
    cmeRange?: [number, number] }>();
  for (const point of forecast.predictions) {
    const time = Date.parse(point.valid_time);
    const values = point.variables[variable]?.continuous;
    rows.set(time, { time: point.valid_time, actual: actuals.get(time) ?? null,
      low: values?.q10 ?? null, median: values?.q50 ?? null, high: values?.q90 ?? null });
  }
  if (variable === 'v' && forecast.cme_speed?.events.length && forecast.cme_speed.state !== 'unavailable') {
    for (const point of forecast.cme_speed.points) {
      const row = rows.get(Date.parse(point.valid_time));
      if (row) Object.assign(row, { cmeNominal: point.speed_nominal, cmeEarly: point.speed_early,
        cmeLate: point.speed_late, cmeRange: [point.scenario_lower, point.scenario_upper] });
    }
  }
  // Keep the simulated clock in the plotted domain even when observations are missing.
  if (!rows.has(now)) rows.set(now, { time: new Date(now).toISOString(), low: null, median: null, high: null, actual: null });
  return [...rows.entries()].sort(([a], [b]) => a - b).map(([, row]) => row);
}
