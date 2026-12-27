import type { GicOutlook } from '@/components/gic/gicOutlook';
import type { ReferenceLineSnapshot } from '@/components/gic/GicReferenceLine';
import type { Forecast } from '@/forecast/types';
import type { Reading } from '@/timeline/timeline';
import type { DragAssessment } from '../../impacts/satellite-drag/DragRiskView';

export type DemoObservation = { time: string; values: Record<string, number | null> };
/** Hourly measurements from 30 days before the replay to its end; `values` start at `start`. */
export type DemoObservations = { start: string; values: Record<string, (number | null)[]> };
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
  /** Every product's release by API target, for the pages that show them together. */
  forecasts?: Record<string, Forecast | null>;
  actuals?: DemoObservation[];
  solar_events?: DemoEventReport | null;
  assessment?: DragAssessment | null;
  l1_front?: DemoL1Front | null;
  gic?: { outlook: GicOutlook };
  reference_line?: ReferenceLineSnapshot['reference_line'];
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
  observations: DemoObservations;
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

/** Whether the event's archive holds this site path. */
export function hasDemoPage({ pages }: Pick<DemoEvent, 'pages'>, path: string): boolean {
  const page = /^\/(?:conditions|impacts)\/([a-z0-9-]+)$/.exec(path)?.[1];
  return ['/', '/conditions', '/aurora'].includes(path) || !!page && pages.includes(page);
}

export function demoHref(path: string, event: string, offset?: number): string {
  const base = `/demo/${event}${path === '/' ? '' : path}`;
  return offset === undefined ? base : `${base}?offset=${offset}`;
}

/** What was measured after the simulated time. The archive stores southward field as bs = −Bz, with 0 for northward. */
export function outcomeReadings(observations: DemoObservation[], observed: string): Reading[] {
  return observations.map(({ time, values }) => ({
    time: Date.parse(time),
    value: (observed === 'bz' ? values.bs == null ? null : 0 - values.bs : values[observed]) ?? null,
  }));
}
