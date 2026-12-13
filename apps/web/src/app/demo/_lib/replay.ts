import type { GicOutlook } from '@/components/gic/gicOutlook';
import type { Forecast, ForecastPoint } from '@/forecast/types';
import type { DensityRelease, DensityScenario, DensityVariant } from './density';

export type DemoObservation = { time: string; values: Record<string, number | null> };
type ReplayOffsets = readonly [number, number];
export const LEGACY_REPLAY_OFFSETS: ReplayOffsets = [-96, 72];

export type DemoEventReport = {
  issue_time: string;
  events: Array<{ event_id: string; status: string; available_at: string; arrival_at: string | null }>;
  cme_speed?: Forecast['cme_speed'];
};
type DemoMetadata = {
  version: string;
  generated_at: string;
  event: { name: string; starts_at: string; source_url: string; description: string };
  observation_source: string;
  input_source: string;
  models: Record<string, { model?: string | null; sha256: string; training_end: string | null; training_evidence: string }>;
  replay_offsets?: ReplayOffsets;
};

export type DemoBundle = DemoMetadata & {
  schema_version: 1;
  observations: DemoObservation[];
  releases: Record<string, Forecast[]>;
  density_scenario?: DensityScenario;
  density_scenario_available?: boolean;
  event_releases?: DemoEventReport[];
  fast_l1?: {
    model: string;
    sha256: string;
    receipt_delay_minutes: number;
    fronts: Array<Omit<DemoL1Front, 'receipt_delay_minutes' | 'update_issued_at'> & {
      predictions: Array<Pick<ForecastPoint, 'valid_time' | 'variables'>>;
    }>;
  };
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
  forecast: Forecast | null;
  solarEvents: DemoEventReport | null;
  densityReleases: Partial<Record<DensityVariant, DensityRelease>>;
  l1Front?: DemoL1Front;
  gic?: { outlook: GicOutlook; currentA: number | null; currentAt: string | null };
  /** Releases behind the Now page's outlook; only the Now section carries them. */
  outlook?: { geomagnetic: Forecast | null; speed: Forecast | null };
};

export type DemoManifest = DemoMetadata & {
  schema_version: 1;
  available_variables_by_product: Record<string, string[]>;
  density_scenario_available: boolean;
};

export type DemoPageBundle = Omit<DemoManifest, 'schema_version' | 'density_scenario_available'> & {
  replay_offsets: ReplayOffsets;
  product?: string;
  observations: DemoObservation[];
  density_scenario?: Omit<DensityScenario, 'releases'>;
  initialIssue: { offset: number; data: DemoIssue } | null;
};

export function parseOffset(value: string | null, [start, end] = LEGACY_REPLAY_OFFSETS): number {
  if (value === null || !/^-?\d+$/.test(value)) return start;
  return Math.min(end, Math.max(start, Number(value)));
}

export function replayTime(bundle: Pick<DemoMetadata, 'event'>, offset: number): number {
  return Date.parse(bundle.event.starts_at) + offset * 3600000;
}

export function countdown(offset: number): string {
  return offset === 0 ? 'T0 · Event begins' : offset < 0 ? `T−${Math.abs(offset)} h · Until event` : `T+${offset} h · Since event`;
}

export function demoHref(path: string, offset: number): string {
  return `/demo${path === '/' ? '' : path}?offset=${offset}`;
}

// Kp and ap are published per 3-hour interval, F10.7 daily, everything else hourly.
function observationInterval(variable: string): number {
  return ['kp', 'ap'].includes(variable) ? 3 * 3600000 : variable === 'f10_7' ? 24 * 3600000 : 3600000;
}

export function observationKnownAt(time: string, variable: string): number {
  const interval = observationInterval(variable);
  return Math.floor(Date.parse(time) / interval) * interval + interval;
}

/**
 * The latest value of each variable that was already published at `now`. A value counts as
 * current while its publication is at most two intervals old, so one missing interval is tolerated.
 */
export function latestKnownValues(observations: DemoObservation[], now: number): Record<string, { value: number; time: string }> {
  const latest: Record<string, { value: number; time: string }> = {};
  for (const observation of observations) {
    for (const [key, value] of Object.entries(observation.values)) {
      if (value == null) continue;
      const knownAt = observationKnownAt(observation.time, key);
      if (knownAt > now || now - knownAt >= 2 * observationInterval(key)) continue;
      if (!latest[key] || Date.parse(latest[key].time) < Date.parse(observation.time)) latest[key] = { value, time: observation.time };
    }
  }
  return latest;
}

export function comparisonRows(forecast: Forecast, observations: DemoObservation[], variable: string,
  now: number, showFuture: boolean, horizon?: number | null) {
  const predictions = forecast.predictions.filter(point => horizon == null || point.lead_hours <= horizon);
  const end = predictions.length ? Math.max(...predictions.map(point => Date.parse(point.valid_time))) : now;
  const rows = new Map<number, { time: string; low: number | null; median: number | null; high: number | null;
    actual: number | null; cmeNominal?: number; cmeEarly?: number; cmeLate?: number;
    cmeRange?: [number, number] }>();
  if (showFuture) {
    for (const point of observations) {
      const time = Date.parse(point.time);
      if (time > end || observationKnownAt(point.time, variable) <= now) continue;
      rows.set(time, { time: point.time, low: null, median: null, high: null, actual: point.values[variable] ?? null });
    }
  }
  for (const point of predictions) {
    const time = Date.parse(point.valid_time);
    const values = point.variables[variable]?.continuous;
    rows.set(time, { time: point.valid_time, actual: null, ...rows.get(time),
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
