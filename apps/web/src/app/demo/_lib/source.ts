import type { Coverage, ObservationHistory } from '@/observations/history';
import type { Summary } from '@/observations/observations';
import type { HistoryWindow } from '@/hooks/useLiveQuery';
import type { DemoIssue, DemoObservations } from './replay';

const HOUR = 3_600_000;
const DAILY = ['f10_7', 's10', 'm10', 'y10'];
/** Hours covered by one published value. */
const intervalHours = (key: string) => DAILY.includes(key) ? 24 : key === 'kp' || key === 'ap' ? 3 : 1;
const iso = (time: number) => new Date(time).toISOString();

/** The archive's value for the hour, or undefined while the interval it belongs to was not over at `now`. */
function publishedAt({ start, values }: DemoObservations, key: string, time: number, now: number): number | null | undefined {
  const interval = intervalHours(key) * HOUR;
  if (Math.floor(time / interval) * interval + interval > now) return undefined;
  return values[key]?.[(time - Date.parse(start)) / HOUR] ?? null;
}

/** The latest published measurements, in the shape of `/observations`. */
export function replaySummary(observations: DemoObservations, keys: string[], now: number): Summary {
  return Object.fromEntries(keys.map(key => {
    const interval = intervalHours(key) * HOUR;
    for (let time = Math.floor(now / interval) * interval - interval; time >= Date.parse(observations.start); time -= interval) {
      const value = publishedAt(observations, key, time, now);
      if (value != null) return [key, { value, interval_start: iso(time), interval_end: iso(time + interval) }];
    }
    return [key, null];
  }));
}

function coverage(points: { time: number; value: number | null }[]): Coverage {
  const missing = points.filter(point => point.value === null);
  const gaps: Coverage['gaps'] = [];
  for (const { time } of missing) {
    const last = gaps.at(-1);
    if (last && Date.parse(last.to) === time) { last.to = iso(time + HOUR); last.slots++; }
    else gaps.push({ from: iso(time), to: iso(time + HOUR), reason: 'missing', slots: 1 });
  }
  const usable = points.length - missing.length;
  return { expected_slots: points.length, usable_slots: usable, missing_slots: missing.length, invalid_slots: 0,
    percent: points.length ? Math.round(usable / points.length * 1000) / 10 : null, resolution_seconds: 3600, gaps };
}

/** Hourly history as it was known at `now`, in the shape of `/observations/history`. */
export function replayHistory(observations: DemoObservations, keys: string[], { from, to }: HistoryWindow, now: number): ObservationHistory {
  return { from, to, series: Object.fromEntries(keys.map(key => {
    // The last daily value stays in use until the next one, as on the live site.
    const carried = DAILY.includes(key) ? replaySummary(observations, [key], now)[key]?.value ?? null : null;
    const points = [];
    for (let time = Date.parse(from); time < Date.parse(to); time += HOUR) {
      const value = publishedAt(observations, key, time, now);
      points.push({ time, value: value === undefined ? carried : value });
    }
    return [key, { points: points.map(({ time, value }) => ({ observed_at: iso(time), value })), coverage: coverage(points) }];
  })) };
}

/** Answers the API paths behind the site's pages from one archived hour. */
export function readReplay(issue: DemoIssue | undefined, observations: DemoObservations, now: number, path: string, range?: HistoryWindow): unknown {
  const url = new URL(path, 'http://archive');
  const keys = url.searchParams.get('observations')?.split(',') ?? [];
  if (url.pathname === '/observations') return replaySummary(observations, keys, now);
  if (url.pathname === '/observations/history' && range) return replayHistory(observations, keys, range, now);
  if (!issue) return undefined;
  if (url.pathname === '/forecasts/solar-wind-events') return issue.solar_events ? solarEvents(issue.solar_events) : undefined;
  if (url.pathname === '/risk/gic') return issue.gic && { generated_at: iso(now), stations: [], outlook: issue.gic.outlook, reference_line: issue.reference_line };
  const target = url.pathname.replace('/forecasts/', '');
  return issue.forecasts?.[target] ?? (issue.forecast?.target === target ? issue.forecast : undefined);
}

/** The archive holds ENLIL arrival predictions only. */
function solarEvents(report: NonNullable<DemoIssue['solar_events']>) {
  return { ...report, source_status: { WSAEnlilSimulations: { state: 'archived' } }, events: report.events.map(event => ({
    ...event, source: 'DONKI/WSA-ENLIL', kind: 'CME', source_url: null,
    // A DONKI identifier starts with the time the CME was first seen.
    observed_at: `${event.event_id.slice(0, 19)}Z`, arrival_window_start: null, arrival_window_end: null,
  })) };
}
