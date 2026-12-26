import type { Forecast } from '@/forecast/types';
import { formatMeasurement, formatProbability, formatShortTime } from './format';

export type PeakChance = { probability: number; time: string };
export type PeakValue = { value: number; time: string };

/** Highest probability of `key` reaching `threshold` across the release, and when it occurs. */
export function peakChance(forecast: Forecast, key: string, threshold: number): PeakChance | null {
  let peak: PeakChance | null = null;
  for (const point of forecast.predictions) {
    const probability = point.variables[key]?.binary
      ?.find(item => item.threshold === threshold && (item.operator === undefined || item.operator === 'gte'))?.probability;
    if (probability != null && (!peak || probability > peak.probability)) peak = { probability, time: point.valid_time };
  }
  return peak;
}

/** Highest (or lowest) median (q50) value of `key` across the release, and when it occurs. */
export function peakMedian(forecast: Forecast, key: string, direction: 'highest' | 'lowest' = 'highest'): PeakValue | null {
  let peak: PeakValue | null = null;
  for (const point of forecast.predictions) {
    const value = point.variables[key]?.continuous?.q50;
    if (value != null && (!peak || (direction === 'highest' ? value > peak.value : value < peak.value))) peak = { value, time: point.valid_time };
  }
  return peak;
}

const HOUR = 3_600_000;

/** Releases are hourly; one older than this means newer ones are missing. */
export const isOverdue = (forecast: Forecast, now: number) => now - Date.parse(forecast.issue_time) > 3 * HOUR;

/** What a release says about one UTC day. `from` is later than `start` only for the day in progress. */
export type DayOutlook = {
  start: number; from: number;
  storm: PeakChance | null;
  wind: PeakValue | null;
  /** The last prediction, when it comes before the end of the day. */
  stormUntil: string | null;
  windUntil: string | null;
};

/** The four UTC days starting with the one in progress. Days beyond a release have no peak. */
export function dayOutlooks(geomagnetic: Forecast | null | undefined, wind: Forecast | null | undefined, hour: number): DayOutlook[] {
  const today = Math.floor(hour / (24 * HOUR)) * 24 * HOUR;
  return [0, 1, 2, 3].map(index => {
    const start = today + index * 24 * HOUR, from = Math.max(hour, start), to = start + 24 * HOUR;
    const within = (forecast: Forecast) => ({ ...forecast, predictions: forecast.predictions.filter(point => {
      const time = Date.parse(point.valid_time);
      return time >= from && time < to;
    }) });
    const until = (forecast: Forecast | null | undefined) => {
      const last = forecast?.predictions.at(-1)?.valid_time;
      return last && Date.parse(last) < to - HOUR ? new Date(last).toISOString() : null;
    };
    const storms = geomagnetic && within(geomagnetic), winds = wind && within(wind);
    return {
      start, from, storm: storms ? peakChance(storms, 'kp', 5) : null, wind: winds ? peakMedian(winds, 'v') : null,
      stormUntil: until(storms), windUntil: until(winds),
    };
  });
}

/** What a product's one-line outlook reports: an extreme of the median, or the peak chance of a threshold. */
export type HeadlineRule =
  | { key: string; kind: 'highest' | 'lowest'; unit: string; prefix?: string }
  | { key: string; kind: 'chance'; threshold: number; label: string };

export function forecastHeadline(forecast: Forecast, rules: HeadlineRule[]): string | null {
  const parts = rules.flatMap(rule => {
    if (rule.kind === 'chance') {
      const peak = peakChance(forecast, rule.key, rule.threshold);
      return peak ? [`Up to ${formatProbability(peak.probability)} chance of ${rule.label}, highest ${formatShortTime(peak.time)}`] : [];
    }
    const peak = peakMedian(forecast, rule.key, rule.kind);
    // This is the extreme of the hourly most-likely values, not the most likely extreme.
    const what = rule.kind === 'highest' ? 'peaks at' : 'falls to';
    return peak ? [`${rule.prefix ?? ''}Most likely value ${what} ${formatMeasurement(peak.value, rule.unit)} ${rule.unit} on ${formatShortTime(peak.time)}`] : [];
  });
  return parts.length ? `${parts.join('. ')}.` : null;
}

export type CmeArrival = { event_id: string; status: string; source: string; arrival_at: string | null; glancing_blow?: boolean | null };

/** ENLIL-predicted Earth arrivals, including those whose time has passed; earliest first. */
export function predictedCmeArrivals<T extends CmeArrival>(events: T[]): T[] {
  return events
    .filter(event => event.source === 'DONKI/WSA-ENLIL' && ['predicted_hit', 'prediction_elapsed'].includes(event.status) && event.arrival_at)
    .sort((a, b) => Date.parse(a.arrival_at!) - Date.parse(b.arrival_at!));
}

/**
 * ENLIL-predicted Earth arrivals at or after `issuedAt`, earliest first. Callers pass the events
 * release's issue time: the backend marks arrivals before it as prediction_elapsed, and the
 * release is reissued hourly, so it stays consistent with the rest of that release.
 */
export function upcomingCmeArrivals<T extends CmeArrival>(events: T[], issuedAt: string): T[] {
  const start = Date.parse(issuedAt);
  return predictedCmeArrivals(events).filter(event => event.status === 'predicted_hit' && Date.parse(event.arrival_at!) >= start);
}

export function nextCmeArrival<T extends CmeArrival>(events: T[], issuedAt: string): T | null {
  return upcomingCmeArrivals(events, issuedAt)[0] ?? null;
}
