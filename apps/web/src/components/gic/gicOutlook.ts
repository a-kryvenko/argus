import type { QueryResult } from '@/app/observations/useLiveQuery';
import type { Forecast, ForecastPoint } from '@/forecast/types';

type GicRiskModel = {
  kp_cutoffs: number[];
  current_thresholds_a: number[];
  default_threshold_a: number;
  exceedance_by_kp_band: number[][];
};

export type GicOutlookRow = {
  start: string;
  end: string;
  probability: number | null;
  peakCurrentA?: number | null;
};

export type GicOutlook = {
  status: 'loading' | 'available' | 'partial' | 'unavailable';
  thresholdA: number;
  rows: GicOutlookRow[];
  issuedAt: string | null;
  peak: GicOutlookRow | null;
};

const intervalMs = 3 * 60 * 60 * 1000;
const intervalCount = 8;

function currentRisk(point: ForecastPoint | undefined, cutoffs: number[], exceedanceRates: number[]) {
  const thresholds = point?.variables.kp?.binary;
  if (!thresholds) return null;

  // Differences of nested exceedance probabilities give disjoint Kp band probabilities.
  let upper = 1;
  let risk = 0;
  for (const [index, cutoff] of cutoffs.entries()) {
    const probability = thresholds.find(option =>
      option.threshold === cutoff && (option.operator === undefined || option.operator === 'gte'))?.probability;
    if (probability === undefined || !Number.isFinite(probability) || probability < 0 || probability > upper) return null;
    risk += (upper - probability) * exceedanceRates[index];
    upper = probability;
  }
  return risk + upper * exceedanceRates[cutoffs.length];
}

export function buildGicOutlook(now: number | undefined, query: QueryResult<Forecast>, model: GicRiskModel): GicOutlook {
  const thresholdA = model.default_threshold_a;
  if (now === undefined || query.loading) return { status: 'loading', thresholdA, rows: [], issuedAt: null, peak: null };

  const forecast = query.data;
  const issue = Date.parse(forecast?.issue_time ?? '');
  const release = !query.failed && forecast?.target === 'geomagnetic-activity' && issue <= now ? forecast : undefined;
  const points = new Map(release?.predictions.map(point => [Date.parse(point.valid_time), point]));
  const column = model.current_thresholds_a.indexOf(thresholdA);
  const exceedanceRates = model.exceedance_by_kp_band.map(band => band[column]);
  const firstStart = Math.ceil(now / intervalMs) * intervalMs;
  const rows = Array.from({ length: intervalCount }, (_, index): GicOutlookRow => {
    const start = firstStart + index * intervalMs;
    return {
      start: new Date(start).toISOString(),
      end: new Date(start + intervalMs).toISOString(),
      probability: currentRisk(points.get(start), model.kp_cutoffs, exceedanceRates),
    };
  });
  const peak = rows.reduce<GicOutlookRow | null>((highest, row) => {
    if (row.probability === null) return highest;
    return row.probability > (highest?.probability ?? -1) ? row : highest;
  }, null);
  const status = peak ? rows.some(row => row.probability === null) ? 'partial' : 'available' : 'unavailable';
  return { status, thresholdA, rows, issuedAt: peak ? release?.issue_time ?? null : null, peak };
}
