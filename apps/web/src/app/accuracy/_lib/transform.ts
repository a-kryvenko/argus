import type { BinaryMetricsPoint, ForecastMetrics } from '@/app/accuracy/_lib/types';
import type { HeadlineRule } from '@/forecast/outlook';

export type VariableMetrics = ForecastMetrics['variables'][string];
export type ScoreKey = Exclude<keyof BinaryMetricsPoint, 'lead_hours' | 'reliability'>;
export type MetricRow = { lead_hours: number; values: Record<string, number | null> };
export const scoreLabels: Record<ScoreKey, string> = {
  brier_score: 'Brier score', roc_auc: 'ROC AUC', average_precision: 'Average precision',
  threat_score: 'Threat score', heidke_skill_score: 'Heidke skill score',
};
export const scoreNotes: Record<ScoreKey, string> = {
  brier_score: 'Mean squared error of event probabilities · lower is better.',
  roc_auc: 'Area under the ROC curve · higher is better.',
  average_precision: 'Summary of precision and recall · higher is better.',
  threat_score: 'Hits / (hits + misses + false alarms) · higher is better.',
  heidke_skill_score: 'Skill relative to chance agreement · 0 means no skill over chance; 1 is perfect.',
};
// Products name the 80% range scores either coverage_80 / interval_width_80 or coverage80 / width80.
export const metricLabel = (key: string) => ({ mae: 'MAE', rmse: 'RMSE', bias: 'Bias', coverage_80: 'Inside likely range', coverage80: 'Inside likely range',
  interval_width_80: 'Likely range width', width80: 'Likely range width', n: 'Samples' }[key] ?? key.replaceAll('_', ' '));
const integerFormat = new Intl.NumberFormat('en-US', { maximumFractionDigits: 0 });
const fractionFormat = new Intl.NumberFormat('en-US', { maximumFractionDigits: 3 });
const exactFormat = new Intl.NumberFormat('en-US', { useGrouping: false, maximumSignificantDigits: 21 });
export const metricNumber = (value: number | null | undefined) => {
  if (value == null || !Number.isFinite(value)) return '—';
  const magnitude = Math.abs(value);
  if (magnitude > 0 && magnitude < 0.001) return value > 0 ? '<0.001' : '>-0.001';
  return (magnitude >= 1 ? integerFormat : fractionFormat).format(value);
};
export const metricTitle = (value: number | null | undefined) => value == null || !Number.isFinite(value)
  ? undefined : exactFormat.format(value);
export function metricUnit(key: string, unit: string) {
  if (['mae', 'rmse', 'bias', 'interval_width_80', 'width80'].includes(key) || /^q\d+_pinball$/.test(key)) return unit;
  if (key.startsWith('coverage') || ['lower_tail', 'upper_tail'].includes(key)) return 'fraction';
  if (key === 'n' || key === 'scheduled') return 'samples';
  return '';
}
export function leadHours(variable?: VariableMetrics) {
  return [...new Set([...(variable?.continuous?.by_lead_hour.map(row => row.lead_hours) ?? []),
    ...(variable?.binary.flatMap(series => series.by_lead_hour.map(row => row.lead_hours)) ?? [])])].sort((a, b) => a - b);
}
export function continuousKeys(variable?: VariableMetrics) {
  return [...new Set(variable?.continuous?.by_lead_hour.flatMap(row => Object.keys(row.values)) ?? [])];
}
export function binaryRows(variable: VariableMetrics, score: ScoreKey): MetricRow[] {
  const hours = [...new Set(variable.binary.flatMap(series => series.by_lead_hour.map(row => row.lead_hours)))].sort((a, b) => a - b);
  return hours.map(lead_hours => ({ lead_hours, values: Object.fromEntries(variable.binary.map(series => [String(series.threshold), series.by_lead_hour.find(row => row.lead_hours === lead_hours)?.[score] ?? null])) }));
}
// A null separator prevents drawing a line across omitted hourly evaluations.
export function chartRows(rows: MetricRow[]): MetricRow[] {
  const sorted = [...rows].sort((a, b) => a.lead_hours - b.lead_hours);
  return sorted.flatMap((row, index) => index > 0 && row.lead_hours - sorted[index - 1].lead_hours > 1
    ? [{ lead_hours: sorted[index - 1].lead_hours + 1, values: {} }, row] : [row]);
}

type HeadlineVariable = { key: string; label: string };
// Two significant figures: an average error is itself uncertain, so 50,133 K reads as 50,000 K.
const errorFormat = new Intl.NumberFormat('en-US', { maximumSignificantDigits: 2 });
const percentFormat = new Intl.NumberFormat('en-US', { style: 'percent', maximumFractionDigits: 0 });

/**
 * One plain sentence of evidence at a fixed lead time for the quantity the product's forecast
 * headline reports: typical error and range coverage for a value rule, or how well event hours
 * are ranked (ROC AUC) for a chance rule. The first rule with scores wins.
 */
export function accuracyHeadline(metrics: ForecastMetrics, rules: HeadlineRule[], variables: HeadlineVariable[], lead = 24): string | null {
  for (const rule of rules) {
    const scores = metrics.variables[rule.key];
    if (rule.kind === 'chance') {
      const auc = scores?.binary.find(item => item.threshold === rule.threshold)?.by_lead_hour.find(point => point.lead_hours === lead)?.roc_auc;
      if (auc != null) return `${lead} h ahead, hours with ${rule.label} were given a higher chance than other hours ${percentFormat.format(auc)} of the time.`;
      continue;
    }
    const values = scores?.continuous?.by_lead_hour.find(point => point.lead_hours === lead)?.values;
    if (values?.mae == null) continue;
    const label = variables.find(variable => variable.key === rule.key)?.label ?? rule.key;
    // The API names 80% coverage either coverage80 or coverage_80 depending on the product.
    const coverage = values.coverage_80 ?? values.coverage80;
    const samples = values.n == null ? '' : ` across ${integerFormat.format(values.n)} forecasts`;
    return `${lead} h ahead, ${label} forecasts were off by ${errorFormat.format(values.mae)}${rule.unit === 'index' ? '' : ` ${rule.unit}`} on average${samples}`
      + (coverage == null ? '.' : `; ${percentFormat.format(coverage)} of outcomes fell inside the likely range.`);
  }
  return null;
}
