import type { ChanceLevel, Quantile, Reading } from '@/timeline/timeline';
import type { ProductVariable } from './products';
import type { Forecast } from './types';

/** The part of a release that is still ahead: predictions from the hour in progress onwards. */
export function remainingForecast(forecast: Forecast, hour: number): Forecast {
  return { ...forecast, predictions: forecast.predictions.filter(point => Date.parse(point.valid_time) >= hour) };
}

/** One entry per valid time. Unavailable values stay null instead of disappearing or becoming zero. */
export function quantiles(forecast: Forecast, key: string): Quantile[] {
  return forecast.predictions.map(point => {
    const values = point.variables[key]?.continuous;
    return { time: Date.parse(point.valid_time), low: values?.q10 ?? null, median: values?.q50 ?? null, high: values?.q90 ?? null };
  });
}

/** Chances of reaching each level. Times without a prediction are left out; a zero chance is kept. */
export function chanceLevels(forecast: Forecast, variable: Pick<ProductVariable, 'key' | 'thresholds' | 'mainThreshold'>): ChanceLevel[] {
  return variable.thresholds.map(({ value, label, axisLabel }) => ({
    threshold: value,
    label,
    axisLabel,
    main: value === variable.mainThreshold,
    points: forecast.predictions.flatMap(point => {
      const prediction = point.variables[variable.key]?.binary?.find(item =>
        item.threshold === value && (item.operator === undefined || item.operator === 'gte'));
      return prediction ? [{ time: Date.parse(point.valid_time), probability: prediction.probability }] : [];
    }),
  }));
}

export type CmeSpeedPoint = {
  valid_time: string; speed_background: number; speed_nominal: number; speed_early: number; speed_late: number;
  scenario_lower: number; scenario_upper: number;
};
export type CmeScenarios = { nominal: Reading[]; early: Reading[]; late: Reading[]; range: Quantile[] };

/** The wind speed without a CME. It has no likely range of its own. */
export function backgroundSpeed(points: CmeSpeedPoint[]): Quantile[] {
  return points.map(point => ({ time: Date.parse(point.valid_time), low: null, median: point.speed_background, high: null }));
}

/** Speed curves that assume the predicted CME reaches Earth. */
export function cmeScenarios(points: CmeSpeedPoint[]): CmeScenarios {
  const line = (key: 'speed_nominal' | 'speed_early' | 'speed_late') =>
    points.map(point => ({ time: Date.parse(point.valid_time), value: point[key] }));
  return {
    nominal: line('speed_nominal'), early: line('speed_early'), late: line('speed_late'),
    range: points.map(point => ({ time: Date.parse(point.valid_time), low: point.scenario_lower, median: null, high: point.scenario_upper })),
  };
}
