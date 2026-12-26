import { useMemo } from 'react';
import { formatMeasurement, formatProbability, formatShortTime } from '@/forecast/format';
import { chanceLevels, quantiles, remainingForecast } from '@/forecast/layers';
import { isOverdue, peakChance, peakMedian } from '@/forecast/outlook';
import type { ProductVariable } from '@/forecast/products';
import type { Forecast } from '@/forecast/types';
import type { QueryResult } from '@/hooks/useLiveQuery';
import { historyReadings, type ObservationHistory } from '@/observations/history';
import { measurement, type LiveSnapshot } from '@/observations/observations';
import { levelBlocks, pointAt, type TimeWindow } from '@/timeline/timeline';
import type { TimelineData } from '@/timeline/TimelineChart';

/** Forecast releases are hourly. */
export const FORECAST_REFRESH_MS = 5 * 60_000;

export type VariableSources = {
  /** Undefined until the browser's clock is known. */
  window: TimeWindow | undefined;
  history: QueryResult<ObservationHistory>;
  snapshot: LiveSnapshot;
  forecast: QueryResult<Forecast>;
};

export type VariableLabel = { value: string; unit?: string; status?: string; note: string };

/** The latest measurement and the forecast extreme within the visible period. */
function currentLabel(variable: ProductVariable, { window, snapshot, forecast }: VariableSources, visible: Forecast | undefined): VariableLabel {
  const { point, usable, status } = measurement(variable.observed, snapshot);
  const level = variable.thresholds.find(item => item.value === variable.mainThreshold);
  const chance = visible && level && peakChance(visible, variable.key, level.value);
  const extreme = visible && variable.quantile && peakMedian(visible, variable.key, variable.extreme);
  const issued = visible && window && isOverdue(visible, window.now) ? ` · forecast issued ${formatShortTime(visible.issue_time)}` : '';
  return {
    value: formatMeasurement(point?.value, variable.unit), unit: variable.unit, status: usable || !snapshot.data ? undefined : status,
    // Sums up what the chart draws: a curve where there is one, otherwise the levels.
    note: extreme ? `${variable.extreme === 'highest' ? 'Up to' : 'Down to'} ${formatMeasurement(extreme.value, variable.unit)} ${variable.unit}, ${formatShortTime(extreme.time)}${issued}`
      : chance ? `Up to ${formatProbability(chance.probability)} chance of ${level!.label}, ${formatShortTime(chance.time)}${issued}`
        : forecast.data ? 'No current forecast' : forecast.failed ? 'Forecast unavailable' : 'Loading forecast…',
  };
}

/** What a chart of this width shows at one time. */
export function labelAt(time: number, window: TimeWindow, width: number, variable: ProductVariable, data: TimelineData): VariableLabel {
  if (time < window.hour) {
    const value = pointAt(data.observed ?? [], time)?.value;
    return { value: formatMeasurement(value, variable.unit), unit: variable.unit, note: value == null ? 'No measurement' : 'Measured' };
  }
  const level = data.levels?.find(item => item.main);
  if (level) {
    const block = levelBlocks(level.points, window, width).find(item => item.from <= time && time < item.to);
    return block ? { value: formatProbability(block.peak), note: `Highest chance of ${level.label} in this block` } : { value: '—', note: 'No forecast' };
  }
  const point = pointAt(data.quantiles ?? [], time);
  return point?.median == null ? { value: '—', unit: variable.unit, note: 'No forecast' } : {
    value: formatMeasurement(point.median, variable.unit), unit: variable.unit,
    note: `Most likely · range ${formatMeasurement(point.low, variable.unit)} to ${formatMeasurement(point.high, variable.unit)}`,
  };
}

/** One quantity from measurement to forecast: its chart data and the reading beside the chart. */
export function useVariableView(variable: ProductVariable, sources: VariableSources, hover: number | undefined, width: number) {
  const { window, history, forecast } = sources;
  const hour = window?.hour, end = window?.to;
  const remaining = useMemo(() => forecast.data && hour !== undefined ? remainingForecast(forecast.data, hour) : undefined, [forecast.data, hour]);
  const visible = useMemo(() => remaining && { ...remaining, predictions: remaining.predictions.filter(point => Date.parse(point.valid_time) < end!) }, [remaining, end]);
  const data = useMemo<TimelineData>(() => ({
    observed: historyReadings(history.data, variable.observed), bars: variable.key === 'kp', range: variable.range, unit: variable.unit,
    quantiles: remaining && variable.quantile ? quantiles(remaining, variable.key) : undefined,
    // The speed keeps its curve; its levels are on the detailed page.
    levels: remaining && !variable.quantile ? chanceLevels(remaining, variable) : undefined,
  }), [history.data, variable, remaining]);
  return { data, label: hover !== undefined && window ? labelAt(hover, window, width, variable, data) : currentLabel(variable, sources, visible) };
}
