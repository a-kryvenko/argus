'use client';
import { useMemo, type ReactNode } from 'react';
import Link from 'next/link';
import { formatMeasurement, formatProbability, formatShortTime } from '@/forecast/format';
import { chanceLevels, quantiles, remainingForecast } from '@/forecast/layers';
import { peakChance, peakMedian } from '@/forecast/outlook';
import { productApiPath, productsBySlug, type ProductVariable } from '@/forecast/products';
import type { Forecast } from '@/forecast/types';
import { useLiveQuery, type QueryResult } from '@/hooks/useLiveQuery';
import { useWidth } from '@/hooks/useWidth';
import { historyReadings, type ObservationHistory } from '@/observations/history';
import { measurement, type LiveSnapshot } from '@/observations/observations';
import { levelBlocks, pointAt, type TimeWindow } from '@/timeline/timeline';
import TimelineChart, { type TimelineData, type TimeMarks } from '@/timeline/TimelineChart';
import styles from './conditions.module.css';

/** Forecast releases are hourly. */
export const FORECAST_REFRESH_MS = 5 * 60_000;

export type RowContext = {
  /** Undefined until the browser's clock is known. */
  window: TimeWindow | undefined;
  history: QueryResult<ObservationHistory>;
  snapshot: LiveSnapshot;
  marks: TimeMarks;
  hover: number | undefined;
  onHover: (time: number | undefined) => void;
};

type Label = { value: string; unit?: string; status?: string; note: string };

/** The latest measurement and the forecast extreme within the visible period. */
function currentLabel(variable: ProductVariable, snapshot: LiveSnapshot, forecast: QueryResult<Forecast>, visible: Forecast | undefined): Label {
  const { point, usable, status } = measurement(variable.observed, snapshot);
  const level = variable.thresholds.find(item => item.value === variable.mainThreshold);
  const chance = visible && level && peakChance(visible, variable.key, level.value);
  const extreme = visible && variable.quantile && peakMedian(visible, variable.key, variable.extreme);
  return {
    value: formatMeasurement(point?.value, variable.unit), unit: variable.unit, status: usable || !snapshot.data ? undefined : status,
    // Sums up what the row draws: a curve where there is one, otherwise the levels.
    note: extreme ? `${variable.extreme === 'highest' ? 'Up to' : 'Down to'} ${formatMeasurement(extreme.value, variable.unit)} ${variable.unit}, ${formatShortTime(extreme.time)}`
      : chance ? `Up to ${formatProbability(chance.probability)} chance of ${level!.label}, ${formatShortTime(chance.time)}`
        : forecast.data ? 'No current forecast' : forecast.failed ? 'Forecast unavailable' : 'Loading forecast…',
  };
}

/** What the row's chart shows at one time. */
function labelAt(time: number, window: TimeWindow, width: number, variable: ProductVariable, data: TimelineData): Label {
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

export function Row({ href, title, label, children }: { href: string; title: string; label: ReactNode; children: ReactNode }) {
  return <div className={styles.row} role="group" aria-label={title}>
    <div className={styles.label}><h3><Link href={href}>{title}</Link></h3>{label}</div>
    {children}
  </div>;
}

function VariableRow({ href, title, variable, forecast, window, history, snapshot, marks, hover, onHover }: RowContext & {
  href: string; title: string; variable: ProductVariable; forecast: QueryResult<Forecast>;
}) {
  const [plot, width] = useWidth<HTMLDivElement>();
  const hour = window?.hour, end = window?.to;
  const remaining = useMemo(() => forecast.data && hour !== undefined ? remainingForecast(forecast.data, hour) : undefined, [forecast.data, hour]);
  const visible = useMemo(() => remaining && { ...remaining, predictions: remaining.predictions.filter(point => Date.parse(point.valid_time) < end!) }, [remaining, end]);
  const data = useMemo<TimelineData>(() => ({
    observed: historyReadings(history.data, variable.observed), bars: variable.key === 'kp', range: variable.range, unit: variable.unit,
    quantiles: remaining && variable.quantile ? quantiles(remaining, variable.key) : undefined,
    // The speed row keeps its curve; its levels are on the detailed page.
    levels: remaining && !variable.quantile ? chanceLevels(remaining, variable) : undefined,
  }), [history.data, variable, remaining]);
  const label = hover !== undefined && window ? labelAt(hover, window, width, variable, data) : currentLabel(variable, snapshot, forecast, visible);
  const height = variable.quantile ? 96 : 40 + variable.thresholds.length * 26;
  return <Row href={href} title={title} label={<>
    <p className={styles.value}>{label.value}{label.unit && <small>{label.unit}</small>}{label.status && <small className={styles.status}>{label.status}</small>}</p>
    <p className={styles.note}>{label.note}</p>
  </>}>
    <div ref={plot} style={{ minHeight: height }}>
      {window && <TimelineChart label={`${title}, measured and forecast, ${variable.unit}. The detailed page has every value.`} window={window} height={height} data={data} marks={marks} hover={hover} onHover={onHover} />}
    </div>
  </Row>;
}

/** The rows of one forecast product, which share its release. */
export default function ProductRows({ slug, rows, ...context }: RowContext & { slug: string; rows: { key: string; title: string }[] }) {
  const product = productsBySlug[slug];
  const forecast = useLiveQuery<Forecast>(productApiPath(product), undefined, FORECAST_REFRESH_MS);
  return rows.map(({ key, title }) => <VariableRow key={key} {...context} href={`/conditions/${slug}`} title={title}
    variable={product.variables.find(item => item.key === key)!} forecast={forecast} />);
}
