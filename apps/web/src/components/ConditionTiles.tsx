import { formatMeasurement, formatProbability, formatShortTime } from '@/forecast/format';
import { peakChance, peakMedian } from '@/forecast/outlook';
import type { ProductVariable } from '@/forecast/products';
import type { Forecast } from '@/forecast/types';
import { measurement, type LiveSnapshot } from '@/observations/observations';
import type { Reading } from '@/timeline/timeline';
import styles from './forecast.module.css';
import { StatTile } from './ui/StatTile';

/** The quantity in three numbers: now, the forecast extreme and the extreme of the visible past. */
export default function ConditionTiles({ variable, snapshot, remaining, loading, observed, pastHours }: {
  variable: ProductVariable; snapshot: LiveSnapshot; remaining: Forecast | null; loading: boolean; observed: Reading[]; pastHours: number;
}) {
  const { point, measuredAt, usable, status } = measurement(variable.observed, snapshot);
  const past = observed.reduce<Reading | null>((best, reading) => reading.value == null ? best
    : best?.value == null || (variable.extreme === 'highest' ? reading.value > best.value : reading.value < best.value) ? reading : best, null);
  const level = variable.thresholds.find(item => item.value === variable.mainThreshold);
  const chance = remaining && level && peakChance(remaining, variable.key, level.value);
  const extreme = remaining && variable.quantile && peakMedian(remaining, variable.key, variable.extreme);
  const peak = variable.quantile ? extreme : chance;
  const ahead = peak ? formatShortTime(peak.time) : loading ? 'Loading…' : 'No current forecast';
  const word = variable.extreme === 'highest' ? 'Highest' : 'Lowest';
  return <div className={styles.tiles}>
    <StatTile label="Last measured" value={formatMeasurement(point?.value, variable.unit)} unit={variable.unit}
      tone={usable || !snapshot.data ? 'ok' : 'watch'} status={usable || !snapshot.data ? undefined : status}
      note={measuredAt ? formatShortTime(measuredAt) : snapshot.data ? 'No recent measurement' : status} />
    {variable.quantile
      ? <StatTile label={variable.extreme === 'highest' ? 'Forecast peak' : 'Forecast low'} value={formatMeasurement(extreme ? extreme.value : null, variable.unit)} unit={`${variable.unit} most likely`} note={ahead} />
      : <StatTile label={`Chance of ${level?.label}`} value={formatProbability(chance ? chance.probability : null)} unit="at its peak" note={ahead} />}
    <StatTile label={`${word} in the last ${pastHours / 24 === 1 ? '24 hours' : `${pastHours / 24} days`}`} value={formatMeasurement(past?.value, variable.unit)} unit={variable.unit}
      note={past ? formatShortTime(new Date(past.time).toISOString()) : 'No measurements'} />
  </div>;
}
