'use client';

import { useId, useState } from 'react';
import { CartesianGrid, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { formatProbability } from '@/forecast/format';
import type { GicOutlookRow } from './gicOutlook';
import { utcClock } from './HistoryChart';
import styles from './gicForecastChart.module.css';

const timeRangeFormat = new Intl.DateTimeFormat('en-GB', {
  day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit', hourCycle: 'h23', timeZone: 'UTC',
});
const axisTick = { fill: '#a4b1bf', fontSize: 11 };
const lineColor = '#85b8df';
const tooltipStyle = { background: '#17222f', color: '#e6edf3', borderColor: '#354658', borderRadius: 4, fontSize: 12 };
const probabilityBounds = [0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 0.75, 1];

export function formatForecastInterval(start: string, end: string) {
  return timeRangeFormat.formatRange(new Date(start), new Date(end)) + ' UTC';
}

const tickTime = (start: string) => utcClock.format(new Date(start));

export default function GicForecastChart({ rows }: { rows: GicOutlookRow[] }) {
  const selectId = useId();
  const [selectedStart, setSelectedStart] = useState<string>();
  const first = rows[0];
  const last = rows.at(-1);
  if (!first || !last) return null;
  const selected = rows.find(row => row.start === selectedStart) ?? first;
  const maximum = Math.max(0, ...rows.map(row => row.probability ?? 0));
  const axisTop = probabilityBounds.find(bound => bound >= maximum) ?? 1;

  return (
    <section className={styles.chart} aria-label="GIC threshold exceedance probability">
      <header className={styles.heading}>
        <h3>GIC threshold exceedance probability</h3>
        <p>{formatForecastInterval(first.start, last.end)}</p>
      </header>
      <ResponsiveContainer width="100%" height={204} minWidth={0}>
        <LineChart data={rows} accessibilityLayer margin={{ top: 12, right: 12, bottom: 1, left: 0 }}
          onClick={event => { if (typeof event.activeLabel === 'string') setSelectedStart(event.activeLabel); }}>
          <CartesianGrid stroke="#293745" vertical={false} />
          <XAxis dataKey="start" tickFormatter={tickTime} interval="preserveStartEnd" padding={{ left: 8, right: 8 }}
            minTickGap={10} tick={axisTick} tickLine={false} axisLine={false} />
          <YAxis domain={[0, axisTop]} ticks={[0, axisTop / 2, axisTop]} width={46}
            tickFormatter={formatProbability} tick={axisTick} tickLine={false} axisLine={false} />
          <Tooltip isAnimationActive={false} filterNull={false} contentStyle={tooltipStyle} itemStyle={{ color: lineColor }}
            cursor={{ stroke: '#ffffff26' }}
            labelFormatter={value => {
              const row = rows.find(point => point.start === value);
              return row ? formatForecastInterval(row.start, row.end) : '';
            }}
            formatter={value => typeof value === 'number' ? formatProbability(value) : 'Unavailable'} />
          <ReferenceLine x={selected.start} stroke="#93a5b9" strokeDasharray="2 3" />
          <Line dataKey="probability" name="Exceedance probability" type="linear" stroke={lineColor} strokeWidth={2}
            dot={{ r: 3, fill: lineColor }} activeDot={{ r: 4 }} connectNulls={false} isAnimationActive={false} />
        </LineChart>
      </ResponsiveContainer>
      <p className={styles.caption}>UTC window starts. Gaps indicate unavailable forecasts.</p>
      <div className={styles.inspector}>
        <div className={styles.control}>
          <label htmlFor={selectId}>Forecast interval (UTC)</label>
          <select id={selectId} value={selected.start} onChange={event => setSelectedStart(event.target.value)}>
            {rows.map(row => <option key={row.start} value={row.start}>{formatForecastInterval(row.start, row.end)}</option>)}
          </select>
        </div>
        <dl className={styles.readout} aria-live="polite">
          <dt>Exceedance probability</dt>
          <dd>{selected.probability === null ? 'Unavailable' : formatProbability(selected.probability)}</dd>
        </dl>
      </div>
    </section>
  );
}
