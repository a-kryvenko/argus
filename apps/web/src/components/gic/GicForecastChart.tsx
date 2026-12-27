'use client';

import { useId, useState } from 'react';
import { CartesianGrid, Line, LineChart, ReferenceDot, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { formatProbability } from '@/forecast/format';
import type { GicOutlookRow } from './gicOutlook';
import { utcClock } from './HistoryChart';
import { axisTick, chartColor, tooltipStyle } from '../chartTheme';
import styles from './gicForecastChart.module.css';

const timeRangeFormat = new Intl.DateTimeFormat('en-GB', {
  day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit', hourCycle: 'h23', timeZone: 'UTC',
});
const [lineColor, currentColor] = chartColor.series;
const ampFormat = new Intl.NumberFormat('en-GB', { maximumFractionDigits: 4 });
const formatCurrent = (current: number) => ampFormat.format(current) + ' A';
// Axis ticks can sit below 1% (e.g. 0.5%), so they keep one decimal unlike displayed values.
const axisPercent = new Intl.NumberFormat('en-GB', { style: 'percent', maximumFractionDigits: 1 });
const probabilityBounds = [0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 0.75, 1];

export function formatForecastInterval(start: string, end: string) {
  // Node and browsers put different spaces around the dash, which would break hydration of the replay.
  return timeRangeFormat.formatRange(new Date(start), new Date(end)).replace(/\s/g, ' ') + ' UTC';
}

const tickTime = (start: string) => utcClock.format(new Date(start));

export default function GicForecastChart({ rows, currentThreshold }: { rows: GicOutlookRow[]; currentThreshold?: number }) {
  const selectId = useId();
  const [selectedStart, setSelectedStart] = useState<string>();
  const first = rows[0];
  const last = rows.at(-1);
  if (!first || !last) return null;
  const selected = rows.find(row => row.start === selectedStart) ?? first;
  const maximum = Math.max(0, ...rows.map(row => row.probability ?? 0));
  const axisTop = probabilityBounds.find(bound => bound >= maximum) ?? 1;
  const showCurrent = currentThreshold !== undefined && rows.some(row => row.peakCurrentA != null);
  const selectedCurrent = selected.peakCurrentA;

  return (
    <section className={styles.chart} aria-label="GIC threshold exceedance probability">
      <header className={styles.heading}>
        <h3>GIC threshold exceedance probability</h3>
        <p>{formatForecastInterval(first.start, last.end)}</p>
      </header>
      <ResponsiveContainer width="100%" height={204} minWidth={0}>
        <LineChart data={rows} accessibilityLayer margin={{ top: 12, right: 12, bottom: 1, left: 0 }}
          onClick={event => { if (typeof event.activeLabel === 'string') setSelectedStart(event.activeLabel); }}>
          <CartesianGrid stroke={chartColor.grid} vertical={false} />
          <XAxis dataKey="start" tickFormatter={tickTime} interval="preserveStartEnd" padding={{ left: 8, right: 8 }}
            minTickGap={10} tick={axisTick} tickLine={false} axisLine={false} />
          <YAxis yAxisId="probability" domain={[0, axisTop]} ticks={[0, axisTop / 2, axisTop]} width={46}
            tickFormatter={value => axisPercent.format(value)} tick={axisTick} tickLine={false} axisLine={false} />
          {showCurrent && <YAxis yAxisId="current" orientation="right" domain={[0, Math.max(currentThreshold, ...rows.map(row => row.peakCurrentA ?? 0))]} width={52}
            tickFormatter={formatCurrent} tick={axisTick} tickLine={false} axisLine={false} />}
          <Tooltip isAnimationActive={false} filterNull={false} contentStyle={tooltipStyle} itemStyle={{ color: lineColor }}
            cursor={{ stroke: chartColor.guide, strokeOpacity: .4 }}
            labelFormatter={value => {
              const row = rows.find(point => point.start === value);
              return row ? formatForecastInterval(row.start, row.end) : '';
            }}
            formatter={(value, name) => typeof value !== 'number' ? 'Unavailable'
              : name === 'Modelled current peak' ? formatCurrent(value) : formatProbability(value)} />
          <ReferenceLine yAxisId="probability" x={selected.start} stroke={chartColor.guide} strokeDasharray="2 3" />
          <Line yAxisId="probability" dataKey="probability" name="Exceedance probability" type="linear" stroke={lineColor} strokeWidth={2}
            dot={{ r: 3, fill: lineColor }} activeDot={{ r: 4 }} connectNulls={false} isAnimationActive={false} />
          {showCurrent && <ReferenceLine yAxisId="current" y={currentThreshold} stroke={currentColor} strokeDasharray="4 4" />}
          {showCurrent && <Line yAxisId="current" dataKey="peakCurrentA" name="Modelled current peak" type="linear"
            stroke={currentColor} strokeWidth={2} dot={{ r: 3, fill: currentColor }} connectNulls={false} isAnimationActive={false} />}
          {showCurrent && rows.map(row => row.peakCurrentA != null && row.peakCurrentA >= currentThreshold
            ? <ReferenceDot key={row.start} yAxisId="current" x={row.start} y={row.peakCurrentA} r={5} fill={currentColor} stroke={chartColor.tooltipBackground} />
            : null)}
        </LineChart>
      </ResponsiveContainer>
      <p className={styles.caption}>UTC window starts. Gaps indicate unavailable values.
        {showCurrent && <> Amber shows the modelled three-hour current peak. The dashed amber line marks {formatCurrent(currentThreshold)}.</>}</p>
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
          {showCurrent && <>
            <dt>Modelled current peak</dt>
            <dd>{selectedCurrent == null ? 'Unavailable' : formatCurrent(selectedCurrent)}
              {selectedCurrent != null && selectedCurrent >= currentThreshold && ' · Threshold reached'}</dd>
          </>}
        </dl>
      </div>
    </section>
  );
}
