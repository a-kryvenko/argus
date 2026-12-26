'use client';
import { Fragment } from 'react';
import { Area, CartesianGrid, ComposedChart, Line, ReferenceDot, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { axisTimeParts, formatForecastTime, formatMeasurement, quantileData } from '../forecast/format';
import { variables } from '../lib/variables';
import { axisTick, chartColor, CHART_FONT_SIZE } from './chartTheme';
import styles from './forecast.module.css';

// Series roles: forecast (1), CME impact and actual outcome (2), early (3), late (4), L1 update (5).
const [forecastColor, impactColor, earlyColor, lateColor, l1Color] = chartColor.series;

type CMEValues = { l1Point?: number; cmeNominal?: number | null; cmeEarly?: number | null; cmeLate?: number | null; cmeRange?: [number, number] | null };
type QuantileRow = ReturnType<typeof quantileData>[number] & CMEValues & { timestamp: number; band: [number, number] | null; actual?: number | null };

export default function WindChart({ data, title = variables.v.label, unit = variables.v.unit, selectedTime, onSelectTime, now, eventTime, comparison = false, scenarios = false, integrated = false }: {
  data: Array<ReturnType<typeof quantileData>[number] & CMEValues & { actual?: number | null }>; now?: number; eventTime?: number; comparison?: boolean; scenarios?: boolean; integrated?: boolean; title?: string; unit?: string; selectedTime?: string; onSelectTime?: (time: string) => void;
}) {
  const number = (value: number | null | undefined) => formatMeasurement(value, unit);
  const rows: QuantileRow[] = data.map(row => ({ ...row, timestamp: Date.parse(row.time),
    band: row.low != null && row.high != null ? [row.low, row.high] : null }));
  const hasMedian = rows.some(row => row.median != null);
  const hasQuantiles = !scenarios && (!comparison || hasMedian);
  // A daily forecast on an hourly axis has no adjacent points to draw a line or band.
  const isolated = comparison && hasQuantiles ? rows.filter((row, i) =>
    row.median != null && rows[i - 1]?.median == null && rows[i + 1]?.median == null) : [];
  const hasL1 = rows.some(row => row.l1Point != null);
  const hasCME = rows.some(row => row.cmeNominal != null);
  const hasActual = comparison && rows.some(row => row.actual != null);
  const available = hasMedian || hasActual;
  const chartLabel = scenarios ? 'CME scenario forecast' : comparison ? 'forecast and observations' : 'quantile forecast';
  const chartTag = hasCME ? 'BACKGROUND + CME' : scenarios ? 'CME SCENARIOS' : comparison ? 'FORECAST / OBSERVED' : 'LIKELY RANGE';
  const emptyMessage = scenarios
    ? 'The speed forecast is currently unavailable. Arrival predictions remain listed below.'
    : comparison ? 'No forecast or actual outcomes available in this horizon.' : 'No quantile forecast available in this horizon.';
  return <section className={styles.chart} aria-label={`${title} ${chartLabel}`}>
    <div className={styles.chartHeading}><h3>{title}<small>{unit}</small></h3><span className={styles.chartTag}>{chartTag}</span></div>
    {(scenarios || hasQuantiles || hasL1 || hasActual) && <div className={styles.chartLegend}>
      {scenarios && <span><i className={styles.lineSwatch} />Background</span>}
      {hasQuantiles && <><span><i className={styles.lineSwatch} />{hasCME && !integrated ? 'Background, most likely' : 'Most likely'}</span><span><i className={styles.bandSwatch} />Likely range (8 in 10)</span></>}
      {hasL1 && <span><i style={{ color: l1Color }}>●</i> L1 speed update</span>}
      {hasActual && <span className={styles.chartLegendAside}><i style={{ color: impactColor }}>┄</i> Actual outcome</span>}
    </div>}
    {hasCME && <div className={styles.chartLegend}><span><i style={{ color: impactColor }}>━</i> Expected CME impact</span><span><i style={{ color: earlyColor }}>┄</i> Early arrival</span><span><i style={{ color: lateColor }}>┄</i> Late arrival</span><span className={styles.chartLegendAside}>Shading: possible CME scenarios</span></div>}
    {available ? <div className={styles.quantilePlot}>
      <ResponsiveContainer width="100%" height="100%">
        <ComposedChart data={rows} margin={{ top: 12, right: 52, bottom: 8, left: 0 }}
          onClick={event => { const index = Number(event.activeTooltipIndex); if (event.activeTooltipIndex != null && rows[index]) onSelectTime?.(rows[index].time); }}>
          <CartesianGrid vertical={false} stroke={chartColor.grid} />
          <XAxis dataKey="timestamp" type="number" domain={rows.length === 1 ? [rows[0].timestamp - 3600000, rows[0].timestamp + 3600000] : ['dataMin', 'dataMax']}
            minTickGap={50} tick={axisTick} tickLine={false} axisLine={false}
            tickFormatter={value => axisTimeParts(value).join(', ')} />
          <YAxis width={62} domain={['auto', 'auto']} allowDecimals={!scenarios} tick={axisTick} tickLine={false} axisLine={false} tickFormatter={number} />
          <Tooltip isAnimationActive={false} content={({ active, payload }) => {
            const row = payload?.[0]?.payload as QuantileRow | undefined;
            return active && row ? <div className={styles.tooltip}><strong>{formatForecastTime(row.time)}</strong>
              {scenarios && <p>Background <b>{number(row.median)} {unit}</b></p>}
              {hasQuantiles && <><p>Most likely <b>{number(row.median)} {unit}</b></p><p>Likely range <span>{number(row.low)}–{number(row.high)} {unit}</span></p></>}
              {row.l1Point != null && <p>L1 speed update <b>{number(row.l1Point)} {unit}</b></p>}
              {row.cmeNominal != null && <><p>CME impact <b>{number(row.cmeNominal)} {unit}</b></p><p>Early / late <span>{number(row.cmeEarly)} / {number(row.cmeLate)} {unit}</span></p><p>Scenario range <span>{number(row.cmeRange?.[0])}–{number(row.cmeRange?.[1])} {unit}</span></p></>}
              {hasActual && <><p>Actual outcome <b>{number(row.actual)} {unit}</b></p>{hasQuantiles && <p>Most likely − observed <b>{number(row.median != null && row.actual != null ? row.median - row.actual : null)} {unit}</b></p>}</>}
            </div> : null;
          }} />
          {hasQuantiles && <Area dataKey="band" type="linear" fill={forecastColor} fillOpacity={.13} stroke={forecastColor} strokeOpacity={.4} strokeWidth={.6} connectNulls={false} isAnimationActive={false} name="q10–q90" />}
          {(hasQuantiles || scenarios) && <Line dataKey="median" type="linear" stroke={forecastColor} strokeWidth={1.8} dot={false} activeDot={{ r: 4, stroke: chartColor.now, strokeWidth: 1 }} connectNulls={false} isAnimationActive={false} name={scenarios ? 'Background' : 'Median'} />}
          {hasCME && <>
            <Area dataKey="cmeRange" type="linear" fill={lateColor} fillOpacity={.09} stroke="none" connectNulls={false} isAnimationActive={false} name="CME scenario envelope" />
            <Line dataKey="cmeNominal" type="linear" stroke={impactColor} strokeWidth={2} dot={false} connectNulls={false} isAnimationActive={false} name="Expected CME impact" />
            <Line dataKey="cmeEarly" type="linear" stroke={earlyColor} strokeDasharray="4 3" dot={false} connectNulls={false} isAnimationActive={false} name="Early CME arrival" />
            <Line dataKey="cmeLate" type="linear" stroke={lateColor} strokeDasharray="4 3" dot={false} connectNulls={false} isAnimationActive={false} name="Late CME arrival" />
          </>}
          {hasL1 && <Line dataKey="l1Point" stroke={l1Color} dot={{ r: 3 }} connectNulls={false} isAnimationActive={false} name="L1 speed update" />}
          {hasActual && <Line dataKey="actual" type="linear" stroke={impactColor} strokeDasharray="5 3" strokeWidth={2} dot={false} connectNulls={false} isAnimationActive={false} name="Actual outcome" />}
          {isolated.map(({ time, timestamp, median, band }) => <Fragment key={time}>
            {band && <ReferenceLine segment={[{ x: timestamp, y: band[0] }, { x: timestamp, y: band[1] }]}
              stroke={forecastColor} strokeWidth={4} strokeOpacity={.45} />}
            <ReferenceDot x={timestamp} y={median!} r={4} fill={forecastColor} stroke="none" />
          </Fragment>)}
          {now != null && <ReferenceLine x={now} stroke={chartColor.now} label={{ value: 'Now', fill: chartColor.now, fontSize: CHART_FONT_SIZE }} />}
          {eventTime != null && <ReferenceLine x={eventTime} stroke={impactColor} strokeDasharray="4 4" label={{ value: 'T0', fill: chartColor.now, fontSize: CHART_FONT_SIZE }} />}
          {selectedTime && <ReferenceLine x={Date.parse(selectedTime)} stroke={chartColor.guide} strokeDasharray="3 3" />}
        </ComposedChart>
      </ResponsiveContainer>
    </div> : <p className={styles.emptyChart} role="status">{emptyMessage}</p>}
    {hasQuantiles && <p className={styles.chartNote}>{isolated.length ? 'Vertical bars show' : 'Shaded:'} the likely range, where the model expects 8 in 10 outcomes (10th–90th percentile). It is not a guaranteed range. Click a time to inspect; missing values remain gaps.</p>}
    {hasCME && <p className={styles.chartNote}>CME curves assume the ENLIL-predicted impact reaches Earth. Their envelope shows possible scenarios, not quantiles or impact probabilities.{!scenarios && (integrated ? ' The main forecast includes the arrival-window correction; its uncertainty is conditional on the predicted impact.' : ' The most likely line and the chances of reaching each level describe the background forecast.')}</p>}
  </section>;
}
