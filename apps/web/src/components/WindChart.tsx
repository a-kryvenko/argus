'use client';
import { Area, CartesianGrid, ComposedChart, Line, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { formatForecastTime, quantileData } from '../forecast/format';
import styles from './forecast.module.css';

type CMEValues = { l1Point?: number; cmeNominal?: number | null; cmeEarly?: number | null; cmeLate?: number | null; cmeRange?: [number, number] | null };
type QuantileRow = ReturnType<typeof quantileData>[number] & CMEValues & { timestamp: number; band: [number, number] | null; actual?: number | null };

export default function WindChart({ data, title = 'Solar wind speed', unit = 'km/s', selectedTime, onSelectTime, now, eventTime, comparison = false, scenarios = false, integrated = false }: {
  data: Array<ReturnType<typeof quantileData>[number] & CMEValues & { actual?: number | null }>; now?: number; eventTime?: number; comparison?: boolean; scenarios?: boolean; integrated?: boolean; title?: string; unit?: string; selectedTime?: string; onSelectTime?: (time: string) => void;
}) {
  const number = (value: number | null | undefined) => value == null ? '—' : value.toLocaleString('en-US', { maximumFractionDigits: scenarios ? 0 : 3 });
  const rows: QuantileRow[] = data.map(row => ({ ...row, timestamp: Date.parse(row.time),
    band: row.low != null && row.high != null ? [row.low, row.high] : null }));
  const hasMedian = rows.some(row => row.median != null);
  const hasQuantiles = !scenarios && (!comparison || hasMedian);
  const hasL1 = rows.some(row => row.l1Point != null);
  const hasCME = rows.some(row => row.cmeNominal != null);
  const hasActual = comparison && rows.some(row => row.actual != null);
  const available = hasMedian || hasActual;
  const chartLabel = scenarios ? 'CME scenario forecast' : comparison ? 'forecast and observations' : 'quantile forecast';
  const chartTag = hasCME ? 'BACKGROUND + CME' : scenarios ? 'CME SCENARIOS' : comparison ? 'FORECAST / OBSERVED' : 'QUANTILES';
  const emptyMessage = scenarios
    ? 'The speed forecast is currently unavailable. Arrival predictions remain listed below.'
    : comparison ? 'No forecast or actual outcomes available in this horizon.' : 'No quantile forecast available in this horizon.';
  return <section className={styles.chart} aria-label={`${title} ${chartLabel}`}>
    <div className={styles.chartHeading}><h3>{title}<small>{unit}</small></h3><span className={styles.chartTag}>{chartTag}</span></div>
    {(scenarios || hasQuantiles || hasL1 || hasActual) && <div className={styles.chartLegend}>
      {scenarios && <span><i className={styles.lineSwatch} />Background</span>}
      {hasQuantiles && <><span><i className={styles.lineSwatch} />{hasCME && !integrated ? 'Background · q50' : 'Median · q50'}</span><span><i className={styles.bandSwatch} />q10–q90 interval</span></>}
      {hasL1 && <span style={{ color: '#f39270' }}>● L1 speed update</span>}
      {hasActual && <span className={styles.chartLegendAside} style={{ color: '#f1c777' }}>┄ Actual outcome</span>}
    </div>}
    {hasCME && <div className={styles.chartLegend}><span style={{ color: '#f1c777' }}>━ Expected CME impact</span><span style={{ color: '#73c9b0' }}>┄ Early arrival</span><span style={{ color: '#bf9bf1' }}>┄ Late arrival</span><span className={styles.chartLegendAside}>Shading: possible CME scenarios</span></div>}
    {available ? <div className={styles.quantilePlot}>
      <ResponsiveContainer width="100%" height="100%">
        <ComposedChart data={rows} margin={{ top: 12, right: 42, bottom: 8, left: 0 }}
          onClick={event => { const index = Number(event.activeTooltipIndex); if (event.activeTooltipIndex != null && rows[index]) onSelectTime?.(rows[index].time); }}>
          <CartesianGrid vertical={false} stroke="#26333f" />
          <XAxis dataKey="timestamp" type="number" domain={rows.length === 1 ? [rows[0].timestamp - 3600000, rows[0].timestamp + 3600000] : ['dataMin', 'dataMax']}
            minTickGap={50} tick={{ fill: '#92a4b5', fontSize: 10, fontFamily: 'monospace' }} tickLine={false} axisLine={false}
            tickFormatter={value => new Date(value).toISOString().slice(5, 16).replace('T', ' ')} />
          <YAxis width={62} domain={['auto', 'auto']} allowDecimals={!scenarios} tick={{ fill: '#92a4b5', fontSize: 10, fontFamily: 'monospace' }} tickLine={false} axisLine={false} tickFormatter={number} />
          <Tooltip isAnimationActive={false} content={({ active, payload }) => {
            const row = payload?.[0]?.payload as QuantileRow | undefined;
            return active && row ? <div className={styles.tooltip}><strong>{formatForecastTime(row.time)}</strong>
              {scenarios && <p>Background <b>{number(row.median)} {unit}</b></p>}
              {hasQuantiles && <><p>q50 <b>{number(row.median)} {unit}</b></p><p>q10 <span>{number(row.low)} {unit}</span></p><p>q90 <span>{number(row.high)} {unit}</span></p></>}
              {row.l1Point != null && <p>L1 speed update <b>{number(row.l1Point)} {unit}</b></p>}
              {row.cmeNominal != null && <><p>CME impact <b>{number(row.cmeNominal)} {unit}</b></p><p>Early / late <span>{number(row.cmeEarly)} / {number(row.cmeLate)} {unit}</span></p><p>Scenario range <span>{number(row.cmeRange?.[0])}–{number(row.cmeRange?.[1])} {unit}</span></p></>}
              {hasActual && <><p>Actual outcome <b>{number(row.actual)} {unit}</b></p>{hasQuantiles && <p>q50 − observed <b>{number(row.median != null && row.actual != null ? row.median - row.actual : null)} {unit}</b></p>}</>}
            </div> : null;
          }} />
          {hasQuantiles && <Area dataKey="band" type="linear" fill="#65b5eb" fillOpacity={.13} stroke="#54778e" strokeWidth={.6} connectNulls={false} isAnimationActive={false} name="q10–q90" />}
          {(hasQuantiles || scenarios) && <Line dataKey="median" type="linear" stroke="#79b9e6" strokeWidth={1.8} dot={false} activeDot={{ r: 4, stroke: '#cbe6fa', strokeWidth: 1 }} connectNulls={false} isAnimationActive={false} name={scenarios ? 'Background' : 'Median'} />}
          {hasCME && <>
            <Area dataKey="cmeRange" type="linear" fill="#bf9bf1" fillOpacity={.09} stroke="none" connectNulls={false} isAnimationActive={false} name="CME scenario envelope" />
            <Line dataKey="cmeNominal" type="linear" stroke="#f1c777" strokeWidth={2} dot={false} connectNulls={false} isAnimationActive={false} name="Expected CME impact" />
            <Line dataKey="cmeEarly" type="linear" stroke="#73c9b0" strokeDasharray="4 3" dot={false} connectNulls={false} isAnimationActive={false} name="Early CME arrival" />
            <Line dataKey="cmeLate" type="linear" stroke="#bf9bf1" strokeDasharray="4 3" dot={false} connectNulls={false} isAnimationActive={false} name="Late CME arrival" />
          </>}
          {hasL1 && <Line dataKey="l1Point" stroke="#f39270" dot={{ r: 3 }} connectNulls={false} isAnimationActive={false} name="L1 speed update" />}
          {hasActual && <Line dataKey="actual" type="linear" stroke="#f1c777" strokeDasharray="5 3" strokeWidth={2} dot={false} connectNulls={false} isAnimationActive={false} name="Actual outcome" />}
          {now != null && <ReferenceLine x={now} stroke="#e6edf3" label={{ value: 'Now', fill: '#e6edf3', fontSize: 11 }} />}
          {eventTime != null && <ReferenceLine x={eventTime} stroke="#f1c777" strokeDasharray="4 4" label={{ value: 'T0', fill: '#f1c777', fontSize: 11 }} />}
          {selectedTime && <ReferenceLine x={Date.parse(selectedTime)} stroke="#8999a9" strokeDasharray="3 3" />}
        </ComposedChart>
      </ResponsiveContainer>
    </div> : <p className={styles.emptyChart} role="status">{emptyMessage}</p>}
    {hasQuantiles && <p className={styles.chartNote}>Shaded interval: 10th–90th percentiles, not a guaranteed range. Click a time to inspect; missing values remain gaps.</p>}
    {hasCME && <p className={styles.chartNote}>CME curves assume the ENLIL-predicted impact reaches Earth. Their envelope shows possible scenarios, not quantiles or impact probabilities.{!scenarios && (integrated ? ' The main forecast includes the arrival-window correction; its uncertainty is conditional on the predicted impact.' : ' q50 and threshold probabilities describe the background forecast.')}</p>}
  </section>;
}
