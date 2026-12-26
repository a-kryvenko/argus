'use client';

import { useMemo } from 'react';
import { CartesianGrid, Legend, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { chartPoints, type History, type Metric } from './solarWind';
import { definition, metricColors, number } from './observations';
import type { QueryResult } from './useLiveQuery';
import { axisTick, chartColor, CHART_FONT_SIZE, tooltipStyle } from '@/components/chartTheme';
import styles from './page.module.css';
import HistoryCoverage from './HistoryCoverage';

const charts: { title: string; unit: string; metrics: Metric[] }[] = [
  { title: 'Magnetic field · Bz / Bt', unit: definition('bz').unit, metrics: ['bz', 'bt'] },
  { title: definition('v').label, unit: definition('v').unit, metrics: ['v'] },
  { title: definition('n').label, unit: definition('n').unit, metrics: ['n'] },
];
function timestamp(value: string | number) {
  return new Date(value).toISOString().replace('T', ' ').slice(0, 19) + ' UTC';
}

export default function SolarWindLive({ hours, history }: {
  hours: number; history: QueryResult<History>;
}) {
  const { data: visibleHistory, failed } = history;
  const data = useMemo(() => visibleHistory ? charts.map(chart => chartPoints(visibleHistory, chart.metrics)) : [], [visibleHistory]);
  return <section aria-label="Solar wind history" className={styles.chartSection}>
    <div className={styles.sectionHeading}><h3>Solar wind</h3><span>Hourly observations</span></div>
    {failed && <p role="alert" className={styles.notice}>Solar wind history could not be refreshed. {visibleHistory ? 'Showing the last response for this period.' : 'No history available for this period.'} Retrying automatically.</p>}
    {!visibleHistory && !failed && <div className={styles.chartPlaceholder} role="status">Loading solar wind history…</div>}
    {visibleHistory && !data.some(points => points.length > 0) && <p className={styles.notice}>No stored measurements in this interval.</p>}
    <div className={`${styles.chartGrid} ${styles.windChartGrid}`}>
      {visibleHistory && charts.map((chart, index) => <section className={styles.chart} key={chart.title}
        aria-label={`${chart.title}, ${chart.unit}`}>
        <div className={styles.chartHeading}>
          <h4>{chart.title} <small>{chart.unit}</small></h4>

        </div>
        <ResponsiveContainer width="100%" height={190}>
          <LineChart data={data[index]} syncId="solar-wind" syncMethod="value" margin={{ top: 8, right: 24, left: -8, bottom: 4 }}>
            <CartesianGrid stroke={chartColor.grid} vertical={false} />
            <XAxis dataKey="time" type="number" domain={[Date.parse(visibleHistory.from), Date.parse(visibleHistory.to)]}
              tickFormatter={value => new Date(value).toISOString().slice(hours > 24 ? 5 : 11, 16).replace('T', ' ')} minTickGap={45}
              tick={axisTick} tickLine={false} axisLine={false} />
            <YAxis width={48} domain={['auto', 'auto']} tick={axisTick} tickFormatter={value => number(value)} tickLine={false} axisLine={false} />
            <Tooltip isAnimationActive={false} labelFormatter={value => timestamp(Number(value))}
              contentStyle={tooltipStyle} itemStyle={{ color: chartColor.tooltipText }} />
            {chart.metrics.length > 1 && <Legend wrapperStyle={{ fontSize: CHART_FONT_SIZE }} height={22} iconType="plainline"
              formatter={value => <span style={{ color: chartColor.label }}>{value}</span>} />}
            {chart.metrics.includes('bz') && <ReferenceLine y={0} stroke={chartColor.guide} strokeDasharray="3 3" ifOverflow="extendDomain" />}
            {chart.metrics.map(metric => <Line key={metric} dataKey={metric} name={metric === 'bz' ? 'Bz · GSM' : metric === 'bt' ? 'Bt · total' : definition(metric).label} unit={` ${chart.unit}`}
              stroke={metricColors[metric]} type="linear" legendType="line" dot={false} connectNulls={false} isAnimationActive={false} strokeDasharray={metric === 'bt' ? '5 3' : undefined} strokeWidth={metric === 'bz' ? 1.8 : 1.5} />)}
          </LineChart>
        </ResponsiveContainer>
        <details className={styles.chartDataDetails}>
          <summary><span>Data coverage</span><span>{chart.metrics.map(metric => {
            const percent = visibleHistory.series[metric]?.coverage.percent;
            return `${chart.metrics.length > 1 ? `${metric.toUpperCase()} ` : ''}${percent == null ? '—' : `${number(percent)}%`}`;
          }).join(' · ')}</span></summary>
          <div className={styles.chartCoverage}>{chart.metrics.map(metric => <HistoryCoverage key={metric} label={definition(metric).label} coverage={visibleHistory.series[metric]?.coverage} />)}</div>
        </details>
      </section>)}
    </div>
    <p className={styles.sectionNote}>Coverage counts UTC hours with usable observations. Gaps break chart lines.</p>
  </section>;
}
