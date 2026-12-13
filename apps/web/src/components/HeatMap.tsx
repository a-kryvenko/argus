'use client';
import EChart from './EChart';
import { CHART_FONT_SIZE, chartColor } from './chartTheme';
import { axisTimeParts, formatForecastTime, formatProbability } from '../forecast/format';
import styles from './forecast.module.css';


export default function HeatMap({ title, yLabels, data, times, selectedTime, onSelectTime }: {
  title: string; yLabels: string[]; data: number[][]; times: string[];
  selectedTime?: string; onSelectTime?: (time: string) => void;
}) {
  // Hourly columns are labelled at whole 6-hour (or, beyond two days, 12-hour) UTC steps.
  const step = times.length > 48 ? 12 : 6;
  const option = {
    animation: false,
    aria: { enabled: true, description: `${title}. Chance from 0 to 100 percent. Empty cells indicate unavailable data. All times UTC. Exact values are available in the forecast inspector and hourly table.` },
    tooltip: {
      confine: true, transitionDuration: 0, backgroundColor: chartColor.tooltipBackground, borderColor: chartColor.tooltipBorder, textStyle: { color: chartColor.tooltipText, fontSize: CHART_FONT_SIZE },
      formatter: (params: { data: number[] }) => {
        const [x, y, , probability] = params.data;
        return `${formatForecastTime(times[x])}<br/>${yLabels[y]}: <b>${formatProbability(probability)}</b> chance`;
      },
    },
    grid: { top: 8, right: 16, bottom: 45, left: 12, containLabel: true },
    xAxis: { type: 'category', data: times, axisTick: { show: false }, axisLine: { show: false },
      axisLabel: { color: chartColor.axis, fontSize: CHART_FONT_SIZE, fontFamily: 'var(--font-mono)', hideOverlap: true, interval: (_index: number, value: string) => new Date(value).getUTCHours() % step === 0,
        formatter: (value: string) => axisTimeParts(value).join('\n') } },
    yAxis: { type: 'category', data: yLabels, axisTick: { show: false }, axisLine: { show: false }, axisLabel: { color: chartColor.label, fontSize: CHART_FONT_SIZE } },
    // Rows carry the raw probability last for tooltips; colour by the rounded percent (dimension 2).
    visualMap: { dimension: 2, min: 0, max: 100, show: false, inRange: { color: chartColor.sequential } },
    series: [{ name: title, type: 'heatmap', data, itemStyle: { borderColor: chartColor.surface, borderWidth: 1 },
      emphasis: { itemStyle: { borderColor: chartColor.now, borderWidth: 1 } },
      markLine: { silent: true, symbol: 'none', label: { show: false }, lineStyle: { color: chartColor.label, type: 'dashed', width: 1 },
        data: selectedTime && times.includes(selectedTime) ? [{ xAxis: selectedTime }] : [] },
    }],
  };
  return <section className={styles.chart} aria-label={title}>
    <div className={styles.chartHeading}><h3>{title}</h3><span className={styles.chartTag}>CHANCE</span></div>
    {data.length ? <>
      <EChart option={option} style={{ height: 42 * yLabels.length + 70, width: '100%' }} notMerge
        onEvents={{ click: (event: { data?: number[]; componentType?: string }) => {
          if (event.componentType === 'series' && event.data && times[event.data[0]]) onSelectTime?.(times[event.data[0]]);
        } }} />
      <div className={styles.probabilityLegend} aria-label="Chance color scale: 0 to 100 percent"><span>Chance</span><span>0%</span><i aria-hidden="true" /><span>100%</span></div>
      <p className={styles.chartNote}>Chance of meeting or exceeding each level at that hour. Click a cell to inspect. Empty cells are unavailable.</p>
    </> : <p className={styles.emptyChart} role="status">No chance forecast available in this horizon.</p>}
  </section>;
}
