'use client';
import { memo, type PointerEvent } from 'react';
import { chartColor } from '@/components/chartTheme';
import { axisTimeParts, formatMeasurement, formatProbability, formatShortTime } from '@/forecast/format';
import type { CmeScenarios } from '@/forecast/layers';
import { useWidth } from '@/hooks/useWidth';
import { chanceStep, HOUR, hourAtX, joinEnds, levelBlocks, PLOT_LEFT, PLOT_RIGHT, segments, timeTicks, timeToX, valueDomain,
  type ChanceLevel, type Quantile, type Reading, type TimeWindow } from './timeline';
import styles from './timeline.module.css';

export type TimelineData = {
  /** Measured hourly values. */
  observed?: Reading[];
  /** Draws measurements as hourly bars, for an index that starts at zero. */
  bars?: boolean;
  /** The value axis always covers at least this range. */
  range: [number, number];
  unit: string;
  quantiles?: Quantile[];
  levels?: ChanceLevel[];
  scenarios?: CmeScenarios;
  /** Speed updates from the latest L1 measurements. */
  updates?: Reading[];
  /** What was measured after the simulated time of a replay. */
  outcome?: Reading[];
};

/** Predicted CME arrivals and, in a replay, the moment the event began. */
export type TimeMarks = { arrivals?: number[]; event?: number };

type Size = { window: TimeWindow; width: number; height: number };
const PADDING = 10;
const [forecastColor, nominalColor, earlyColor, lateColor, updateColor] = chartColor.series;

const usableReading = (point: Reading) => point.value != null;
const usableQuantile = (point: Quantile) => point.low != null && point.high != null;
const path = (points: { time: number }[], x: (time: number) => number, y: (index: number) => number) =>
  points.map((point, index) => `${index ? 'L' : 'M'}${x(point.time).toFixed(1)} ${y(index).toFixed(1)}`).join('');

function levelLayout(levels: ChanceLevel[], { window, width, height }: Size, caption: boolean) {
  const top = caption ? 26 : 4;
  const rowHeight = Math.min(48, (height - top - 4) / levels.length);
  // The strongest level is on top, as on a value axis.
  return [...levels].sort((a, b) => Math.abs(b.threshold) - Math.abs(a.threshold)).map((level, row) => ({
    level, y: top + row * rowHeight, height: rowHeight,
    blocks: levelBlocks(level.points, window, width).map(block => {
      const left = timeToX(block.from, window, width) + 1.5;
      return { ...block, x: left, width: Math.max(2, timeToX(Math.min(block.to, window.to), window, width) - left - 1.5) };
    }),
  }));
}

function Line({ points, x, y, ...stroke }: { points: Reading[]; x: (time: number) => number; y: (value: number) => number; stroke: string; strokeWidth?: number; strokeDasharray?: string }) {
  return segments(points, usableReading).map(part => part.length > 1
    ? <path key={part[0].time} d={path(part, x, index => y(part[index].value!))} fill="none" strokeLinejoin="round" strokeWidth={2} {...stroke} />
    : <circle key={part[0].time} cx={x(part[0].time)} cy={y(part[0].value!)} r={2.5} fill={stroke.stroke} />);
}

/** Leads the eye from the last measurement to the curve that follows. Thin and dotted, because it is not data. */
function Join({ ends, x, y, stroke }: { ends: [Reading, Reading] | undefined; x: (time: number) => number; y: (value: number) => number; stroke: string }) {
  return ends && <path data-join d={path(ends, x, index => y(ends[index].value!))} stroke={stroke} strokeWidth={1.5} strokeDasharray="2 3" />;
}

function Band({ points, x, y, fill, opacity }: { points: Quantile[]; x: (time: number) => number; y: (value: number) => number; fill: string; opacity: number }) {
  return segments(points, usableQuantile).map(part => part.length > 1
    ? <path key={part[0].time} fill={fill} opacity={opacity} d={`${path(part, x, index => y(part[index].high!))}${path([...part].reverse(), x, index => y(part[part.length - 1 - index].low!)).replace('M', 'L')}Z`} />
    // A daily forecast has no neighbouring hours to form an area with.
    : <line key={part[0].time} x1={x(part[0].time)} x2={x(part[0].time)} y1={y(part[0].low!)} y2={y(part[0].high!)} stroke={fill} strokeWidth={4} opacity={.4} />);
}

/** Everything that stays still while the pointer moves. */
const Plot = memo(function Plot({ window, width, height, data, marks, valueAxis }: Size & { data: TimelineData; marks?: TimeMarks; valueAxis: boolean }) {
  const x = (time: number) => timeToX(time, window, width);
  const visible = <T extends { time: number }>(points: T[] | undefined, from = window.from) => (points ?? []).filter(point => point.time >= from && point.time <= window.to);
  const observed = visible(data.observed);
  const quantiles = visible(data.quantiles, window.hour);
  const medians = quantiles.map(point => ({ time: point.time, value: point.median }));
  const updates = visible(data.updates, window.hour);
  const outcome = visible(data.outcome, window.hour);
  const scenarios = data.scenarios && {
    range: visible(data.scenarios.range, window.hour), nominal: visible(data.scenarios.nominal, window.hour),
    early: visible(data.scenarios.early, window.hour), late: visible(data.scenarios.late, window.hour),
  };
  const values = [...observed, ...updates, ...outcome, ...scenarios?.nominal ?? [], ...scenarios?.early ?? [], ...scenarios?.late ?? []].map(point => point.value)
    .concat([...quantiles, ...scenarios?.range ?? []].flatMap(point => [point.low, point.high]))
    .filter(value => value != null);
  const domain = valueDomain(values, data.range);
  const y = (value: number) => PADDING + (domain.high - value) / (domain.high - domain.low) * (height - 2 * PADDING);
  const now = x(window.now), right = width - PLOT_RIGHT;
  const rows = data.levels ? levelLayout(data.levels, { window, width, height }, valueAxis) : [];
  // Horizons differ between products, so the empty part of the axis says why it is empty.
  const forecastEnd = Math.max(window.now, ...rows.flatMap(row => row.blocks.map(block => Math.min(block.to, window.to))),
    ...quantiles.filter(point => point.median != null).map(point => point.time), ...scenarios?.nominal.map(point => point.time) ?? []);
  const emptyFrom = data.levels || data.quantiles ? x(forecastEnd) : right;
  return <>
    <rect x={PLOT_LEFT} y={0} width={now - PLOT_LEFT} height={height} fill={chartColor.past} />
    {timeTicks(window, width, 64).map(time => <line key={time} x1={x(time)} x2={x(time)} y1={0} y2={height} stroke={chartColor.grid} />)}
    {valueAxis && domain.ticks.map(tick => <g key={tick}>
      {/* Levels have their own rows on the forecast side, so the value grid stops at the present. */}
      <line x1={PLOT_LEFT} x2={data.levels ? now : right} y1={y(tick)} y2={y(tick)} stroke={chartColor.grid} />
      <text className={styles.tick} x={PLOT_LEFT - 8} y={y(tick) + 4} textAnchor="end">{formatMeasurement(tick, data.unit).replace('-', '−')}</text>
    </g>)}
    {valueAxis && domain.low < 0 && domain.high > 0 && <line x1={PLOT_LEFT} x2={data.levels ? now : right} y1={y(0)} y2={y(0)} stroke={chartColor.axisLine} />}
    {data.bars
      ? observed.map(point => point.value != null && <rect key={point.time} x={x(point.time)} y={Math.min(y(0) - 1, y(point.value))}
        width={Math.max(.5, x(point.time + HOUR) - x(point.time) - .5)} height={Math.max(1, y(0) - y(point.value))} fill={chartColor.observedBar} />)
      : <Line points={observed} x={x} y={y} stroke={chartColor.observed} />}
    <Band points={quantiles} x={x} y={y} fill={forecastColor} opacity={.15} />
    {scenarios && <>
      <Band points={scenarios.range} x={x} y={y} fill={lateColor} opacity={.1} />
      <Line points={scenarios.early} x={x} y={y} stroke={earlyColor} strokeWidth={1.5} strokeDasharray="4 3" />
      <Line points={scenarios.late} x={x} y={y} stroke={lateColor} strokeWidth={1.5} strokeDasharray="4 3" />
      <Line points={scenarios.nominal} x={x} y={y} stroke={nominalColor} />
    </>}
    {!data.bars && <>
      <Join ends={joinEnds(observed, medians)} x={x} y={y} stroke={forecastColor} />
      <Join ends={joinEnds(observed, outcome)} x={x} y={y} stroke={chartColor.observed} />
    </>}
    <Line points={medians} x={x} y={y} stroke={forecastColor} />
    <Line points={outcome} x={x} y={y} stroke={chartColor.observed} strokeDasharray="5 3" />
    {updates.map(point => point.value != null && <circle key={point.time} cx={x(point.time)} cy={y(point.value)} r={3} fill={updateColor} />)}
    {rows.length > 0 && <>
      <rect x={now} y={0} width={Math.max(0, width - now)} height={height} fill={chartColor.surface} />
      {valueAxis && right - now > 190 && <text className={styles.caption} x={now + 8} y={17}>Chance of reaching each level</text>}
      {rows.map(row => <g key={row.level.threshold}>
        {row.blocks.map(block => <rect key={block.from} data-chance={block.peak} x={block.x} y={row.y + 1} width={block.width} height={row.height - 2} rx={4} fill={chartColor.chance[chanceStep(block.peak)]} />)}
        <text className={row.level.main ? styles.mainLevel : styles.tick} x={right + 6} y={row.y + row.height / 2 + 4}>{row.level.axisLabel}</text>
      </g>)}
    </>}
    {right - emptyFrom > 130 && <text className={styles.tick} x={(emptyFrom + right) / 2} y={height / 2 + 4} textAnchor="middle">{forecastEnd > window.now ? 'Beyond the forecast' : 'No current forecast'}</text>}
    {marks?.arrivals?.filter(time => time >= window.from && time <= window.to && !(data.levels && time > window.now))
      .map((time, index) => <line key={index} data-mark="arrival" x1={x(time)} x2={x(time)} y1={0} y2={height} stroke={chartColor.arrival} strokeWidth={1.5} strokeDasharray="4 3" />)}
    {marks?.event != null && marks.event >= window.from && marks.event <= window.to && <g>
      <line x1={x(marks.event)} x2={x(marks.event)} y1={0} y2={height} stroke={chartColor.now} strokeDasharray="4 4" />
      <text className={styles.caption} x={x(marks.event) + 4} y={13}>T0</text>
    </g>}
    <line x1={now} x2={now} y1={0} y2={height} stroke={chartColor.now} />
  </>;
});

/** The pinned time and the time under the pointer. Over chance blocks it outlines the block and prints its number. */
function Cursor({ window, width, height, levels, valueAxis, time, pinned }: Size & { levels?: ChanceLevel[]; valueAxis: boolean; time: number; pinned: boolean }) {
  const x = timeToX(time, window, width);
  const blocks = levels ? levelLayout(levels, { window, width, height }, valueAxis)
    .flatMap(row => row.blocks.filter(block => block.from <= time && time < block.to).map(block => ({ ...block, y: row.y + 1, height: row.height - 2 }))) : [];
  if (blocks.length) return blocks.map(block => <g key={block.y}>
    <rect x={block.x} y={block.y} width={block.width} height={block.height} rx={4} fill="none" stroke={chartColor.cursor} strokeWidth={2} />
    {/* The first and last blocks can be too narrow for a number, which then stands beside the block. */}
    {!pinned && <text className={styles.chance} y={block.y + block.height / 2 + 4.5}
      {...(block.width >= 32 ? { x: block.x + block.width / 2, textAnchor: 'middle' as const }
        : block.x + block.width + 40 <= width - PLOT_RIGHT ? { x: block.x + block.width + 5 } : { x: block.x - 5, textAnchor: 'end' as const })}>{formatProbability(block.peak)}</text>}
  </g>);
  return <line x1={x} x2={x} y1={0} y2={height} stroke={chartColor.cursor} strokeWidth={1.5} strokeDasharray={pinned ? '3 3' : undefined} />;
}

type PointerProps = {
  hover?: number;
  onHover?: (time: number | undefined) => void;
  onSelect?: (time: number) => void;
};

function pointerHandlers({ onHover, onSelect }: PointerProps, window: TimeWindow, width: number) {
  const timeAt = (event: PointerEvent<SVGSVGElement>) => hourAtX(event.clientX - event.currentTarget.getBoundingClientRect().left, window, width);
  const show = (event: PointerEvent<SVGSVGElement>) => onHover?.(timeAt(event));
  return {
    onPointerMove: show,
    onPointerDown: show,
    // A finger has no hover, so the last touched time stays until the next touch.
    onPointerLeave: (event: PointerEvent<SVGSVGElement>) => { if (event.pointerType === 'mouse') onHover?.(undefined); },
    onClick: onSelect && ((event: PointerEvent<SVGSVGElement>) => {
      const time = timeAt(event);
      if (time !== undefined) onSelect(time);
    }),
  };
}

/** One quantity from measurement to forecast. Charts with the same window and width line up by time. */
export default function TimelineChart({ label, window, height, data, marks, valueAxis = true, hover, selected, onHover, onSelect }: {
  /** Describes the chart for readers who cannot see it. */
  label: string;
  window: TimeWindow; height: number;
  /** Keep the same object between renders: the plot redraws only when it changes. */
  data: TimelineData; marks?: TimeMarks;
  /** Off for a chart that only holds chance rows. */
  valueAxis?: boolean;
  selected?: number;
} & PointerProps) {
  const [element, width] = useWidth<SVGSVGElement>();
  const cursor = hover ?? selected;
  return <svg ref={element} className={styles.chart} data-chart height={height} role="img" aria-label={label} {...pointerHandlers({ onHover, onSelect }, window, width)}>
    <Plot window={window} width={width} height={height} data={data} marks={marks} valueAxis={valueAxis} />
    {cursor !== undefined && cursor >= window.from && cursor <= window.to &&
      <Cursor window={window} width={width} height={height} levels={data.levels} valueAxis={valueAxis} time={cursor} pinned={hover === undefined} />}
  </svg>;
}

/** The time axis above one chart or a stack of charts. */
export function TimelineAxis({ window, measured = true, hover, onHover }: {
  window: TimeWindow;
  /** Off when the charts below hold no measurements. */
  measured?: boolean;
} & Pick<PointerProps, 'hover' | 'onHover'>) {
  const [element, width] = useWidth<SVGSVGElement>();
  const now = timeToX(window.now, window, width), right = width - PLOT_RIGHT;
  const tag = hover === undefined ? 0 : Math.min(width - 164, Math.max(0, timeToX(hover, window, width) - 82));
  return <svg ref={element} className={styles.chart} height={46} aria-hidden="true" {...pointerHandlers({ onHover }, window, width)}>
    {measured && hover === undefined && now - PLOT_LEFT > 70 && <text className={styles.tick} x={now - 8} y={16} textAnchor="end">Measured</text>}
    {hover === undefined && right - now > 60 && <text className={styles.tick} x={now + 8} y={16}>Forecast</text>}
    {timeTicks(window, width, 64).map(time => {
      const x = timeToX(time, window, width);
      const [day, clock] = axisTimeParts(time);
      return <g key={time}>
        <line x1={x} x2={x} y1={28} y2={46} stroke={chartColor.axisLine} />
        {x + 48 <= width && <text className={styles.tick} x={x + 4} y={40}>{clock === '00:00' ? day : clock}</text>}
      </g>;
    })}
    <line x1={now} x2={now} y1={4} y2={46} stroke={chartColor.now} />
    {hover !== undefined && <g>
      <rect x={tag} y={1} width={164} height={22} rx={6} fill={chartColor.cursor} />
      <text className={styles.tag} x={tag + 82} y={16} textAnchor="middle">{formatShortTime(new Date(hover).toISOString())}</text>
    </g>}
  </svg>;
}

/** What each color step of a chance block means. */
export function ChanceLegend() {
  return <p className={styles.legend}><span>Chance</span>{['under 10%', '10–25%', '25–50%', '50–75%', 'over 75%'].map((label, step) =>
    <span key={label}><i style={{ background: chartColor.chance[step] }} aria-hidden="true" />{label}</span>)}</p>;
}

type LegendItem = { label: string; color: string; mark?: 'line' | 'dashed' | 'band' | 'bar' | 'upright' };

export function TimelineLegend({ items }: { items: LegendItem[] }) {
  return <p className={styles.legend}>{items.map(({ label, color, mark = 'line' }) =>
    <span key={label}><i data-mark={mark} style={{ color }} aria-hidden="true" />{label}</span>)}</p>;
}

export const legend = {
  observed: { label: 'Measured', color: chartColor.observed },
  observedBars: { label: 'Measured', color: chartColor.observedBar, mark: 'bar' },
  median: { label: 'Most likely', color: forecastColor },
  band: { label: 'Likely range (8 in 10)', color: forecastColor, mark: 'band' },
  outcome: { label: 'Actual outcome', color: chartColor.observed, mark: 'dashed' },
  arrival: { label: 'Predicted CME arrival', color: chartColor.arrival, mark: 'upright' },
  background: { label: 'Background', color: forecastColor },
  scenarios: [
    { label: 'Expected CME impact', color: nominalColor },
    { label: 'Early arrival', color: earlyColor, mark: 'dashed' },
    { label: 'Late arrival', color: lateColor, mark: 'dashed' },
    { label: 'Possible scenarios', color: lateColor, mark: 'band' },
  ],
  update: { label: 'L1 speed update', color: updateColor, mark: 'bar' },
} satisfies Record<string, LegendItem | LegendItem[]>;
