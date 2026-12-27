// Geometry and data shaping for charts that place measurements and forecasts on one UTC time axis.
export const HOUR = 3_600_000;

/** The visible period. `hour` is the UTC hour in progress: measurements end there and forecasts start. */
export type TimeWindow = { from: number; hour: number; now: number; to: number };
export type Reading = { time: number; value: number | null };
export type Quantile = { time: number; low: number | null; median: number | null; high: number | null };
export type ChancePoint = { time: number; probability: number };
export type ChanceLevel = { threshold: number; label: string; axisLabel: string; main: boolean; points: ChancePoint[] };
export type ChanceBlock = { from: number; to: number; peak: number };
export type Domain = { low: number; high: number; ticks: number[] };

// Shared by every chart, so stacked charts line up by time.
export const PLOT_LEFT = 56;
export const PLOT_RIGHT = 48;

export function timeWindow(now: number, pastHours: number, nextHours: number): TimeWindow {
  const hour = Math.floor(now / HOUR) * HOUR;
  return { from: hour - pastHours * HOUR, hour, now, to: hour + nextHours * HOUR };
}

export function timeToX(time: number, window: TimeWindow, width: number): number {
  return PLOT_LEFT + (time - window.from) / (window.to - window.from) * (width - PLOT_LEFT - PLOT_RIGHT);
}

export function xToTime(x: number, window: TimeWindow, width: number): number {
  const share = (x - PLOT_LEFT) / (width - PLOT_LEFT - PLOT_RIGHT);
  return window.from + Math.min(1, Math.max(0, share)) * (window.to - window.from);
}

/** The start of the hour under a pointer, or undefined beside the plot. */
export function hourAtX(x: number, window: TimeWindow, width: number): number | undefined {
  if (x < PLOT_LEFT || x > width - PLOT_RIGHT) return undefined;
  return Math.min(window.to - HOUR, Math.floor(xToTime(x, window, width) / HOUR) * HOUR);
}

/** UTC times at the smallest round step that keeps labels `spacing` pixels apart. */
export function timeTicks(window: TimeWindow, width: number, spacing: number): number[] {
  const pixels = timeToX(window.from + HOUR, window, width) - PLOT_LEFT;
  const step = ([6, 12, 24, 48, 96, 168].find(hours => hours * pixels >= spacing) ?? 336) * HOUR;
  const ticks = [];
  for (let time = Math.ceil(window.from / step) * step; time <= window.to; time += step) ticks.push(time);
  return ticks;
}

/** Splits hourly points at missing values and missing hours, so a chart never draws across a gap. */
export function segments<T extends { time: number }>(points: T[], usable: (point: T) => boolean): T[][] {
  const result: T[][] = [];
  let previous: number | undefined;
  for (const point of points) {
    if (!usable(point)) { previous = undefined; continue; }
    if (previous === undefined || point.time - previous > HOUR) result.push([]);
    result.at(-1)!.push(point);
    previous = point.time;
  }
  return result;
}

/** A longer silence is missing data, and the chart shows it as a gap. */
const LONGEST_JOIN = 6 * HOUR;

/**
 * The last measurement and the first later value, to be joined on a chart. The hour in progress always lies
 * between them: its mean is not known yet, and a forecast starts with the next hour.
 */
export function joinEnds(observed: Reading[], later: Reading[]): [Reading, Reading] | undefined {
  const last = observed.filter(point => point.value != null).at(-1);
  const next = later.find(point => point.value != null);
  return last && next && next.time > last.time && next.time - last.time <= LONGEST_JOIN ? [last, next] : undefined;
}

/** The hourly value that covers `time`, or undefined when that hour has none. */
export function pointAt<T extends { time: number }>(points: T[], time: number): T | undefined {
  return points.find(point => point.time <= time && time < point.time + HOUR);
}

/** Fits the values inside round ticks and never zooms in further than `least`. */
export function valueDomain(values: number[], least: [number, number]): Domain {
  const low = Math.min(least[0], ...values);
  const high = Math.max(least[1], ...values);
  const rough = (high - low) / 3;
  const magnitude = 10 ** Math.floor(Math.log10(rough));
  const step = [1, 2, 3, 5, 10].find(factor => factor * magnitude >= rough)! * magnitude;
  const first = Math.floor(low / step), last = Math.ceil(high / step);
  const ticks = Array.from({ length: last - first + 1 }, (_, index) => (first + index) * step);
  return { low: ticks[0], high: ticks.at(-1)!, ticks };
}

/** Hours in one chance block: the shortest UTC-aligned step that is at least `minimum` pixels wide. */
export function blockHours(window: TimeWindow, width: number, minimum: number): number {
  const pixels = timeToX(window.from + HOUR, window, width) - PLOT_LEFT;
  return [3, 6, 12, 24].find(hours => hours * pixels >= minimum) ?? 24;
}

/** The highest chance within each UTC-aligned block. Hours without a forecast stay uncovered. */
export function chanceBlocks(points: ChancePoint[], hours: number): ChanceBlock[] {
  const blocks: ChanceBlock[] = [];
  for (const { time, probability } of points) {
    const block = blocks.at(-1);
    if (!block || time !== block.to || time % (hours * HOUR) === 0) blocks.push({ from: time, to: time + HOUR, peak: probability });
    else {
      block.to = time + HOUR;
      block.peak = Math.max(block.peak, probability);
    }
  }
  return blocks;
}

/** The blocks a chart of this width shows for one level: forecast hours only, wide enough to hold a number. */
export function levelBlocks(points: ChancePoint[], window: TimeWindow, width: number): ChanceBlock[] {
  return chanceBlocks(points.filter(point => point.time >= window.hour && point.time < window.to), blockHours(window, width, 40));
}

/** Color step of a chance, 0 (below 10%) to 4 (75% and above). */
export function chanceStep(probability: number): number {
  return [.1, .25, .5, .75].filter(bound => probability >= bound).length;
}
