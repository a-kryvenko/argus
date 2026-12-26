// Chart styling as references to the design tokens in app/globals.css.
// SVG charts (Recharts, hand-drawn SVG) accept these var() strings directly;
// canvas charts must pass them through resolveTokens first.

const token = (name: string) => `var(--color-${name})`;

export const chartColor = {
  series: [1, 2, 3, 4, 5].map(index => token(`chart-${index}`)),
  // Chance of reaching a level, from under 10% to over 75%.
  chance: [1, 2, 3, 4, 5].map(index => token(`chance-${index}`)),
  // Chance of aurora, from 10–25% to over 75%, and where it needs no storm.
  aurora: [1, 2, 3, 4].map(index => token(`aurora-${index}`)),
  auroraCommon: token('aurora-common'),
  land: token('map-land'),
  water: token('map-water'),
  outline: token('map-outline'),
  night: token('map-night'),
  // Measurements stay neutral, so color always means a forecast.
  observed: token('text-secondary'),
  observedBar: token('observed-bar'),
  past: token('bg'),
  arrival: token('chart-4'),
  cursor: token('accent'),
  grid: token('border-subtle'),
  axis: token('text-muted'),
  axisLine: token('border-strong'),
  label: token('text-secondary'),
  // Neutral guides: zero lines, the selected time, perfect calibration.
  guide: token('text-muted'),
  now: token('text'),
  watch: token('status-watch'),
  severe: token('status-severe'),
  surface: token('surface'),
  tooltipBackground: token('surface-raised'),
  tooltipBorder: token('border-strong'),
  tooltipText: token('text'),
};

// 12px is the minimum readable size; see --text-xs.
export const CHART_FONT_SIZE = 12;

export const axisTick = { fill: chartColor.axis, fontSize: CHART_FONT_SIZE, fontFamily: 'var(--font-mono)' };

export const tooltipStyle = {
  background: chartColor.tooltipBackground,
  borderColor: chartColor.tooltipBorder,
  borderRadius: 4,
  color: chartColor.tooltipText,
  fontSize: CHART_FONT_SIZE,
};

const VARIABLE = /^var\((--[\w-]+)\)$/;

// Canvas cannot read CSS variables. Each var() string is resolved against the
// element's computed style. Colors are also normalized by the canvas parser,
// which returns a hex or rgba() string that every canvas library accepts;
// other variables (font families) are returned as computed.
let colorProbe: CanvasRenderingContext2D | null | undefined;

// The canvas parser ignores colors it cannot read and keeps the previous
// fillStyle, so two different sentinels detect a rejected value.
function normalizeColor(color: string) {
  colorProbe ??= document.createElement('canvas').getContext('2d');
  if (!colorProbe) return color;
  const parsed = ['black', 'white'].map(sentinel => {
    colorProbe!.fillStyle = sentinel;
    colorProbe!.fillStyle = color;
    return colorProbe!.fillStyle;
  });
  return parsed[0] === parsed[1] ? parsed[0] : color;
}

export function resolveTokens<T>(value: T, element: Element): T {
  const style = getComputedStyle(element);
  const resolve = (input: unknown): unknown => {
    if (typeof input === 'string') {
      const match = VARIABLE.exec(input);
      const resolved = match && style.getPropertyValue(match[1]).trim();
      if (!match || !resolved) return input;
      return match[1].startsWith('--color-') ? normalizeColor(resolved) : resolved;
    }
    if (Array.isArray(input)) return input.map(resolve);
    if (input && typeof input === 'object' && Object.getPrototypeOf(input) === Object.prototype) {
      return Object.fromEntries(Object.entries(input).map(([key, entry]) => [key, resolve(entry)]));
    }
    return input;
  };
  return resolve(value) as T;
}
