const forecastTimeFormat = new Intl.DateTimeFormat("en-GB", {
  timeZone: "UTC",
  day: "2-digit",
  month: "short",
  year: "numeric",
  hour: "2-digit",
  minute: "2-digit",
  hourCycle: "h23",
});
const shortTimeFormat = new Intl.DateTimeFormat("en-GB", {
  timeZone: "UTC", weekday: "short", day: "numeric", month: "short", hour: "2-digit", minute: "2-digit", hourCycle: "h23",
});
const probabilityFormat = new Intl.NumberFormat('en-US', { maximumFractionDigits: 0 });

// Model probabilities are not meaningful below a whole percent, so the extremes read as "<1%" and ">99%".
export function formatProbability(value: number | null | undefined): string {
  if (value == null || !Number.isFinite(value)) return '—';
  if (value > 0 && value < .005) return '<1%';
  if (value < 1 && value >= .995) return '>99%';
  return `${probabilityFormat.format(value * 100)}%`;
}

// Displayed precision per unit, matched to what the instruments and models resolve.
const measurementFormats: Record<string, Intl.NumberFormat> = {
  'km/s': new Intl.NumberFormat('en-US', { maximumFractionDigits: 0 }),
  sfu: new Intl.NumberFormat('en-US', { maximumFractionDigits: 0 }),
  K: new Intl.NumberFormat('en-US', { maximumSignificantDigits: 3 }),
};
const defaultMeasurementFormat = new Intl.NumberFormat('en-US', { maximumFractionDigits: 1 });

export function formatMeasurement(value: number | null | undefined, unit = ''): string {
  if (value == null || !Number.isFinite(value)) return '—';
  // Rounding a small negative value must not print "-0".
  return (measurementFormats[unit] ?? defaultMeasurementFormat).format(value).replace(/^-(?=0(\.0+)?$)/, '');
}

export function formatForecastTime(value: string): string {
  const date = new Date(value);
  if (!Number.isFinite(date.getTime())) return "Time unavailable";
  return forecastTimeFormat.format(date) + " UTC";
}

/** Compact time for summaries within the next days, e.g. "Mon 14 Dec, 18:00 UTC". */
export function formatShortTime(value: string): string {
  const date = new Date(value);
  if (!Number.isFinite(date.getTime())) return "Time unavailable";
  return shortTimeFormat.format(date).replace(/^(\w+),? /, "$1 ") + " UTC";
}

const axisDayFormat = new Intl.DateTimeFormat("en-GB", { timeZone: "UTC", weekday: "short", day: "numeric" });

/** Chart axis label: weekday and day, then the UTC time, e.g. ["Mon 14", "18:00"]. */
export function axisTimeParts(value: string | number): [string, string] {
  const date = new Date(value);
  return [axisDayFormat.format(date), date.toISOString().slice(11, 16)];
}
