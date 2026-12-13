import type { Forecast } from "@/forecast/types";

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

// Horizons are relative to the release's issue time, not the current clock.
export function forecastWindow(forecast: Forecast, hours: number | null): Forecast {
  return { ...forecast, predictions: hours == null ? forecast.predictions :
    forecast.predictions.filter(point => point.lead_hours <= hours) };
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

export function quantileData(forecast: Forecast, key: string) {
  return forecast.predictions.map((point) => {
    const values = point.variables[key]?.continuous;
    return {
      time: point.valid_time,
      low: values?.q10 ?? null,
      median: values?.q50 ?? null,
      high: values?.q90 ?? null,
    };
  });
}

export function speedScenarioData(forecast: Forecast) {
  const scenario = forecast.cme_speed;
  const points = new Map((scenario?.state === 'unavailable' || !scenario?.events.length ? [] : scenario.points)
    .map(point => [Date.parse(point.valid_time), point]));
  return quantileData(forecast, 'v').map((row, i) => {
    const point = points.get(Date.parse(row.time));
    return { ...row, l1Point: forecast.predictions[i].variables.v?.l1_point, cmeNominal: point?.speed_nominal ?? null,
      cmeEarly: point?.speed_early ?? null, cmeLate: point?.speed_late ?? null,
      cmeRange: point ? [point.scenario_lower, point.scenario_upper] as [number, number] : null };
  });
}

export function probabilityData(
  forecast: Forecast,
  key: string,
  thresholds: number[],
) {
  const rows: number[][] = [];
  forecast.predictions.forEach((point, x) => {
    thresholds.forEach((threshold, y) => {
      const prediction = point.variables[key]?.binary?.find(
        (item) => item.threshold === threshold &&
          (item.operator === undefined || item.operator === "gte"),
      );
      if (prediction)
        // Rounded percent colours the cell; the raw probability lets tooltips print "<1%".
        rows.push([x, y, Math.round(prediction.probability * 100), prediction.probability]);
    });
  });
  return rows;
}
