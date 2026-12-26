// Where and when aurora may be seen: the Kp level sets how far the oval reaches, the Sun decides whether the sky is dark.
import type { Forecast } from '@/forecast/types';
import { HOUR } from '@/timeline/timeline';
import { LATITUDE_STEP, LONGITUDE_STEP, MAGNETIC_LATITUDES } from './magneticLatitude';

export type Place = { name: string; latitude: number; longitude: number };
/** A direction from Earth's centre: x to 0° E on the equator, y to the north pole, z to 90° W. */
export type Vector = [number, number, number];
/** The chance of reaching each forecast Kp level at one hour. */
export type AuroraHour = { time: number; chances: Partial<Record<number, number>> };

export const RADIAN = Math.PI / 180;
/** The Kp levels the forecast covers. */
export const KP_LEVELS = [4, 5, 6] as const;
/** Kp reaches 2 about every other night, so aurora is common where this is enough. */
export const COMMON_KP = 2;
/** Aurora is hard to see until the Sun is this far below the horizon. */
export const DARK_ALTITUDE = -8;

export function direction(latitude: number, longitude: number): Vector {
  const parallel = Math.cos(latitude * RADIAN);
  return [parallel * Math.cos(longitude * RADIAN), Math.sin(latitude * RADIAN), -parallel * Math.sin(longitude * RADIAN)];
}
const dot = (a: Vector, b: Vector) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const angle = (sine: number) => Math.asin(Math.max(-1, Math.min(1, sine))) / RADIAN;

/** Corrected magnetic latitude, which follows the real field lines and not a simple dipole; within 0.2° of the full model where aurora occurs. */
export function magneticLatitude({ latitude, longitude }: Omit<Place, 'name'>): number {
  const row = (latitude + 90) / LATITUDE_STEP, column = ((longitude + 180) % 360 + 360) % 360 / LONGITUDE_STEP;
  const south = Math.min(Math.floor(row), MAGNETIC_LATITUDES.length - 2), west = Math.floor(column);
  const across = (line: number[]) => line[west] + (line[(west + 1) % line.length] - line[west]) * (column - west);
  const low = across(MAGNETIC_LATITUDES[south]), high = across(MAGNETIC_LATITUDES[south + 1]);
  return low + (high - low) * (row - south);
}

/** NOAA's rule of thumb: the oval's equatorward edge is near 66° magnetic latitude at Kp 0 and moves 2° per level. */
export const ovalEdge = (kp: number) => 66 - 2 * kp;
export const neededKp = (place: Omit<Place, 'name'>) => Math.max(0, (66 - Math.abs(magneticLatitude(place))) / 2);

/** What the forecast can say about a place: the level to watch, or why no level describes it. */
export type Reach = 'common' | 'beyond' | typeof KP_LEVELS[number];
export function reach(place: Omit<Place, 'name'>): Reach {
  const needed = neededKp(place);
  if (needed <= COMMON_KP) return 'common';
  return KP_LEVELS.find(level => needed <= level) ?? 'beyond';
}

/** The point where the Sun is overhead (low-precision solar position, within about 0.01°). */
export function subsolarPoint(time: number): { latitude: number; longitude: number } {
  const days = (time - Date.UTC(2000, 0, 1, 12)) / (24 * HOUR);
  const anomaly = (357.529 + .98560028 * days) * RADIAN, mean = 280.459 + .98564736 * days;
  const ecliptic = (mean + 1.915 * Math.sin(anomaly) + .02 * Math.sin(2 * anomaly)) * RADIAN, tilt = 23.439 * RADIAN;
  const ascension = Math.atan2(Math.cos(tilt) * Math.sin(ecliptic), Math.cos(ecliptic)) / RADIAN;
  const sidereal = 280.46062 + 360.98564737 * days;
  return { latitude: angle(Math.sin(tilt) * Math.sin(ecliptic)), longitude: (((ascension - sidereal + 180) % 360) + 360) % 360 - 180 };
}
export function sunDirection(time: number): Vector {
  const { latitude, longitude } = subsolarPoint(time);
  return direction(latitude, longitude);
}
export const isDark = ({ latitude, longitude }: Omit<Place, 'name'>, time: number) =>
  angle(dot(direction(latitude, longitude), sunDirection(time))) < DARK_ALTITUDE;

/** The hours of a geomagnetic release that carry a Kp forecast. */
export function auroraHours(forecast: Forecast): AuroraHour[] {
  return forecast.predictions.flatMap(point => {
    const levels = point.variables.kp?.binary.filter(item => item.operator === undefined || item.operator === 'gte');
    return levels?.length ? [{ time: Date.parse(point.valid_time), chances: Object.fromEntries(levels.map(item => [item.threshold, item.probability])) }] : [];
  });
}

export type Best = { time: number; chance: number };
/** One dark period at a place. `best` is empty where no forecast level describes the place. */
export type Night = { from: number; to: number; best: Best | null; /** The last forecast hour ends before the night does. */ forecastEnd: number | null };

/** The dark periods that overlap the forecast, each with its best hour. */
export function nights(place: Place, hours: AuroraHour[]): Night[] {
  if (!hours.length) return [];
  const level = reach(place), first = hours[0].time, last = hours.at(-1)!.time;
  const periods: { from: number; to: number }[] = [];
  // A day on both sides finds the true start and end of the first and the last night.
  for (let time = first - 24 * HOUR; time <= last + 24 * HOUR; time += HOUR) {
    if (!isDark(place, time)) continue;
    const period = periods.at(-1);
    if (period?.to === time) period.to = time + HOUR;
    else periods.push({ from: time, to: time + HOUR });
  }
  return periods.filter(period => period.to > first && period.from <= last).map(period => {
    let best: Best | null = null;
    if (typeof level === 'number') for (const hour of hours) {
      const chance = hour.chances[level];
      if (chance !== undefined && hour.time >= period.from && hour.time < period.to && (!best || chance > best.chance)) best = { time: hour.time, chance };
    }
    return { ...period, best, forecastEnd: last + HOUR < period.to ? last + HOUR : null };
  });
}

/** The best hour of all nights, the earliest one on ties. */
export const bestOf = (list: Night[]) => list.reduce<Best | null>((best, night) => night.best && (!best || night.best.chance > best.chance) ? night.best : best, null);
