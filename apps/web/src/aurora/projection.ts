// The aurora map: a Mercator strip per hemisphere between 40° and 78° latitude, wide enough for the whole circle.
import { DARK_ALTITUDE, magneticLatitude, RADIAN, subsolarPoint } from './visibility';

export type Hemisphere = 'north' | 'south';
export const MAP_HEIGHT = 480;
const LOW = 40, HIGH = 78;
const mercator = (latitude: number) => Math.log(Math.tan(Math.PI / 4 + latitude * RADIAN / 2));
const SCALE = MAP_HEIGHT / (mercator(HIGH) - mercator(LOW));
export const MAP_WIDTH = 2 * Math.PI * SCALE;

export const mapX = (longitude: number) => longitude * RADIAN * SCALE;
/** Latitudes outside the strip land on its edge. */
export function mapY(latitude: number, hemisphere: Hemisphere): number {
  const height = (mercator(Math.max(LOW, Math.min(HIGH, hemisphere === 'north' ? latitude : -latitude))) - mercator(LOW)) * SCALE;
  return hemisphere === 'north' ? MAP_HEIGHT - height : height;
}
export const onMap = (latitude: number, hemisphere: Hemisphere) => {
  const height = hemisphere === 'north' ? latitude : -latitude;
  return height > LOW && height < HIGH;
};
export function mapPoint(x: number, y: number, hemisphere: Hemisphere): { latitude: number; longitude: number } {
  const height = hemisphere === 'north' ? MAP_HEIGHT - y : y;
  const latitude = (2 * Math.atan(Math.exp(mercator(LOW) + height / SCALE)) - Math.PI / 2) / RADIAN;
  return { latitude: hemisphere === 'north' ? latitude : -latitude, longitude: ((x / SCALE / RADIAN + 180) % 360 + 360) % 360 - 180 };
}

/** The latitude on a meridian where the magnetic latitude reaches this absolute value, for 45° to 70°. */
export function magneticParallel(longitude: number, magnetic: number, hemisphere: Hemisphere): number {
  const side = hemisphere === 'north' ? 1 : -1;
  // Between 30° and 85° each of these values occurs once on a meridian, so halving the span finds it.
  let equatorward = 30, poleward = 85;
  for (let step = 0; step < 20; step++) {
    const middle = (equatorward + poleward) / 2;
    if (Math.abs(magneticLatitude({ latitude: middle * side, longitude })) < magnetic) equatorward = middle;
    else poleward = middle;
  }
  return poleward * side;
}

/** The dark part of a meridian within the strip, from south to north; both ends are equal where it stays light. */
export function darkSpan(longitude: number, time: number, hemisphere: Hemisphere): [number, number] {
  const sun = subsolarPoint(time);
  const [low, high] = hemisphere === 'north' ? [LOW, HIGH] : [-HIGH, -LOW];
  // The sine of the Sun's altitude along a meridian is r·cos(latitude − noon).
  const a = Math.sin(sun.latitude * RADIAN), b = Math.cos(sun.latitude * RADIAN) * Math.cos((longitude - sun.longitude) * RADIAN);
  const noon = Math.atan2(a, b) / RADIAN, cosine = Math.sin(DARK_ALTITUDE * RADIAN) / Math.hypot(a, b);
  if (cosine <= -1) return noon > 0 ? [low, low] : [high, high];
  const reach = Math.acos(cosine) / RADIAN, above = noon + reach, below = noon - reach;
  if (above < high) return [Math.max(low, above), high];
  if (below > low) return [low, Math.min(high, below)];
  return low - below < above - high ? [low, low] : [high, high];
}

/** Outlines given as [longitude, latitude]. Points outside the strip stay just beyond its edge, so it cuts the shapes cleanly. */
export function mapOutline(lines: [number, number][][], hemisphere: Hemisphere): string {
  return lines.filter(line => line.some(([, latitude]) => onMap(latitude, hemisphere))).map(line => 'M' + line.map(([longitude, latitude]) => {
    const height = hemisphere === 'north' ? latitude : -latitude;
    const overshoot = height <= LOW ? 9 : height >= HIGH ? -9 : 0;
    return `${mapX(longitude).toFixed(1)} ${(mapY(latitude, hemisphere) + (hemisphere === 'north' ? overshoot : -overshoot)).toFixed(1)}`;
  }).join('L')).join('');
}

export const MERIDIANS = Array.from({ length: 181 }, (_, index) => index * 2 - 180);
const line = (xs: number[], ys: number[]) => xs.map((x, index) => `${mapX(x).toFixed(1)} ${ys[index].toFixed(1)}`).join('L');

/** The outline between two latitudes given for every meridian. */
export function mapArea(from: number[], to: number[], hemisphere: Hemisphere): string {
  const y = (latitude: number) => mapY(latitude, hemisphere);
  return `M${line(MERIDIANS, from.map(y))}L${line([...MERIDIANS].reverse(), [...to].reverse().map(y))}Z`;
}
export const mapLine = (latitudes: number[], hemisphere: Hemisphere) => `M${line(MERIDIANS, latitudes.map(latitude => mapY(latitude, hemisphere)))}`;
