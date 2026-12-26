import type { Place } from './visibility';

export const places: Place[] = [
  // The page opens on the first place, so the forecast levels should reach it.
  { name: 'Stockholm', latitude: 59.33, longitude: 18.07 },
  { name: 'Edinburgh', latitude: 55.95, longitude: -3.19 },
  { name: 'Tromsø', latitude: 69.65, longitude: 18.96 },
  { name: 'Reykjavík', latitude: 64.15, longitude: -21.94 },
  { name: 'London', latitude: 51.51, longitude: -.13 },
  { name: 'Warsaw', latitude: 52.23, longitude: 21.01 },
  { name: 'Kyiv', latitude: 50.45, longitude: 30.52 },
  { name: 'Fairbanks', latitude: 64.84, longitude: -147.72 },
  { name: 'Calgary', latitude: 51.05, longitude: -114.07 },
  { name: 'Minneapolis', latitude: 44.98, longitude: -93.27 },
  { name: 'Hobart', latitude: -42.88, longitude: 147.33 },
];

/** A point picked on the map or the globe, named by its coordinates. */
export function pointPlace(latitude: number, longitude: number): Place {
  return { name: `${Math.abs(latitude).toFixed(1)}° ${latitude < 0 ? 'S' : 'N'}, ${Math.abs(longitude).toFixed(1)}° ${longitude < 0 ? 'W' : 'E'}`, latitude, longitude };
}
