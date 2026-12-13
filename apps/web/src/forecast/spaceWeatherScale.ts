export type StatusTone = 'ok' | 'watch' | 'warning' | 'severe' | 'extreme';

// The summary API reports risk as 0 (none) to 4 (extreme).
export const riskTones: StatusTone[] = ['ok', 'watch', 'warning', 'severe', 'extreme'];

export type GeomagneticLevel = { scale: string; label: string; tone: StatusTone };

const storms: Array<Omit<GeomagneticLevel, 'scale'>> = [
  { label: 'Minor storm', tone: 'warning' },
  { label: 'Moderate storm', tone: 'warning' },
  { label: 'Strong storm', tone: 'severe' },
  { label: 'Severe storm', tone: 'severe' },
  { label: 'Extreme storm', tone: 'extreme' },
];

// NOAA G-scale: G1 at Kp 5 up to G5 at Kp 9. Kp is reported in thirds and NOAA counts
// 5- as 5, except that 9- is still G4. Kp 4 is "active" but below storm level.
export function geomagneticLevel(kp: number): GeomagneticLevel {
  const whole = kp >= 9 ? 9 : Math.min(Math.round(kp), 8);
  if (whole >= 5) return { scale: `G${whole - 4}`, ...storms[whole - 5] };
  if (whole === 4) return { scale: 'G0', label: 'Active', tone: 'watch' };
  return { scale: 'G0', label: 'Quiet', tone: 'ok' };
}

// Speeds above about 500 km/s usually come from coronal holes or CMEs and can drive storms.
function windState(speed: number) {
  if (speed >= 700) return 'very fast';
  if (speed >= 500) return 'fast';
  return 'calm';
}

export function conditionsSentence({ kp, speed, bz }: { kp: number | null; speed: number | null; bz: number | null }): string {
  const parts: string[] = [];
  if (kp != null) {
    const level = geomagneticLevel(kp);
    parts.push(level.scale === 'G0'
      ? `Geomagnetic conditions are ${level.label.toLowerCase()}.`
      : `A ${level.label.toLowerCase()} (${level.scale}) is in progress.`);
  }
  if (speed != null) {
    // A southward field (negative Bz) lets solar wind energy into the magnetosphere.
    const southward = bz != null && bz <= -5 ? ' with a southward magnetic field that can drive storms' : '';
    parts.push(`The solar wind is ${windState(speed)} at ${Math.round(speed)} km/s${southward}.`);
  }
  return parts.length ? parts.join(' ') : 'Current conditions are unavailable.';
}
