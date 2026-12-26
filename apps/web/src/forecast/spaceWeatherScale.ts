export type StatusTone = 'ok' | 'watch' | 'warning' | 'severe' | 'extreme';

const riskTones: StatusTone[] = ['ok', 'watch', 'warning', 'severe', 'extreme'];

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

/** How a chance of reaching storm level (Kp 5) reads in words. Uses the whole percent shown beside it. */
export function chanceState(probability: number): { status: string; tone: StatusTone } {
  const percent = Math.round(probability * 100);
  if (percent >= 50) return { status: 'Storm likely', tone: 'warning' };
  if (percent >= 10) return { status: 'Storm possible', tone: 'watch' };
  return { status: 'Storm unlikely', tone: 'ok' };
}

export const worstTone = (a: StatusTone, b: StatusTone) => riskTones[Math.max(riskTones.indexOf(a), riskTones.indexOf(b))];

const weekday = new Intl.DateTimeFormat('en-GB', { timeZone: 'UTC', weekday: 'long' });

/** The Now page's conclusion: a storm in progress first, then what the forecast says up to its last hour `until`. */
export function stormHeadline(level: GeomagneticLevel | null, peak: { probability: number; time: string } | null, until: string | undefined, now: number): string {
  if (level && level.scale !== 'G0') return `${level.label} in progress`;
  if (!peak || !until) return level ? `${level.label} now` : 'Space weather now';
  const { status, tone } = chanceState(peak.probability);
  const time = tone === 'ok' ? until : peak.time;
  if (new Date(time).toISOString().slice(0, 10) === new Date(now).toISOString().slice(0, 10)) return `${status} today`;
  return `${status} ${tone === 'ok' ? 'through' : 'on'} ${weekday.format(new Date(time))}`;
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
