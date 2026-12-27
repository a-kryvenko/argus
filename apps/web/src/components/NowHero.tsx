import type { ReactNode } from 'react';
import Link from 'next/link';
import { useSiteHref } from '@/app/demo/_components/DemoContext';
import { formatMeasurement, formatProbability, formatShortTime } from '@/forecast/format';
import { isOverdue, nextCmeArrival, peakChance, type CmeArrival } from '@/forecast/outlook';
import { chanceState, drivesStorms, geomagneticLevel, stormHeadline, windState, worstTone } from '@/forecast/spaceWeatherScale';
import type { Forecast } from '@/forecast/types';
import styles from './now.module.css';

/** Neither data nor a failure means the source is still loading. */
export type Source<T> = { data?: T | null; failed: boolean };
export type EventForecast = { issue_time: string; events: CmeArrival[] };

/** The page's conclusion: what the next days bring, then what is happening now. */
export default function NowHero({ now, measured, status, statusWarning, storm, events, children }: {
  /** Undefined until the browser's clock is known. */
  now: number | undefined;
  /** Null marks a value that is missing or too old to describe the present. */
  measured?: { kp: number | null; speed: number | null; bz: number | null };
  status?: string;
  statusWarning?: boolean;
  /** The part of the geomagnetic release that is still ahead. */
  storm: Source<Forecast>;
  events: Source<EventForecast>;
  /** Shown beside the conclusion. */
  children?: ReactNode;
}) {
  const href = useSiteHref();
  const level = measured?.kp == null ? null : geomagneticLevel(measured.kp);
  const peak = storm.data ? peakChance(storm.data, 'kp', 5) : null;
  // An arrival between the release and now has already happened.
  const arrival = events.data && nextCmeArrival(events.data.events, new Date(Math.max(Date.parse(events.data.issue_time), now ?? 0)).toISOString());
  const tones = [level?.tone, peak && chanceState(peak.probability).tone].filter(tone => tone != null);
  const sentences = [
    arrival && `A CME ${arrival.glancing_blow == null ? 'may reach' : arrival.glancing_blow ? 'may graze' : 'should reach'} Earth around ${formatShortTime(arrival.arrival_at!)}.`,
    peak ? `The chance of a geomagnetic storm (Kp ≥ 5) peaks at ${formatProbability(peak.probability)} on ${formatShortTime(peak.time)}.`
      : storm.data || storm.failed ? 'No current storm forecast is available.' : 'Loading the storm forecast…',
    storm.data && peak && now !== undefined && isOverdue(storm.data, now) && `This forecast was issued ${formatShortTime(storm.data.issue_time)}; a newer one is not available yet.`,
  ].filter(Boolean);
  const { speed = null, bz = null } = measured ?? {};
  const conditions = [
    level && <li key="kp" data-tone={level.tone}>{level.scale} {level.label}</li>,
    speed != null && <li key="v">Solar wind {windState(speed)}, {formatMeasurement(speed, 'km/s')} km/s</li>,
    bz != null && <li key="bz">Bz {formatMeasurement(bz, 'nT')} nT{drivesStorms(bz) && ', southward, can drive storms'}</li>,
  ].filter(Boolean);
  return <div className={styles.top} data-split={children ? true : undefined}>
    <header className={styles.hero} data-tone={tones.length ? tones.reduce(worstTone) : undefined}>
      <div>
        <h1>{now === undefined ? 'Space weather now' : stormHeadline(level, peak, storm.data?.predictions.at(-1)?.valid_time, now)}</h1>
        <p>{sentences.join(' ')}</p>
        <Link className={styles.heroLink} href={href('/conditions')}>See how it develops</Link>
      </div>
      <div className={styles.current}>
        <strong>Now</strong>
        {conditions.length > 0 ? <ul aria-label="Current conditions">{conditions}</ul>
          : <span>{measured ? 'Current conditions are unavailable.' : 'Loading current conditions…'}</span>}
        {status && <span className={styles.observed} data-warning={statusWarning}>{status}</span>}
      </div>
    </header>
    {children}
  </div>;
}
