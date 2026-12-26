import type { ReactNode } from 'react';
import Link from 'next/link';
import { formatProbability, formatShortTime } from '@/forecast/format';
import { isOverdue, nextCmeArrival, peakChance, type CmeArrival } from '@/forecast/outlook';
import { chanceState, conditionsSentence, geomagneticLevel, stormHeadline, worstTone } from '@/forecast/spaceWeatherScale';
import type { Forecast } from '@/forecast/types';
import { StatusBadge } from './ui/StatusBadge';
import styles from './now.module.css';

/** Neither data nor a failure means the source is still loading. */
export type Source<T> = { data?: T | null; failed: boolean };
export type EventForecast = { issue_time: string; events: CmeArrival[] };

/** The page's conclusion: what the next days bring, then what is happening now. */
export default function NowHero({ now, measured, status, statusWarning, storm, events, href = path => path, children }: {
  /** Undefined until the browser's clock is known. */
  now: number | undefined;
  /** Null marks a value that is missing or too old to describe the present. */
  measured?: { kp: number | null; speed: number | null; bz: number | null };
  status?: string;
  statusWarning?: boolean;
  /** The part of the geomagnetic release that is still ahead. */
  storm: Source<Forecast>;
  events: Source<EventForecast>;
  /** Maps a site path to the current context (the replay keeps its simulated hour). */
  href?: (path: string) => string;
  /** Shown beside the conclusion. */
  children?: ReactNode;
}) {
  const level = measured?.kp == null ? null : geomagneticLevel(measured.kp);
  const peak = storm.data ? peakChance(storm.data, 'kp', 5) : null;
  // An arrival between the release and now has already happened.
  const arrival = events.data && nextCmeArrival(events.data.events, new Date(Math.max(Date.parse(events.data.issue_time), now ?? 0)).toISOString());
  const inStorm = !!level && level.scale !== 'G0';
  const conditions = measured ? conditionsSentence(measured) : 'Loading current conditions…';
  const tones = [level?.tone, peak && chanceState(peak.probability).tone].filter(tone => tone != null);
  const sentences = [
    inStorm && conditions,
    arrival && `A CME ${arrival.glancing_blow == null ? 'may reach' : arrival.glancing_blow ? 'may graze' : 'should reach'} Earth around ${formatShortTime(arrival.arrival_at!)}.`,
    peak ? `The chance of a geomagnetic storm (Kp ≥ 5) peaks at ${formatProbability(peak.probability)} on ${formatShortTime(peak.time)}.`
      : storm.data || storm.failed ? 'No current storm forecast is available.' : null,
    storm.data && peak && now !== undefined && isOverdue(storm.data, now) && `This forecast was issued ${formatShortTime(storm.data.issue_time)}; a newer one is not available yet.`,
    !inStorm && conditions,
  ].filter(Boolean);
  return <div className={styles.top} data-split={children ? true : undefined}>
    <header className={styles.hero} data-tone={tones.length ? tones.reduce(worstTone) : undefined}>
      <div className={styles.heroStatus}>
        {level && <StatusBadge tone={level.tone} large>{level.scale} · {level.label} now</StatusBadge>}
        {status && <span className={styles.observed} data-warning={statusWarning}>{status}</span>}
      </div>
      <div>
        <h1>{now === undefined ? 'Space weather now' : stormHeadline(level, peak, storm.data?.predictions.at(-1)?.valid_time, now)}</h1>
        <p>{sentences.join(' ')}</p>
      </div>
      <Link className={styles.heroLink} href={href('/conditions')}>See how it develops</Link>
    </header>
    {children}
  </div>;
}
