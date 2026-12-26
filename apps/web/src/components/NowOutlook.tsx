import Link from 'next/link';
import { ArrowRight } from 'lucide-react';
import { StatTile } from './ui/StatTile';
import { formatMeasurement, formatProbability, formatShortTime } from '@/forecast/format';
import { nextCmeArrival, peakChance, peakMedian, type CmeArrival } from '@/forecast/outlook';
import type { StatusTone } from '@/forecast/spaceWeatherScale';
import type { Forecast } from '@/forecast/types';
import { variables } from '@/lib/variables';
import styles from './overview.module.css';

/** A release as the page holds it: no data and no error means it is still loading. */
export type OutlookSource<T> = { data: T | null; error: string | null };
export type EventForecast = { issue_time: string; events: CmeArrival[] };

function chanceState(probability: number): { status: string; tone: StatusTone } {
  if (probability >= .5) return { status: 'Storm likely', tone: 'warning' };
  if (probability >= .1) return { status: 'Storm possible', tone: 'watch' };
  return { status: 'Storm unlikely', tone: 'ok' };
}

const pending = (source: OutlookSource<unknown>) => source.error ? 'Forecast unavailable' : 'Loading…';

/** The Now page's look ahead: storm chance, solar wind peak and the next CME arrival, each linking to its forecast. */
export default function NowOutlook({ geomagnetic, wind, events, eventsNote, href = path => path }: {
  geomagnetic: OutlookSource<Forecast>;
  wind: OutlookSource<Forecast>;
  events: OutlookSource<EventForecast>;
  /** Context under the CME arrival, e.g. how many CMEs were observed recently. */
  eventsNote: string;
  /** Maps a site path to the current context (the replay keeps its simulated hour). */
  href?: (path: string) => string;
}) {
  const storm = geomagnetic.data && peakChance(geomagnetic.data, 'kp', 5);
  const windPeak = wind.data && peakMedian(wind.data, 'v');
  const fastChance = wind.data && peakChance(wind.data, 'v', 500);
  const arrival = events.data && nextCmeArrival(events.data.events, events.data.issue_time);
  return <section className={styles.section} aria-labelledby="outlook-title">
    <h2 id="outlook-title">Outlook</h2>
    <div className={styles.outlook}>
      <StatTile label="Geomagnetic storm (Kp ≥ 5)" value={storm ? formatProbability(storm.probability) : '—'} unit={storm ? 'peak chance' : undefined}
        {...(storm ? chanceState(storm.probability) : {})}
        note={storm ? `Highest ${formatShortTime(storm.time)} · next ${geomagnetic.data!.horizon_hours} h` : pending(geomagnetic)}>
        <Link className={styles.more} href={href('/conditions/geomagnetic-activity')}>Geomagnetic forecast<ArrowRight size={14} aria-hidden="true" /></Link>
      </StatTile>
      <StatTile label="Solar wind peak" value={windPeak ? formatMeasurement(windPeak.value, variables.v.unit) : '—'} unit={windPeak ? `${variables.v.unit} most likely` : undefined}
        tone={windPeak && windPeak.value >= 500 ? 'watch' : 'ok'}
        note={windPeak ? `${formatShortTime(windPeak.time)}${fastChance ? ` · ${formatProbability(fastChance.probability)} chance of ≥ 500 km/s` : ''}` : pending(wind)}>
        <Link className={styles.more} href={href('/conditions/solar-wind-speed')}>Solar wind forecast<ArrowRight size={14} aria-hidden="true" /></Link>
      </StatTile>
      <StatTile label="Next CME arrival" value={arrival?.arrival_at ? formatShortTime(arrival.arrival_at) : events.data ? 'None expected' : '—'}
        tone={arrival ? 'watch' : 'ok'} status={arrival?.glancing_blow == null ? undefined : arrival.glancing_blow ? 'Glancing blow' : 'Direct hit'}
        note={events.data ? eventsNote : pending(events)}>
        <Link className={styles.more} href={href('/conditions/solar-events')}>Solar events<ArrowRight size={14} aria-hidden="true" /></Link>
      </StatTile>
    </div>
  </section>;
}
