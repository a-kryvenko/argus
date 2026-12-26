import Link from 'next/link';
import { ArrowRight } from 'lucide-react';
import { StatTile } from './ui/StatTile';
import { formatMeasurement, formatProbability, formatShortTime } from '@/forecast/format';
import { nextCmeArrival, peakChance, peakMedian } from '@/forecast/outlook';
import { chanceState } from '@/forecast/spaceWeatherScale';
import type { Forecast } from '@/forecast/types';
import { variables } from '@/lib/variables';
import type { EventForecast } from './NowHero';
import styles from './overview.module.css';

/** A release as the page holds it: no data and no error means it is still loading. */
type OutlookSource<T> = { data: T | null; error: string | null };

const pending = (source: OutlookSource<unknown>) => source.error ? 'Forecast unavailable' : 'Loading…';

/** The dashboard's look ahead: storm chance, solar wind peak and the next CME arrival, each linking to its forecast. */
export default function NowOutlook({ geomagnetic, wind, events }: {
  geomagnetic: OutlookSource<Forecast>;
  wind: OutlookSource<Forecast>;
  events: OutlookSource<EventForecast>;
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
        <Link className={styles.more} href="/conditions/geomagnetic-activity">Geomagnetic forecast<ArrowRight size={14} aria-hidden="true" /></Link>
      </StatTile>
      <StatTile label="Solar wind peak" value={windPeak ? formatMeasurement(windPeak.value, variables.v.unit) : '—'} unit={windPeak ? `${variables.v.unit} most likely` : undefined}
        tone={windPeak && windPeak.value >= 500 ? 'watch' : 'ok'}
        note={windPeak ? `${formatShortTime(windPeak.time)}${fastChance ? ` · ${formatProbability(fastChance.probability)} chance of ≥ 500 km/s` : ''}` : pending(wind)}>
        <Link className={styles.more} href="/conditions/solar-wind-speed">Solar wind forecast<ArrowRight size={14} aria-hidden="true" /></Link>
      </StatTile>
      <StatTile label="Next CME arrival" value={arrival?.arrival_at ? formatShortTime(arrival.arrival_at) : events.data ? 'None expected' : '—'}
        tone={arrival ? 'watch' : 'ok'} status={arrival?.glancing_blow == null ? undefined : arrival.glancing_blow ? 'Glancing blow' : 'Direct hit'}
        note={events.data ? 'ENLIL arrival predictions' : pending(events)}>
        <Link className={styles.more} href="/conditions/solar-events">Solar events<ArrowRight size={14} aria-hidden="true" /></Link>
      </StatTile>
    </div>
  </section>;
}
