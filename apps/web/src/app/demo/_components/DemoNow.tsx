'use client';
import { useMemo } from 'react';
import NextDays from '../../../components/NextDays';
import NowHero from '../../../components/NowHero';
import { StatTile } from '../../../components/ui/StatTile';
import { formatMeasurement, formatShortTime } from '../../../forecast/format';
import { remainingForecast } from '../../../forecast/layers';
import { geomagneticLevel } from '../../../forecast/spaceWeatherScale';
import { variables } from '../../../lib/variables';
import { HOUR } from '../../../timeline/timeline';
import type { DemoEventReport, DemoIssue } from '../_lib/replay';
import styles from '../../../components/overview.module.css';

// The same drivers as the live Now page, read from the archived hourly observations.
const drivers = [
  { key: 'f10_7', label: 'Solar flux F10.7', unit: variables.f10_7.unit },
  { key: 'v', label: variables.v.label, unit: variables.v.unit },
  { key: 'n', label: 'Solar wind density', unit: variables.n.unit },
  { key: 'bs', label: variables.bs.label, unit: variables.bs.unit, note: 'Larger southward values drive storms' },
  { key: 'kp', label: 'Kp index', unit: '' },
  { key: 'dst', label: 'Dst index', unit: variables.dst.unit, note: 'Strongly negative values mark a storm' },
] as const;
// The replay archive holds ENLIL arrival predictions only, so every event carries that source.
const enlilEvents = (report: DemoEventReport) => ({
  issue_time: report.issue_time,
  events: report.events.map(event => ({ ...event, source: 'DONKI/WSA-ENLIL' })),
});

export default function DemoNow({ now, issue, loadFailed, href, eventDescription }: {
  now: number; issue: DemoIssue | undefined; loadFailed: boolean;
  href: (path: string) => string; eventDescription: string;
}) {
  const values = issue?.observations ?? {};
  const kp = values.kp?.value ?? null;
  const observedAt = values.v?.observed_at ?? values.kp?.observed_at;
  // A missing release for this hour is unavailable, not loading: the archive has no gaps to wait for.
  const failed = !!issue || loadFailed;
  const { geomagnetic, speed } = issue?.outlook ?? {};
  const hour = Math.floor(now / HOUR) * HOUR;
  const storm = useMemo(() => ({ data: geomagnetic && remainingForecast(geomagnetic, hour), failed }), [geomagnetic, hour, failed]);
  const wind = useMemo(() => ({ data: speed && remainingForecast(speed, hour), failed }), [speed, hour, failed]);
  return <>
    <NowHero now={now} href={href} storm={storm}
      events={{ data: issue?.solar_events && enlilEvents(issue.solar_events), failed }}
      measured={issue && { kp, speed: values.v?.value ?? null, bz: values.bs ? -values.bs.value : null }}
      status={observedAt ? `Observed ${formatShortTime(observedAt)}` : 'No observations at this hour'} />
    <NextDays now={now} storm={storm} wind={wind} />
    <section className={styles.section} aria-labelledby="drivers-title">
      <h2 id="drivers-title">Current conditions</h2>
      <div className={styles.drivers}>{drivers.map(driver => {
        const reading = values[driver.key];
        const kpLevel = driver.key === 'kp' && reading ? geomagneticLevel(reading.value) : null;
        return <StatTile key={driver.key} label={driver.label} value={reading ? formatMeasurement(reading.value, driver.unit) : '—'}
          unit={reading ? driver.unit || undefined : undefined} tone={kpLevel?.tone} status={kpLevel?.label}
          note={reading ? 'note' in driver ? driver.note : undefined : 'No recent observation'} />;
      })}</div>
    </section>
    <p className={styles.eventNote}>{eventDescription} Forecasts are the releases that were available at the simulated time.</p>
  </>;
}
