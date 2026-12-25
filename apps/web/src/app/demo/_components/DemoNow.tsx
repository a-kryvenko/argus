'use client';
import NowOutlook from '../../../components/NowOutlook';
import { PageHeader } from '../../../components/ui/Page';
import { StatTile } from '../../../components/ui/StatTile';
import { StatusBadge } from '../../../components/ui/StatusBadge';
import { formatMeasurement, formatShortTime } from '../../../forecast/format';
import { conditionsSentence, geomagneticLevel } from '../../../forecast/spaceWeatherScale';
import { variables } from '../../../lib/variables';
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
// Releases are hourly: arrivals between the issue time and the simulated now have already happened.
const enlilEvents = (report: DemoEventReport, now: number) => ({
  issue_time: new Date(Math.max(Date.parse(report.issue_time), now)).toISOString(),
  events: report.events.map(event => ({ ...event, source: 'DONKI/WSA-ENLIL' })),
});

export default function DemoNow({ now, issue, loadFailed, href, eventDescription }: {
  now: number; issue: DemoIssue | undefined; loadFailed: boolean;
  href: (path: string) => string; eventDescription: string;
}) {
  const values = issue?.observations ?? {};
  const kp = values.kp?.value ?? null;
  const level = kp == null ? null : geomagneticLevel(kp);
  const observedAt = values.v?.observed_at ?? values.kp?.observed_at;
  // A missing release for this hour is unavailable, not loading: the archive has no gaps to wait for.
  const source = <T,>(data: T | null | undefined) => ({ data: data ?? null, error: issue && !data || loadFailed ? 'unavailable' : null });
  return <>
    <PageHeader title="Space weather now"
      badge={level && <StatusBadge tone={level.tone} large>{level.scale} · {level.label}</StatusBadge>}
      description={conditionsSentence({ kp, speed: values.v?.value ?? null, bz: values.bs ? -values.bs.value : null })}
      status={observedAt ? `Observed ${formatShortTime(observedAt)}` : 'No observations at this hour'} />
    <NowOutlook href={href}
      geomagnetic={source(issue?.outlook?.geomagnetic)} wind={source(issue?.outlook?.speed)}
      events={source(issue?.solar_events && enlilEvents(issue.solar_events, now))}
      eventsNote={`ENLIL arrival predictions published before ${formatShortTime(new Date(now).toISOString())}`} />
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
