'use client';

import { useState } from 'react';
import Link from 'next/link';
import { ArrowRight } from 'lucide-react';
import WorkspaceShell from './WorkspaceShell';
import SDOChannels from './SDOChannels';
import ResourceState from './ResourceState';
import { useResource } from '../hooks/useResource';
import { Page, PageAction, PageFooter, PageHeader } from './ui/Page';
import { StatTile } from './ui/StatTile';
import { StatusBadge } from './ui/StatusBadge';
import { formatMeasurement } from '@/forecast/format';
import NowOutlook, { type EventForecast } from './NowOutlook';
import { conditionsSentence, geomagneticLevel, riskTones } from '@/forecast/spaceWeatherScale';
import type { Forecast } from '@/forecast/types';
import styles from './overview.module.css';

type Risk = 0 | 1 | 2 | 3 | 4;
type Observation = {
  title: string;
  value: number | null;
  measurements: string;
  observed_at: string | null;
  risk_level: Risk;
  image_url: string | null;
};
type Group = { title: string; items: Observation[]; risk_level: Risk };
type Summary = {
  generated_at: string;
  observations: Record<'plasma' | 'geo' | 'hmf' | 'radio', Group>;
  cme_events: { event_id: string }[];
  cme_events_available: boolean;
  sdo_images: Record<string, { asset_id: string; urls: Record<string, string> }>;
};

// Key drivers shown on the Now page, in reading order from the Sun to Earth; the rest are on Observations.
const drivers = [
  { key: 'F10.7', label: 'Solar flux F10.7' },
  { key: 'v', label: 'Solar wind speed' },
  { key: 'n', label: 'Solar wind density' },
  { key: 'Bz', label: 'Magnetic field Bz', note: 'Southward (negative) values drive storms' },
  { key: 'Kp', label: 'Kp index' },
  { key: 'Dst', label: 'Dst index', note: 'Strongly negative values mark a storm' },
] as const;
const riskLabels = ['', 'Elevated', 'High', 'Very high', 'Extreme'];
// Solar wind data older than this is shown as delayed (see Methodology › Observations).
const delayedAfterMs = 10 * 60 * 1000;
const time = new Intl.DateTimeFormat('en-GB', { hour: '2-digit', minute: '2-digit', timeZone: 'UTC', hourCycle: 'h23' });

function Sparkline({ item, label }: { item: Observation; label: string }) {
  const [failed, setFailed] = useState(false);
  if (!item.image_url || failed) return null;
  // eslint-disable-next-line @next/next/no-img-element
  return <img className={styles.sparkline} src={item.image_url}
    alt={`${label}: recent observations and forecast`} width={480} height={240} onError={() => setFailed(true)} />;
}

// Forecast releases are hourly; refresh with the summary so an open page does not go stale.
const outlookRefreshMs = 5 * 60 * 1000;

function Outlook({ observedCmes }: { observedCmes: number | null }) {
  const geomagnetic = useResource<Forecast>('/forecasts/geomagnetic-activity', outlookRefreshMs);
  const wind = useResource<Forecast>('/forecasts/solar-wind-speed', outlookRefreshMs);
  const events = useResource<EventForecast>('/forecasts/solar-wind-events', outlookRefreshMs);
  return <NowOutlook geomagnetic={geomagnetic} wind={wind} events={events}
    eventsNote={observedCmes == null ? 'ENLIL arrival predictions' : `${observedCmes} CME${observedCmes === 1 ? '' : 's'} observed in the last 7 days`} />;
}

export default function ObservationOverview() {
  const [viewerOpen, setViewerOpen] = useState(false);
  const { data, error, retry } = useResource<Summary>('/summary', viewerOpen ? undefined : 5 * 60 * 1000);
  const items = data ? Object.values(data.observations).flatMap(group => group.items) : [];
  const find = (key: string) => items.find(item => item.title === key);
  const kp = find('Kp')?.value ?? null;
  const speed = find('v');
  const level = kp == null ? null : geomagneticLevel(kp);
  const delayed = !!data && (!speed?.observed_at || Date.parse(data.generated_at) - Date.parse(speed.observed_at) > delayedAfterMs);
  return <WorkspaceShell section="Now" contentId="overview-content">
    <Page id="overview-content">
      <PageHeader title="Space weather now"
        badge={level && <StatusBadge tone={level.tone} large>{level.scale} · {level.label}</StatusBadge>}
        description={data ? conditionsSentence({ kp, speed: speed?.value ?? null, bz: find('Bz')?.value ?? null }) : undefined}
        status={data && (delayed ? 'Solar wind data delayed' : speed?.observed_at ? `Observed ${time.format(new Date(speed.observed_at))} UTC` : undefined)}
        statusWarning={delayed}
        actions={<PageAction href="/api/v1/summary" external aria-label="Summary API (JSON)">API</PageAction>} />
      {!data && <ResourceState error={error} retry={retry} label="current conditions" />}
      {data && <>
        <Outlook observedCmes={data.cme_events_available ? data.cme_events.length : null} />
        <section className={styles.section} aria-labelledby="drivers-title">
          <div className={styles.sectionHeading}>
            <h2 id="drivers-title">Current conditions</h2>
            <Link className={styles.more} href="/observations">All observations<ArrowRight size={14} aria-hidden="true" /></Link>
          </div>
          <div className={styles.drivers}>{drivers.map(driver => {
            const item = find(driver.key);
            if (!item) return null;
            // Kp severity comes from the G-scale so the tile agrees with the header badge.
            const kpLevel = driver.key === 'Kp' && item.value != null ? geomagneticLevel(item.value) : null;
            const status = kpLevel ? kpLevel.label : riskLabels[item.risk_level];
            return <StatTile key={driver.key} label={driver.label} value={formatMeasurement(item.value, item.measurements)} unit={item.measurements}
              tone={kpLevel ? kpLevel.tone : riskTones[item.risk_level]} status={status || undefined} note={'note' in driver ? driver.note : undefined}>
              <Sparkline key={item.image_url} item={item} label={driver.label} />
            </StatTile>;
          })}</div>
        </section>
      </>}
      <section className={styles.section} aria-labelledby="sun-title">
        <h2 id="sun-title">The Sun today</h2>
        <SDOChannels assets={data?.sdo_images ?? {}} onViewerOpenChange={setViewerOpen} />
      </section>
      <PageFooter />
    </Page>
  </WorkspaceShell>;
}
