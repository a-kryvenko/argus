'use client';
import Link from 'next/link';
import { ArrowRight } from 'lucide-react';
import { PageHeader } from '@/components/ui/Page';
import { StatTile } from '@/components/ui/StatTile';
import NowOutlook, { type EventForecast } from '@/components/NowOutlook';
import { useGicOutlook } from '@/components/gic/useGicOutlook';
import { useResource } from '@/hooks/useResource';
import { DRAG_RISK, GIC_RISK } from '../navigation';
import { useSession } from '../session';
import { formatProbability, formatShortTime } from '@/forecast/format';
import type { StatusTone } from '@/forecast/spaceWeatherScale';
import type { Forecast } from '@/forecast/types';
import { spacecraftStatus, type Attention, type DensityItem } from './density-advisory';
import styles from '@/components/overview.module.css';

// One word per attention level for the tile; the drag page explains each in full.
const attention: Record<Attention, { value: string; tone: StatusTone }> = {
  not_assessed: { value: 'Not assessed', tone: 'ok' },
  within_reference: { value: 'Normal', tone: 'ok' },
  watch: { value: 'CME watch', tone: 'watch' },
  review: { value: 'Review', tone: 'warning' },
  high: { value: 'High', tone: 'severe' },
};

function gicTone(probability: number): StatusTone {
  if (probability >= .5) return 'warning';
  if (probability >= .1) return 'watch';
  return 'ok';
}

const more = (href: string, label: string) =>
  <Link className={styles.more} href={href}>{label}<ArrowRight size={14} aria-hidden="true" /></Link>;

function Spacecraft() {
  const { data, error } = useResource<DensityItem[]>('/dashboard/density-advisory');
  if (!data) return <StatTile label="Spacecraft" value="—" note={error ? 'Drag assessments could not be loaded.' : 'Loading…'}>{more('/dashboard/risk/leo', 'Drag risk')}</StatTile>;
  if (!data.length) return <StatTile label="Spacecraft" value="None yet" note="Add a spacecraft to monitor its drag risk.">{more('/dashboard/risk/leo', 'Add spacecraft')}</StatTile>;
  return data.map(item => {
    const level = attention[item.attention];
    const { warning, details } = spacecraftStatus(item);
    // A data problem (stale density, paused monitoring) needs attention even when the level itself is normal.
    const tone = level.tone === 'ok' && warning ? 'watch' : level.tone;
    return <StatTile key={item.profile.id} label={item.profile.name} value={level.value} unit="drag" tone={tone}
      note={details[0] ?? (item.latest ? `Assessed ${formatShortTime(item.latest.computed_at)}` : undefined)}>
      {more('/dashboard/risk/leo', 'Drag risk')}
    </StatTile>;
  });
}

function PowerLine() {
  const { peak, thresholdA, status } = useGicOutlook('/dashboard/risk/gic').outlook;
  return <StatTile label="Power line · western Montana reference" value={peak?.probability != null ? formatProbability(peak.probability) : '—'}
    unit={peak ? `peak chance of ≥ ${thresholdA} A` : undefined} tone={peak?.probability != null ? gicTone(peak.probability) : 'ok'}
    note={peak ? `Highest ${formatShortTime(peak.start)}` : status === 'loading' ? 'Loading…' : 'GIC outlook unavailable'}>
    {more('/dashboard/risk/gic', 'GIC risk')}
  </StatTile>;
}

/** A client's answer-first overview: each monitored asset's status, then the space weather that drives it. */
export default function ClientOverview() {
  const permissions = useSession()?.permissions ?? [];
  const drag = permissions.includes(DRAG_RISK), gic = permissions.includes(GIC_RISK);
  const geomagnetic = useResource<Forecast>('/forecasts/geomagnetic-activity');
  const wind = useResource<Forecast>('/forecasts/solar-wind-speed');
  const events = useResource<EventForecast>('/forecasts/solar-wind-events');
  return <>
    <PageHeader title="Dashboard" description={drag || gic ? 'The status of your monitored assets, then the space weather outlook that drives them.' : 'The current space weather outlook.'} />
    {(drag || gic) && <section className={styles.section} aria-labelledby="assets-title">
      <h2 id="assets-title">Your assets</h2>
      <div className={styles.outlook}>
        {drag && <Spacecraft />}
        {gic && <PowerLine />}
      </div>
    </section>}
    <NowOutlook geomagnetic={geomagnetic} wind={wind} events={events} eventsNote="ENLIL arrival predictions" />
  </>;
}
