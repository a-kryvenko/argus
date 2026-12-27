'use client';
import { useMemo } from 'react';
import Link from 'next/link';
import { ArrowRight, ArrowUpRight } from 'lucide-react';
import { useDemo, useSiteHref } from '@/app/demo/_components/DemoContext';
import { remainingForecast } from '@/forecast/layers';
import { predictedCmeArrivals } from '@/forecast/outlook';
import { productApiPath, productsBySlug } from '@/forecast/products';
import type { Forecast } from '@/forecast/types';
import { useClock } from '@/hooks/useClock';
import { useLiveQuery } from '@/hooks/useLiveQuery';
import { useObservationHistory } from '@/hooks/useObservationHistory';
import { historyReadings } from '@/observations/history';
import { measurement, OVERVIEW_KEYS, type Summary } from '@/observations/observations';
import { DEFAULT_HOURS } from '@/timeline/PeriodControls';
import { timeWindow } from '@/timeline/timeline';
import { ChanceLegend, legend, TimelineLegend } from '@/timeline/TimelineChart';
import ConditionCard from './ConditionCard';
import NextDays from './NextDays';
import NowHero, { type EventForecast } from './NowHero';
import SDOChannels, { SunCard, useSunViewer } from './SDOChannels';
import { Page, PageFooter } from './ui/Page';
import { FORECAST_REFRESH_MS } from './variableView';
import styles from './now.module.css';

// In reading order from the Sun to Earth; the rest are on Conditions & forecast.
const cards = [
  { slug: 'solar-radiation', key: 'f10_7', title: 'Solar flux F10.7' },
  { slug: 'solar-wind-speed', key: 'v', title: 'Solar wind speed' },
  { slug: 'solar-wind-density', key: 'n', title: 'Solar wind density' },
  { slug: 'hmf', key: 'bs', title: 'Magnetic field Bz' },
  { slug: 'geomagnetic-activity', key: 'kp', title: 'Kp index' },
  { slug: 'dst', key: 'dst', title: 'Dst index' },
].map(card => ({ ...card, variable: productsBySlug[card.slug].variables.find(item => item.key === card.key)! }));

const useForecast = (slug: string) => useLiveQuery<Forecast>(productApiPath(productsBySlug[slug]), undefined, FORECAST_REFRESH_MS);

export default function ObservationOverview() {
  const demo = useDemo();
  const hrefFor = useSiteHref();
  const now = useClock();
  const window = useMemo(() => now === undefined ? undefined : timeWindow(now, DEFAULT_HOURS, DEFAULT_HOURS), [now]);
  const snapshot = { ...useLiveQuery<Summary>(`/observations?observations=${OVERVIEW_KEYS.join(',')}`), now };
  const history = useObservationHistory(OVERVIEW_KEYS, DEFAULT_HOURS, now);
  const events = useLiveQuery<EventForecast>('/forecasts/solar-wind-events', undefined, FORECAST_REFRESH_MS);
  const forecasts = {
    'solar-radiation': useForecast('solar-radiation'), 'solar-wind-speed': useForecast('solar-wind-speed'), 'solar-wind-density': useForecast('solar-wind-density'),
    hmf: useForecast('hmf'), 'geomagnetic-activity': useForecast('geomagnetic-activity'), dst: useForecast('dst'),
  } as Record<string, ReturnType<typeof useForecast>>;
  const sun = useSunViewer(now);

  const hour = window?.hour;
  const { data: geomagnetic, failed: stormFailed } = forecasts['geomagnetic-activity'];
  const { data: speedForecast, failed: windFailed } = forecasts['solar-wind-speed'];
  const storm = useMemo(() => ({ data: geomagnetic && hour !== undefined ? remainingForecast(geomagnetic, hour) : undefined, failed: stormFailed }), [geomagnetic, hour, stormFailed]);
  const wind = useMemo(() => ({ data: speedForecast && hour !== undefined ? remainingForecast(speedForecast, hour) : undefined, failed: windFailed }), [speedForecast, hour, windFailed]);
  const measured = useMemo(() => ({ kp: historyReadings(history.data, 'kp'), speed: historyReadings(history.data, 'v') }), [history.data]);
  const marks = useMemo(() => ({ arrivals: predictedCmeArrivals(events.data?.events ?? []).map(event => Date.parse(event.arrival_at!)) }), [events.data]);

  const speed = measurement('v', snapshot);
  const current = (key: string) => {
    const { point, usable } = measurement(key, snapshot);
    return usable ? point!.value : null;
  };
  return <Page>
    <NowHero now={now} storm={storm} events={events}
      measured={snapshot.data || snapshot.failed ? { kp: current('kp'), speed: current('v'), bz: current('bz') } : undefined}
      status={!snapshot.data ? undefined : speed.usable ? `Observed ${speed.measuredAt!.slice(11, 16)} UTC` : `Solar wind: ${speed.status.toLowerCase()}`} statusWarning={!speed.usable}>
      {/* NASA serves the latest images only, so the replay has none. */}
      {!demo && <SunCard viewer={sun} />}
    </NowHero>
    {(snapshot.failed || history.failed) && <p className="state-message" role="alert">Measurements could not be refreshed. Retrying automatically.</p>}
    {now !== undefined && <NextDays now={now} storm={storm} wind={wind} measured={measured} />}
    <section className={styles.section} aria-labelledby="conditions-title">
      <div className={styles.heading}>
        <h2 id="conditions-title">Conditions now and next</h2>
        <Link href={hrefFor('/conditions')}>Conditions &amp; forecast<ArrowRight size={14} aria-hidden="true" /></Link>
      </div>
      <div className={styles.legends}>
        <TimelineLegend items={[{ ...legend.observed, label: `Last ${DEFAULT_HOURS} hours` }, { ...legend.median, label: `Next ${DEFAULT_HOURS} hours` }, legend.band, legend.arrival]} />
        <ChanceLegend />
      </div>
      <div className={styles.cards}>{cards.map(({ slug, title, variable }) =>
        <ConditionCard key={title} href={`/conditions/${slug}`} title={title} variable={variable} window={window} history={history} snapshot={snapshot}
          forecast={forecasts[slug]} marks={marks} />)}</div>
    </section>
    {demo ? <PageFooter note={`${demo.eventDescription} All times UTC.`} /> : <>
      <SDOChannels viewer={sun} />
      {sun.dialog}
      <PageFooter><a href={`/api/v1/observations?observations=${OVERVIEW_KEYS.join(',')}`}>Latest measurements · JSON<ArrowUpRight size={13} aria-hidden="true" /></a></PageFooter>
    </>}
  </Page>;
}
