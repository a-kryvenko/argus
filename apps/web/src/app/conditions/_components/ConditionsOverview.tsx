'use client';
import { useMemo, useState } from 'react';
import { ArrowUpRight } from 'lucide-react';
import { FORECAST_REFRESH_MS } from '@/components/variableView';
import { Page, PageAction, PageFooter, PageHeader } from '@/components/ui/Page';
import { useClock } from '@/hooks/useClock';
import { useLiveQuery } from '@/hooks/useLiveQuery';
import { useObservationHistory } from '@/hooks/useObservationHistory';
import { OVERVIEW_KEYS, type Summary } from '@/observations/observations';
import PeriodControls, { DEFAULT_HOURS } from '@/timeline/PeriodControls';
import { timeWindow } from '@/timeline/timeline';
import { ChanceLegend, legend, TimelineAxis, TimelineLegend } from '@/timeline/TimelineChart';
import { usePointerTime } from '@/timeline/usePointerTime';
import EventsRow, { visibleCmes, type EventRelease } from './EventsRow';
import ProductRows, { type RowContext } from './ProductRows';
import styles from './conditions.module.css';

/** Everything measured and expected on one time axis, from the Sun to Earth. */
export default function ConditionsOverview() {
  const now = useClock();
  const [pastHours, setPastHours] = useState(DEFAULT_HOURS);
  const [nextHours, setNextHours] = useState(DEFAULT_HOURS);
  const window = useMemo(() => now === undefined ? undefined : timeWindow(now, pastHours, nextHours), [now, pastHours, nextHours]);
  const [hover, setHover] = usePointerTime(window);
  const snapshot = useLiveQuery<Summary>(`/observations?observations=${OVERVIEW_KEYS.join(',')}`);
  const history = useObservationHistory(OVERVIEW_KEYS, pastHours, now);
  const events = useLiveQuery<EventRelease>('/forecasts/solar-wind-events', undefined, FORECAST_REFRESH_MS);
  const cmes = useMemo(() => events.data && window ? visibleCmes(events.data.events, window) : [], [events.data, window]);
  const marks = useMemo(() => ({ arrivals: cmes.map(event => Date.parse(event.arrival_at!)) }), [cmes]);
  const outdated = !!now && !!snapshot.receivedAt && now - snapshot.receivedAt > 120_000;
  const context: RowContext = { window, history, snapshot: { ...snapshot, now }, marks, hover, onHover: setHover };
  return <Page>
    <PageHeader title="Conditions & forecast" description="What was measured and what is expected, from the Sun to Earth. All times UTC."
      status={snapshot.archived ? 'Historical replay' : snapshot.failed ? 'Refresh delayed' : outdated ? 'Old snapshot' : 'Live · updates every 60 s'} statusWarning={snapshot.failed || outdated}
      actions={!snapshot.archived && <PageAction href="/api/v1/observations" external aria-label="Observations API (JSON)">API</PageAction>} />
    <div className={styles.toolbar}>
      <div className={styles.legends}>
        <TimelineLegend items={[legend.observed, legend.median, legend.band, legend.arrival]} />
        <ChanceLegend />
      </div>
      <PeriodControls past={{ value: pastHours, onChange: setPastHours }} next={{ value: nextHours, onChange: setNextHours }} />
    </div>
    {history.failed && <p className="state-message" role="alert">Measurements could not be refreshed. Retrying automatically.</p>}
    <div className={styles.timeline}>
      <div className={styles.axis}>
        <p className={styles.hint}>Point at a chart to read one time</p>
        {window ? <TimelineAxis window={window} hover={hover} onHover={setHover} /> : <div style={{ height: 46 }} />}
      </div>
      <section aria-labelledby="sun-title">
        <h2 id="sun-title">Sun</h2>
        <EventsRow {...context} release={events} cmes={cmes} />
        <ProductRows {...context} slug="solar-radiation" rows={[{ key: 'f10_7', title: 'Solar flux F10.7' }]} />
      </section>
      <section aria-labelledby="wind-title">
        <h2 id="wind-title">Solar wind at L1</h2>
        <ProductRows {...context} slug="solar-wind-speed" rows={[{ key: 'v', title: 'Speed' }]} />
        <ProductRows {...context} slug="solar-wind-density" rows={[{ key: 'n', title: 'Density' }]} />
        <ProductRows {...context} slug="hmf" rows={[{ key: 'bs', title: 'Magnetic field Bz' }, { key: 'bt', title: 'Total field Bt' }]} />
      </section>
      <section aria-labelledby="earth-title">
        <h2 id="earth-title">Earth</h2>
        <ProductRows {...context} slug="geomagnetic-activity" rows={[{ key: 'kp', title: 'Kp index' }]} />
        <ProductRows {...context} slug="dst" rows={[{ key: 'dst', title: 'Dst index' }]} />
      </section>
    </div>
    <PageFooter note="Each block shows the highest chance at any one hour within it. Gaps in a line are missing measurements.">
      {!snapshot.archived && <a href="/api/v1/observations/history?observations=v,n,bz,bt,kp,dst,f10_7&limit=168">Hourly history · JSON<ArrowUpRight size={12} aria-hidden="true" /></a>}
    </PageFooter>
  </Page>;
}
