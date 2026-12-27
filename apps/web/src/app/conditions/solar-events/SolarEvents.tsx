'use client';
import { useMemo, useState } from 'react';
import Link from 'next/link';
import { useDemo, useSiteHref } from '@/app/demo/_components/DemoContext';
import { outcomeReadings } from '@/app/demo/_lib/replay';
import styles from '@/components/forecast.module.css';
import ResourceState from '@/components/ResourceState';
import { Page, PageFooter, PageHeader } from '@/components/ui/Page';
import TableScroll from '@/components/ui/TableScroll';
import { formatForecastTime, formatShortTime } from '@/forecast/format';
import { backgroundSpeed, cmeScenarios, type CmeSpeedPoint } from '@/forecast/layers';
import { predictedCmeArrivals, upcomingCmeArrivals } from '@/forecast/outlook';
import { productsBySlug } from '@/forecast/products';
import { useClock } from '@/hooks/useClock';
import { useObservationHistory } from '@/hooks/useObservationHistory';
import { useResource } from '@/hooks/useResource';
import { historyReadings } from '@/observations/history';
import PeriodControls from '@/timeline/PeriodControls';
import { timeWindow } from '@/timeline/timeline';
import TimelineChart, { legend, TimelineAxis, TimelineLegend, type TimelineData } from '@/timeline/TimelineChart';
import { usePointerTime } from '@/timeline/usePointerTime';
import ConditionsNav from '../_components/ConditionsNav';

type Event = { event_id: string; kind: string; status: string; source: string; arrival_at: string | null; source_url: string | null; glancing_blow?: boolean | null };
/** The replay's archive has no arrival window. */
type SpeedEvent = { event_id: string; arrival_early?: string; arrival_late?: string; peak_speed: number; peak_time: string };
type EventForecast = { issue_time: string; events: Event[]; source_status: Record<string, { state: string }>; cme_speed?: { state: string; points: CmeSpeedPoint[]; events: SpeedEvent[]; excluded_events: { event_id: string; reason: string }[] } | null };
const number = (v: number) => Math.round(v).toLocaleString('en-US');
const [speedVariable] = productsBySlug['solar-wind-speed'].variables;

export default function SolarEvents() {
  const demo = useDemo();
  const hrefFor = useSiteHref();
  const now = useClock();
  // A CME takes days to arrive, so both parts open with a week instead of the usual day.
  const [pastHours, setPastHours] = useState(168);
  const [nextHours, setNextHours] = useState(168);
  const { data, error, retry } = useResource<EventForecast>('/forecasts/solar-wind-events');
  const history = useObservationHistory(['v'], pastHours, now);
  const window = useMemo(() => now === undefined ? undefined : timeWindow(now, pastHours, nextHours), [now, pastHours, nextHours]);
  const [hover, setHover] = usePointerTime(window);
  const speed = data?.cme_speed;
  const points = speed?.points ?? [];
  const chart = useMemo<TimelineData>(() => ({
    observed: historyReadings(history.data, 'v'), range: speedVariable.range, unit: speedVariable.unit,
    quantiles: data ? backgroundSpeed(data.cme_speed?.points ?? []) : undefined,
    scenarios: data?.cme_speed?.points.length ? cmeScenarios(data.cme_speed.points) : undefined,
    outcome: demo ? outcomeReadings(demo.actuals, 'v') : undefined,
  }), [history.data, data, demo]);
  const impacts = useMemo(() => predictedCmeArrivals(data?.events ?? []), [data]);
  const marks = useMemo(() => ({ arrivals: impacts.map(e => Date.parse(e.arrival_at!)), event: demo?.eventTime }), [impacts, demo]);
  const upcoming = data ? upcomingCmeArrivals(data.events, data.issue_time) : [];
  const past = impacts.filter(e => !upcoming.includes(e)).reverse();
  const next = upcoming[0];
  const arrivalTable = (events: Event[], label: string) => <TableScroll className={styles.tableScroll} label={label}><table>
    <thead><tr><th scope="col">Event</th><th scope="col">Predicted arrival · UTC</th><th scope="col">Arrival window · UTC</th><th scope="col">Expected peak · km/s</th></tr></thead>
    <tbody>{events.map(e => {
      const impact = speed?.events.find(p => p.event_id === e.event_id);
      return <tr key={e.event_id}>
        <th scope="row">{e.source_url?.startsWith('https://') ? <a href={e.source_url} target="_blank" rel="noreferrer">{e.event_id}</a> : e.event_id}</th>
        <td>{e.arrival_at ? formatForecastTime(e.arrival_at) : <Missing />}</td>
        <td>{impact?.arrival_early && impact.arrival_late ? `${formatForecastTime(impact.arrival_early)} – ${formatForecastTime(impact.arrival_late)}` : <Missing />}</td>
        <td>{impact ? number(impact.peak_speed) : <Missing />}</td>
      </tr>;
    })}</tbody>
  </table></TableScroll>;
  return <Page>
    <PageHeader title="Solar events"
      description={!data ? 'When coronal mass ejections (CMEs) will reach Earth and how fast the solar wind will be on impact.'
        : next?.arrival_at ? `Next CME arrival expected ${formatShortTime(next.arrival_at)}${next.glancing_blow ? ', a glancing blow' : ''}. ${upcoming.length > 1 ? `${upcoming.length} arrivals are expected in total.` : ''}`.trim()
          : 'No CME arrivals are expected in the current model runs.'}
      status={data && `Issued ${formatShortTime(data.issue_time)}`} />
    <ConditionsNav current="/conditions/solar-events" />
    {!data && <ResourceState error={error} retry={retry} label="solar-event forecast" />}
    {data && <>
      <div className={styles.toolbar}>
        <PeriodControls past={{ value: pastHours, onChange: setPastHours }} next={{ value: nextHours, hours: [48, 96, 168], onChange: setNextHours }} />
      </div>
      <section className={styles.chart} aria-label="Solar wind speed at Earth">
        <div className={styles.chartHeading}><h2>Solar wind speed at Earth <small>km/s</small></h2></div>
        <div className={styles.chartLegend}>
          <TimelineLegend items={[legend.observed, ...(points.length ? [legend.background, ...legend.scenarios] : []), ...(demo ? [legend.outcome] : []), legend.arrival]} />
        </div>
        {window && <>
          <TimelineAxis window={window} hover={hover} onHover={setHover} />
          <TimelineChart label="Solar wind speed at Earth, measured and expected with CME scenarios, km/s. Exact values are in the hourly table." window={window} height={290} data={chart} marks={marks} hover={hover} onHover={setHover} />
        </>}
        {history.failed && <p className={styles.chartNote} role="alert">Measurements could not be refreshed. Retrying automatically.</p>}
      </section>
      {speed?.state === 'partial' && <p className={styles.notice}>Some arrival predictions have no supported speed estimate.</p>}
      <section className={styles.eventSection} aria-labelledby="arrivals-title">
        <h2 id="arrivals-title">Expected CME arrivals</h2>
        {upcoming.length ? arrivalTable(upcoming, 'Expected CME arrivals') : <p>No CME arrivals are expected in the current model runs.</p>}
        {past.length > 0 && <details className={styles.dataTable}><summary>Past arrival predictions <span>{past.length} events</span></summary>{arrivalTable(past, 'Past arrival predictions')}</details>}
      </section>
      {points.length > 0 && <details className={styles.dataTable}><summary>Hourly speed forecast <span>km/s · UTC</span></summary><TableScroll className={styles.tableScroll} label="Hourly speed forecast"><table><thead><tr><th scope="col">Time · UTC</th><th scope="col">Background</th><th scope="col">Expected impact</th><th scope="col">Early</th><th scope="col">Late</th><th scope="col">Scenario range</th></tr></thead><tbody>{points.map(p => <tr key={p.valid_time}><th scope="row">{formatForecastTime(p.valid_time)}</th><td>{number(p.speed_background)}</td><td>{number(p.speed_nominal)}</td><td>{number(p.speed_early)}</td><td>{number(p.speed_late)}</td><td>{number(p.scenario_lower)}–{number(p.scenario_upper)}</td></tr>)}</tbody></table></TableScroll></details>}
      <details className={styles.methodDetails}><summary>About this forecast</summary>
        <p>Arrival times come from NASA CCMC WSA–ENLIL model runs (source status: {data.source_status.WSAEnlilSimulations?.state ?? 'unavailable'}). High-speed streams from coronal holes are not included.</p>
        {demo && <p>The replay uses the predictions published by the simulated time. Notices about several CMEs at once are left out.</p>}
        <p>Speeds on impact are scenarios that assume the predicted CME reaches Earth; they are not probabilities.</p>
      </details>
    </>}
    <PageFooter><Link href={hrefFor('/conditions/solar-wind-speed')}>Solar wind speed</Link></PageFooter>
  </Page>;
}

function Missing() {
  return <span className={styles.missing}><span aria-hidden="true">—</span><span className={styles.visuallyHidden}>Unavailable</span></span>;
}
