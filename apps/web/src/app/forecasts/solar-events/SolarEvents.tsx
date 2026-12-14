'use client';
import Link from 'next/link';
import WindChart from '@/components/WindChart';
import { useResource } from '@/hooks/useResource';
import { formatForecastTime, formatShortTime } from '@/forecast/format';
import { upcomingCmeArrivals } from '@/forecast/outlook';
import ResourceState from '@/components/ResourceState';
import { Page, PageFooter, PageHeader } from '@/components/ui/Page';
import styles from '@/components/forecast.module.css';
import TableScroll from '@/components/ui/TableScroll';

type SpeedPoint = { valid_time: string; speed_background: number; speed_nominal: number; speed_early: number; speed_late: number; scenario_lower: number; scenario_upper: number };
type Event = { event_id: string; kind: string; status: string; source: string; arrival_at: string | null; source_url: string | null; glancing_blow?: boolean | null };
type SpeedEvent = { event_id: string; arrival_early: string; arrival_late: string; peak_speed: number; peak_time: string };
type EventForecast = { issue_time: string; events: Event[]; source_status: Record<string, { state: string }>; cme_speed?: { state: string; points: SpeedPoint[]; events: SpeedEvent[]; excluded_events: { event_id: string; reason: string }[] } | null };
const number = (v: number) => Math.round(v).toLocaleString('en-US');

export default function SolarEvents() {
  const { data, error, retry } = useResource<EventForecast>('/forecasts/solar-wind-events');
  const speed = data?.cme_speed;
  const points = speed?.points ?? [];
  const chartData = points.map(p => ({
    time: p.valid_time, median: p.speed_background, low: null, high: null,
    cmeNominal: p.speed_nominal, cmeEarly: p.speed_early, cmeLate: p.speed_late,
    cmeRange: [p.scenario_lower, p.scenario_upper] as [number, number],
  }));
  const impacts = data?.events.filter(e => e.source === 'DONKI/WSA-ENLIL' && ['predicted_hit', 'prediction_elapsed'].includes(e.status)) ?? [];
  const upcoming = data ? upcomingCmeArrivals(data.events, data.issue_time) : [];
  const past = impacts.filter(e => !upcoming.includes(e))
    .sort((a, b) => Date.parse(b.arrival_at ?? '') - Date.parse(a.arrival_at ?? ''));
  const next = upcoming[0];
  const arrivalTable = (events: Event[], label: string) => <TableScroll className={styles.tableScroll} label={label}><table>
    <thead><tr><th scope="col">Event</th><th scope="col">Predicted arrival · UTC</th><th scope="col">Arrival window · UTC</th><th scope="col">Expected peak · km/s</th></tr></thead>
    <tbody>{events.map(e => {
      const impact = speed?.events.find(p => p.event_id === e.event_id);
      return <tr key={e.event_id}>
        <th scope="row">{e.source_url?.startsWith('https://') ? <a href={e.source_url} target="_blank" rel="noreferrer">{e.event_id}</a> : e.event_id}</th>
        <td>{e.arrival_at ? formatForecastTime(e.arrival_at) : <Missing />}</td>
        <td>{impact ? `${formatForecastTime(impact.arrival_early)} – ${formatForecastTime(impact.arrival_late)}` : <Missing />}</td>
        <td>{impact ? number(impact.peak_speed) : <Missing />}</td>
      </tr>;
    })}</tbody>
  </table></TableScroll>;
  return <Page id="forecast-content">
    <PageHeader title="Solar events"
      description={!data ? 'When coronal mass ejections (CMEs) will reach Earth and how fast the solar wind will be on impact.'
        : next?.arrival_at ? `Next CME arrival expected ${formatShortTime(next.arrival_at)}${next.glancing_blow ? ', a glancing blow' : ''}. ${upcoming.length > 1 ? `${upcoming.length} arrivals are expected in total.` : ''}`.trim()
          : 'No CME arrivals are expected in the current model runs.'}
      status={data && `Issued ${formatShortTime(data.issue_time)}`} />
    {!data && <ResourceState error={error} retry={retry} label="solar-event forecast" />}
    {data && <>
      <WindChart data={chartData} title="Solar wind speed at Earth" scenarios />
      {speed?.state === 'partial' && <p className={styles.notice}>Some arrival predictions have no supported speed estimate.</p>}
      <section className={styles.eventSection} aria-labelledby="arrivals-title">
        <h2 id="arrivals-title">Expected CME arrivals</h2>
        {upcoming.length ? arrivalTable(upcoming, 'Expected CME arrivals') : <p>No CME arrivals are expected in the current model runs.</p>}
        {past.length > 0 && <details className={styles.dataTable}><summary>Past arrival predictions <span>{past.length} events</span></summary>{arrivalTable(past, 'Past arrival predictions')}</details>}
      </section>
      {points.length > 0 && <details className={styles.dataTable}><summary>Hourly speed forecast <span>km/s · UTC</span></summary><TableScroll className={styles.tableScroll} label="Hourly speed forecast"><table><thead><tr><th scope="col">Time · UTC</th><th scope="col">Background</th><th scope="col">Expected impact</th><th scope="col">Early</th><th scope="col">Late</th><th scope="col">Scenario range</th></tr></thead><tbody>{points.map(p => <tr key={p.valid_time}><th scope="row">{formatForecastTime(p.valid_time)}</th><td>{number(p.speed_background)}</td><td>{number(p.speed_nominal)}</td><td>{number(p.speed_early)}</td><td>{number(p.speed_late)}</td><td>{number(p.scenario_lower)}–{number(p.scenario_upper)}</td></tr>)}</tbody></table></TableScroll></details>}
      <details className={styles.methodDetails}><summary>About this forecast</summary>
        <p>Arrival times come from NASA CCMC WSA–ENLIL model runs (source status: {data.source_status.WSAEnlilSimulations?.state ?? 'unavailable'}). High-speed streams from coronal holes are not included.</p>
        <p>Speeds on impact are scenarios that assume the predicted CME reaches Earth; they are not probabilities.</p>
      </details>
    </>}
    <PageFooter><Link href="/forecasts/solar-wind-speed">Solar wind speed forecast</Link></PageFooter>
  </Page>;
}

function Missing() {
  return <span className={styles.missing}><span aria-hidden="true">—</span><span className={styles.visuallyHidden}>Unavailable</span></span>;
}
