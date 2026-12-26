'use client';
import { useMemo } from 'react';
import styles from '../../../components/forecast.module.css';
import TableScroll from '@/components/ui/TableScroll';
import { productsBySlug } from '@/forecast/products';
import { backgroundSpeed, cmeScenarios } from '@/forecast/layers';
import { HOUR, timeWindow } from '@/timeline/timeline';
import TimelineChart, { legend, TimelineAxis, TimelineLegend, type TimelineData } from '@/timeline/TimelineChart';
import { usePointerTime } from '@/timeline/usePointerTime';
import { formatForecastTime } from '../../../forecast/format';
import { outcomeReadings, type DemoEventReport, type DemoObservation } from '../_lib/replay';
import { useDemo } from './DemoContext';

const [speedVariable] = productsBySlug['solar-wind-speed'].variables;
const noObservations: DemoObservation[] = [];

export default function DemoCME({ report, actuals = noObservations }: { report: DemoEventReport | null; actuals?: DemoObservation[] }) {
  if (!report) return <p role="status">No historical ENLIL release is available for this hour.</p>;
  const impacts = report.events.filter(event => event.arrival_at && ['predicted_hit', 'prediction_elapsed'].includes(event.status));
  const speed = report.cme_speed;
  return <section aria-label="Historical CME arrival context">
    <h2>ENLIL CME arrivals · Earth</h2>
    <p>Issued {formatForecastTime(report.issue_time)} · 168 h arrival context. Availability follows archived NASA/DONKI notification publication; Argus receipt times are unknown.</p>
    {impacts.length ? <TableScroll className={styles.tableScroll} label="Published CME arrival predictions"><table><thead><tr><th>CME</th><th>Published UTC</th><th>ENLIL arrival UTC</th><th>Status</th></tr></thead><tbody>{impacts.map(event => <tr key={event.event_id}><td>{event.event_id}</td><td>{formatForecastTime(event.available_at)}</td><td>{formatForecastTime(event.arrival_at!)}</td><td>{event.status === 'prediction_elapsed' ? 'Predicted time elapsed' : 'Predicted impact'}</td></tr>)}</tbody></table></TableScroll> : <p>No published impact prediction in the supported single-CME archive at this hour. This does not establish absence of incoming CMEs.</p>}
    <p>Single-CME notifications only; ambiguous multi-CME notices are excluded. Arrival spreads and speed scenarios are uncalibrated.</p>
    {!!speed?.events.length && speed.points.length > 0 && <SpeedScenarios speed={speed} actuals={actuals} />}
    {speed?.state === 'unavailable' && <p>CME speed scenarios are unavailable for this issue.</p>}
    {speed?.state === 'partial' && <p>Some published arrivals have no supported speed estimate.</p>}
  </section>;
}

function SpeedScenarios({ speed, actuals }: { speed: NonNullable<DemoEventReport['cme_speed']>; actuals: DemoObservation[] }) {
  const demo = useDemo();
  const now = demo?.now ?? Date.parse(speed.points[0].valid_time);
  const window = useMemo(() => {
    const hours = (Date.parse(speed.points.at(-1)!.valid_time) - Math.floor(now / HOUR) * HOUR) / HOUR;
    return timeWindow(now, 0, Math.max(24, Math.ceil(hours)));
  }, [now, speed]);
  const [hover, setHover] = usePointerTime(window);
  const data = useMemo<TimelineData>(() => ({
    range: speedVariable.range, unit: speedVariable.unit, quantiles: backgroundSpeed(speed.points), scenarios: cmeScenarios(speed.points), outcome: outcomeReadings(actuals, 'v'),
  }), [speed, actuals]);
  const marks = useMemo(() => ({ arrivals: speed.events.map(event => Date.parse(event.arrival_at)), event: demo?.eventTime }), [speed, demo?.eventTime]);
  return <section className={styles.chart} aria-label="CME speed scenarios">
    <div className={styles.chartHeading}><h2>CME speed scenarios <small>km/s</small></h2></div>
    <div className={styles.chartLegend}><TimelineLegend items={[legend.background, ...legend.scenarios, legend.outcome, legend.arrival]} /></div>
    <TimelineAxis window={window} hover={hover} onHover={setHover} />
    <TimelineChart label="CME speed scenarios and the actual outcome, km/s" window={window} height={290} data={data} marks={marks} hover={hover} onHover={setHover} />
  </section>;
}
