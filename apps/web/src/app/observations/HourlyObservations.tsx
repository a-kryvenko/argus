'use client';

import type { ObservationPoint } from '@/app/observations/types';
import { useLiveQuery } from './useLiveQuery';
import styles from './page.module.css';
import TableScroll from '@/components/ui/TableScroll';
import { variables } from '@/lib/variables';

const metrics: { key: keyof Omit<ObservationPoint, 'issue_time'>; label: string; unit: string }[] = [
  { key: 'ap', label: 'Ap index', unit: '' },
  { key: 'f10_7', label: 'F10.7 solar flux', unit: variables.f10_7.unit },
  { key: 's10', label: 'S10 estimate', unit: variables.s10.unit },
  { key: 'm10', label: 'M10 estimate', unit: variables.m10.unit },
  { key: 'y10', label: 'Y10 estimate', unit: variables.y10.unit },
];

function timestamp(value: string) {
  return new Date(value).toISOString().replace('T', ' ').slice(0, 16);
}

function number(value: number | null | undefined) {
  return typeof value === 'number' && Number.isFinite(value) ? value.toLocaleString('en-US', { maximumFractionDigits: 1 }) : '—';
}

export default function HourlyObservations() {
  const { data, loading, failed: error, receivedAt } = useLiveQuery<{ points: ObservationPoint[] }>('/observations/history?observations=ap,f10_7,s10,m10,y10&limit=24');
  const points = data?.points ?? [];
  const checkedAt = receivedAt ? new Date(receivedAt).toISOString() : undefined;

  const latest = points.at(-1);
  const delayed = latest && checkedAt && new Date(checkedAt).getTime() - new Date(latest.issue_time).getTime() > 3 * 3_600_000;

  return (
    <section>
      <h2>Hourly indices</h2>
      <p className={styles.description}>Latest available hourly observations. Checks for updates every minute. All times are UTC.</p>
      <p className={styles.description}>Each row shows the stored normalized values for that hour. A dash marks an unavailable value.</p>
      <nav className="api-links" aria-label="Observations API">
        <a href="/api/v1/observations">Latest observation API (JSON)</a>
        <a href="/api/v1/observations/history?observations=ap,f10_7,s10,m10,y10&limit=24">Observation history API (JSON)</a>
      </nav>
      {loading && <p className="state-message" role="status">Loading observations…</p>}
      {error && <p className="state-message" role="alert">Unable to refresh observations. {latest ? 'Showing the last loaded data. ' : ''}Retrying automatically in one minute.</p>}
      {!loading && !error && !latest && <p className="state-message">No observations are available yet.</p>}
      {latest && <>
        <div className={styles.status}>
          <p>Observed: <time dateTime={latest.issue_time}>{timestamp(latest.issue_time)} UTC</time></p>
          {checkedAt && <p>Last checked: {timestamp(checkedAt)} UTC</p>}
          {delayed && <p className={styles.warning}>Latest observation is more than 3 hours old.</p>}
        </div>
        <div className={styles.grid}>
          {metrics.map(metric => <section className={styles.card} key={metric.key}>
            <h2>{metric.label}</h2>
            <p className={styles.value}>{number(latest[metric.key])} <span>{metric.unit}</span></p>
          </section>)}
        </div>
        <h2 className={styles.historyHeading}>Observation history</h2>
        <TableScroll className={styles.tableWrapper} label="Observation history, scroll horizontally to see all measurements">
          <table className={styles.table}>
            <caption>Last {points.length} hourly records, newest first</caption>
            <thead><tr><th scope="col">Observed (UTC)</th>{metrics.map(metric => <th scope="col" key={metric.key}>{metric.label}{metric.unit && <small>{metric.unit}</small>}</th>)}</tr></thead>
            <tbody>{[...points].reverse().map(point => <tr key={point.issue_time}>
              <th scope="row"><time dateTime={point.issue_time}>{timestamp(point.issue_time)}</time></th>
              {metrics.map(metric => <td key={metric.key}>{number(point[metric.key])}</td>)}
            </tr>)}</tbody>
          </table>
        </TableScroll>
      </>}
    </section>
  );
}
