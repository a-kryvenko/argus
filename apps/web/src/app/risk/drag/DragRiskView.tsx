'use client';

import Link from 'next/link';
import { useEffect, useState } from 'react';
import { CartesianGrid, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import forecastStyles from '@/components/forecast.module.css';
import { formatForecastTime } from '@/forecast/format';
import { ApiError, apiRequest } from '@/lib/http';
import styles from './drag-risk.module.css';

const referenceSatellite = {
  altitude_km: 450,
  inclination_deg: 51.6,
  mass_kg: 100,
  effective_area_m2: 0.5,
  drag_coefficient: 2.2,
  horizon_hours: 24,
  thresholds: { elevated_altitude_loss_m: 100, high_altitude_loss_m: 250 },
};
const { elevated_altitude_loss_m: elevated, high_altitude_loss_m: high } = referenceSatellite.thresholds;
const riskNames = { low: 'Low', elevated: 'Elevated', high: 'High', not_assessed: 'Not assessed' };
const number = new Intl.NumberFormat('en-GB', { maximumSignificantDigits: 3 });
const chartTick = { fill: '#a1b3c4', fontSize: 11, fontFamily: 'var(--font-mono)' };

type DragPoint = {
  valid_time: string;
  lead_hours: number;
  mean_density_kg_m3: number;
  delta_v_loss_m_s: number;
  estimated_altitude_loss_m: number;
};

type DragAssessment = {
  start_time: string;
  end_time: string;
  source: { geomagnetic_observed_at?: string | null; dtc_observed_at?: string | null };
  mean_density_kg_m3: number;
  delta_v_loss_m_s: number;
  estimated_altitude_loss_m: number;
  drag_risk: keyof typeof riskNames;
  predictions: DragPoint[];
  meta?: { source: { model: 'JB2008' | 'DTM2020' } } | null;
};

type Result = { attempt: number; assessment?: DragAssessment; error?: string };

function useAssessment() {
  const [attempt, setAttempt] = useState(0);
  const [result, setResult] = useState<Result>();
  useEffect(() => {
    const controller = new AbortController();
    let disposed = false;
    const timeout = setTimeout(() => controller.abort(), 95_000);
    apiRequest<DragAssessment>('/risks/leo-drag', {
      method: 'POST', cache: 'no-store', signal: controller.signal,
      headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(referenceSatellite),
    }).then(assessment => {
      if (!disposed) setResult({ attempt, assessment });
    }).catch((error: unknown) => {
      if (disposed) return;
      const message = error instanceof ApiError && error.status === 422
        ? 'The reference orbit is outside the range of the current density release or drag model.'
        : 'The latest drag assessment is unavailable.';
      setResult(previous => ({ attempt, assessment: previous?.assessment, error: message }));
    }).finally(() => clearTimeout(timeout));
    return () => {
      disposed = true;
      clearTimeout(timeout);
      controller.abort();
    };
  }, [attempt]);
  return {
    assessment: result?.assessment,
    loading: result?.attempt !== attempt,
    error: result?.attempt === attempt ? result.error : undefined,
    refresh: () => setAttempt(value => value + 1),
  };
}

function Timestamp({ value }: { value: string }) {
  return <time dateTime={value}>{formatForecastTime(value)}</time>;
}

function AssessmentChart({ predictions }: { predictions: DragPoint[] }) {
  return <section className={forecastStyles.chart} aria-label="Estimated cumulative altitude loss">
    <div className={`${forecastStyles.chartHeading} ${styles.chartHeading}`}>
      <h2>Estimated cumulative altitude loss <small>m</small></h2>
    </div>
    <div className={forecastStyles.chartLegend}>
      <span><i className={forecastStyles.lineSwatch} />Model estimate</span>
      <span><i className={styles.elevated} />{elevated} m elevated</span>
      <span><i className={styles.high} />{high} m high</span>
      <span>Hours from issue</span>
    </div>
    <div className={forecastStyles.quantilePlot}>
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={predictions} margin={{ top: 10, right: 26, bottom: 5, left: 5 }}>
          <CartesianGrid vertical={false} stroke="var(--border-subtle)" />
          <XAxis dataKey="lead_hours" type="number" domain={[0, referenceSatellite.horizon_hours]}
            ticks={[0, 6, 12, 18, 24]} tickFormatter={hours => `+${hours} h`}
            tick={chartTick} tickLine={false} axisLine={false} />
          <YAxis width={44} domain={[0, 'auto']} tick={chartTick} tickLine={false} axisLine={false} />
          <Tooltip isAnimationActive={false} content={({ active, payload }) => {
            const point = payload?.[0]?.payload as DragPoint | undefined;
            return active && point ? <div className={forecastStyles.tooltip}>
              <strong><Timestamp value={point.valid_time} /></strong>
              <p>Altitude loss <b>{number.format(point.estimated_altitude_loss_m)} m</b></p>
              <p>Drag impulse per unit mass <b>{number.format(point.delta_v_loss_m_s)} m/s</b></p>
            </div> : null;
          }} />
          <ReferenceLine y={elevated} ifOverflow="extendDomain" stroke="#e5b96c" strokeDasharray="5 4" />
          <ReferenceLine y={high} ifOverflow="extendDomain" stroke="#f18b85" strokeDasharray="5 4" />
          <Line dataKey="estimated_altitude_loss_m" name="Estimated altitude loss" type="linear" stroke="#79b9e6"
            strokeWidth={2} dot={false} isAnimationActive={false} />
        </LineChart>
      </ResponsiveContainer>
    </div>
  </section>;
}

function HourlyTable({ predictions }: { predictions: DragPoint[] }) {
  return <details className={forecastStyles.dataTable}>
    <summary>Hourly estimates</summary>
    <div className={forecastStyles.tableScroll}>
      <table>
        <thead><tr><th scope="col">Valid time</th><th scope="col">Lead</th><th scope="col">Altitude loss (m)</th><th scope="col">Drag impulse (m/s)</th><th scope="col">Mean density (kg/m³)</th></tr></thead>
        <tbody>{predictions.map(point => <tr key={point.valid_time}>
          <td><Timestamp value={point.valid_time} /></td><td>+{point.lead_hours} h</td>
          <td>{number.format(point.estimated_altitude_loss_m)}</td><td>{number.format(point.delta_v_loss_m_s)}</td>
          <td>{point.mean_density_kg_m3.toExponential(2)}</td>
        </tr>)}</tbody>
      </table>
    </div>
  </details>;
}

function ReferenceSatellite({ assessment }: { assessment?: DragAssessment }) {
  const geomagneticTime = assessment?.source.geomagnetic_observed_at ?? assessment?.source.dtc_observed_at;
  return <aside className={styles.satellite} aria-label="Reference satellite">
    <h2>Reference satellite</h2>
    <p>Illustrative spacecraft in a fixed circular orbit.</p>
    <dl className={styles.facts}>
      <div><dt>Altitude</dt><dd>{referenceSatellite.altitude_km} km</dd></div>
      <div><dt>Inclination</dt><dd>{referenceSatellite.inclination_deg}°</dd></div>
      <div><dt>Mass</dt><dd>{referenceSatellite.mass_kg} kg</dd></div>
      <div><dt>Effective area</dt><dd>{referenceSatellite.effective_area_m2} m²</dd></div>
      <div><dt>Drag coefficient</dt><dd>{referenceSatellite.drag_coefficient}</dd></div>
      {assessment?.meta && <div><dt>Density model</dt><dd>{assessment.meta.source.model}</dd></div>}
      {geomagneticTime && <div><dt>Geomagnetic input</dt><dd><Timestamp value={geomagneticTime} /></dd></div>}
    </dl>
    <details className={styles.method}>
      <summary>Assessment method</summary>
      <p>The model averages density over longitude and orbital phase. It holds observed solar and geomagnetic drivers fixed at issue time.</p>
      <p>Loss estimates use constant altitude, area and drag coefficient for 24 hours. The example thresholds classify cumulative loss and carry no calibrated probability.</p>
    </details>
  </aside>;
}

export default function DragRiskView() {
  const { assessment, loading, error, refresh } = useAssessment();
  return <>
    <div className={forecastStyles.pageHeading}>
      <div><h1>Orbital drag risk</h1><p>24-hour atmospheric drag assessment for a reference satellite in low Earth orbit.</p></div>
      <button className={styles.refresh} type="button" disabled={loading} onClick={refresh}>
        {loading ? 'Calculating…' : 'Refresh assessment'}
      </button>
    </div>
    {loading && <p className={styles.pending} role="status">{assessment ? 'Refreshing the assessment…' : 'Calculating drag from the latest density release…'}</p>}
    {error && <p className={forecastStyles.notice} role="alert">{error}{assessment && ' Showing the previous assessment.'}</p>}
    {assessment && <section aria-label="Drag assessment" className={forecastStyles.summary}>
      <dl className={`${forecastStyles.summaryGrid} ${styles.summary}`}>
        <div className={styles.metric}><dt>24-hour screening</dt>
          <dd className={styles.risk} data-level={assessment.drag_risk}>{riskNames[assessment.drag_risk]}</dd>
          <dd className={styles.metricNote}>Elevated at {elevated} m · high at {high} m</dd>
        </div>
        <div className={styles.metric}><dt>Estimated altitude loss</dt><dd>{number.format(assessment.estimated_altitude_loss_m)} <small>m</small></dd></div>
        <div className={styles.metric}><dt>Drag impulse per unit mass</dt><dd>{number.format(assessment.delta_v_loss_m_s)} <small>m/s</small></dd></div>
        <div className={styles.metric}><dt>Mean modelled density</dt><dd>{assessment.mean_density_kg_m3.toExponential(2)} <small>kg/m³</small></dd></div>
      </dl>
      <div className={forecastStyles.summaryCaption}>
        <span>Density release <Timestamp value={assessment.start_time} /></span>
        <span>Assessment ends <Timestamp value={assessment.end_time} /></span>
      </div>
    </section>}
    <div className={styles.columns} data-has-assessment={!!assessment}>
      {assessment && <div className={forecastStyles.plots}>
        <AssessmentChart predictions={assessment.predictions} />
        <HourlyTable predictions={assessment.predictions} />
      </div>}
      <ReferenceSatellite assessment={assessment} />
    </div>
    <div className={forecastStyles.pageFooter}>
      <Link href="/dashboard/risk/leo">Assess your spacecraft in the dashboard</Link>
      <a href="/api/v1/docs">API documentation</a>
    </div>
  </>;
}
