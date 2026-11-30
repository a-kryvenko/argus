'use client';

import { formatForecastTime } from '@/forecast/format';
import HistoryChart, { historyMinutes } from './HistoryChart';
import styles from './referenceLine.module.css';

export type ReferenceLineCurrent = { time: string; current_a: number };

type ReferenceLineModel = {
  station_code: string;
  location: string;
  length_km: number;
  bearing_deg: number;
  loop_resistance_ohm: number;
  ground_resistivity_ohm_m: number;
  history_minutes: number;
  status: 'fresh' | 'stale' | 'unavailable';
  observed_at: string | null;
  eastward_field_v_per_km: number | null;
  induced_voltage_v: number | null;
  current_a: number | null;
  peak_30m_current_a: number | null;
  peak_30m_at: string | null;
  series: ReferenceLineCurrent[];
  current_projection?: ReferenceLineCurrent[];
  projection_expires_at?: string | null;
};

export type ReferenceLineSnapshot = { generated_at: string; reference_line: ReferenceLineModel };

export const referenceLineMethod = 'The reference model estimates the electric field from one-minute NUR magnetic measurements and a uniform ground model. Positive field values point east. Assuming the field is uniform along the corridor, its magnitude times the line length gives the induced voltage. Dividing voltage by loop resistance gives the current magnitude. The resistivity follows an effective conductivity from a regional event study.';
export const conductivityStudyUrl = 'https://doi.org/10.1029/2006SW000229';

const modelFormat = new Intl.NumberFormat('en-GB', { maximumSignificantDigits: 3 });
const statusLabel = { fresh: 'Estimate available', stale: 'Delayed', unavailable: 'Unavailable' };

export default function GicReferenceLine({ snapshot, failed }: { snapshot?: ReferenceLineSnapshot; failed: boolean }) {
  const model = snapshot?.reference_line;
  const modelStatus = model?.status ?? 'unavailable';
  const status = failed && modelStatus === 'fresh' ? 'stale' : modelStatus;
  const estimate = status === 'fresh' ? model : undefined;
  const peak = failed ? undefined : model;
  const showHistory = snapshot && model && model.series.length > 0;
  const outputs = [
    { label: 'Estimated current magnitude', value: estimate?.current_a, unit: 'A', time: estimate?.observed_at },
    { label: '30-minute peak current', value: peak?.peak_30m_current_a, unit: 'A', time: peak?.peak_30m_at },
    { label: 'Induced voltage', value: estimate?.induced_voltage_v, unit: 'V' },
    { label: 'Eastward electric field', value: estimate?.eastward_field_v_per_km, unit: 'V/km' },
  ];

  return <section aria-labelledby="gic-reference-line" className={styles.panel}>
    <div className={styles.heading}>
      <div>
        <h2 id="gic-reference-line">Nurmijärvi reference line</h2>
        <p>{model?.location ?? 'Nurmijärvi, Finland'} · Illustrative transmission corridor</p>
      </div>
      <span className={styles.status} role="status" data-status={status}>{statusLabel[status]}</span>
    </div>
    <div className={styles.body} data-history={!!showHistory}>
      <dl className={styles.outputs}>
        {outputs.map(({ label, value, unit, time }) => <div key={label}>
          <dt>{label}</dt>
          <dd className={styles.value}>{value == null ? '—' : <>{modelFormat.format(value)} <span>{unit}</span></>}</dd>
          {time && <dd className={styles.time}><time dateTime={time}>{formatForecastTime(time)}</time></dd>}
        </div>)}
      </dl>
      {showHistory && <div className={styles.chart}>
        <h3>Modelled current · Last {historyMinutes / 60} hours · A · UTC</h3>
        <HistoryChart values={new Map(model.series.map(point => [Date.parse(point.time), point.current_a]))}
          generatedAt={snapshot.generated_at} minutes={historyMinutes} height={166} label="Modelled current" unit="A" format={modelFormat} />
      </div>}
    </div>
    {status !== 'fresh' && <p className={styles.note}>
      {status === 'stale' ? 'Waiting for a recent estimate. Any history shown is from the last available observations.' : `An estimate needs ${model ? model.history_minutes / 60 : 6} consecutive hours of usable NUR magnetometer observations.`}
    </p>}
    {model && <dl className={styles.parameters}>
      <div><dt>Reference corridor</dt><dd>{model.length_km} km east–west ({model.bearing_deg}°)</dd></div>
      <div><dt>Loop resistance</dt><dd>{model.loop_resistance_ohm} Ω</dd></div>
      <div><dt>Uniform ground resistivity</dt><dd>{modelFormat.format(model.ground_resistivity_ohm_m)} Ω·m</dd></div>
      <div><dt>Continuous input window</dt><dd>{model.history_minutes / 60} h</dd></div>
    </dl>}
  </section>;
}
