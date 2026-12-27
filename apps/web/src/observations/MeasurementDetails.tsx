import { ArrowUpRight } from 'lucide-react';
import { formatForecastTime } from '@/forecast/format';
import type { Coverage } from './history';
import HistoryCoverage from './HistoryCoverage';
import { delayedAfter, measurement, type LiveSnapshot } from './observations';
import styles from './measurement.module.css';

const explanations: Record<string, string> = {
  v: 'Solar wind speed measured upstream of Earth at L1.',
  n: 'Proton number density in the solar wind at L1.',
  bz: 'Bz is the north–south magnetic field at L1 in GSM coordinates; negative values indicate a southward field.',
  bt: 'Total magnitude of the interplanetary magnetic field at L1.',
  t: 'Proton temperature in the solar wind at L1.',
  kp: 'Estimated planetary geomagnetic activity index. The history shows the value used for each hour; it may be revised.',
  ap: 'Estimated planetary activity on a linear scale, derived from Kp. Values may be revised.',
  dst: 'Provisional index of the disturbance in the equatorial magnetic field. Values may be revised.',
  f10_7: 'Solar radio flux at a wavelength of 10.7 cm, measured daily in solar flux units (sfu).',
  s10: 'Solar extreme ultraviolet index in solar flux units, published daily.',
  m10: 'Solar middle ultraviolet index in solar flux units, published daily.',
  y10: 'Solar X-ray and Lyman-alpha index in solar flux units, published daily.',
};

const rtsw = { label: 'NOAA SWPC RTSW', docs: 'https://www.spaceweather.gov/products/solar-wind' };
const kpIndex = { label: 'NOAA SWPC', docs: 'https://www.spaceweather.gov/products/planetary-k-index' };
const sources: Record<string, { label: string; docs?: string }> = {
  'swpc.rtsw_mag': rtsw,
  'swpc.rtsw_plasma': rtsw,
  'swpc.kp': kpIndex,
  'swpc.kp_1m': kpIndex,
  'swpc.dst': { label: 'WDC Kyoto via NOAA SWPC', docs: 'https://wdc.kugi.kyoto-u.ac.jp/dstdir/' },
  'usgs.dst3_1m': { label: 'USGS' },
  'swpc.f107': { label: 'NOAA SWPC', docs: 'https://www.spaceweather.gov/phenomena/f107-cm-radio-emissions' },
  'celestrak.f107': { label: 'CelesTrak', docs: 'https://celestrak.org/SpaceData/SW-Last5Years.csv' },
};

/** What was measured, by whom and how complete the visible history is. */
export default function MeasurementDetails({ observed, label, snapshot, coverage }: {
  observed: string; label: string; snapshot: LiveSnapshot; coverage?: Coverage;
}) {
  const { point, measuredAt, status } = measurement(observed, snapshot);
  const source = point?.source_product ? sources[point.source_product] ?? { label: point.source_product } : undefined;
  const delay = delayedAfter(observed, snapshot.archived);
  return <details className={styles.details}>
    <summary>About the measurements <span>{label}</span></summary>
    <div className={styles.body}>
      <p>{explanations[observed]}</p>
      <dl>
        {source && <div><dt>Source</dt><dd>{source.docs ? <a href={source.docs}>{source.label}<ArrowUpRight size={12} aria-hidden="true" /></a> : source.label}</dd></div>}
        <div><dt>{point?.interval_start ? 'Interval start' : 'Observed'}</dt><dd>{measuredAt ? formatForecastTime(measuredAt) : '—'}</dd></div>
        <div><dt>Status</dt><dd>{status}</dd></div>
        <div><dt>Delayed after</dt><dd>{delay < 3600 ? `${delay / 60} min` : `${delay / 3600} h`}</dd></div>
      </dl>
      {coverage && <HistoryCoverage coverage={coverage} />}
      {!snapshot.archived && <a href={`/api/v1/observations/history?observations=${observed}&limit=168`}>Measurement data · JSON<ArrowUpRight size={12} aria-hidden="true" /></a>}
    </div>
  </details>;
}
