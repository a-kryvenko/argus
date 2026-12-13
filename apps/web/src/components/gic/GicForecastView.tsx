import { formatForecastTime, formatProbability } from '@/forecast/format';
import GicForecastChart, { formatForecastInterval } from './GicForecastChart';
import type { GicOutlook } from './gicOutlook';
import referenceRiskModel from '../../../../../configs/models/gic-reference-line-v1.json';
import styles from './gicForecast.module.css';

const statusText = {
  loading: 'Loading forecast…',
  available: 'Forecast available',
  partial: 'Partial forecast',
  unavailable: 'Forecast unavailable',
};
const ampFormat = new Intl.NumberFormat('en-GB', { maximumFractionDigits: 4 });

export default function GicForecastView({ outlook, showCurrent = false }: { outlook: GicOutlook; showCurrent?: boolean }) {
  const { status, rows, thresholdA, issuedAt, peak } = outlook;
  const threshold = ampFormat.format(thresholdA) + ' A';
  const showChart = status === 'available' || status === 'partial' || showCurrent;

  return (
    <section className={styles.panel} aria-labelledby="gic-forecast-title">
      <header className={styles.heading}>
        <div>
          <h2 id="gic-forecast-title">GIC risk outlook</h2>
          <p>Western Montana reference line · Experimental 24-hour forecast</p>
        </div>
        <span role="status" className={styles.status} data-status={status}>{statusText[status]}</span>
      </header>
      <p className={styles.note}>Chance that modelled induced current reaches {threshold} in each three-hour window. This is a screening threshold for the reference line.</p>
      {showChart && <>
        <dl className={styles.metrics}>
          <div>
            <dt>Screening threshold</dt>
            <dd className={styles.value}>{threshold}</dd>
          </div>
          {peak && <div>
            <dt>Highest three-hour probability</dt>
            <dd className={styles.value}>{formatProbability(peak.probability)}</dd>
            <dd className={styles.timestamp}>{formatForecastInterval(peak.start, peak.end)}</dd>
          </div>}
          {issuedAt && <div>
            <dt>Forecast issued</dt>
            <dd className={styles.timestamp}><time dateTime={issuedAt}>{formatForecastTime(issuedAt)}</time></dd>
          </div>}
        </dl>
        <GicForecastChart rows={rows} currentThreshold={showCurrent ? thresholdA : undefined} />
      </>}
      <p className={styles.note}>Combines the geomagnetic forecast with historical observations from {referenceRiskModel.provenance.magnetometer.name}.</p>
    </section>
  );
}
