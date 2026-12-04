import styles from './page.module.css';

export type Coverage = {
  expected_slots: number; usable_slots: number; missing_slots: number; invalid_slots: number;
  percent: number | null; resolution_seconds: number;
  gaps: { from: string; to: string; reason: 'missing' | 'invalid' | 'partial'; slots: number }[];
};
const stamp = (value: string) => new Date(value).toISOString().replace('T', ' ').slice(0, 16);
export default function HistoryCoverage({ coverage, label }: { coverage?: Coverage; label: string }) {
  if (!coverage) return null;
  return <details className={styles.coverage}>
    <summary><span>{label} <span className={styles.mono}>{coverage.percent == null ? '—' : `${coverage.percent}%`}</span> coverage</span>
      <span className={coverage.invalid_slots || coverage.missing_slots ? styles.warning : styles.muted}>
        {coverage.missing_slots || coverage.invalid_slots ? `${coverage.missing_slots} missing · ${coverage.invalid_slots} unusable`
          : coverage.percent == null ? 'No evaluated hours' : 'Complete'}
      </span>
    </summary>
    <div className={styles.coverageDetails}>
      <p>{coverage.percent == null ? 'No expected UTC hours in this period.' : `${coverage.usable_slots} of ${coverage.expected_slots} hours with usable observations.`}</p>
      {coverage.gaps.length > 0 && <>
        <ul>{coverage.gaps.slice(0, 50).map(gap => <li key={gap.from}>{stamp(gap.from)} – {stamp(gap.to)} UTC · {gap.slots} {gap.reason === 'missing' ? 'missing' : gap.reason === 'partial' ? 'missing or unusable' : 'unusable'}</li>)}</ul>
        {coverage.gaps.length > 50 && <p>Showing the first 50 of {coverage.gaps.length} gaps. The history JSON contains the full list.</p>}
      </>}
    </div>
  </details>;
}
