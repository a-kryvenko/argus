import type { Coverage } from './history';
import styles from './measurement.module.css';

const stamp = (value: string) => new Date(value).toISOString().replace('T', ' ').slice(0, 16);

export default function HistoryCoverage({ coverage }: { coverage: Coverage }) {
  const { percent, missing_slots: missing, invalid_slots: unusable, usable_slots: usable, expected_slots: expected, gaps } = coverage;
  if (percent == null) return <p>No complete UTC hours in this period.</p>;
  return <div className={styles.coverage}>
    <p>{usable} of {expected} hours have usable measurements ({percent}%){missing || unusable ? `: ${missing} missing, ${unusable} unusable` : ''}.</p>
    {gaps.length > 0 && <ul>{gaps.slice(0, 50).map(gap => <li key={gap.from}>
      {stamp(gap.from)} – {stamp(gap.to)} UTC · {gap.slots} {gap.reason === 'missing' ? 'missing' : gap.reason === 'partial' ? 'missing or unusable' : 'unusable'}
    </li>)}</ul>}
    {gaps.length > 50 && <p>Showing the first 50 of {gaps.length} gaps. The history JSON contains the full list.</p>}
  </div>;
}
