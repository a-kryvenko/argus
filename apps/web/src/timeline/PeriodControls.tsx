import styles from './timeline.module.css';

export const PAST_HOURS = [24, 72, 168, 720];
export const NEXT_HOURS = [24, 48, 96];
/** Charts open with equally long measured and forecast parts. */
export const DEFAULT_HOURS = 24;

const short = (hours: number) => hours > 96 || hours === 72 ? `${hours / 24} d` : `${hours} h`;
const full = (hours: number) => hours % 24 === 0 && hours > 96 || hours === 72 ? `${hours / 24} days` : `${hours} hours`;

function Period({ title, name, hours, value, onChange }: {
  title: string; name: string; hours: number[]; value: number; onChange: (hours: number) => void;
}) {
  return <div className={styles.period}><span aria-hidden="true">{title}</span>
    <div role="group" aria-label={name}>{hours.map(item =>
      <button key={item} type="button" aria-pressed={item === value} aria-label={`${title} ${full(item)}`} onClick={() => onChange(item)}>{short(item)}</button>)}</div>
  </div>;
}

/** How far a timeline reaches into the past and the future. */
export default function PeriodControls({ past, next }: {
  past: { value: number; onChange: (hours: number) => void };
  next: { value: number; hours?: number[]; onChange: (hours: number) => void };
}) {
  return <div className={styles.periods}>
    <Period title="Past" name="Measured period" hours={PAST_HOURS} {...past} />
    <Period title="Next" name="Forecast period" {...next} hours={next.hours ?? NEXT_HOURS} />
  </div>;
}
