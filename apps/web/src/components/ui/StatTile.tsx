import type { ReactNode } from 'react';
import type { StatusTone } from '@/forecast/spaceWeatherScale';
import styles from './stat.module.css';

/** One measured or forecast quantity: label, value with unit, optional status and supporting content. */
export function StatTile({ label, value, unit, tone = 'ok', status, note, children }: {
  label: string;
  value: string;
  unit?: string;
  tone?: StatusTone;
  /** Plain-language level, shown when the value is outside normal conditions. */
  status?: string;
  note?: ReactNode;
  children?: ReactNode;
}) {
  return <section className={styles.tile} data-tone={tone} aria-label={label}>
    <h3>{label}</h3>
    <p className={styles.reading}><span className={styles.value}>{value}</span>{unit && <span className={styles.unit}>{unit}</span>}</p>
    {status && <p className={styles.status}>{status}</p>}
    {note && <p className={styles.note}>{note}</p>}
    {children}
  </section>;
}
