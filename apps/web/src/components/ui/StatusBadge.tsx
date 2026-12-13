import type { ReactNode } from 'react';
import type { StatusTone } from '@/forecast/spaceWeatherScale';
import styles from './stat.module.css';

// Color alone does not carry meaning: the label always states the level.
export function StatusBadge({ tone, children, large = false }: { tone: StatusTone; children: ReactNode; large?: boolean }) {
  return <span className={styles.badge} data-tone={tone} data-large={large}>{children}</span>;
}
