'use client';
import Link from 'next/link';
import { useSiteHref } from '@/app/demo/_components/DemoContext';
import type { ProductVariable } from '@/forecast/products';
import { formatShortTime } from '@/forecast/format';
import { useWidth } from '@/hooks/useWidth';
import TimelineChart, { type TimeMarks } from '@/timeline/TimelineChart';
import { usePointerTime } from '@/timeline/usePointerTime';
import { useVariableView, type VariableSources } from './variableView';
import styles from './now.module.css';

const HEIGHT = 110;

/** One quantity in brief: its latest value, the forecast extreme and a small chart. */
export default function ConditionCard({ href, title, variable, marks, ...sources }: VariableSources & {
  href: string; title: string; variable: ProductVariable; marks: TimeMarks;
}) {
  const hrefFor = useSiteHref();
  const [plot, width] = useWidth<HTMLDivElement>();
  const { window } = sources;
  const [hover, setHover] = usePointerTime(window);
  const { data, label } = useVariableView(variable, sources, hover, width);
  return <section className={styles.card} aria-label={title}>
    <h3><Link href={hrefFor(href)}>{title}</Link></h3>
    <p className={styles.number}>{label.value}{label.unit && <small>{label.unit}</small>}{label.status && <small className={styles.delayed}>{label.status}</small>}</p>
    <p className={styles.note}>{hover === undefined ? label.note : `${formatShortTime(new Date(hover).toISOString())} · ${label.note}`}</p>
    <div ref={plot} style={{ minHeight: HEIGHT }}>
      {window && <TimelineChart label={`${title}, measured and forecast, ${variable.unit}. The detailed page has every value.`} window={window} height={HEIGHT} data={data} marks={marks} hover={hover} onHover={setHover} />}
    </div>
  </section>;
}
