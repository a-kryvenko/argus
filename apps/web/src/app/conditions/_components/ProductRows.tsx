'use client';
import type { ReactNode } from 'react';
import Link from 'next/link';
import { useSiteHref } from '@/app/demo/_components/DemoContext';
import { FORECAST_REFRESH_MS, useVariableView, type VariableSources } from '@/components/variableView';
import { productApiPath, productsBySlug, type ProductVariable } from '@/forecast/products';
import type { Forecast } from '@/forecast/types';
import { useLiveQuery } from '@/hooks/useLiveQuery';
import { useWidth } from '@/hooks/useWidth';
import TimelineChart, { type TimeMarks } from '@/timeline/TimelineChart';
import styles from './conditions.module.css';

export type RowContext = Omit<VariableSources, 'forecast'> & {
  marks: TimeMarks;
  hover: number | undefined;
  onHover: (time: number | undefined) => void;
};

export function Row({ href, title, label, children }: { href: string; title: string; label: ReactNode; children: ReactNode }) {
  const hrefFor = useSiteHref();
  return <div className={styles.row} role="group" aria-label={title}>
    <div className={styles.label}><h3><Link href={hrefFor(href)}>{title}</Link></h3>{label}</div>
    {children}
  </div>;
}

function VariableRow({ href, title, variable, marks, hover, onHover, ...sources }: RowContext & VariableSources & {
  href: string; title: string; variable: ProductVariable;
}) {
  const [plot, width] = useWidth<HTMLDivElement>();
  const { window } = sources;
  const { data, label } = useVariableView(variable, sources, hover, width);
  const height = variable.quantile ? 96 : 40 + variable.thresholds.length * 26;
  return <Row href={href} title={title} label={<>
    <p className={styles.value}>{label.value}{label.unit && <small>{label.unit}</small>}{label.status && <small className={styles.status}>{label.status}</small>}</p>
    <p className={styles.note}>{label.note}</p>
  </>}>
    <div ref={plot} style={{ minHeight: height }}>
      {window && <TimelineChart label={`${title}, measured and forecast, ${variable.unit}. The detailed page has every value.`} window={window} height={height} data={data} marks={marks} hover={hover} onHover={onHover} />}
    </div>
  </Row>;
}

/** The rows of one forecast product, which share its release. */
export default function ProductRows({ slug, rows, ...context }: RowContext & { slug: string; rows: { key: string; title: string }[] }) {
  const product = productsBySlug[slug];
  const forecast = useLiveQuery<Forecast>(productApiPath(product), undefined, FORECAST_REFRESH_MS);
  return rows.map(({ key, title }) => <VariableRow key={key} {...context} href={`/conditions/${slug}`} title={title}
    variable={product.variables.find(item => item.key === key)!} forecast={forecast} />);
}
