'use client';
import { useDemo } from '../app/demo/_components/DemoContext';
import { comparisonRows, observationKnownAt } from '../app/demo/_lib/replay';
import { useState } from 'react';
import Link from 'next/link';
import { ArrowUpRight, ChevronDown, Clock3, Crosshair } from 'lucide-react';
import type { Forecast, ForecastPoint } from '@/forecast/types';
import { formatForecastTime, formatMeasurement, formatProbability, forecastWindow, probabilityData, quantileData, speedScenarioData } from '../forecast/format';
import { productApiPath, type ProductConfig } from '../forecast/products';
import HeatMap from './HeatMap';
import WindChart from './WindChart';
import ResourceState from './ResourceState';
import ForecastTimeSlider from './ForecastTimeSlider';
import styles from './forecast.module.css';

export type ForecastResource = { data: Forecast | null; error: string | null; retry: () => void };

function probability(point: ForecastPoint | undefined, key: string, threshold: number) {
  return point?.variables[key]?.binary.find(item => item.threshold === threshold && (!item.operator || item.operator === 'gte'))?.probability;
}

function indexByTime<T>(items: readonly T[] | undefined, timeOf: (item: T) => string) {
  const index = new Map<number, T>();
  for (const item of items ?? []) {
    // Archive and forecast timestamps can encode the same instant differently.
    const time = Date.parse(timeOf(item));
    if (Number.isFinite(time) && !index.has(time)) index.set(time, item);
  }
  return index;
}

export default function ForecastBoard({ product, resource, overview = false }: {
  product: ProductConfig; resource: ForecastResource; overview?: boolean;
}) {
  const { data: forecast, error, retry } = resource;
  const demo = useDemo();
  const hrefFor = (href: string) => demo ? demo.href(href) : href;
  const [variableKey, setVariableKey] = useState(product.variables[0].key);
  const [horizon, setHorizon] = useState<number | null>(null);
  const [selectedTime, setSelectedTime] = useState<string>();
  const [inspectorOpen, setInspectorOpen] = useState(false);
  const variable = product.variables.find(item => item.key === variableKey) ?? product.variables[0];
  const view = forecast ? forecastWindow(forecast, horizon) : null;
  const point = view?.predictions.find(item => item.valid_time === selectedTime) ?? view?.predictions[0];
  const values = point?.variables[variable.key];
  const updateTime = values?.update_issued_at ?? point?.update_issued_at;
  const hasL1Speed = variable.key === 'v' && view?.predictions.some(item => item.variables.v?.l1_point != null);
  const selectTime = (time: string) => { setSelectedTime(time); setInspectorOpen(true); };
  const primaryThreshold = variable.thresholds[0];
  const lastPoint = view?.predictions.at(-1);
  const speedScenario = variable.key === 'v' ? view?.cme_speed : null;
  const observationsByTime = indexByTime(demo?.bundle.observations, item => item.time);
  const speedPointsByTime = indexByTime(speedScenario?.points, item => item.valid_time);
  // Outcomes published after the simulated now stay hidden unless the viewer asks to see them.
  const outcomeVisible = (time: string) => !!demo && (demo.showFuture || observationKnownAt(time, variable.key) <= demo.now);
  const actualValue = (time: string) => outcomeVisible(time) ? observationsByTime.get(Date.parse(time))?.values[variable.key] : null;
  const cmePoint = point && speedScenario?.events.length && speedScenario.state !== 'unavailable'
    ? speedPointsByTime.get(Date.parse(point.valid_time)) : undefined;
  const actual = point ? actualValue(point.valid_time) : null;
  return <section aria-label={`${product.title} forecast workspace`}>
    <div className={styles.boardHeading}>
      <div><h2>{overview ? product.title : 'Forecast timeline'}</h2><p>{product.description}</p></div>

    </div>
    <div className={styles.toolbar}>
      <div className={styles.variableTabs} role="group" aria-label="Forecast variable">
        {product.variables.map(item => <button key={item.key} aria-pressed={variable.key === item.key} onClick={() => { setVariableKey(item.key); setInspectorOpen(true); }}>
          <span>{item.key.toUpperCase()}</span>{item.label}
        </button>)}
      </div>
      <div className={styles.horizonControl}><span>LEAD HORIZON</span><div className={styles.periods} role="group" aria-label="Forecast horizon">
        {[24, 48].map(hours => <button key={hours} aria-label={`First ${hours} hours`} aria-pressed={horizon === hours} disabled={!forecast || forecast.horizon_hours < hours} onClick={() => setHorizon(hours)}>{hours}h</button>)}
        <button aria-label="Full forecast" aria-pressed={horizon === null} onClick={() => setHorizon(null)}>Full{forecast && ` · ${forecast.horizon_hours}h`}</button>
      </div></div>
    </div>
    {forecast && <div className={styles.releaseStrip}>
      <span><Clock3 size={12} aria-hidden="true" />ISSUED <time dateTime={forecast.issue_time}>{formatForecastTime(forecast.issue_time)}</time></span>
      <span>VISIBLE VALID TIMES <span>{point && view?.predictions[0] ? `${formatForecastTime(view.predictions[0].valid_time)} — ${formatForecastTime(lastPoint!.valid_time)}` : 'None in this horizon'}</span></span>
    </div>}
    <div className={styles.boardGrid}>
      <div className={styles.plots}>
        {!forecast && (demo ? <p className={styles.notice} role="status">{error ?? 'No demo release is available at this time.'}</p> : <ResourceState error={error} retry={retry} label={`${product.title.toLowerCase()} forecast`} />)}
        {forecast && !forecast.available_variables.includes(variable.key) && <p className={styles.notice} role="status">{variable.label} is not available in this release.</p>}
        {view && <>
          {(variable.quantile || demo?.showFuture) && <WindChart title={variable.label} unit={variable.unit} data={demo ? comparisonRows(view, demo.bundle.observations, variable.key, demo.now, demo.showFuture) : variable.key === 'v' ? speedScenarioData(view) : quantileData(view, variable.key)} comparison={!!demo} integrated={variable.key === 'v' && !!view.cme_speed?.integrated_into_speed} now={demo?.now} eventTime={demo ? Date.parse(demo.bundle.event.starts_at) : undefined} selectedTime={point?.valid_time} onSelectTime={selectTime} />}
          {variable.key === 'v' && <p className={styles.notice}>{!view.cme_speed || view.cme_speed.state === 'unavailable' ? 'CME speed outlook unavailable for this release.' : view.cme_speed.state === 'partial' ? 'Some CME arrivals have no supported speed estimate.' : `${view.cme_speed.events.length} CME impact ${view.cme_speed.events.length === 1 ? 'scenario' : 'scenarios'} in this release.`} <Link href={hrefFor('/forecasts/solar-events')}>Solar events</Link></p>}
          {variable.thresholds.length > 0 && <HeatMap title={`${variable.label}${variable.key === 'v' && view.cme_speed && !view.cme_speed.integrated_into_speed ? ' background' : ''} · chance of reaching each level`} yLabels={variable.thresholds.map(item => item.label)}
            data={probabilityData(view, variable.key, variable.thresholds.map(item => item.value))} times={view.predictions.map(item => item.valid_time)} selectedTime={point?.valid_time} onSelectTime={selectTime} />}
          <details className={styles.dataTable}>
            <summary>Hourly forecast values <span>{view.predictions.length} forecast times · UTC</span></summary>
            <div className={styles.tableScroll} tabIndex={0} role="region" aria-label="Hourly forecast values, scroll horizontally">
              <table><caption>{variable.label} · {variable.unit}. Probabilities refer to meeting or exceeding a threshold.</caption>
                <thead><tr><th>Valid time · UTC</th><th>Lead</th>{variable.quantile && <><th>Likely low · q10</th><th>Most likely · q50</th><th>Likely high · q90</th></>}{variable.key === 'v' && view.cme_speed && <th>CME impact</th>}{hasL1Speed && <th>L1 speed update</th>}{demo && <th>Observed</th>}{variable.thresholds.map(item => <th key={item.value}>{item.label}</th>)}</tr></thead>
                <tbody>{view.predictions.map(item => <tr key={item.valid_time} data-selected={point?.valid_time === item.valid_time}>
                  <th scope="row"><button aria-label={`Inspect forecast at ${formatForecastTime(item.valid_time)}`} onClick={() => selectTime(item.valid_time)}>{item.valid_time.slice(0, 16).replace('T', ' ')}</button></th>
                  <td>+{item.lead_hours}h</td>{variable.quantile && <>{(['q10', 'q50', 'q90'] as const).map(q => <td key={q}>{formatMeasurement(item.variables[variable.key]?.continuous?.[q], variable.unit)}</td>)}</>}{speedScenario && <td>{formatMeasurement(speedPointsByTime.get(Date.parse(item.valid_time))?.speed_nominal, variable.unit)}</td>}{hasL1Speed && <td>{formatMeasurement(item.variables.v?.l1_point, variable.unit)}</td>}{demo && <td>{formatMeasurement(actualValue(item.valid_time), variable.unit)}</td>}
                  {variable.thresholds.map(threshold => <td key={threshold.value}>{formatProbability(probability(item, variable.key, threshold.value))}</td>)}
                </tr>)}</tbody>
              </table>
            </div>
          </details>
        </>}
        <p className={styles.footerNote}>Forecast times are relative to the stated issue time. Products and variables can have different horizons.</p>
      </div>
      <aside className={styles.inspector} aria-label="Forecast inspector" data-expanded={inspectorOpen}>
        <div className={styles.inspectorHeading}><Crosshair size={14} aria-hidden="true" /><span>FORECAST INSPECTOR</span>
          <button className={styles.inspectorToggle} onClick={() => setInspectorOpen(open => !open)} aria-expanded={inspectorOpen} aria-controls={`forecast-inspector-${product.slug}`}>Details<ChevronDown size={14} aria-hidden="true" /></button>
        </div>
        <div className={styles.inspectorBody} id={`forecast-inspector-${product.slug}`}>
          <ForecastTimeSlider id={`forecast-time-${product.slug}`} predictions={view?.predictions ?? []} time={point?.valid_time} onChange={selectTime} />
          <div className={styles.inspectorReading}>
            <span>{values?.l1_point != null ? 'L1 SPEED UPDATE' : variable.quantile ? (variable.key === 'v' && view?.cme_speed && !view.cme_speed.integrated_into_speed ? 'BACKGROUND · MOST LIKELY' : 'MOST LIKELY') : primaryThreshold?.label ?? variable.label}</span>
            <p>{variable.quantile ? formatMeasurement(values?.l1_point ?? values?.continuous?.q50, variable.unit) : formatProbability(primaryThreshold ? probability(point, variable.key, primaryThreshold.value) : null)} <small>{variable.quantile ? variable.unit : ''}</small></p>
            <span>{point ? `Lead +${point.lead_hours} hours` : 'Awaiting forecast'}</span>
          </div>
          {point && !values && <p className={styles.notice}>No values for {variable.label} at this forecast time.</p>}
          {demo && point && (() => {
            const visible = outcomeVisible(point.valid_time);
            return <dl className={styles.facts}><div><dt>Actual outcome</dt><dd>{visible ? formatMeasurement(actual, variable.unit) : 'Hidden'} {variable.unit}</dd></div>{variable.quantile && <div><dt>Forecast error · most likely − actual</dt><dd>{visible ? formatMeasurement(actual != null && values?.continuous ? values.continuous.q50 - actual : null, variable.unit) : 'Hidden'} {variable.unit}</dd></div>}</dl>;
          })()}
          {variable.quantile && <div className={styles.quantileValues}><div><span>Likely low</span><strong>{formatMeasurement(values?.continuous?.q10, variable.unit)}</strong></div><div><span>Likely high</span><strong>{formatMeasurement(values?.continuous?.q90, variable.unit)}</strong></div></div>}
          {cmePoint && <dl className={styles.facts}><div><dt>Expected CME impact</dt><dd>{formatMeasurement(cmePoint.speed_nominal, variable.unit)} km/s</dd></div><div><dt>Early / late arrival</dt><dd>{formatMeasurement(cmePoint.speed_early, variable.unit)} / {formatMeasurement(cmePoint.speed_late, variable.unit)} km/s</dd></div><div><dt>Possible scenario range</dt><dd>{formatMeasurement(cmePoint.scenario_lower, variable.unit)}–{formatMeasurement(cmePoint.scenario_upper, variable.unit)} km/s</dd></div></dl>}
          {variable.thresholds.length > 0 && <div className={styles.thresholdValues}><h3>{variable.key === 'v' && view?.cme_speed && !view.cme_speed.integrated_into_speed ? 'Background chance of reaching' : 'Chance of reaching'}</h3>{variable.thresholds.map(threshold => {
            const value = probability(point, variable.key, threshold.value);
            return <div key={threshold.value}><p><span>{threshold.label}</span><strong>{formatProbability(value)}</strong></p><div className={styles.probabilityTrack} aria-hidden="true"><span style={{ width: `${value == null ? 0 : value * 100}%` }} /></div></div>;
          })}</div>}
          <dl className={styles.facts}>
            <div><dt>Product</dt><dd>{product.title}</dd></div>
            <div><dt>Issued · UTC</dt><dd>{forecast ? formatForecastTime(forecast.issue_time) : '—'}</dd></div>
            {updateTime && <div><dt>L1 update · UTC</dt><dd>{formatForecastTime(updateTime)}</dd></div>}
            <div><dt>Valid · UTC</dt><dd>{point ? formatForecastTime(point.valid_time) : '—'}</dd></div>
            <div><dt>Release horizon</dt><dd>{forecast ? `${forecast.horizon_hours} hours` : '—'}</dd></div>
          </dl>
          <details className={styles.methodDetails}><summary>Reading this forecast</summary>
            {variable.quantile && <p>“Most likely” is the median (q50). The likely range runs from the 10th to the 90th percentile (q10–q90): the model expects 8 in 10 outcomes inside it, but it is not a guaranteed minimum and maximum.</p>}
            {variable.thresholds.length > 0 && <p>Each probability describes whether a value meets or exceeds a threshold at one forecast time. It is not the probability of an event occurring at any time during the full horizon or an impact score.</p>}
            <p>A dash or an empty cell means unavailable, not zero. Selecting a horizon does not change the model’s issue time.</p>
          </details>
          {!demo && <><Link className={styles.inspectorLink} href={`/forecasts/${product.slug}/accuracy`}>Accuracy<ArrowUpRight size={13} aria-hidden="true" /></Link>
          <a className={styles.inspectorLink} href={`/api/v1${productApiPath(product)}`}>Forecast data · JSON<ArrowUpRight size={13} aria-hidden="true" /></a></>}
        </div>
      </aside>
    </div>
  </section>;
}
