'use client';
import { memo, useCallback, useMemo, useState } from 'react';
import Link from 'next/link';
import { ArrowUpRight, ChevronDown, Clock3, Crosshair } from 'lucide-react';
import { useDemo } from '../app/demo/_components/DemoContext';
import { outcomeReadings } from '../app/demo/_lib/replay';
import { formatForecastTime, formatMeasurement, formatProbability } from '../forecast/format';
import { chanceLevels, cmeScenarios, quantiles, remainingForecast } from '../forecast/layers';
import { productApiPath, type ProductConfig, type ProductVariable } from '../forecast/products';
import type { Forecast, ForecastPoint } from '../forecast/types';
import type { QueryResult } from '../hooks/useLiveQuery';
import { historyReadings, type ObservationHistory } from '../observations/history';
import MeasurementDetails from '../observations/MeasurementDetails';
import type { LiveSnapshot } from '../observations/observations';
import PeriodControls, { NEXT_HOURS } from '../timeline/PeriodControls';
import { HOUR, timeWindow, type Reading } from '../timeline/timeline';
import TimelineChart, { ChanceLegend, legend, TimelineAxis, TimelineLegend, type TimelineData } from '../timeline/TimelineChart';
import TimeSlider, { type Moment } from '../timeline/TimeSlider';
import { usePointerTime } from '../timeline/usePointerTime';
import ConditionTiles from './ConditionTiles';
import ResourceState from './ResourceState';
import TableScroll from './ui/TableScroll';
import styles from './forecast.module.css';

export type ForecastResource = { data: Forecast | null; error: string | null; retry: () => void };
/** Live measurements before the forecast. A replay has none: its archive starts at the simulated time. */
export type Measured = {
  pastHours: number;
  onPastHours: (hours: number) => void;
  history: QueryResult<ObservationHistory>;
  snapshot: LiveSnapshot;
};

function probability(point: ForecastPoint | undefined, key: string, threshold: number) {
  return point?.variables[key]?.binary.find(item => item.threshold === threshold && (!item.operator || item.operator === 'gte'))?.probability;
}

const valueAt = (readings: Reading[], time: number | undefined) => readings.find(reading => reading.time === time)?.value;

export default function ForecastBoard({ product, resource, now, measured }: {
  product: ProductConfig; resource: ForecastResource;
  /** Undefined until the browser's clock is known. */
  now: number | undefined;
  measured?: Measured;
}) {
  const { data: forecast, error, retry } = resource;
  const demo = useDemo();
  const hrefFor = (href: string) => demo ? demo.href(href) : href;
  const [variableKey, setVariableKey] = useState(product.variables[0].key);
  const [chosenHours, setChosenHours] = useState<number>();
  const [selectedTime, setSelectedTime] = useState<number>();
  const [inspectorOpen, setInspectorOpen] = useState(false);
  const variable = product.variables.find(item => item.key === variableKey) ?? product.variables[0];

  const nextOptions = NEXT_HOURS.filter(hours => hours <= (forecast?.horizon_hours ?? 96));
  const nextHours = chosenHours !== undefined && nextOptions.includes(chosenHours) ? chosenHours : nextOptions.at(-1) ?? NEXT_HOURS[0];
  const pastHours = measured?.pastHours ?? 0;
  const window = useMemo(() => now === undefined ? undefined : timeWindow(now, pastHours, nextHours), [now, pastHours, nextHours]);
  const [hover, setHover] = usePointerTime(window);
  const hour = window?.hour, end = window?.to;
  const remaining = useMemo(() => forecast && hour !== undefined ? remainingForecast(forecast, hour) : null, [forecast, hour]);
  const predictions = useMemo(() => remaining?.predictions.filter(point => Date.parse(point.valid_time) <= end!) ?? [], [remaining, end]);
  const history = measured?.history.data;
  const observed = useMemo(() => historyReadings(history, variable.observed), [history, variable]);
  const outcome = useMemo(() => demo ? outcomeReadings(demo.actuals, variable.observed) : [], [demo, variable]);

  const expired = !!remaining && !remaining.predictions.length;
  const cmeSpeed = variable.key === 'v' && !expired ? forecast?.cme_speed : null;
  const scenarios = useMemo(() => cmeSpeed?.events.length && cmeSpeed.state !== 'unavailable' ? cmeScenarios(cmeSpeed.points) : undefined, [cmeSpeed]);
  const levels = useMemo(() => remaining && variable.thresholds.length ? chanceLevels(remaining, variable) : undefined, [remaining, variable]);
  const updates = useMemo(() => variable.key === 'v' ? remaining?.predictions.flatMap(point => {
    const value = point.variables.v?.l1_point;
    return value == null ? [] : [{ time: Date.parse(point.valid_time), value }];
  }) : undefined, [remaining, variable]);
  const main = useMemo<TimelineData>(() => ({
    observed: demo ? undefined : observed, bars: variable.key === 'kp', range: variable.range, unit: variable.unit,
    quantiles: remaining && variable.quantile ? quantiles(remaining, variable.key) : undefined,
    // In a replay the outcome needs the forecast side, so levels get their own chart below.
    levels: variable.quantile || demo ? undefined : levels, scenarios, updates, outcome,
  }), [demo, observed, variable, remaining, levels, scenarios, updates, outcome]);
  const levelChart = useMemo<TimelineData | undefined>(() => levels && !expired && (variable.quantile || demo)
    ? { range: variable.range, unit: variable.unit, levels } : undefined, [levels, expired, variable, demo]);
  const marks = useMemo(() => ({ arrivals: cmeSpeed?.events.map(event => Date.parse(event.arrival_at)), event: demo?.eventTime }), [cmeSpeed, demo]);

  const moments = useMemo<Moment[]>(() => [
    ...observed.filter(reading => reading.value != null && window && reading.time >= window.from && reading.time < window.hour)
      .map(reading => ({ time: reading.time, distance: `${(window!.hour - reading.time) / HOUR} h ago` })),
    ...predictions.map(point => ({ time: Date.parse(point.valid_time), distance: `+${point.lead_hours} hours` })),
  ], [observed, window, predictions]);
  const firstAhead = predictions[0] ? Date.parse(predictions[0].valid_time) : moments.at(-1)?.time;
  const pinned = moments.some(moment => moment.time === selectedTime) ? selectedTime : firstAhead;
  const shown = moments.find(moment => moment.time === hover) ?? moments.find(moment => moment.time === pinned);
  const point = predictions.find(item => Date.parse(item.valid_time) === shown?.time);
  const values = point?.variables[variable.key];
  const pin = useCallback((time: number) => { setSelectedTime(time); setInspectorOpen(true); }, []);
  // A time chosen away from the chart replaces the one still pointed at or last touched there.
  const select = useCallback((time: number) => { setHover(undefined); pin(time); }, [setHover, pin]);
  const selectNearest = (time: number) => {
    const nearest = moments.reduce<Moment | undefined>((best, moment) => !best || Math.abs(moment.time - time) < Math.abs(best.time - time) ? moment : best, undefined);
    if (nearest) pin(nearest.time);
  };

  const separateCme = !!cmeSpeed && !cmeSpeed.integrated_into_speed;
  const mainLevel = variable.thresholds.find(item => item.value === variable.mainThreshold);
  const measuredValue = shown && !point ? valueAt(observed, shown.time) : undefined;
  const cmePoint = shown && scenarios ? cmeSpeed?.points.find(item => Date.parse(item.valid_time) === shown.time) : undefined;
  const updateTime = values?.update_issued_at ?? point?.update_issued_at;
  const title = `${variable.label} ${demo ? 'forecast and actual outcome' : 'measured and forecast'}`;
  const chartProps = { hover, selected: pinned, onHover: setHover, onSelect: selectNearest };

  return <section aria-label={`${product.title} workspace`}>
    <div className={styles.toolbar}>
      {product.variables.length > 1 && <div className={styles.variableTabs} role="group" aria-label="Variable">
        {product.variables.map(item => <button key={item.key} aria-pressed={variable.key === item.key} onClick={() => setVariableKey(item.key)}>{item.label}</button>)}
      </div>}
      {forecast && <p className={styles.release}>
        <Clock3 size={13} aria-hidden="true" />Forecast issued <time dateTime={forecast.issue_time}>{formatForecastTime(forecast.issue_time)}</time>
      </p>}
      <div className={styles.horizonControl}>
        <PeriodControls past={measured && { value: pastHours, onChange: measured.onPastHours }} next={{ value: nextHours, hours: nextOptions, onChange: setChosenHours }} />
      </div>
    </div>
    {measured && window && <ConditionTiles variable={variable} snapshot={measured.snapshot} remaining={remaining} loading={!forecast && !error} observed={observed} pastHours={pastHours} />}
    <div className={styles.boardGrid}>
      <div className={styles.plots}>
        {!forecast && (demo ? <p className={styles.notice} role="status">{error ?? 'No demo release is available at this time.'}</p> : <ResourceState error={error} retry={retry} label={`${product.title.toLowerCase()} forecast`} />)}
        {forecast && expired && <p className={styles.notice} role="status">The latest forecast was issued {formatForecastTime(forecast.issue_time)} and has ended. A newer one is not available yet.</p>}
        {forecast && !forecast.available_variables.includes(variable.key) && <p className={styles.notice} role="status">{variable.label} is not available in this release.</p>}
        {measured?.history.failed && <p className={styles.notice} role="alert">Measurements could not be refreshed. {history ? 'Showing the last response for this period.' : 'No measurements available for this period.'} Retrying automatically.</p>}
        {window && (forecast || history) && <section className={styles.chart} aria-label={title}>
          <div className={styles.chartHeading}><h2>{title} <small>{variable.unit}</small></h2></div>
          <div className={styles.chartLegend}>
            <TimelineLegend items={[
              ...(demo ? [] : [variable.key === 'kp' ? legend.observedBars : legend.observed]),
              ...(variable.quantile ? [separateCme ? legend.background : legend.median, legend.band] : []),
              ...(scenarios ? [...legend.scenarios, legend.arrival] : []), ...(updates?.length ? [legend.update] : []), ...(demo ? [legend.outcome] : []),
            ]} />
            {levels && !expired && <ChanceLegend />}
          </div>
          <TimelineAxis window={window} hover={hover} onHover={setHover} />
          <TimelineChart {...chartProps} label={`${title}, ${variable.unit}. Exact values are in the inspector and the hourly table.`} window={window} height={levelChart ? 230 : 290} data={main} marks={marks} />
          {levelChart && <>
            <h3 className={styles.levelHeading}>{separateCme ? 'Background chance' : 'Chance'} of reaching each level</h3>
            <TimelineChart {...chartProps} label={`${variable.label}, chance of reaching each level`} window={window} height={variable.thresholds.length * 30 + 8} data={levelChart} valueAxis={false} />
          </>}
          {levels && !expired && <p className={styles.chartNote}>Each row is a level; each block shows the highest chance of reaching it at any one hour within the block. Point at a block to see the number.</p>}
          {variable.quantile && <p className={styles.chartNote}>Shaded: the likely range, where the model expects 8 in 10 outcomes (10th–90th percentile). It is not a guaranteed range.</p>}
          {scenarios && <p className={styles.chartNote}>CME curves assume the ENLIL-predicted impact reaches Earth. Their envelope shows possible scenarios, not quantiles or impact probabilities.{separateCme ? ' The most likely line and the chances of reaching each level describe the background wind.' : ' The main forecast includes the arrival-window correction; its uncertainty is conditional on the predicted impact.'}</p>}
        </section>}
        {forecast && !expired && variable.key === 'v' && <p className={styles.notice}>{!forecast.cme_speed || forecast.cme_speed.state === 'unavailable' ? 'CME speed outlook unavailable for this release.' : forecast.cme_speed.state === 'partial' ? 'Some CME arrivals have no supported speed estimate.' : `${forecast.cme_speed.events.length} CME impact ${forecast.cme_speed.events.length === 1 ? 'scenario' : 'scenarios'} in this release.`} <Link href={hrefFor('/conditions/solar-events')}>Solar events</Link></p>}
        {predictions.length > 0 && <ValuesTable variable={variable} predictions={predictions} selected={pinned} onSelect={select}
          cmeSpeed={scenarios ? cmeSpeed : null} hasUpdates={!!updates?.length} outcome={demo ? outcome : undefined} />}
        {measured && <MeasurementDetails observed={variable.observed} label={variable.label} snapshot={measured.snapshot} coverage={history?.series[variable.observed]?.coverage} />}
      </div>
      <aside className={styles.inspector} aria-label="Selected time" data-expanded={inspectorOpen}>
        <div className={styles.inspectorHeading}><Crosshair size={14} aria-hidden="true" /><span>Selected time</span>
          <button className={styles.inspectorToggle} onClick={() => setInspectorOpen(open => !open)} aria-expanded={inspectorOpen} aria-controls={`inspector-${product.slug}`}>Details<ChevronDown size={14} aria-hidden="true" /></button>
        </div>
        <div className={styles.inspectorBody} id={`inspector-${product.slug}`}>
          <TimeSlider id={`time-${product.slug}`} moments={moments} time={shown?.time} onChange={select} />
          <div className={styles.inspectorReading}>
            <span>{measuredValue !== undefined ? 'Measured' : values?.l1_point != null ? 'L1 speed update' : variable.quantile ? separateCme ? 'Background, most likely' : 'Most likely' : `Chance of ${mainLevel?.label ?? variable.label}`}</span>
            <p>{measuredValue !== undefined ? formatMeasurement(measuredValue, variable.unit) : variable.quantile ? formatMeasurement(values?.l1_point ?? values?.continuous?.q50, variable.unit)
              : formatProbability(mainLevel && probability(point, variable.key, mainLevel.value))} <small>{measuredValue !== undefined || variable.quantile ? variable.unit : ''}</small></p>
            <span>{shown ? point ? `${shown.distance} from issue` : shown.distance : 'Awaiting data'}</span>
          </div>
          {point && !values && <p className={styles.notice}>No values for {variable.label} at this forecast time.</p>}
          {point && variable.quantile && <div className={styles.quantileValues}><div><span>Likely low</span><strong>{formatMeasurement(values?.continuous?.q10, variable.unit)}</strong></div><div><span>Likely high</span><strong>{formatMeasurement(values?.continuous?.q90, variable.unit)}</strong></div></div>}
          {demo && point && <Outcome value={valueAt(outcome, shown?.time)} median={values?.continuous?.q50} variable={variable} />}
          {cmePoint && <dl className={styles.facts}><div><dt>Expected CME impact</dt><dd>{formatMeasurement(cmePoint.speed_nominal, variable.unit)} km/s</dd></div><div><dt>Early / late arrival</dt><dd>{formatMeasurement(cmePoint.speed_early, variable.unit)} / {formatMeasurement(cmePoint.speed_late, variable.unit)} km/s</dd></div><div><dt>Possible scenario range</dt><dd>{formatMeasurement(cmePoint.scenario_lower, variable.unit)}–{formatMeasurement(cmePoint.scenario_upper, variable.unit)} km/s</dd></div></dl>}
          {point && variable.thresholds.length > 0 && <div className={styles.thresholdValues}><h3>{separateCme ? 'Background chance at this hour' : 'Chance at this hour'}</h3>{variable.thresholds.map(threshold => {
            const value = probability(point, variable.key, threshold.value);
            return <div key={threshold.value}><p><span>{threshold.label}</span><strong>{formatProbability(value)}</strong></p><div className={styles.probabilityTrack} aria-hidden="true"><span style={{ width: `${value == null ? 0 : value * 100}%` }} /></div></div>;
          })}</div>}
          {updateTime && <dl className={styles.facts}><div><dt>L1 update · UTC</dt><dd>{formatForecastTime(updateTime)}</dd></div></dl>}
          <details className={styles.methodDetails}><summary>Reading this forecast</summary>
            {variable.quantile && <p>“Most likely” is the median (q50). The likely range runs from the 10th to the 90th percentile (q10–q90): the model expects 8 in 10 outcomes inside it, but it is not a guaranteed minimum and maximum.</p>}
            {variable.thresholds.length > 0 && <p>Each probability describes whether a value meets or exceeds a level at one forecast time. It is not the probability of an event occurring at any time during the full horizon or an impact score.</p>}
            <p>A dash or a gap means unavailable, not zero.</p>
          </details>
          {!demo && <><Link className={styles.inspectorLink} href={`/conditions/${product.slug}/accuracy`}>Accuracy<ArrowUpRight size={13} aria-hidden="true" /></Link>
          <a className={styles.inspectorLink} href={`/api/v1${productApiPath(product)}`}>Forecast data · JSON<ArrowUpRight size={13} aria-hidden="true" /></a></>}
        </div>
      </aside>
    </div>
  </section>;
}

function Outcome({ value, median, variable }: { value: number | null | undefined; median: number | undefined; variable: ProductVariable }) {
  return <dl className={styles.facts}>
    <div><dt>Actual outcome</dt><dd>{formatMeasurement(value, variable.unit)} {variable.unit}</dd></div>
    {variable.quantile && <div><dt>Forecast error · most likely − actual</dt><dd>{formatMeasurement(value != null && median !== undefined ? median - value : null, variable.unit)} {variable.unit}</dd></div>}
  </dl>;
}

const ValuesTable = memo(function ValuesTable({ variable, predictions, selected, onSelect, cmeSpeed, hasUpdates, outcome }: {
  variable: ProductVariable; predictions: ForecastPoint[]; selected?: number; onSelect: (time: number) => void;
  cmeSpeed: Forecast['cme_speed']; hasUpdates: boolean; outcome?: Reading[];
}) {
  const impact = new Map(cmeSpeed?.points.map(item => [Date.parse(item.valid_time), item.speed_nominal]));
  return <details className={styles.dataTable}>
    <summary>Hourly forecast values <span>{predictions.length} forecast times · UTC</span></summary>
    <TableScroll className={styles.tableScroll} label="Hourly forecast values, scroll horizontally">
      <table><caption>{variable.label} · {variable.unit}. Probabilities refer to meeting or exceeding a level.</caption>
        <thead><tr><th>Valid time · UTC</th><th>Lead</th>{variable.quantile && <><th>Likely low · q10</th><th>Most likely · q50</th><th>Likely high · q90</th></>}{cmeSpeed && <th>CME impact</th>}{hasUpdates && <th>L1 speed update</th>}{outcome && <th>Actual outcome</th>}{variable.thresholds.map(item => <th key={item.value}>{item.label}</th>)}</tr></thead>
        <tbody>{predictions.map(item => {
          const time = Date.parse(item.valid_time);
          return <tr key={item.valid_time} data-selected={time === selected}>
            <th scope="row"><button aria-label={`Inspect forecast at ${formatForecastTime(item.valid_time)}`} onClick={() => onSelect(time)}>{item.valid_time.slice(0, 16).replace('T', ' ')}</button></th>
            <td>+{item.lead_hours}h</td>
            {variable.quantile && (['q10', 'q50', 'q90'] as const).map(q => <td key={q}>{formatMeasurement(item.variables[variable.key]?.continuous?.[q], variable.unit)}</td>)}
            {cmeSpeed && <td>{formatMeasurement(impact.get(time), variable.unit)}</td>}
            {hasUpdates && <td>{formatMeasurement(item.variables.v?.l1_point, variable.unit)}</td>}
            {outcome && <td>{formatMeasurement(valueAt(outcome, time), variable.unit)}</td>}
            {variable.thresholds.map(threshold => <td key={threshold.value}>{formatProbability(probability(item, variable.key, threshold.value))}</td>)}
          </tr>;
        })}</tbody>
      </table>
    </TableScroll>
  </details>;
});
