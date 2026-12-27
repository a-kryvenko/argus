'use client';
import { useMemo, useState } from 'react';
import { formatMeasurement, formatProbability } from '@/forecast/format';
import { chanceLevels, quantiles } from '@/forecast/layers';
import { dayOutlooks, type DayOutlook } from '@/forecast/outlook';
import { productsBySlug } from '@/forecast/products';
import { chanceState } from '@/forecast/spaceWeatherScale';
import type { Forecast } from '@/forecast/types';
import { useWidth } from '@/hooks/useWidth';
import { HOUR, type Reading, type TimeWindow } from '@/timeline/timeline';
import TimelineChart, { ChanceLegend, legend, TimelineAxis, TimelineLegend, type TimelineData } from '@/timeline/TimelineChart';
import { usePointerTime } from '@/timeline/usePointerTime';
import type { Source } from './NowHero';
import { StatusBadge } from './ui/StatusBadge';
import { labelAt } from './variableView';
import styles from './now.module.css';

const DAY = 24 * HOUR;
const [kp] = productsBySlug['geomagnetic-activity'].variables;
const [speed] = productsBySlug['solar-wind-speed'].variables;
const longDay = new Intl.DateTimeFormat('en-GB', { timeZone: 'UTC', weekday: 'long', day: 'numeric' });

/** Why a day has no value: the release is not there, has already ended, starts after the day or ends before it. */
function pending({ data, failed }: Source<Forecast>, name: string, day: DayOutlook) {
  if (!data) return failed ? `The ${name} forecast is unavailable` : 'Loading forecast…';
  if (!data.predictions.length) return `No current ${name} forecast`;
  // A release starts an hour after its issue, so the last one of a day only covers the next days.
  return Date.parse(data.predictions[0].valid_time) >= day.start + DAY ? `No ${name} forecast hours left today` : `No ${name} forecast yet`;
}

type DaySources = {
  now: number; storm: Source<Forecast>; wind: Source<Forecast>;
  /** Hourly values before now, shown for the day in progress. */
  measured:{ kp: Reading[]; speed: Reading[] };
};

/** The next four UTC days at a glance and one of them by the hour. */
export default function NextDays({ now, storm, wind, measured }: DaySources) {
  const [chosen, setChosen] = useState<number>();
  const hour = Math.floor(now / HOUR) * HOUR;
  const days = useMemo(() => dayOutlooks(storm.data, wind.data, hour), [storm.data, wind.data, hour]);
  const strongest = days.reduce((best, day) => (day.storm?.probability ?? 0) > (best.storm?.probability ?? 0) ? day : best);
  // Opens on the day worth looking at; when every day is quiet, on today.
  const selected = days.find(day => day.start === chosen) ?? (strongest.storm && chanceState(strongest.storm.probability).tone !== 'ok' ? strongest : days[0]);
  const nameOf = (day: DayOutlook) => day === days[0] ? 'Today' : longDay.format(day.start);
  return <section className={styles.panel} aria-labelledby="days-title">
    <div className={styles.heading}>
      <h2 id="days-title">Next four days</h2>
      <p>Highest hourly chance of a storm (Kp ≥ 5) each UTC day</p>
    </div>
    <div className={styles.days} role="group" aria-label="Day">
      {days.map(day => {
        const state = day.storm && chanceState(day.storm.probability);
        return <button key={day.start} type="button" className={styles.day} aria-pressed={day === selected} onClick={() => setChosen(day.start)}>
          <span className={styles.dayName}>{nameOf(day)}</span>
          <span className={styles.number}>{formatProbability(day.storm?.probability)}</span>
          {state ? <StatusBadge tone={state.tone}>{state.status}</StatusBadge> : <span>{pending(storm, 'storm', day)}</span>}
          <span>{day.wind ? `Wind up to ${formatMeasurement(day.wind.value, speed.unit)} ${speed.unit}` : pending(wind, 'wind', day)}</span>
          {day.stormUntil && <span>Storm forecast until {day.stormUntil.slice(11, 16)} UTC</span>}
          {day.windUntil && <span>Wind forecast until {day.windUntil.slice(11, 16)} UTC</span>}
        </button>;
      })}
    </div>
    <DayDetail key={selected.start} name={nameOf(selected)} day={selected} now={now} storm={storm} wind={wind} measured={selected === days[0] ? measured : undefined} />
  </section>;
}

function DayDetail({ name, day, now, storm, wind, measured }: Omit<DaySources, 'measured'> & Partial<Pick<DaySources, 'measured'>> & { name: string; day: DayOutlook }) {
  const [plot, width] = useWidth<HTMLDivElement>();
  const window = useMemo<TimeWindow>(() => ({ from: day.start, hour: day.from, now: Math.max(day.start, now), to: day.start + DAY }), [day.start, day.from, now]);
  const [hover, setHover] = usePointerTime(window);
  const levels = useMemo<TimelineData | undefined>(() => storm.data ? { observed: measured?.kp, bars: true, range: kp.range, unit: kp.unit, levels: chanceLevels(storm.data, kp) } : undefined, [storm.data, measured]);
  const speeds = useMemo<TimelineData | undefined>(() => wind.data ? { observed: measured?.speed, range: speed.range, unit: speed.unit, quantiles: quantiles(wind.data, speed.key) } : undefined, [wind.data, measured]);
  const reading = hover !== undefined && speeds && (measured || hover >= day.from) ? labelAt(hover, window, width, speed, speeds) : undefined;
  const chart = { window, hover, onHover: setHover };
  // The measured hours of a day stay visible when no forecast hours are left.
  const showStorm = !!day.storm || !!measured?.kp.length, showWind = !!day.wind || !!measured?.speed.length;
  return <div ref={plot} className={styles.detail}>
    {(showStorm && levels || showWind && speeds) && <>
      <div className={styles.legends}><ChanceLegend /><TimelineLegend items={[...(measured ? [legend.observed] : []), legend.median, legend.band]} /></div>
      <TimelineAxis {...chart} measured={!!measured} />
    </>}
    <h3>{measured ? 'Kp index and the chance of reaching each level' : 'Chance of reaching each Kp level'}, {name}</h3>
    {showStorm && levels ? <TimelineChart {...chart} label={`Chance of reaching each Kp level, ${name}. The Geomagnetic Activity page has every value.`} height={kp.thresholds.length * 30 + (measured ? 30 : 8)} data={levels} valueAxis={!!measured} />
      : <p>{pending(storm, 'storm', day)}</p>}
    <h3>Solar wind speed, {name} {reading && <small>{reading.value} {reading.unit} · {reading.note}</small>}</h3>
    {showWind && speeds ? <TimelineChart {...chart} label={`Solar wind speed, ${name}, km/s. The Solar Wind Speed page has every value.`} height={150} data={speeds} />
      : <p>{pending(wind, 'wind', day)}</p>}
  </div>;
}
