'use client';
import { useEffect, useMemo, useRef, useState, type KeyboardEvent } from 'react';
import dynamic from 'next/dynamic';
import Link from 'next/link';
import { Pause, Play } from 'lucide-react';
import { useSiteHref } from '@/app/demo/_components/DemoContext';
import { places, pointPlace } from '@/aurora/places';
import type { Hemisphere } from '@/aurora/projection';
import { auroraHours, bestOf, magneticLatitude, isDark, KP_LEVELS, neededKp, nights, reach, type AuroraHour, type Night, type Place } from '@/aurora/visibility';
import { chartColor } from '@/components/chartTheme';
import { Page, PageAction, PageFooter, PageHeader } from '@/components/ui/Page';
import TableScroll from '@/components/ui/TableScroll';
import { FORECAST_REFRESH_MS } from '@/components/variableView';
import { formatProbability, formatShortTime } from '@/forecast/format';
import { remainingForecast } from '@/forecast/layers';
import { isOverdue } from '@/forecast/outlook';
import { productApiPath, productsBySlug } from '@/forecast/products';
import type { Forecast } from '@/forecast/types';
import { useClock } from '@/hooks/useClock';
import { useLiveQuery } from '@/hooks/useLiveQuery';
import { chanceStep, HOUR } from '@/timeline/timeline';
import type AuroraGlobe from './AuroraGlobe';
import styles from './aurora.module.css';

const AuroraMap = dynamic(() => import('./AuroraMap'), { ssr: false, loading: () => <p className={styles.message} role="status">Loading the map…</p> });

const forecastPath = productApiPath(productsBySlug['geomagnetic-activity']);
const highest = KP_LEVELS[KP_LEVELS.length - 1];
const weekday = new Intl.DateTimeFormat('en-GB', { timeZone: 'UTC', weekday: 'long' });
const clock = (time: number) => `${new Date(time).toISOString().slice(11, 16)} UTC`;
const shortTime = (time: number) => formatShortTime(new Date(time).toISOString());
/** A night is named by its local evening, even when it only gets dark after midnight. */
const nightName = (night: Night, place: Place) => night.to - night.from > 24 * HOUR ? 'Polar night'
  : `${weekday.format((night.from + night.to) / 2 + (place.longitude / 15 - 12) * HOUR)} night`;
const kpNeeded = (place: Place) => neededKp(place) > 9 ? 'Above 9' : neededKp(place).toFixed(1);
const hemisphereOf = (place: Place): Hemisphere => place.latitude < 0 ? 'south' : 'north';

/** The place's outlook in one word or number, for a period with this best chance. */
function outlook(place: Place, chance: number | undefined) {
  const level = reach(place);
  return level === 'common' ? 'Common' : level === 'beyond' ? `Above Kp ${highest}` : formatProbability(chance);
}

function PlacePanel({ place, hour, failed, playing, onSelect }: { place: Place; hour?: AuroraHour; failed: boolean; playing: boolean; onSelect: (place: Place) => void }) {
  const level = reach(place), magnetic = magneticLatitude(place);
  const [value, note] = !hour ? ['—', failed ? 'No current Kp forecast is available.' : 'Loading forecast…']
    : !isDark(place, hour.time) ? ['Too light', 'The Sun is up or it is twilight there.']
      : level === 'common' ? [outlook(place, undefined), 'Aurora reaches this far without a storm.']
        : level === 'beyond' ? [outlook(place, undefined), `The forecast ends at Kp ${highest}, which has a ${formatProbability(hour.chances[highest])} chance at this hour.`]
          : [outlook(place, hour.chances[level]), `Chance of Kp ≥ ${level}, which brings aurora here, at this hour`];
  const known = places.includes(place);
  return <section className={styles.panel} aria-labelledby="place-label">
    <label id="place-label" htmlFor="aurora-place">Place</label>
    <select id="aurora-place" value={known ? place.name : ''} onChange={event => onSelect(places.find(item => item.name === event.target.value)!)}>
      {!known && <option value="">{place.name}</option>}
      {places.map(item => <option key={item.name}>{item.name}</option>)}
    </select>
    <div aria-live={playing ? 'off' : 'polite'}><strong className={styles.value}>{value}</strong><p>{note}</p></div>
    <dl>
      <dt>Needs Kp of about</dt><dd>{kpNeeded(place)}</dd>
      <dt>Magnetic latitude</dt><dd>{magnetic.toFixed(1).replace('-', '−')}°</dd>
      {level !== 'common' && <><dt>Look towards</dt><dd>{magnetic > 0 ? 'north' : 'south'}</dd></>}
    </dl>
  </section>;
}

// The shade that night has on the map.
const darkColor = `color-mix(in srgb, ${chartColor.night} 28%, ${chartColor.surface})`;

/** Every forecast hour at the place: colored when it is dark, empty when it is not. */
function HourStrip({ place, hours }: { place: Place; hours: AuroraHour[] }) {
  const level = reach(place);
  return <svg className={styles.strip} viewBox={`0 0 ${hours.length} 1`} preserveAspectRatio="none" aria-hidden="true">
    {hours.map((hour, index) => {
      if (!isDark(place, hour.time)) return null;
      const step = typeof level === 'number' ? chanceStep(hour.chances[level] ?? 0) : 0;
      return <rect key={hour.time} x={index} width={1.02} height={1} fill={level === 'common' ? chartColor.auroraCommon : step ? chartColor.aurora[step - 1] : darkColor} />;
    })}
  </svg>;
}

function Legend() {
  return <p className={styles.legend}>
    <span>Chance of aurora in the dark</span>
    <span><i style={{ background: darkColor }} aria-hidden="true" />under 10%</span>
    {['10–25%', '25–50%', '50–75%', 'over 75%'].map((label, step) => <span key={label}><i style={{ background: chartColor.aurora[step] }} aria-hidden="true" />{label}</span>)}
    <span><i style={{ background: chartColor.auroraCommon }} aria-hidden="true" />Common without a storm</span>
  </p>;
}

const tabs = [{ id: 'map', title: 'Map' }, { id: 'globe', title: 'Globe' }] as const;

/** Where aurora may be seen while the Kp forecast lasts: on a map, on a globe and night by night at one place. */
export default function AuroraForecast() {
  const now = useClock();
  const hrefFor = useSiteHref();
  const { data, failed, archived } = useLiveQuery<Forecast>(forecastPath, undefined, FORECAST_REFRESH_MS);
  const [place, setPlace] = useState(places[0]);
  // The views centre on the last place chosen by name; a point picked on them does not move them.
  const [focus, setFocus] = useState(places[0]);
  const [hemisphere, setHemisphere] = useState<Hemisphere>('north');
  const [chosenTime, setChosenTime] = useState<number>();
  const [playing, setPlaying] = useState(false);
  const [tab, setTab] = useState<typeof tabs[number]['id']>('map');
  const [Globe, setGlobe] = useState<typeof AuroraGlobe>();
  const [globeFailed, setGlobeFailed] = useState(false);
  const [level, setLevel] = useState<number>(5);
  const card = useRef<HTMLElement>(null);

  const start = now === undefined ? undefined : Math.floor(now / HOUR) * HOUR;
  const hours = useMemo(() => data && start !== undefined ? auroraHours(remainingForecast(data, start)) : [], [data, start]);
  const placeNights = useMemo(() => nights(place, hours), [place, hours]);
  const others = useMemo(() => places.map(item => {
    const list = nights(item, hours);
    return { place: item, best: bestOf(list), dark: list.length > 0 };
  }).sort((a, b) => rank(b) - rank(a)), [hours]);
  // Opens at the best dark hour of the place.
  const opening = bestOf(placeNights)?.time ?? hours.find(hour => isDark(place, hour.time))?.time;
  const hour = hours.find(item => item.time === chosenTime) ?? hours.find(item => item.time === opening) ?? hours[0];
  const index = hour ? hours.indexOf(hour) : 0;
  const time = hour?.time ?? start;

  const nextTime = hours[(index + 1) % hours.length]?.time;
  useEffect(() => {
    if (!playing) return;
    const timer = setTimeout(() => setChosenTime(nextTime), 250);
    return () => clearTimeout(timer);
  }, [playing, nextTime]);

  function select(next: Place) {
    setPlace(next);
    // A new object, so choosing the same place again brings it back to the middle.
    setFocus({ ...next });
    setHemisphere(hemisphereOf(next));
  }
  function pick(latitude: number, longitude: number) {
    const point = pointPlace(latitude, longitude);
    setPlace(point);
    setHemisphere(hemisphereOf(point));
  }
  function open(next: typeof tab) {
    setTab(next);
    if (next !== 'globe' || Globe && !globeFailed) return;
    setGlobeFailed(false);
    import('./AuroraGlobe').then(module => setGlobe(() => module.default),() => setGlobeFailed(true));
  }
  function onTabKey(event: KeyboardEvent<HTMLButtonElement>) {
    if (event.key !== 'ArrowLeft' && event.key !== 'ArrowRight') return;
    event.preventDefault(); // The replay moves its clock on unhandled arrow keys.
    const other = tab === 'map' ? 'globe' : 'map';
    document.getElementById(`tab-${other}`)?.focus();
    open(other);
  }
  const unavailable = failed && !data || !!data && start !== undefined && !hours.length;
  const label = `${time === undefined ? '' : `${shortTime(time)}. `}The selected place and the table below give the same forecast in words.`;
  return <Page>
    <PageHeader title="Aurora forecast" description="Where the northern and southern lights may be seen while the Kp forecast lasts, two days ahead. Choose a place, or click a point on the map or the globe."
      status={data && now !== undefined ? isOverdue(data, now) ? `Old forecast · issued ${formatShortTime(data.issue_time)}` : `Issued ${formatShortTime(data.issue_time)}` : undefined} statusWarning={!!data && now !== undefined && isOverdue(data, now)}
      actions={!archived && <PageAction href={`/api/v1${forecastPath}`} external aria-label="Kp forecast API (JSON)">API</PageAction>} />
    {unavailable && <p className="state-message" role="alert">No current Kp forecast is available. Retrying automatically.</p>}
    <section ref={card} className={styles.card} aria-label="Aurora map and globe">
      <div className={styles.tabs} role="tablist" aria-label="View">
        {tabs.map(({ id, title }) => <button key={id} type="button" role="tab" id={`tab-${id}`} aria-controls="aurora-view" aria-selected={tab === id} tabIndex={tab === id ? 0 : -1}
          onClick={() => open(id)} onKeyDown={onTabKey}>{title}</button>)}
      </div>
      <div className={styles.view} id="aurora-view" role="tabpanel" aria-labelledby={`tab-${tab}`}>
        {time !== undefined && (tab === 'map'
          ? <AuroraMap hemisphere={hemisphere} time={time} chances={hour?.chances} places={places} selected={place} focus={focus} onPick={pick} label={`Map of where aurora may be seen, ${label}`} />
          : globeFailed ? <p className={styles.message} role="alert">The globe could not be shown in this browser. The Map tab has the same forecast.</p>
            : Globe ? <Globe time={time} kp={level} places={places} selected={place} focus={focus} onPick={pick} onFail={() => setGlobeFailed(true)} label={`Globe with the aurora oval at Kp ${level}, ${label}`} />
              : <p className={styles.message} role="status">Loading the globe…</p>)}
        <PlacePanel place={place} hour={hour} failed={unavailable} playing={playing} onSelect={select} />
        <div className={styles.options}>
          {tab === 'map' ? <div className={styles.segments} role="group" aria-label="Hemisphere">
            {(['north', 'south'] as const).map(item => <button key={item} type="button" aria-pressed={hemisphere === item} onClick={() => setHemisphere(item)}>{item === 'north' ? 'North' : 'South'}</button>)}
          </div> : <>
            <div className={styles.segments} role="group" aria-label="Aurora oval at">
              {KP_LEVELS.map(item => <button key={item} type="button" aria-pressed={level === item} onClick={() => setLevel(item)}>Kp {item}</button>)}
            </div>
            <p>{hour ? `${formatProbability(hour.chances[level])} chance of Kp ≥ ${level} at this hour` : 'No forecast'}</p>
          </>}
        </div>
      </div>
      <div className={styles.time}>
        <button type="button" className={styles.play} aria-label={playing ? 'Pause' : 'Play'} disabled={!hours.length} onClick={() => setPlaying(!playing)}>
          {playing ? <Pause size={16} aria-hidden="true" /> : <Play size={16} aria-hidden="true" />}</button>
        <p>{hour ? <><strong>{shortTime(hour.time)}</strong><small>{hour.time === start ? 'This hour' : `In ${(hour.time - start!) / HOUR} h`}</small></> : <strong>No forecast hours</strong>}</p>
        <div>
          <input type="range" aria-label="Forecast time" min={0} max={Math.max(0, hours.length - 1)} value={index} disabled={!hours.length}
            aria-valuetext={hour && shortTime(hour.time)} onChange={event => { setPlaying(false); setChosenTime(hours[+event.target.value].time); }} />
          <HourStrip place={place} hours={hours} />
        </div>
      </div>
    </section>
    <Legend />

    <section className={styles.section} aria-labelledby="nights-title">
      <h2 id="nights-title">Next nights, {place.name}</h2>
      {!hours.length ? <p>{unavailable ? 'No current Kp forecast is available.' : 'Loading forecast…'}</p>
        : !placeNights.length ? <p>It does not get dark enough here while the forecast lasts.</p>
          : <ul className={styles.nights}>{placeNights.map(night => <li key={night.from}>
            <h3>{nightName(night, place)}</h3>
            <strong className={styles.value}>{outlook(place, night.best?.chance)}</strong>
            <p>{night.best && <>Best around {clock(night.best.time)}<br /></>}
              {night.to - night.from > 24 * HOUR ? 'Dark all day' : `Dark from about ${clock(night.from).slice(0, 5)} to ${clock(night.to)}`}
              {night.forecastEnd && <><br />Forecast until {shortTime(night.forecastEnd)}</>}</p>
          </li>)}</ul>}
    </section>

    {hours.length > 0 && <section className={styles.section} aria-labelledby="places-title">
      <h2 id="places-title">Best chance by place</h2>
      <TableScroll className={styles.table} label="Best chance by place">
        <table>
          <thead><tr><th scope="col">Place</th><th scope="col">Needs Kp</th><th scope="col">Best time</th><th scope="col">Chance</th></tr></thead>
          <tbody>{others.map(({ place: item, best, dark }) => <tr key={item.name} data-selected={item === place}>
            <th scope="row"><button type="button" onClick={() => { select(item); card.current?.scrollIntoView({ block: 'center' }); }}>{item.name}</button></th>
            <td>{kpNeeded(item)}</td>
            <td>{!dark ? 'Not dark enough' : best ? shortTime(best.time) : '—'}</td>
            <td>{dark ? outlook(item, best?.chance) : '—'}</td>
          </tr>)}</tbody>
        </table>
      </TableScroll>
    </section>}
    <PageFooter note="All times UTC. Clouds, moonlight and city lights are not included.">
      <Link href="/help#aurora">How this is estimated</Link>
      <Link href={hrefFor('/conditions/geomagnetic-activity')}>Kp forecast</Link>
    </PageFooter>
  </Page>;
}

/** Common places first, then by chance, then those the forecast cannot reach, then those without a night. */
function rank({ place, best, dark }: { place: Place; best: { chance: number } | null; dark: boolean }): number {
  if (!dark) return -2;
  return reach(place) === 'common' ? 2 : best?.chance ?? -1;
}
