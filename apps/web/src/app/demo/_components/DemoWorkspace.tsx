'use client';
import { memo, useCallback, useEffect, useMemo, useRef, useState, useSyncExternalStore, type CSSProperties } from 'react';
import Link from 'next/link';
import { Pause, Play } from 'lucide-react';
import { useRouter, useSearchParams } from 'next/navigation';
import WorkspaceShell from '../../../components/WorkspaceShell';
import { Page } from '../../../components/ui/Page';
import ObservationOverview from '../../../components/ObservationOverview';
import GicExample from '../../../components/gic/GicExample';
import AuroraForecast from '../../aurora/_components/AuroraForecast';
import ConditionProduct from '../../conditions/_components/ConditionProduct';
import ConditionsOverview from '../../conditions/_components/ConditionsOverview';
import SolarEvents from '../../conditions/solar-events/SolarEvents';
import { DragAssessmentView } from '../../impacts/satellite-drag/DragRiskView';
import DemoFastL1 from './DemoFastL1';
import { productsBySlug } from '../../../forecast/products';
import { formatForecastTime } from '../../../forecast/format';
import { countdown, demoHref, hasDemoPage, REPLAY_OFFSETS, parseOffset, replayTime, type DemoIssue, type DemoObservation, type DemoPageBundle } from '../_lib/replay';
import { readReplay } from '../_lib/source';
import { DemoContext } from './DemoContext';
import type { HistoryWindow } from '../../../hooks/useLiveQuery';
import { useDemoIssue } from './useDemoIssue';
import styles from './demo.module.css';

const subscribeToHydration = () => () => {};
const PLAYBACK_INTERVAL_MS = 500;
const REPLAY_SHORTCUTS = [-72, -48, -24, -12, -6, -3, -1, 0, 12, 24, 48];
const noActuals: DemoObservation[] = [];

/** The site's own page for this section. Its data hooks read the replay instead of the live service. */
const Section = memo(function Section({ path, assessment }: { path: string; assessment: DemoIssue['assessment'] }) {
  if (path === '/') return <ObservationOverview />;
  if (path === '/conditions') return <ConditionsOverview />;
  if (path === '/conditions/solar-events') return <SolarEvents />;
  if (path === '/aurora') return <AuroraForecast />;
  if (path === '/impacts/power-grid') return <GicExample />;
  if (path === '/impacts/satellite-drag') return <Page>
    <DragAssessmentView assessment={assessment ?? undefined} error={assessment ? undefined : 'No satellite drag assessment is available for this hour.'} />
  </Page>;
  const slug = path.slice('/conditions/'.length);
  return <ConditionProduct key={slug} product={productsBySlug[slug]} />;
});

function signedHour(hour: number) {
  return hour === 0 ? '0' : `${hour < 0 ? '−' : '+'}${Math.abs(hour)}`;
}

export default function DemoWorkspace({ bundle, sectionPath }: { bundle: DemoPageBundle | null; sectionPath: string }) {
  // The server preview must not accept input before Next's History API effects run.
  const interactive = useSyncExternalStore(subscribeToHydration, () => true, () => false);
  const router = useRouter();
  const search = useSearchParams();
  const replayOffsets = bundle?.event.replay_offsets ?? REPLAY_OFFSETS;
  const [startOffset, endOffset] = replayOffsets;
  const offset = parseOffset(search.get('offset'), replayOffsets);
  const shortcuts = new Set([startOffset, ...REPLAY_SHORTCUTS.filter(hour => hour > startOffset && hour < endOffset), endOffset]);
  const [playing, setPlaying] = useState(false);
  const [panelHeight, setPanelHeight] = useState(150);
  const panel = useRef<HTMLElement>(null);
  const playbackDeadline = useRef(0);
  const { issue, displayedOffset, error, loading, retry } = useDemoIssue(bundle, sectionPath, offset);
  const now = issue ? Date.parse(issue.as_of) : bundle ? replayTime(bundle, displayedOffset) : undefined;
  const eventId = bundle?.event.id;
  const context = useMemo(() => {
    if (!bundle || now === undefined) return null;
    const has = (path: string) => hasDemoPage(bundle.event, path);
    return {
      sectionPath, now, has, retry, actuals: issue?.actuals ?? noActuals,
      eventTime: Date.parse(bundle.event.starts_at), eventDescription: bundle.event.description,
      href: (path: string) => has(path) ? demoHref(path, bundle.event.id, displayedOffset) : path,
      read: (path: string, range?: HistoryWindow) => readReplay(issue, bundle.observations, now, path, range),
    };
  }, [bundle, sectionPath, issue, now, displayedOffset, retry]);
  const setOffset = useCallback((value: number) => {
    if (eventId) window.history.replaceState(null, '', demoHref(sectionPath, eventId, value));
  }, [eventId, sectionPath]);
  const seek = useCallback((value: number) => {
    setPlaying(false);
    setOffset(value);
  }, [setOffset]);
  const togglePlayback = () => {
    if (!playing) {
      playbackDeadline.current = performance.now() + PLAYBACK_INTERVAL_MS;
      if (offset === endOffset) setOffset(startOffset);
    }
    setPlaying(!playing);
  };
  useEffect(() => {
    if (!panel.current) return;
    const observer = new ResizeObserver(([entry]) => setPanelHeight(Math.ceil(entry.target.getBoundingClientRect().height)));
    observer.observe(panel.current);
    return () => observer.disconnect();
  }, []);
  useEffect(() => {
    if (!interactive || !bundle) return;
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.defaultPrevented || event.isComposing || event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
      if (event.key !== 'ArrowLeft' && event.key !== 'ArrowRight') return;
      const target = event.target;
      if (target instanceof HTMLElement && (target.isContentEditable ||
        target.closest('input, select, textarea, [role="slider"], .recharts-wrapper'))) return;
      event.preventDefault();
      const current = parseOffset(new URLSearchParams(window.location.search).get('offset'), replayOffsets);
      const step = event.key === 'ArrowLeft' ? -1 : 1;
      seek(parseOffset(String(current + step), replayOffsets));
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [bundle, interactive, replayOffsets, seek]);
  useEffect(() => {
    if (!playing || offset >= endOffset || !bundle || loading || error) return;
    // Time spent loading the current hour counts toward its playback interval.
    const delay = Math.max(0, Math.ceil(playbackDeadline.current - performance.now()));
    const timer = window.setTimeout(() => {
      playbackDeadline.current = performance.now() + PLAYBACK_INTERVAL_MS;
      setOffset(offset + 1);
      if (offset + 1 === endOffset) setPlaying(false);
    }, delay);
    return () => window.clearTimeout(timer);
  }, [playing, offset, bundle, endOffset, loading, error, setOffset]);
  const content = bundle && now != null ? <WorkspaceShell>
    {(error || issue?.l1_front) && <div className={styles.notices}>
      {error && <div className="state-message" role="alert">
        <p>{error.reload ? 'A new demo dataset was published. Reload to continue.' : 'The selected demo hour could not be loaded.'}</p>
        <button type="button" className="retry-button" onClick={error.reload ? () => window.location.reload() : retry}>{error.reload ? 'Reload demo' : 'Try again'}</button>
      </div>}
      {issue?.l1_front && <DemoFastL1 front={issue.l1_front} />}
    </div>}
    <Section path={sectionPath} assessment={issue?.assessment} />
  </WorkspaceShell> : <main className={styles.unavailable}><h1>Historical demo is not published yet</h1><p>The event, historical observations and model forecasts are being prepared. Return to the live site for current conditions.</p></main>;
  return <div className={styles.root} style={{ '--demo-panel-height': `${panelHeight}px` } as CSSProperties}>
    <section ref={panel} className={styles.panel} aria-label="Demo time controls">
      <div className={styles.event}>
        <strong className={styles.badge}>Demo</strong>
        {bundle && bundle.events.length > 1 ?
          <select className={styles.eventName} aria-label="Demo event" value={bundle.event.id} disabled={!interactive}
            onChange={event => {
              setPlaying(false);
              router.push(demoHref(sectionPath, event.target.value, displayedOffset));
            }}>
            {bundle.events.map(event => <option key={event.id} value={event.id}>{event.name}</option>)}
          </select> : <strong className={styles.eventName} title={bundle?.event.description}>{bundle?.event.name ?? 'Historical event replay'}</strong>}
      </div>
      {bundle && now != null ? <div className={styles.controls} aria-busy={loading}>
        <div className={styles.time}>
          <time dateTime={new Date(now).toISOString()}>{formatForecastTime(new Date(now).toISOString())} · Simulated now</time>
          <output htmlFor="demo-time">{countdown(displayedOffset)}</output>
        </div>
        <button type="button" className={styles.play} disabled={!interactive || startOffset === endOffset} aria-label={playing ? 'Pause replay' : 'Play replay'} onClick={togglePlayback}>
          {playing ? <Pause size={14} aria-hidden="true" /> : <Play size={14} aria-hidden="true" />}
        </button>
        <input id="demo-time" className={styles.scrubber} aria-label="Hours relative to event" aria-valuetext={`${countdown(offset)}, ${formatForecastTime(new Date(replayTime(bundle, offset)).toISOString())}`} type="range" disabled={!interactive} min={startOffset} max={endOffset} step={1} value={offset} onChange={event => seek(Number(event.target.value))} />
        <select className={styles.jump} aria-label="Jump to" disabled={!interactive} value={shortcuts.has(offset) ? String(offset) : ''} onChange={event => seek(Number(event.target.value))}>
          {!shortcuts.has(offset) && <option value="" disabled>Jump to…</option>}
          {[...shortcuts].map(value => <option key={value} value={value}>{value === 0 ? 'T0 · event begins' : `T${signedHour(value)} h`}</option>)}
        </select>
      </div> : <p>Demo data unavailable · Live forecasts are available on the normal site.</p>}
      <Link className={styles.exit} href={sectionPath}>Exit demo</Link>
    </section>
    {context ? <DemoContext.Provider value={context}>{content}</DemoContext.Provider> : content}
  </div>;
}
