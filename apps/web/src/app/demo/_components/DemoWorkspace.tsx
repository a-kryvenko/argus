'use client';
import { memo, useCallback, useEffect, useMemo, useRef, useState, useSyncExternalStore, type CSSProperties } from 'react';
import Link from 'next/link';
import { usePathname, useSearchParams } from 'next/navigation';
import WorkspaceShell from '../../../components/WorkspaceShell';
import ForecastBoard from '../../../components/ForecastBoard';
import DensityScenario from './DensityScenario';
import DemoCME from './DemoCME';
import DemoFastL1 from './DemoFastL1';
import DemoGicRisk from './DemoGicRisk';
import { products, productsBySlug } from '../../../forecast/products';
import { formatForecastTime } from '../../../forecast/format';
import { countdown, demoHref, LEGACY_REPLAY_OFFSETS, parseOffset, replayTime, type DemoPageBundle } from '../_lib/replay';
import { DemoContext } from './DemoContext';
import { useDemoIssue } from './useDemoIssue';
import styles from './demo.module.css';
import forecastStyles from '../../../components/forecast.module.css';

const subscribeToHydration = () => () => {};
const PLAYBACK_INTERVAL_MS = 500;
const REPLAY_SHORTCUTS = [-72, -48, -24, -12, -6, -3, -1, 0, 12, 24, 48];
const ReplayForecastBoard = memo(ForecastBoard);
const ReplayDensityScenario = memo(DensityScenario);
const ReplayCME = memo(DemoCME);
const ReplayGicRisk = memo(DemoGicRisk);

function signedHour(hour: number) {
  return hour === 0 ? '0' : `${hour < 0 ? '−' : '+'}${Math.abs(hour)}`;
}

export default function DemoWorkspace({ bundle, sectionPath }: { bundle: DemoPageBundle | null; sectionPath: string }) {
  // The server preview must not accept input before Next's History API effects run.
  const interactive = useSyncExternalStore(subscribeToHydration, () => true, () => false);
  const pathname = usePathname();
  const search = useSearchParams();
  const replayOffsets = bundle?.replay_offsets ?? LEGACY_REPLAY_OFFSETS;
  const [startOffset, endOffset] = replayOffsets;
  const offset = parseOffset(search.get('offset'), replayOffsets);
  const shortcuts = new Set([startOffset, ...REPLAY_SHORTCUTS.filter(hour => hour > startOffset && hour < endOffset), endOffset]);
  const [playing, setPlaying] = useState(false);
  const [showFuture, setShowFuture] = useState(true);
  const [panelHeight, setPanelHeight] = useState(150);
  const panel = useRef<HTMLElement>(null);
  const playbackDeadline = useRef(0);
  const { issue, displayedOffset, error, loading, retry } = useDemoIssue(bundle, sectionPath, offset);
  const now = bundle ? replayTime(bundle, displayedOffset) : undefined;
  const href = useCallback((path: string) => demoHref(path, displayedOffset), [displayedOffset]);
  const context = useMemo(() => bundle && now != null
    ? { bundle, now, offset: displayedOffset, showFuture, href } : null, [bundle, now, displayedOffset, showFuture, href]);
  const setOffset = useCallback((value: number) => {
    const params = new URLSearchParams(window.location.search);
    params.set('offset', String(value));
    window.history.replaceState(null, '', `${pathname}?${params}`);
  }, [pathname]);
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
  const availableProducts = products.filter(product => bundle && product.slug in bundle.available_variables_by_product);
  const selectedProduct = bundle?.product ? productsBySlug[bundle.product] : undefined;
  const catalog = sectionPath === '/forecast';
  const density = sectionPath === '/risk/drag';
  const gic = sectionPath === '/risk/gic';
  const solarEvents = sectionPath === '/forecast/solar-events';
  const eventReport = issue?.solarEvents ?? null;
  const forecast = issue?.forecast ?? null;
  const forecastResource = useMemo(() => ({ data: forecast, error: forecast ? null : 'No demo release is available at this time.', retry }), [forecast, retry]);
  const title = solarEvents ? 'Historical solar events · CME' : density ? 'Drag risk' : gic ? 'GIC risk' : catalog ? 'Demo forecast products' : sectionPath === '/' ? 'Forecast overview' : selectedProduct?.title ?? 'Forecast unavailable';
  const content = bundle && now != null ? <WorkspaceShell section={title}>
    <main id="forecast-content" className={forecastStyles.page}>
      <div className={forecastStyles.pageHeading}><div><h1>{title}</h1><p>{bundle.event.description}</p></div></div>
      {error && <div className="state-message" role="alert">
        <p>{error.reload ? 'A new demo dataset was published. Reload to continue.' : 'The selected demo hour could not be loaded.'}</p>
        <button type="button" className="retry-button" onClick={error.reload ? () => window.location.reload() : retry}>{error.reload ? 'Reload demo' : 'Try again'}</button>
      </div>}
      {(gic || selectedProduct?.slug === 'geomagnetic-activity') && issue?.l1Front && <DemoFastL1 front={issue.l1Front} />}
      {solarEvents ? <ReplayCME report={eventReport} /> : density ? <>
        <label className={styles.toggle}><input type="checkbox" disabled={!interactive} checked={showFuture} onChange={event => setShowFuture(event.target.checked)} />Show actual future values</label>
        <ReplayDensityScenario scenario={bundle.density_scenario ?? null} releases={issue?.densityReleases} now={now} eventTime={Date.parse(bundle.event.starts_at)} showFuture={showFuture} interactive={interactive} />
        <ReplayCME report={eventReport} compact />
      </> : gic ? <>
        <label className={styles.toggle}><input type="checkbox" disabled={!interactive} checked={showFuture} onChange={event => setShowFuture(event.target.checked)} />Show actual future values</label>
        <ReplayGicRisk forecast={forecast} now={now} gic={issue?.gic} showFuture={showFuture} />
      </> : catalog ? <div className={forecastStyles.catalogGrid}><Link href={href('/forecast/solar-events')} className={forecastStyles.productCard}><h2>Solar events · CME</h2><p>Historical ENLIL arrivals and conditional speed scenarios.</p><span>Explore demo forecast →</span></Link>{availableProducts.map(product => <Link key={product.slug} href={href(`/forecast/${product.slug}`)} className={forecastStyles.productCard}><h2>{product.title}</h2><p>{product.description}</p><span>Explore demo forecast →</span></Link>)}</div> : <>
        <nav className={forecastStyles.variableTabs} aria-label="Demo forecast products">{availableProducts.map(product => <Link className={forecastStyles.headingLink} key={product.slug} href={href(`/forecast/${product.slug}`)} aria-current={selectedProduct?.slug === product.slug ? 'page' : undefined}>{product.title}</Link>)}</nav>
        <label className={styles.toggle}><input type="checkbox" disabled={!interactive} checked={showFuture} onChange={event => setShowFuture(event.target.checked)} />Show actual future values</label>
        {selectedProduct && <ReplayForecastBoard key={selectedProduct.slug} product={selectedProduct} resource={forecastResource} />}
      </>}
    </main>
  </WorkspaceShell> : <main className={styles.unavailable}><h1>Historical demo is not published yet</h1><p>The event, historical observations and model forecasts are being prepared. Return to the live site for current conditions.</p></main>;
  return <div className={styles.root} style={{ '--demo-panel-height': `${panelHeight}px` } as CSSProperties}>
    <section ref={panel} className={styles.panel} aria-label="Demo time controls">
      <div className={styles.top}><div className={styles.event}><strong className={styles.badge}>DEMO</strong><strong>{bundle?.event.name ?? 'Historical event replay'}</strong>{bundle && <span>Event begins: {formatForecastTime(bundle.event.starts_at)}</span>}</div><Link className={styles.exit} href={sectionPath}>Exit demo</Link></div>
      {bundle && now != null ? <>
        <div className={styles.time}><time dateTime={new Date(now).toISOString()}>{formatForecastTime(new Date(now).toISOString())} · Simulated now</time><output htmlFor="demo-time">{countdown(displayedOffset)}</output></div>
        <div className={styles.range}><span>T{signedHour(startOffset)} h</span><input id="demo-time" aria-label="Hours relative to event" aria-valuetext={`${countdown(offset)}, ${formatForecastTime(new Date(replayTime(bundle, offset)).toISOString())}`} type="range" disabled={!interactive} min={startOffset} max={endOffset} step={1} value={offset} onChange={event => seek(Number(event.target.value))} /><span>T{signedHour(endOffset)} h</span></div>
        <div className={styles.controls}>
          <button disabled={!interactive || startOffset === endOffset} aria-label={playing ? 'Pause replay' : 'Play replay'} onClick={togglePlayback}>{playing ? 'Pause' : 'Play'}</button>
          {[...shortcuts].map(value =>
            <button key={value} disabled={!interactive} aria-pressed={offset === value} onClick={() => seek(value)}>
              {value === 0 ? 'T0' : `${signedHour(value)}h`}
            </button>
          )}
          <span className={styles.loadingStatus} role="status">{loading ? 'Loading the selected demo hour…' : null}</span>
        </div>
      </> : <p>Demo data unavailable · Live forecasts are available on the normal site.</p>}
    </section>
    {context ? <DemoContext.Provider value={context}>{content}</DemoContext.Provider> : content}
  </div>;
}
