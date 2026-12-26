'use client';
import { chartColor } from '@/components/chartTheme';
import { formatShortTime } from '@/forecast/format';
import { nextCmeArrival, predictedCmeArrivals, type CmeArrival } from '@/forecast/outlook';
import type { QueryResult } from '@/hooks/useLiveQuery';
import { useWidth } from '@/hooks/useWidth';
import { hourAtX, PLOT_LEFT, PLOT_RIGHT, timeTicks, timeToX, type TimeWindow } from '@/timeline/timeline';
import styles from './conditions.module.css';
import { Row, type RowContext } from './ProductRows';

/** `observed_at` is when the CME left the Sun; a model run without a matching observation has none. */
export type CmeEvent = CmeArrival & { observed_at: string | null; arrival_window_start: string | null; arrival_window_end: string | null };
export type EventRelease = { issue_time: string; events: CmeEvent[] };

const leftAt = (event: CmeEvent) => Date.parse(event.observed_at ?? event.arrival_at!);

/** CMEs with a predicted Earth arrival, on their way during the visible period. */
export function visibleCmes(events: CmeEvent[], window: TimeWindow): CmeEvent[] {
  return predictedCmeArrivals(events).filter(event => Date.parse(event.arrival_at!) >= window.from && leftAt(event) <= window.to);
}

const LANE = 20;

export default function EventsRow({ release, cmes, window, hover, onHover }: Pick<RowContext, 'window' | 'hover' | 'onHover'> & {
  release: QueryResult<EventRelease>; cmes: CmeEvent[];
}) {
  const [element, width] = useWidth<HTMLDivElement>();
  const next = release.data && nextCmeArrival(release.data.events, release.data.issue_time);
  const summary = next ? `Next CME arrival ${formatShortTime(next.arrival_at!)}`
    : release.data ? 'No CME arrivals expected' : release.failed ? 'Forecast unavailable' : 'Loading forecast…';
  const height = Math.max(56, cmes.length * LANE + 16);
  const right = width - PLOT_RIGHT;
  return <Row href="/conditions/solar-events" title="Solar events" label={<p className={styles.note}>{summary}{next?.glancing_blow ? ', a glancing blow' : ''}</p>}>
    <div ref={element} style={{ minHeight: height }}>{window && <svg className={styles.events} height={height} role="img" aria-label={`CMEs from the Sun to Earth. ${summary}.`}
      onPointerMove={event => onHover(hourAtX(event.clientX - event.currentTarget.getBoundingClientRect().left, window, width))}
      onPointerLeave={event => { if (event.pointerType === 'mouse') onHover(undefined); }}>
      <rect x={PLOT_LEFT} width={timeToX(window.now, window, width) - PLOT_LEFT} height={height} fill={chartColor.past} />
      {timeTicks(window, width, 64).map(time => <line key={time} x1={timeToX(time, window, width)} x2={timeToX(time, window, width)} y2={height} stroke={chartColor.grid} />)}
      {cmes.map((event, lane) => {
        const x = (time: number) => Math.min(right, Math.max(PLOT_LEFT, timeToX(time, window, width)));
        const y = 8 + LANE / 2 + lane * LANE;
        const departure = leftAt(event), arrival = Date.parse(event.arrival_at!);
        return <g key={event.event_id} data-cme={event.event_id}>
          {event.arrival_window_start && event.arrival_window_end && <rect x={x(Date.parse(event.arrival_window_start))} y={y - 6} rx={3} height={12} fill={chartColor.arrival} opacity={.2}
            width={Math.max(0, x(Date.parse(event.arrival_window_end)) - x(Date.parse(event.arrival_window_start)))} />}
          <line x1={x(departure)} x2={x(arrival)} y1={y} y2={y} stroke={chartColor.arrival} strokeWidth={1.5} />
          {event.observed_at && departure >= window.from && <circle cx={x(departure)} cy={y} r={3.5} fill={chartColor.surface} stroke={chartColor.arrival} strokeWidth={1.5} />}
          {arrival <= window.to && <path d={`M${x(arrival) - 5} ${y - 5}L${x(arrival) + 4} ${y}L${x(arrival) - 5} ${y + 5}Z`} fill={chartColor.arrival} />}
        </g>;
      })}
      <line x1={timeToX(window.now, window, width)} x2={timeToX(window.now, window, width)} y2={height} stroke={chartColor.now} />
      {release.data && !cmes.length && <text x={(PLOT_LEFT + right) / 2} y={height / 2 + 4} textAnchor="middle">No CME arrivals in this period</text>}
      {hover !== undefined && <line x1={timeToX(hover, window, width)} x2={timeToX(hover, window, width)} y2={height} stroke={chartColor.cursor} strokeWidth={1.5} />}
    </svg>}</div>
  </Row>;
}
