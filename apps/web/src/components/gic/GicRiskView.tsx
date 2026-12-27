'use client';

import { useState } from 'react';
import { Card } from '@/app/dashboard/_components/ui/card';
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from '@/app/dashboard/_components/ui/table';
import { EmptyState, Message, Pending } from '@/app/dashboard/_components/presentation';
import { PageAction, PageHeader } from '@/components/ui/Page';
import { formatForecastTime } from '@/forecast/format';
import { cn } from '@/app/dashboard/_lib/classes';
import referenceRiskModel from '../../../../../configs/models/gic-reference-line-v1.json';
import GicForecastView from './GicForecastView';
import GicReferenceLine, { referenceLineMethod, type ReferenceLineSnapshot } from './GicReferenceLine';
import HistoryChart, { historyMinutes, utcClock } from './HistoryChart';
import GicStationMap from './GicStationMap';
import type { GicOutlook } from './gicOutlook';
import { useGicOutlook, type GicEndpoint } from './useGicOutlook';

type Source = { name: string; url: string; license: string; license_url: string };
type Rate = { time: string; nt_per_min: number };
type StationStatus = 'fresh' | 'stale' | 'unavailable';
type Station = {
  code: string;
  name: string;
  country: string;
  latitude: number;
  longitude: number;
  source: Source;
  status: StationStatus;
  observed_at: string | null;
  current_nt_per_min: number | null;
  peak_30m_nt_per_min: number | null;
  peak_30m_at: string | null;
  series: Rate[];
};
type Snapshot = ReferenceLineSnapshot & { stations: Station[]; outlook?: GicOutlook | null };

const screeningThreshold = 100;
const rateFormat = new Intl.NumberFormat('en-GB', { maximumFractionDigits: 1 });
const number = (value: number | null) => value === null ? '—' : rateFormat.format(value);
const statusLabel = { fresh: 'Reporting', stale: 'Delayed', unavailable: 'Unavailable' };
const statusColor = { fresh: 'text-status-ok', stale: 'text-status-watch', unavailable: 'text-muted-foreground' };

function StationHistory({ station, generatedAt }: { station: Station; generatedAt: string }) {
  if (!station.series.length) {
    return <EmptyState title="No usable measurements" description="This station has no one-minute changes in the last six hours." />;
  }
  return <HistoryChart values={new Map(station.series.map(point => [Date.parse(point.time), point.nt_per_min]))}
    generatedAt={generatedAt} minutes={historyMinutes} height={265} label="dB/dt" unit="nT/min" format={rateFormat} threshold={screeningThreshold} />;
}

export default function GicRiskView({ endpoint }: { endpoint: GicEndpoint }) {
  const { snapshot: { data, failed, loading, archived }, outlook } = useGicOutlook<Snapshot>(endpoint);
  const [selectedCode, setSelectedCode] = useState<string>();
  const stations = (data?.stations ?? []).map(station => failed
    ? { ...station, status: station.status === 'fresh' ? 'stale' as const : station.status, current_nt_per_min: null, peak_30m_nt_per_min: null, peak_30m_at: null }
    : station);
  const current = stations.filter(station => station.status === 'fresh');
  const recentPeaks = stations.filter(station => station.peak_30m_nt_per_min !== null);
  const strongest = recentPeaks.reduce<Station | undefined>((peak, station) =>
    !peak || (station.peak_30m_nt_per_min ?? 0) > (peak.peak_30m_nt_per_min ?? 0) ? station : peak, undefined);
  const aboveThreshold = recentPeaks.filter(station => (station.peak_30m_nt_per_min ?? 0) >= screeningThreshold);
  const selected = stations.find(station => station.code === selectedCode) ?? strongest ?? stations.find(station => station.series.length) ?? stations[0];
  const sources = [...new Map(stations.map(station => [station.source.url, station.source])).values()];

  return <>
    {endpoint === '/risk/gic'
      ? <PageHeader title="Power grid"
        description={`Reference example: estimated geomagnetically induced current in an illustrative western Montana transmission line${archived ? '.' : ', with live magnetometer observations.'}`}
        actions={<PageAction href="/access">Get access</PageAction>} />
      : <PageHeader title="GIC risk"
        description="Estimated geomagnetically induced current in the reference western Montana line, with live magnetometer observations." />}
    {/* The replay knows the current that followed, so its chart shows it beside the forecast. */}
    <GicForecastView outlook={outlook} station={referenceRiskModel.provenance.magnetometer.name} showCurrent={archived} />
    {loading && <Pending label="Loading magnetometer observations…" />}
    {failed && <Message>{data ? 'Refresh failed. The last available observation history is shown.' : 'Magnetometer data could not be loaded. Retrying automatically.'}</Message>}
    {!loading && <GicReferenceLine snapshot={data} failed={failed} />}
    {/* The replay's archive has no European stations. */}
    {data && !archived && <>
      <dl className="grid gap-4 md:grid-cols-3">
        <Card className="space-y-1.5 p-4 shadow-none">
          <dt className="text-xs text-muted-foreground">Reporting stations</dt>
          <dd className="text-2xl font-semibold tabular-nums">{current.length} <span className="text-sm font-normal text-muted-foreground">/ {stations.length}</span></dd>
          <dd className="text-xs text-muted-foreground">{formatForecastTime(data.generated_at)}</dd>
        </Card>
        <Card className="space-y-1.5 p-4 shadow-none">
          <dt className="text-xs text-muted-foreground">Highest 30-minute peak</dt>
          <dd className="text-2xl font-semibold tabular-nums">{number(strongest?.peak_30m_nt_per_min ?? null)} <span className="text-sm font-normal text-muted-foreground">nT/min</span></dd>
          <dd className="text-xs text-muted-foreground">{strongest ? `${strongest.name} · ${strongest.country}` : 'No recent station measurements'}</dd>
        </Card>
        <Card className="space-y-1.5 p-4 shadow-none">
          <dt className="text-xs text-muted-foreground">Stations at or above {screeningThreshold} nT/min</dt>
          <dd className={cn('text-2xl font-semibold tabular-nums', aboveThreshold.length > 0 && 'text-status-watch')}>
            {recentPeaks.length ? aboveThreshold.length : '—'} <span className="text-sm font-normal text-muted-foreground">{recentPeaks.length > 0 && `/ ${recentPeaks.length}`}</span>
          </dd>
          <dd className="text-xs text-muted-foreground">30-minute screening window</dd>
        </Card>
      </dl>

      {selected && <div className="grid gap-4 lg:grid-cols-[minmax(0,2fr)_minmax(0,3fr)]">
        <Card className="min-w-0 p-4 shadow-none sm:p-5">
          <h2 className="font-semibold">European station coverage</h2>
          <ul className="my-2 flex flex-wrap gap-x-3 gap-y-1 text-xs text-muted-foreground">
            {(Object.keys(statusLabel) as StationStatus[]).map(status => <li key={status} className="flex items-center gap-1.5">
              <span className={cn('size-1.5 rounded-full bg-current', statusColor[status])} aria-hidden="true" />{statusLabel[status]}
            </li>)}
          </ul>
          <GicStationMap stations={stations} selectedCode={selected.code} onSelect={setSelectedCode} />
        </Card>
        <Card className="min-w-0 p-4 shadow-none sm:p-5">
          <h2 className="font-semibold">{selected.name} · {selected.code}</h2>
          <p className="my-2 text-xs text-muted-foreground">Horizontal magnetic field change · Last 6 hours · nT/min · UTC</p>
          <StationHistory station={selected} generatedAt={data.generated_at} />
        </Card>
      </div>}

      <Card className="min-w-0 shadow-none">
        <h2 className="px-4 pt-4 pb-2 font-semibold sm:px-5">Station observations</h2>
        <Table label="Station observations">
          <TableHeader><TableRow>
            <TableHead scope="col" className="pl-4 sm:pl-5">Station</TableHead>
            <TableHead scope="col" className="hidden lg:table-cell">Country</TableHead>
            <TableHead scope="col" className="hidden lg:table-cell">Data status</TableHead>
            <TableHead scope="col" className="text-right">Latest (nT/min)</TableHead>
            <TableHead scope="col" className="pr-4 text-right sm:pr-5 lg:pr-2">30 min peak (nT/min)</TableHead>
            <TableHead scope="col" className="hidden pr-5 text-right lg:table-cell">Observed (UTC)</TableHead>
          </TableRow></TableHeader>
          <TableBody>{stations.map(station => {
            const observed = station.observed_at && <time dateTime={station.observed_at} title={formatForecastTime(station.observed_at)}>
              {utcClock.format(new Date(station.observed_at))}
            </time>;
            return <TableRow key={station.code} data-state={selected?.code === station.code ? 'selected' : undefined}>
              <TableCell className="pl-4 sm:pl-5">
                <button type="button" className="text-left text-primary hover:underline" aria-pressed={selected?.code === station.code}
                  onClick={() => setSelectedCode(station.code)}>{station.name} <span className="text-xs text-muted-foreground">{station.code}</span></button>
                <p className="mt-0.5 text-xs text-muted-foreground lg:hidden">
                  {station.country} · <span className={statusColor[station.status]}>{statusLabel[station.status]}</span>{observed && <> · {observed} UTC</>}
                </p>
              </TableCell>
              <TableCell className="hidden lg:table-cell">{station.country}</TableCell>
              <TableCell className={cn('hidden whitespace-nowrap text-xs lg:table-cell', statusColor[station.status])}>{statusLabel[station.status]}</TableCell>
              <TableCell className="text-right tabular-nums">{number(station.current_nt_per_min)}</TableCell>
              <TableCell className={cn('pr-4 text-right tabular-nums sm:pr-5 lg:pr-2', (station.peak_30m_nt_per_min ?? 0) >= screeningThreshold && 'font-medium text-status-watch')}>
                <span title={station.peak_30m_at ? formatForecastTime(station.peak_30m_at) : undefined}>{number(station.peak_30m_nt_per_min)}</span>
              </TableCell>
              <TableCell className="hidden pr-5 text-right text-xs tabular-nums lg:table-cell">{observed ?? '—'}</TableCell>
            </TableRow>;
          })}</TableBody>
        </Table>
      </Card>
    </>}
    <details className="rounded-lg border bg-card p-4 text-sm">
      <summary className="cursor-pointer font-medium">Method and data sources</summary>
      <div className="mt-3 space-y-2 leading-relaxed text-muted-foreground">
        <p>{referenceLineMethod}</p>
        {!archived && <p>Station dB/dt is the magnitude of the horizontal magnetic field change between consecutive minutes. The {screeningThreshold} nT/min reference flags rapid changes. The 30-minute peaks use available samples, and gaps in the charts indicate missing values. Reporting windows follow each provider’s publishing cadence.</p>}
        <ul className="flex flex-wrap gap-x-4 gap-y-1">
          {sources.map(source => <li key={source.url}><a className="text-primary hover:underline" href={source.url}>{source.name}</a> · <a className="hover:underline" href={source.license_url}>{source.license}</a></li>)}
          {!archived && <>
            <li><a className="text-primary hover:underline" href="https://doi.org/10.1029/2023JA031804">dB/dt threshold study</a></li>
            <li><a className="text-primary hover:underline" href="https://swe.ssa.esa.int/pow_pow">ESA power grid products</a></li>
            <li><a className="text-primary hover:underline" href="https://www.naturalearthdata.com/downloads/50m-physical-vectors/">Natural Earth basemap</a></li>
          </>}
          <li><a className="text-primary hover:underline" href="/api/v1/risk/gic">GIC risk API (JSON)</a></li>
        </ul>
      </div>
    </details>
  </>;
}
