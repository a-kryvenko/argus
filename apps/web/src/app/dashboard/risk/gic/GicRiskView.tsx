'use client';

import { useState } from 'react';
import { CartesianGrid, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { Badge } from '@/app/dashboard/_components/ui/badge';
import { Card } from '@/app/dashboard/_components/ui/card';
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from '@/app/dashboard/_components/ui/table';
import { EmptyState, Message, PageHeading, Pending } from '@/app/dashboard/_components/presentation';
import { useLiveQuery } from '@/app/live/useLiveQuery';
import { formatForecastTime } from '@/forecast/format';
import { cn } from '@/app/dashboard/_lib/classes';
import GicStationMap from './GicStationMap';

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
type ReferenceLineModel = {
  station_code: 'NUR';
  location: string;
  length_km: number;
  bearing_deg: number;
  loop_resistance_ohm: number;
  ground_resistivity_ohm_m: number;
  history_minutes: number;
  status: StationStatus;
  observed_at: string | null;
  eastward_field_v_per_km: number | null;
  induced_voltage_v: number | null;
  current_a: number | null;
  peak_30m_current_a: number | null;
  peak_30m_at: string | null;
  series: { time: string; current_a: number }[];
};
type Snapshot = { generated_at: string; stations: Station[]; reference_line?: ReferenceLineModel };

const minute = 60_000;
const historyMinutes = 360;
const screeningThreshold = 100;
const rateFormat = new Intl.NumberFormat('en-GB', { maximumFractionDigits: 1 });
const modelFormat = new Intl.NumberFormat('en-GB', { maximumSignificantDigits: 3 });
const utcClock = new Intl.DateTimeFormat('en-GB', { hour: '2-digit', minute: '2-digit', hourCycle: 'h23', timeZone: 'UTC' });
const number = (value: number | null) => value === null ? '—' : rateFormat.format(value);
const statusLabel = { fresh: 'Reporting', stale: 'Delayed', unavailable: 'Unavailable' };
const statusColor = { fresh: 'text-emerald-300', stale: 'text-amber-300', unavailable: 'text-slate-400' };

function HistoryChart({ values, generatedAt, minutes, height, label, unit, format, threshold }: {
  values: Map<number, number>; generatedAt: string; minutes: number; height: number;
  label: string; unit: string; format: Intl.NumberFormat; threshold?: number;
}) {
  const end = Math.floor(Date.parse(generatedAt) / minute) * minute;
  const start = end - minutes * minute;
  const history = Array.from({ length: minutes + 1 }, (_, index) => {
    const time = start + index * minute;
    return {
      time,
      value: values.get(time) ?? null,
      isolated: values.has(time) && !values.has(time - minute) && !values.has(time + minute),
    };
  });

  return <ResponsiveContainer width="100%" height={height} minWidth={0}>
    <LineChart data={history} margin={{ top: 14, right: 16, bottom: 6, left: 0 }}>
      <CartesianGrid vertical={false} stroke="#2a3745" />
      <XAxis dataKey="time" type="number" domain={[start, end]} tickCount={5} tickFormatter={time => utcClock.format(time)}
        tick={{ fill: '#96a8ba', fontSize: 11 }} tickLine={false} axisLine={false} minTickGap={24} />
      <YAxis width={48} domain={[0, 'auto']} tickFormatter={value => format.format(value)}
        tick={{ fill: '#96a8ba', fontSize: 11 }} tickLine={false} axisLine={false} />
      <Tooltip labelFormatter={time => `${utcClock.format(Number(time))} UTC`}
        formatter={value => [`${format.format(Number(value))} ${unit}`, label]}
        contentStyle={{ background: '#17222f', borderColor: '#354658', borderRadius: 4 }} />
      {threshold !== undefined && <ReferenceLine y={threshold} stroke="#f1c777" strokeDasharray="4 4" />}
      <Line dataKey="value" type="linear" stroke="#79b9e6" strokeWidth={1.7} connectNulls={false}
        dot={({ cx, cy, payload }: { cx?: number; cy?: number; payload?: { isolated: boolean } }) =>
          payload?.isolated && cx != null && cy != null ? <circle cx={cx} cy={cy} r={2} fill="#79b9e6" /> : <g />}
        isAnimationActive={false} />
    </LineChart>
  </ResponsiveContainer>;
}

function StationHistory({ station, generatedAt }: { station: Station; generatedAt: string }) {
  if (!station.series.length) {
    return <EmptyState title="No usable measurements" description="This station has no one-minute changes in the last six hours." />;
  }
  return <HistoryChart values={new Map(station.series.map(point => [Date.parse(point.time), point.nt_per_min]))}
    generatedAt={generatedAt} minutes={historyMinutes} height={265} label="dB/dt" unit="nT/min" format={rateFormat} threshold={screeningThreshold} />;
}

function GicReferenceLine({ model, generatedAt, failed }: {
  model?: ReferenceLineModel; generatedAt?: string; failed: boolean;
}) {
  const modelStatus = model?.status ?? 'unavailable';
  const status = failed && modelStatus === 'fresh' ? 'stale' : modelStatus;
  const estimate = status === 'fresh' ? model : undefined;
  const peak = failed ? undefined : model;
  const showHistory = model && generatedAt && model.series.length > 0;
  const outputs = [
    { label: 'Estimated current magnitude', value: estimate?.current_a, unit: 'A', time: estimate?.observed_at },
    { label: '30-minute peak current', value: peak?.peak_30m_current_a, unit: 'A', time: peak?.peak_30m_at },
    { label: 'Induced voltage', value: estimate?.induced_voltage_v, unit: 'V' },
    { label: 'Eastward electric field', value: estimate?.eastward_field_v_per_km, unit: 'V/km' },
  ];

  return <section aria-labelledby="gic-reference-line">
    <Card className="min-w-0 space-y-4 p-4 sm:p-5">
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div>
          <h2 id="gic-reference-line" className="font-semibold">Nurmijärvi reference line</h2>
          <p className="mt-1 text-xs text-muted-foreground">
            {model?.location ?? 'Nurmijärvi, Finland'} · Illustrative transmission corridor
          </p>
        </div>
        <Badge variant="outline" role="status" className={statusColor[status]}>
          {status === 'fresh' ? 'Estimate available' : statusLabel[status]}
        </Badge>
      </div>
      <div className={cn('grid gap-4', showHistory && 'xl:grid-cols-[minmax(0,1fr)_minmax(0,1fr)]')}>
        <dl className="grid grid-cols-2 gap-3 self-start">
          {outputs.map(({ label, value, unit, time }) => <div key={label} className="min-w-0 rounded border bg-background/40 p-3">
            <dt className="text-xs text-muted-foreground">{label}</dt>
            <dd className="mt-1 text-xl font-semibold tabular-nums">{value == null ? '—' : <>{modelFormat.format(value)} <span className="text-xs font-normal text-muted-foreground">{unit}</span></>}</dd>
            {time && <dd className="mt-1 text-xs text-muted-foreground"><time dateTime={time}>{formatForecastTime(time)}</time></dd>}
          </div>)}
        </dl>
        {showHistory && <div className="min-w-0">
          <h3 className="text-xs font-medium">Modelled current · Last {historyMinutes / 60} hours · A · UTC</h3>
          <HistoryChart values={new Map(model.series.map(point => [Date.parse(point.time), point.current_a]))}
            generatedAt={generatedAt} minutes={historyMinutes} height={166} label="Modelled current" unit="A" format={modelFormat} />
        </div>}
      </div>
      {status !== 'fresh' && <p className="text-xs text-muted-foreground">
        {status === 'stale' ? 'Waiting for a recent estimate. Any history shown is from the last available observations.' : `An estimate needs ${model ? model.history_minutes / 60 : 6} consecutive hours of usable NUR magnetometer observations.`}
      </p>}
      {model && <dl className="flex flex-wrap gap-x-5 gap-y-2 border-t pt-3 text-xs">
        <div><dt className="text-muted-foreground">Reference corridor</dt><dd className="mt-1">{model.length_km} km east–west ({model.bearing_deg}°)</dd></div>
        <div><dt className="text-muted-foreground">Loop resistance</dt><dd className="mt-1">{model.loop_resistance_ohm} Ω</dd></div>
        <div><dt className="text-muted-foreground">Uniform ground resistivity</dt><dd className="mt-1">{modelFormat.format(model.ground_resistivity_ohm_m)} Ω·m</dd></div>
        <div><dt className="text-muted-foreground">Continuous input window</dt><dd className="mt-1">{model.history_minutes / 60} h</dd></div>
      </dl>}
    </Card>
  </section>;
}

export default function GicRiskView() {
  const { data, failed, loading } = useLiveQuery<Snapshot>('/dashboard/risk/gic');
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
    <PageHeading title="GIC risk for European power lines"
      description="Estimate geomagnetically induced current for one reference line and compare geomagnetic conditions at European magnetometers." />
    {loading && <Pending label="Loading European magnetometer observations…" />}
    {failed && <Message>{data ? 'Refresh failed. The last available observation history is shown.' : 'Magnetometer data could not be loaded. Retrying automatically.'}</Message>}
    {!loading && <GicReferenceLine model={data?.reference_line} generatedAt={data?.generated_at} failed={failed} />}
    {data && <>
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
          <dd className={cn('text-2xl font-semibold tabular-nums', aboveThreshold.length > 0 && 'text-amber-300')}>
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
        <Table>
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
              <TableCell className={cn('pr-4 text-right tabular-nums sm:pr-5 lg:pr-2', (station.peak_30m_nt_per_min ?? 0) >= screeningThreshold && 'font-medium text-amber-300')}>
                <span title={station.peak_30m_at ? formatForecastTime(station.peak_30m_at) : undefined}>{number(station.peak_30m_nt_per_min)}</span>
              </TableCell>
              <TableCell className="hidden pr-5 text-right text-xs tabular-nums lg:table-cell">{observed ?? '—'}</TableCell>
            </TableRow>;
          })}</TableBody>
        </Table>
      </Card>
    </>}
    <details className="rounded border bg-card p-4 text-sm">
      <summary className="cursor-pointer font-medium">Method and data sources</summary>
      <div className="mt-3 space-y-2 leading-relaxed text-muted-foreground">
        <p>The reference model estimates the electric field from one-minute NUR magnetic measurements and a uniform ground model. Positive field values point east. Assuming the field is uniform along the corridor, its magnitude times the line length gives the induced voltage. Dividing voltage by loop resistance gives the current magnitude. The resistivity follows an effective conductivity from a regional event study.</p>
        <p>Station dB/dt is the magnitude of the horizontal magnetic field change between consecutive minutes. The {screeningThreshold} nT/min reference flags rapid changes. The 30-minute peaks use available samples, and gaps in the charts indicate missing values. Reporting windows follow each provider’s publishing cadence.</p>
        <ul className="flex flex-wrap gap-x-4 gap-y-1">
          {sources.map(source => <li key={source.url}><a className="text-primary hover:underline" href={source.url}>{source.name}</a> · <a className="hover:underline" href={source.license_url}>{source.license}</a></li>)}
          <li><a className="text-primary hover:underline" href="https://doi.org/10.1029/2006SW000229">Nurmijärvi conductivity study</a></li>
          <li><a className="text-primary hover:underline" href="https://doi.org/10.1029/2023JA031804">dB/dt threshold study</a></li>
          <li><a className="text-primary hover:underline" href="https://swe.ssa.esa.int/pow_pow">ESA power grid products</a></li>
          <li><a className="text-primary hover:underline" href="https://www.naturalearthdata.com/downloads/50m-physical-vectors/">Natural Earth basemap</a></li>
        </ul>
      </div>
    </details>
  </>;
}
