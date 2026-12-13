'use client';

import { resolveTokens } from '../chartTheme';
import { useEffect, useRef } from 'react';
import { cn } from '@/app/dashboard/_lib/classes';
import land from './europe-land.json';

type Status = 'fresh' | 'stale' | 'unavailable';
type MapStation = {
  code: string;
  name: string;
  latitude: number;
  longitude: number;
  status: Status;
};

const width = 860;
const height = 530;
const [west, south, east, north] = land.bounds;
const colors = { fresh: 'bg-emerald-300', stale: 'bg-amber-300', unavailable: 'bg-slate-500' };
const labels = { fresh: 'Reporting', stale: 'Delayed', unavailable: 'Unavailable' };

function project(longitude: number, latitude: number) {
  return { x: (longitude - west) / (east - west), y: (north - latitude) / (north - south) };
}

export default function GicStationMap({ stations, selectedCode, onSelect }: {
  stations: MapStation[];
  selectedCode?: string;
  onSelect: (code: string) => void;
}) {
  const canvas = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const context = canvas.current?.getContext('2d');
    if (!context) return;
    // Canvas cannot read CSS variables, so the map resolves its theme colours once.
    const color = (token: string) => resolveTokens(`var(${token})`, canvas.current!);

    context.clearRect(0, 0, width, height);
    context.lineWidth = 1.5;
    context.strokeStyle = color('--color-border-subtle');
    context.beginPath();
    for (const longitude of [-20, -10, 0, 10, 20, 30, 40]) {
      const x = project(longitude, 0).x * width;
      context.moveTo(x, 0);
      context.lineTo(x, height);
    }
    for (const latitude of [30, 40, 50, 60, 70, 80]) {
      const y = project(0, latitude).y * height;
      context.moveTo(0, y);
      context.lineTo(width, y);
    }
    context.stroke();

    context.beginPath();
    for (const [start, ...rest] of land.rings) {
      const first = project(start[0], start[1]);
      context.moveTo(first.x * width, first.y * height);
      for (const [longitude, latitude] of rest) {
        const point = project(longitude, latitude);
        context.lineTo(point.x * width, point.y * height);
      }
      context.closePath();
    }
    context.fillStyle = color('--color-surface-raised');
    context.strokeStyle = color('--color-border-strong');
    context.fill('evenodd');
    context.stroke();
  }, []);

  return (
    <div role="group" aria-label="European magnetometer station map" className="relative h-[265px] overflow-hidden rounded bg-[var(--color-bg-sunken)]">
      <div className="relative mx-auto h-full max-w-[430px]">
        <canvas ref={canvas} width={width} height={height} className="block size-full" aria-hidden="true" />
        {stations.map(station => {
          const { x, y } = project(station.longitude, station.latitude);
          if (x < 0 || x > 1 || y < 0 || y > 1) return null;
          const selected = station.code === selectedCode;
          const label = `${station.name} (${station.code}) · ${labels[station.status]}`;
          return (
            <button key={station.code} type="button" title={label} aria-label={label} aria-pressed={selected}
              onClick={() => onSelect(station.code)} style={{ left: `${x * 100}%`, top: `${y * 100}%` }}
              className={cn('absolute grid size-6 -translate-x-1/2 -translate-y-1/2 place-items-center rounded-full hover:z-20 focus-visible:z-20', selected && 'z-10')}>
              <span aria-hidden="true" className={cn('size-2.5 rounded-full border border-[var(--color-bg-sunken)]', colors[station.status], selected && 'ring-2 ring-primary')} />
            </button>
          );
        })}
      </div>
    </div>
  );
}
