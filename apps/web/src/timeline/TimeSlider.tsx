'use client';
import { useState, useTransition } from 'react';
import { formatForecastTime } from '../forecast/format';
import styles from './timeline.module.css';

/** A time that can be inspected, with its distance from the present or the release, e.g. "+12 hours". */
export type Moment = { time: number; distance: string };

export default function TimeSlider({ id, moments, time, onChange }: {
  id: string; moments: Moment[]; time?: number; onChange: (time: number) => void;
}) {
  const [preview, setPreview] = useState(time);
  const [syncedTime, setSyncedTime] = useState(time);
  const [pending, startTransition] = useTransition();
  if (!pending && syncedTime !== time) {
    setSyncedTime(time);
    setPreview(time);
  }
  const current = moments.find(moment => moment.time === preview) ?? moments.find(moment => moment.time === time) ?? moments[0];
  const label = current ? formatForecastTime(new Date(current.time).toISOString()) : 'No times to inspect';
  return <>
    <label htmlFor={id}>Time · UTC<output className={styles.timestamp} htmlFor={id}>{label}</output></label>
    <input id={id} className={styles.slider} type="range" min={0} max={Math.max(0, moments.length - 1)} step={1}
      value={current ? moments.indexOf(current) : 0} disabled={moments.length < 2}
      aria-label="Time · UTC" aria-valuetext={current ? `${label} · ${current.distance}` : label}
      onChange={event => {
        const moment = moments[Number(event.target.value)];
        if (!moment) return;
        setPreview(moment.time);
        startTransition(() => onChange(moment.time));
      }} />
    {moments.length > 0 && <div className={styles.scale} aria-hidden="true"><span>{moments[0].distance}</span><span>{moments.at(-1)!.distance}</span></div>}
  </>;
}
