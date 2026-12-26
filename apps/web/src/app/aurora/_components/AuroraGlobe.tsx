'use client';
import { useEffect, useRef } from 'react';
import { Minus, Plus } from 'lucide-react';
import world from 'world-atlas/countries-50m.json';
import { createGlobe, type AuroraGlobe as Globe, type Locate } from '@/aurora/globe';
import { readOutlines } from '@/aurora/outlines';
import type { Place } from '@/aurora/visibility';
import { chartColor, resolveTokens } from '@/components/chartTheme';
import DragArea from './DragArea';
import styles from './aurora.module.css';

/** Puts each marker over its place and hides the names that would cover another one, the selected place first. */
function placeMarkers(markers: HTMLElement, places: Place[], locate: Locate) {
  const taken: DOMRect[] = [];
  [...markers.children].forEach((marker, index) => {
    if (!(marker instanceof HTMLElement)) return;
    const at = locate(places[index].latitude, places[index].longitude);
    marker.hidden = !at;
    if (!at) return;
    marker.style.transform = `translate(${at[0]}px, ${at[1]}px)`;
    const name = marker.firstElementChild as HTMLElement, box = name.getBoundingClientRect();
    const free = !taken.some(other => box.left < other.right + 4 && box.right > other.left - 4 && box.top < other.bottom && box.bottom > other.top);
    name.style.visibility = free ? '' : 'hidden';
    if (free) taken.push(box);
  });
}

export default function AuroraGlobe({ time, kp, places, selected, focus, label, onPick, onFail }: {
  time: number;
  /** The level whose oval is drawn. */
  kp: number;
  places: Place[]; selected: Place;
  /** The globe turns to this place when it changes. */
  focus: Place;
  label: string;
  onPick: (latitude: number, longitude: number) => void;
  onFail: () => void;
}) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const markers = useRef<HTMLDivElement>(null);
  const globe = useRef<Globe>(null);
  const shown = [selected, ...places.filter(place => place !== selected)];
  const latest = useRef({ shown, onFail });
  useEffect(() => { latest.current = { shown, onFail }; });
  useEffect(() => {
    try {
      const colors = resolveTokens({ background: chartColor.past, land: chartColor.land, water: chartColor.water, outline: chartColor.outline, viewLine: chartColor.surface }, canvas.current!);
      globe.current = createGlobe(canvas.current!, readOutlines(world), colors, {
        still: matchMedia('(prefers-reduced-motion: reduce)').matches,
        onDraw: locate => { if (markers.current) placeMarkers(markers.current, latest.current.shown, locate); },
      });
    } catch (error) {
      console.warn('The globe could not start', error);
      latest.current.onFail();
    }
    return () => { globe.current?.dispose(); globe.current = null; };
  }, []);
  useEffect(() => {
    const element = canvas.current!;
    // React listens for the wheel passively, which cannot keep the page still.
    function onWheel(event: WheelEvent) {
      const pixels = event.deltaY * [1, 16, element.clientHeight][event.deltaMode];
      // At the nearest and the farthest view the wheel scrolls the page again.
      if (pixels && globe.current?.zoom(Math.exp(-pixels * .0015))) event.preventDefault();
    }
    element.addEventListener('wheel', onWheel, { passive: false });
    return () => element.removeEventListener('wheel', onWheel);
  }, []);
  useEffect(() => { globe.current?.update(time, kp); }, [time, kp]);
  useEffect(() => { globe.current?.redraw(); }, [selected]);
  useEffect(() => { globe.current?.look(focus.latitude, focus.longitude); }, [focus]);
  return <div className={styles.globe}>
    <DragArea className={styles.canvas} onStart={() => globe.current?.grab()} onMove={(dx, dy) => globe.current?.turn(dx, dy)}
      onPick={(x, y) => {
        const point = globe.current?.pick(x, y);
        if (point) onPick(point.latitude, point.longitude);
      }}><canvas ref={canvas} role="img" aria-label={label} /></DragArea>
    <div ref={markers} className={styles.markers} aria-hidden="true">
      {shown.map(place => <div key={place.name} data-selected={place === selected}><span>{place.name}</span></div>)}
    </div>
    <div className={styles.zoom}>
      <button type="button" aria-label="Zoom in" onClick={() => globe.current?.zoom(1.3)}><Plus size={18} aria-hidden="true" /></button>
      <button type="button" aria-label="Zoom out" onClick={() => globe.current?.zoom(1 / 1.3)}><Minus size={18} aria-hidden="true" /></button>
    </div>
  </div>;
}
