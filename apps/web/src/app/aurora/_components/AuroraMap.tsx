'use client';
import { memo, useId, useMemo, useRef, useState } from 'react';
import world from 'world-atlas/countries-110m.json';
import { readOutlines } from '@/aurora/outlines';
import { darkSpan, magneticParallel, MAP_HEIGHT, MAP_WIDTH, mapArea, mapLine, mapOutline, mapPoint, mapX, mapY, MERIDIANS, onMap, type Hemisphere } from '@/aurora/projection';
import { COMMON_KP, KP_LEVELS, ovalEdge, type AuroraHour, type Place } from '@/aurora/visibility';
import { chartColor } from '@/components/chartTheme';
import { chanceStep } from '@/timeline/timeline';
import DragArea from './DragArea';
import styles from './aurora.module.css';

const outlines = readOutlines(world);

const Ground = memo(function Ground({ hemisphere }: { hemisphere: Hemisphere }) {
  return <>
    <path d={mapOutline(outlines.land.flat(), hemisphere)} fill={chartColor.land} fillRule="evenodd" />
    <path d={mapOutline(outlines.borders, hemisphere)} fill="none" stroke={chartColor.outline} strokeOpacity={.35} strokeWidth={.7} />
    <path d={mapOutline(outlines.coast, hemisphere)} fill="none" stroke={chartColor.outline} />
  </>;
});

/** How far the oval reaches at each forecast Kp level, colored by the chance of that level where it is dark. */
const Oval = memo(function Oval({ hemisphere, time, chances }: { hemisphere: Hemisphere; time: number; chances?: AuroraHour['chances'] }) {
  const clip = useId();
  const edges = useMemo(() => new Map([COMMON_KP, ...KP_LEVELS].map(kp => [kp, MERIDIANS.map(longitude => magneticParallel(longitude, ovalEdge(kp), hemisphere))])), [hemisphere]);
  const dark = useMemo(() => {
    const spans = MERIDIANS.map(longitude => darkSpan(longitude, time, hemisphere));
    return mapArea(spans.map(span => span[0]), spans.map(span => span[1]), hemisphere);
  }, [time, hemisphere]);
  const poleward = MERIDIANS.map(() => hemisphere === 'north' ? 90 : -90);
  return <>
    <clipPath id={clip}><path d={dark} /></clipPath>
    <path d={dark} fill={chartColor.night} fillOpacity={.2} />
    <g clipPath={`url(#${clip})`} fillOpacity={.8}>
      <path d={mapArea(edges.get(COMMON_KP)!, poleward, hemisphere)} fill={chartColor.auroraCommon} fillOpacity={.6} />
      {KP_LEVELS.map((level, index) => {
        const chance = chances?.[level] ?? 0, step = chanceStep(chance);
        // Between the edge of this level and the edge of the one below it.
        return step > 0 && <path key={level} data-level={level} data-chance={chance} fill={chartColor.aurora[step - 1]}
          d={mapArea(edges.get(level)!, edges.get(index ? KP_LEVELS[index - 1] : COMMON_KP)!, hemisphere)} />;
      })}
    </g>
    {KP_LEVELS.map(level => <g key={level}>
      <path d={mapLine(edges.get(level)!, hemisphere)} fill="none" stroke={chartColor.outline} strokeWidth={1} strokeDasharray="5 4" />
      {[-130, -40, 50, 140].map(longitude => {
        const latitude = edges.get(level)![(longitude + 180) / 2];
        return onMap(latitude, hemisphere) && <text key={longitude} className={styles.levelName} x={mapX(longitude)} y={mapY(latitude, hemisphere) + 4} textAnchor="middle">Kp {level}</text>;
      })}
    </g>)}
  </>;
});

const Places = memo(function Places({ hemisphere, places, selected }: { hemisphere: Hemisphere; places: Place[]; selected: Place }) {
  const taken: [number, number, number, number][] = [];
  return <>{[selected, ...places.filter(place => place !== selected)].filter(place => onMap(place.latitude, hemisphere)).map(place => {
    const mine = place === selected, x = mapX(place.longitude), y = mapY(place.latitude, hemisphere);
    // A label that would cover another one is left out; the selected place always has one.
    const box: typeof taken[number] = [x, y - 12, x + place.name.length * (mine ? 11 : 9) + 16, y + 12];
    const free = !taken.some(other => box[0] < other[2] && box[2] > other[0] && box[1] < other[3] && box[3] > other[1]);
    if (free) taken.push(box);
    return <g key={place.name} data-place={place.name}>
      <circle cx={x} cy={y} r={mine ? 8 : 4} fill={mine ? chartColor.cursor : chartColor.now} stroke={chartColor.surface} strokeWidth={mine ? 3 : 2} />
      {free && <text className={mine ? styles.selectedName : styles.placeName} x={x + (mine ? 13 : 8)} y={y + 4}>{place.name}</text>}
    </g>;
  }).reverse()}</>;
});

const copies = (id: string) => [-1, 1].map(side => <use key={side} href={`#${id}`} x={side * MAP_WIDTH} />);

/** A light, schematic map: drag it sideways, click it to pick a point. */
export default function AuroraMap({ hemisphere, time, chances, places, selected, focus, label, onPick }: {
  hemisphere: Hemisphere; time: number; chances?: AuroraHour['chances'];
  places: Place[]; selected: Place;
  /** The map centres on this place until it is dragged. */
  focus: Place;
  label: string;
  onPick: (latitude: number, longitude: number) => void;
}) {
  const svg = useRef<SVGSVGElement>(null);
  const from = useRef(0);
  const id = useId();
  const [pan, setPan] = useState<{ focus: Place; centre: number }>();
  const centre = pan?.focus === focus ? pan.centre : mapX(focus.longitude);
  return <DragArea className={styles.map}
    onStart={() => { from.current = centre; }}
    onMove={dx => {
      const next = from.current - dx * 3 * MAP_WIDTH / svg.current!.getBoundingClientRect().width;
      setPan({ focus, centre: ((next + MAP_WIDTH / 2) % MAP_WIDTH + MAP_WIDTH) % MAP_WIDTH - MAP_WIDTH / 2 });
    }}
    onPick={(x, y) => {
      const { width, left } = svg.current!.getBoundingClientRect(), scale = 3 * MAP_WIDTH / width;
      const point = mapPoint((x + svg.current!.parentElement!.getBoundingClientRect().left - left) * scale - 1.5 * MAP_WIDTH, y * scale, hemisphere);
      onPick(point.latitude, point.longitude);
    }}>
    {/* Three copies of the strip side by side leave no edge to run into. Land that crosses 180° reaches into the next copy, so all land comes first. */}
    <svg ref={svg} viewBox={`${-1.5 * MAP_WIDTH} 0 ${3 * MAP_WIDTH} ${MAP_HEIGHT}`} role="img" aria-label={label}
      style={{ aspectRatio: 3 * MAP_WIDTH / MAP_HEIGHT, transform: `translateX(${-(centre / (3 * MAP_WIDTH) + .5) * 100}%)` }}>
      <g id={`${id}-ground`}><Ground hemisphere={hemisphere} /></g>
      {copies(`${id}-ground`)}
      <g id={`${id}-forecast`}>
        <Oval hemisphere={hemisphere} time={time} chances={chances} />
        <Places hemisphere={hemisphere} places={places} selected={selected} />
      </g>
      {copies(`${id}-forecast`)}
    </svg>
  </DragArea>;
}
