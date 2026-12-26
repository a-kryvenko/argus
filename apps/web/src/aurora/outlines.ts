import { feature, mesh } from 'topojson-client';
import type { GeometryCollection, Topology } from 'topojson-specification';

type World = Topology<{ countries: GeometryCollection; land: GeometryCollection }>;
type Point = [longitude: number, latitude: number];
/**
 * Natural Earth outlines (public domain): `land` holds polygons as rings, the others are open lines.
 * A shape that crosses 180° continues beyond it instead of jumping to the other side.
 */
export type Outlines = { land: Point[][][]; coast: Point[][]; borders: Point[][] };

// Polygons are cut at 180° and closed around the south pole; those cuts are not coast.
const isCut = (a: Point, b: Point) => Math.abs(a[0]) > 179.9 && Math.abs(b[0]) > 179.9 || a[1] < -89 && b[1] < -89;
// The data draws a border across the Perekop isthmus; the internationally recognized map has none there.
const isPerekop = (line: Point[]) => line.every(([longitude, latitude]) => longitude > 32 && longitude < 36 && latitude > 45 && latitude < 47);

function withoutCuts(line: Point[]): Point[][] {
  const parts: Point[][] = [[]];
  line.forEach((point, index) => {
    if (index && isCut(line[index - 1], point)) parts.push([]);
    parts.at(-1)!.push(point);
  });
  return parts.filter(part => part.length > 1);
}

function unwrap(line: Point[]): Point[] {
  let turns = 0;
  return line.map(([longitude, latitude], index) => {
    const step = index ? longitude - line[index - 1][0] : 0;
    if (Math.abs(step) > 180) turns -= Math.sign(step);
    return [longitude + turns * 360, latitude];
  });
}

/** Antarctica's ring goes once around the pole, so it is closed along the pole. */
function closeRing(ring: Point[]): Point[] {
  const first = ring[0], last = ring.at(-1)!;
  return Math.abs(last[0] - first[0]) < 180 ? ring : [...ring, [last[0], -90], [first[0], -90], first];
}

/** Reads a world-atlas file. */
export function readOutlines(file: unknown): Outlines {
  const world = file as World;
  const land = feature(world, world.objects.land as GeometryCollection).features
    .flatMap(({ geometry }) => geometry.type === 'MultiPolygon' ? geometry.coordinates : geometry.type === 'Polygon' ? [geometry.coordinates] : []);
  return {
    land: (land as Point[][][]).map(polygon => polygon.map(ring => closeRing(unwrap(ring)))),
    coast: (mesh(world, world.objects.land).coordinates as Point[][]).flatMap(withoutCuts).map(unwrap),
    borders: (mesh(world, world.objects.countries, (a, b) => a !== b).coordinates as Point[][]).filter(line => !isPerekop(line)).map(unwrap),
  };
}
