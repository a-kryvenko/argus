import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import ts from 'typescript';

const moduleUrl = async (path, imports = {}) => {
  let compiled = ts.transpileModule(await readFile(new URL(path, import.meta.url), 'utf8'), {
    compilerOptions: { module: ts.ModuleKind.ESNext, target: ts.ScriptTarget.ES2022 },
  }).outputText;
  for (const [name, url] of Object.entries(imports)) compiled = compiled.replace(`'${name}'`, `'${url}'`);
  return `data:text/javascript;base64,${Buffer.from(compiled).toString('base64')}`;
};
const visibility = await moduleUrl('../src/aurora/visibility.ts', {
  '@/timeline/timeline': await moduleUrl('../src/timeline/timeline.ts'), './magneticLatitude': await moduleUrl('../src/aurora/magneticLatitude.ts'),
});
const { magneticLatitude, reach, subsolarPoint, isDark, auroraHours, nights, bestOf, ovalEdge } = await import(visibility);
const { MAP_HEIGHT, mapX, mapY, mapPoint, magneticParallel, darkSpan } = await import(await moduleUrl('../src/aurora/projection.ts', { './visibility': visibility }));
const { places, pointPlace } = await import(await moduleUrl('../src/aurora/places.ts'));

const HOUR = 3_600_000;
const near = (actual, expected, tolerance) => assert.ok(Math.abs(actual - expected) <= tolerance, `${actual} is not within ${tolerance} of ${expected}`);
const place = name => places.find(item => item.name === name);
const winter = Date.parse('2026-12-21T12:00:00Z');
const forecast = (start, chances) => ({ predictions: chances.map((chance, index) => ({ valid_time: new Date(start + index * HOUR).toISOString(),
  variables: { kp: { continuous: null, binary: [4, 5, 6].map((threshold, step) => ({ threshold, probability: chance / 2 ** step })) } } })) });

test('the magnetic latitude decides which Kp level brings aurora to a place', () => {
  // Reference values of the full AACGM-v2 model for December 2026.
  for (const [name, expected] of [['Edinburgh', 53.13], ['Tromsø', 67.27], ['Kyiv', 46.98], ['Fairbanks', 65.18], ['Calgary', 57.67], ['Hobart', -53.71]])
    near(magneticLatitude(place(name)), expected, .2);
  near(magneticLatitude({ latitude: 60, longitude: 179.999 }), magneticLatitude({ latitude: 60, longitude: -179.999 }), .01);
  assert.ok([90, -90].every(latitude => Math.abs(magneticLatitude({ latitude, longitude: 180 })) > 70));
  assert.deepEqual([0, 5, 9].map(ovalEdge), [66, 56, 48]);
  assert.equal(reach(place('Tromsø')), 'common');
  assert.equal(reach({ latitude: 49.9, longitude: -97.14 }), 4); // Winnipeg
  assert.deepEqual(['Stockholm', 'Minneapolis', 'Edinburgh', 'Kyiv'].map(name => reach(place(name))), [5, 6, 'beyond', 'beyond']);
});

test('the Sun stands where the almanac puts it', () => {
  near(subsolarPoint(winter).latitude, -23.44, .02);
  near(subsolarPoint(Date.parse('2026-06-21T12:00:00Z')).latitude, 23.44, .02);
  // The equation of time is +16.4 minutes on 3 November: the Sun is already 4.1° west at noon UTC.
  near(subsolarPoint(Date.parse('2026-11-03T12:00:00Z')).longitude, -4.1, .1);
  assert.equal(isDark(place('London'), winter), false);
  assert.equal(isDark(place('London'), winter + 8 * HOUR), true);
  assert.equal(isDark(place('Tromsø'), Date.parse('2026-06-21T23:00:00Z')), false);
});

test('nights cover the dark hours and report their best forecast hour', () => {
  const start = winter + 8 * HOUR; // Monday 20:00 UTC, already dark in Stockholm
  const chances = Array.from({ length: 48 }, (_, index) => index === 5 ? .4 : index === 16 ? .9 : index === 27 ? .6 : .1);
  const list = nights(place('Stockholm'), auroraHours(forecast(start, chances)));
  assert.equal(list.length, 3);
  assert.ok(list[0].from < start);
  assert.deepEqual(list.map(night => night.best), [
    // Stockholm needs Kp 5, which has half the chance of Kp 4 here. The highest one, at noon, falls in daylight.
    { time: start + 5 * HOUR, chance: .2 }, { time: start + 27 * HOUR, chance: .3 }, { time: start + 44 * HOUR, chance: .05 }]);
  assert.deepEqual(list.map(night => night.forecastEnd), [null, null, start + 48 * HOUR]);
  assert.deepEqual(bestOf(list), { time: start + 27 * HOUR, chance: .3 });
  // At noon UTC it is still night in Minneapolis. It needs Kp 6, which has a quarter of the chance of Kp 4 here.
  assert.deepEqual(bestOf(nights(place('Minneapolis'), auroraHours(forecast(start, chances)))), { time: start + 16 * HOUR, chance: .225 });
});

test('places without a matching level or without darkness get no invented chance', () => {
  const hours = auroraHours(forecast(winter, Array(48).fill(.5)));
  for (const name of ['Tromsø', 'Kyiv']) {
    assert.ok(nights(place(name), hours).length > 0);
    assert.equal(bestOf(nights(place(name), hours)), null);
  }
  const summer = auroraHours(forecast(Date.parse('2026-06-21T00:00:00Z'), Array(48).fill(.5)));
  assert.deepEqual(nights(place('Reykjavík'), summer), []);
  assert.deepEqual(auroraHours({ predictions: [{ valid_time: 'x', variables: {} }] }), []);
});

test('the map converts points both ways and keeps each pole on its own side', () => {
  assert.deepEqual([mapY(90, 'north'), mapY(-90, 'south')].map(Math.round), [0, MAP_HEIGHT]);
  for (const [hemisphere, latitude] of [['north', 60], ['south', -60]]) {
    const back = mapPoint(mapX(100), mapY(latitude, hemisphere), hemisphere);
    near(back.latitude, latitude, 1e-9);
    near(back.longitude, 100, 1e-9);
  }
  near(mapPoint(mapX(190), 0, 'north').longitude, -170, 1e-9);
});

test('map edges agree with the place model on every meridian', () => {
  for (const longitude of [-150, -73, 0, 107]) {
    for (const [hemisphere, sign] of [['north', 1], ['south', -1]]) {
      for (const edge of [2, 4, 5, 6].map(ovalEdge)) near(magneticLatitude({ longitude, latitude: magneticParallel(longitude, edge, hemisphere) }), edge * sign, .001);
      for (const time of [winter, winter + 7 * HOUR, Date.parse('2026-06-21T20:00:00Z'), Date.parse('2026-03-20T03:00:00Z')]) {
        const [from, to] = darkSpan(longitude, time, hemisphere);
        for (const latitude of [42, 50, 58, 66, 74].map(value => value * sign))
          assert.equal(isDark({ latitude, longitude }, time), latitude > from && latitude < to, `${latitude}, ${longitude} at ${new Date(time).toISOString()}`);
      }
    }
  }
});

test('outlines cross 180° without a jump and draw no border at Perekop', async () => {
  const { readOutlines } = await import(await moduleUrl('../src/aurora/outlines.ts', { 'topojson-client': import.meta.resolve('topojson-client') }));
  for (const file of ['110m', '50m']) {
    const { land, coast, borders } = readOutlines(JSON.parse(await readFile(new URL(import.meta.resolve(`world-atlas/countries-${file}.json`)), 'utf8')));
    for (const line of [...land.flat(), ...coast, ...borders]) line.forEach(([longitude, latitude], index) => {
      // Only the line that closes Antarctica along the pole is long.
      if (index && latitude > -89) assert.ok(Math.abs(longitude - line[index - 1][0]) < 180, `${file}: ${line[index - 1]} to ${longitude},${latitude}`);
    });
    assert.ok(borders.length > 100);
    assert.ok(!borders.some(line => line.some(([longitude, latitude]) => longitude > 33 && longitude < 35 && latitude > 45.5 && latitude < 46.3)));
  }
});

test('a picked point is named by its coordinates', () => {
  assert.equal(pointPlace(-45.04, 170).name, '45.0° S, 170.0° E');
});
