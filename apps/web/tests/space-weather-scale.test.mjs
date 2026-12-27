import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import ts from 'typescript';

const source = await readFile(new URL('../src/forecast/spaceWeatherScale.ts', import.meta.url), 'utf8');
const compiled = ts.transpileModule(source, { compilerOptions: { module: ts.ModuleKind.ESNext } }).outputText;
const { drivesStorms, geomagneticLevel, stormHeadline, windState } = await import(`data:text/javascript;base64,${Buffer.from(compiled).toString('base64')}`);

test('Kp maps to the NOAA G-scale, counting 5- as G1 and 9- as G4', () => {
  assert.deepEqual([0, 3.67, 4.33].map(kp => geomagneticLevel(kp).label), ['Quiet', 'Active', 'Active']);
  assert.deepEqual([4.67, 5, 6, 7.33, 8, 8.67, 9].map(kp => geomagneticLevel(kp).scale), ['G1', 'G1', 'G2', 'G3', 'G4', 'G4', 'G5']);
  assert.equal(geomagneticLevel(9).tone, 'extreme');
  assert.equal(geomagneticLevel(3.33).tone, 'ok');
});

test('the headline names a storm in progress first, then the day of the highest chance', () => {
  const now = Date.parse('2026-12-26T18:30:00Z'); // a Saturday
  const until = '2026-12-28T18:00:00Z';
  const headline = (kp, probability, time = '2026-12-27T03:00:00Z') =>
    stormHeadline(kp == null ? null : geomagneticLevel(kp), probability == null ? null : { probability, time }, until, now);
  assert.equal(headline(5, .9), 'Minor storm in progress');
  assert.equal(headline(2, .5), 'Storm likely on Sunday');
  assert.equal(headline(2, .1), 'Storm possible on Sunday');
  // The words follow the whole percent on the page: 9.6% is shown as 10%.
  assert.equal(headline(2, .096), 'Storm possible on Sunday');
  assert.equal(headline(null, .6, '2026-12-26T21:00:00Z'), 'Storm likely today');
  // "Unlikely" holds to the end of the forecast, not only on the day of the highest chance.
  assert.equal(headline(2, .09), 'Storm unlikely through Monday');
  assert.equal(headline(4, null), 'Active now');
  assert.equal(headline(null, null), 'Space weather now');
});

test('wind is fast from 500 km/s and very fast from 700, and Bz drives storms from −5 nT down', () => {
  assert.deepEqual([499, 500, 699, 700].map(windState), ['calm', 'fast', 'fast', 'very fast']);
  assert.deepEqual([2.9, -4.9, -5, -12].map(drivesStorms), [false, false, true, true]);
});
