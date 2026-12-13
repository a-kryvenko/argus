import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import ts from 'typescript';

const source = await readFile(new URL('../src/forecast/spaceWeatherScale.ts', import.meta.url), 'utf8');
const compiled = ts.transpileModule(source, { compilerOptions: { module: ts.ModuleKind.ESNext } }).outputText;
const { geomagneticLevel, conditionsSentence } = await import(`data:text/javascript;base64,${Buffer.from(compiled).toString('base64')}`);

test('Kp maps to the NOAA G-scale, counting 5- as G1 and 9- as G4', () => {
  assert.deepEqual([0, 3.67, 4.33].map(kp => geomagneticLevel(kp).label), ['Quiet', 'Active', 'Active']);
  assert.deepEqual([4.67, 5, 6, 7.33, 8, 8.67, 9].map(kp => geomagneticLevel(kp).scale), ['G1', 'G1', 'G2', 'G3', 'G4', 'G4', 'G5']);
  assert.equal(geomagneticLevel(9).tone, 'extreme');
  assert.equal(geomagneticLevel(3.33).tone, 'ok');
});

test('the conditions sentence names the storm level, wind state and a southward field', () => {
  assert.equal(conditionsSentence({ kp: 0, speed: 350.3, bz: 2.9 }),
    'Geomagnetic conditions are quiet. The solar wind is calm at 350 km/s.');
  assert.equal(conditionsSentence({ kp: 6, speed: 640, bz: -12 }),
    'A moderate storm (G2) is in progress. The solar wind is fast at 640 km/s with a southward magnetic field that can drive storms.');
  assert.equal(conditionsSentence({ kp: null, speed: null, bz: null }), 'Current conditions are unavailable.');
});
