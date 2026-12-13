import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import ts from 'typescript';

const source = await readFile(new URL('../src/app/observations/solarWind.ts', import.meta.url), 'utf8');
const compiled = ts.transpileModule(source, {
  compilerOptions: { module: ts.ModuleKind.ESNext, target: ts.ScriptTarget.ES2022 },
}).outputText;
const { chartPoints } = await import(`data:text/javascript;base64,${Buffer.from(compiled).toString('base64')}`);
const hour = 3600000;
const point = (time, value, quality = undefined) => ({
  observed_at: new Date(time * hour).toISOString(), value, quality,
});
const history = (series) => ({ resolution_seconds: 3600, series });

test('omitted hours break a line instead of interpolating', () => {
  const rows = chartPoints(history({ bz: { points: [point(0, -2), point(3, -4)] } }), ['bz']);
  assert.deepEqual(rows.map(row => row.bz), [-2, null, -4]);
  assert.equal(rows[1].time, hour);
});

test('adjacent hours stay connected', () => {
  const rows = chartPoints(history({ bz: { points: [point(0, -2), point(1, -4)] } }), ['bz']);
  assert.deepEqual(rows.map(row => row.bz), [-2, -4]);
});

test('provider-flagged numeric samples are excluded from lines', () => {
  const rows = chartPoints(history({ bz: { points: [point(0, -2, 'flagged')] } }), ['bz']);
  assert.equal(rows[0].bz, null);
});

test('a missing hour for one metric preserves another metric at that hour', () => {
  const rows = chartPoints(history({
    bz: { points: [point(0, -2), point(1, -3), point(2, -4)] },
    bt: { points: [point(0, 5), point(2, 6)] },
  }), ['bz', 'bt']);
  assert.deepEqual(rows[1], { time: hour, bz: -3, bt: null });
});
