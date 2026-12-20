import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import ts from 'typescript';
const source = await readFile(new URL('../src/app/demo/_lib/replay.ts', import.meta.url), 'utf8');
const compiled = ts.transpileModule(source, { compilerOptions: { module: ts.ModuleKind.ESNext, target: ts.ScriptTarget.ES2022 } }).outputText;
const { parseOffset, replayTime, countdown, demoHref, comparisonRows } =
  await import(`data:text/javascript;base64,${Buffer.from(compiled).toString('base64')}`);

test('offset is a bounded integer, links retain it and T0 is the precise event time', () => {
  assert.equal(parseOffset(null), -96);
  assert.equal(parseOffset('banana'), -96);
  assert.equal(parseOffset('-12.5'), -96);
  assert.equal(parseOffset('-999'), -96);
  assert.equal(parseOffset('20'), 20);
  assert.equal(parseOffset('999'), 72);
  assert.equal(parseOffset('-48'), -48);
  assert.equal(demoHref('/', 'storm', -48), '/demo/storm?offset=-48');
  assert.equal(demoHref('/forecasts/dst', 'storm', 0), '/demo/storm/forecasts/dst?offset=0');
  assert.equal(countdown(0), 'T0 · Event begins');
  assert.equal(countdown(-48), 'T−48 h · Until event');
  assert.equal(countdown(72), 'T+72 h · Since event');
  const bundle = { event: { starts_at: '2026-01-19T19:38:00Z' } };
  assert.equal(new Date(replayTime(bundle, -48)).toISOString(), '2026-01-17T19:38:00.000Z');
  assert.equal(new Date(replayTime(bundle, 72)).toISOString(), '2026-01-22T19:38:00.000Z');
});

test('offset parsing uses the published replay window when available', () => {
  const offsets = [-24, 96];
  assert.equal(parseOffset(null, offsets), -24);
  assert.equal(parseOffset('bad', offsets), -24);
  assert.equal(parseOffset('-96', offsets), -24);
  assert.equal(parseOffset('90', offsets), 90);
  assert.equal(parseOffset('999', offsets), 96);
});

test('comparison shows future outcomes without adding observation history to the forecast', () => {
  const now = Date.parse('2026-01-19T19:38:00Z');
  const observations = [18, 19, 20, 21].map(hour => ({ time: `2026-01-19T${hour}:00:00Z`, values: { v: hour === 21 ? null : 400 + hour } }));
  const forecast = { predictions: [20, 21].map(hour => ({ valid_time: `2026-01-19T${hour}:00:00+00:00`, lead_hours: hour - 19,
    variables: { v: { continuous: { q10: 390, q50: 410, q90: 430 } } } })) };
  const shown = comparisonRows(forecast, observations, 'v', now);
  assert.ok(shown.every(row => row.time !== observations[0].time));
  assert.equal(shown[0].time, new Date(now).toISOString());
  assert.equal(shown[0].actual, null);
  assert.equal(shown.at(-2).actual, 420);
  assert.equal(shown.at(-2).median, 410);
  assert.equal(shown.at(-1).actual, null);
});

test('CME scenarios remain aligned with translated speed quantiles and observed values', () => {
  const now = Date.parse('2026-01-18T22:00Z');
  const time = '2026-01-18T23:00:00Z';
  const forecast = { predictions: [{ valid_time: time, lead_hours: 1,
    variables: { v: { continuous: { q10: 500, q50: 550, q90: 600 } } } }],
    cme_speed: { state: 'available', events: [{}], points: [{ valid_time: time, speed_nominal: 580,
      speed_early: 570, speed_late: 560, scenario_lower: 550, scenario_upper: 590 }] } };
  const rows = comparisonRows(forecast, [{ time, values: { v: 900 } }], 'v', now);
  const row = rows.find(row => row.time === time);
  assert.equal(row.median, 550);
  assert.equal(row.cmeNominal, 580);
  assert.deepEqual(row.cmeRange, [550, 590]);
  assert.equal(row.actual, 900);
});
