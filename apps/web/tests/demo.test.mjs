import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import ts from 'typescript';
const source = await readFile(new URL('../src/app/demo/_lib/replay.ts', import.meta.url), 'utf8');
const compiled = ts.transpileModule(source, { compilerOptions: { module: ts.ModuleKind.ESNext, target: ts.ScriptTarget.ES2022 } }).outputText;
const { parseOffset, replayTime, countdown, demoHref, comparisonRows, observationKnownAt, latestKnownValues } =
  await import(`data:text/javascript;base64,${Buffer.from(compiled).toString('base64')}`);

test('offset is a bounded integer, links retain it and T0 is the precise event time', () => {
  assert.equal(parseOffset(null), -96);
  assert.equal(parseOffset('banana'), -96);
  assert.equal(parseOffset('-12.5'), -96);
  assert.equal(parseOffset('-999'), -96);
  assert.equal(parseOffset('20'), 20);
  assert.equal(parseOffset('999'), 72);
  assert.equal(parseOffset('-48'), -48);
  assert.equal(demoHref('/', -48), '/demo?offset=-48');
  assert.equal(demoHref('/forecasts/dst', 0), '/demo/forecasts/dst?offset=0');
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
  const shown = comparisonRows(forecast, observations, 'v', now, true);
  assert.ok(shown.every(row => row.time !== observations[0].time));
  assert.equal(shown[0].time, observations[1].time);
  assert.equal(shown[0].actual, 419);
  assert.equal(shown.at(-2).actual, 420);
  assert.equal(shown.at(-2).median, 410);
  assert.equal(shown.at(-1).actual, null);
  const hidden = comparisonRows(forecast, observations, 'v', now, false);
  assert.ok(hidden.every(row => row.actual === null));
  assert.equal(hidden[0].time, new Date(now).toISOString());
});


test('geomagnetic and daily indices are hidden until their complete intervals close', () => {
  const time = '2026-01-19T19:00:00Z';
  assert.equal(new Date(observationKnownAt(time, 'kp')).toISOString(), '2026-01-19T21:00:00.000Z');
  assert.equal(new Date(observationKnownAt(time, 'ap')).toISOString(), '2026-01-19T21:00:00.000Z');
  assert.equal(new Date(observationKnownAt(time, 'f10_7')).toISOString(), '2026-01-20T00:00:00.000Z');
  assert.equal(new Date(observationKnownAt(time, 'dst')).toISOString(), '2026-01-19T20:00:00.000Z');
});


test('CME scenarios remain aligned with translated speed quantiles and hidden outcomes', () => {
  const now = Date.parse('2026-01-18T22:00Z');
  const time = '2026-01-18T23:00:00Z';
  const forecast = { predictions: [{ valid_time: time, lead_hours: 1,
    variables: { v: { continuous: { q10: 500, q50: 550, q90: 600 } } } }],
    cme_speed: { state: 'available', events: [{}], points: [{ valid_time: time, speed_nominal: 580,
      speed_early: 570, speed_late: 560, scenario_lower: 550, scenario_upper: 590 }] } };
  const rows = comparisonRows(forecast, [{ time, values: { v: 900 } }], 'v', now, false);
  const row = rows.find(row => row.time === time);
  assert.equal(row.median, 550);
  assert.equal(row.cmeNominal, 580);
  assert.deepEqual(row.cmeRange, [550, 590]);
  assert.equal(row.actual, null);
});

test('the Now summary uses only values already published at the simulated time', () => {
  const at = time => ({ time, values: { kp: { '15': 3, '18': 6 }[time.slice(11, 13)] ?? null, v: Number(time.slice(11, 13)) * 10, f10_7: 150 } });
  const observations = ['2026-01-18T12:00:00Z', '2026-01-19T15:00:00Z', '2026-01-19T18:00:00Z', '2026-01-19T19:00:00Z'].map(at);
  const now = Date.parse('2026-01-19T19:38:00Z');
  const values = latestKnownValues(observations, now);
  // Kp for 18:00–21:00 is not published until 21:00, so the storm-level 6 stays hidden at 19:38.
  assert.deepEqual(values.kp, { value: 3, time: '2026-01-19T15:00:00Z' });
  // The 19:00 hour closes at 20:00; 18:00 is the latest published solar wind hour.
  assert.deepEqual(values.v, { value: 180, time: '2026-01-19T18:00:00Z' });
  // Daily F10.7 is known at the end of its day: only the 18 January value counts.
  assert.deepEqual(values.f10_7, { value: 150, time: '2026-01-18T12:00:00Z' });
  // Values more than two intervals past publication are not presented as current.
  assert.equal(latestKnownValues(observations, Date.parse('2026-01-20T03:00:00Z')).v, undefined);
});
