import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import ts from 'typescript';

async function load(path) {
  const compiled = ts.transpileModule(await readFile(new URL(path, import.meta.url), 'utf8'), {
    compilerOptions: { module: ts.ModuleKind.ESNext, target: ts.ScriptTarget.ES2022 },
  }).outputText;
  return import(`data:text/javascript;base64,${Buffer.from(compiled).toString('base64')}`);
}
const { parseOffset, replayTime, countdown, demoHref, hasDemoPage, outcomeReadings } = await load('../src/app/demo/_lib/replay.ts');
const { readReplay } = await load('../src/app/demo/_lib/source.ts');

// Two days of hours from midnight: hourly speed counts the hours, Kp and F10.7 hold one value per interval.
const hours = Array.from({ length: 48 }, (_, hour) => hour);
const observations = { start: '2026-01-18T00:00:00+00:00', values: {
  v: hours.map(hour => hour === 40 ? null : 400 + hour), kp: hours.map(hour => Math.floor(hour / 3) % 9), f10_7: hours.map(hour => hour < 24 ? 160 : 170),
} };
const now = Date.parse('2026-01-19T19:38:00Z');

test('the replay summary holds the last interval that was over at the simulated time', () => {
  const summary = readReplay(undefined, observations, now, '/observations?observations=v,kp,f10_7,dst');
  assert.deepEqual(summary.v, { value: 442, interval_start: '2026-01-19T18:00:00.000Z', interval_end: '2026-01-19T19:00:00.000Z' });
  assert.deepEqual(summary.kp, { value: 13 % 9, interval_start: '2026-01-19T15:00:00.000Z', interval_end: '2026-01-19T18:00:00.000Z' });
  assert.deepEqual(summary.f10_7, { value: 160, interval_start: '2026-01-18T00:00:00.000Z', interval_end: '2026-01-19T00:00:00.000Z' });
  assert.equal(summary.dst, null);
});

test('the replay history never shows a measurement before it was published', () => {
  const range = { from: '2026-01-19T15:00:00Z', to: '2026-01-19T22:00:00Z' };
  const { series } = readReplay(undefined, observations, now, '/observations/history?observations=v,kp,f10_7', range);
  const values = key => series[key].points.map(point => point.value);
  assert.deepEqual(values('v'), [439, null, 441, 442, null, null, null]);
  assert.deepEqual(values('kp'), [4, 4, 4, null, null, null, null]);
  assert.deepEqual(values('f10_7'), [160, 160, 160, 160, 160, 160, 160]);
  assert.equal(series.v.coverage.missing_slots, 4);
});

test('forecasts come from the archived hour, and a missing release reads as no data', () => {
  const dst = { target: 'dst' };
  assert.equal(readReplay({ forecast: dst }, observations, now, '/forecasts/dst'), dst);
  assert.equal(readReplay({ forecasts: { dst } }, observations, now, '/forecasts/dst'), dst);
  assert.equal(readReplay({ forecast: dst }, observations, now, '/forecasts/solar-wind-speed'), undefined);
  assert.equal(readReplay(undefined, observations, now, '/forecasts/dst'), undefined);
});

test('links stay in the replay only for pages the event holds', () => {
  const event = { pages: ['now', 'dst', 'power-grid'] };
  for (const path of ['/', '/conditions', '/aurora', '/conditions/dst', '/impacts/power-grid']) assert.equal(hasDemoPage(event, path), true, path);
  for (const path of ['/conditions/solar-wind-temperature', '/accuracy', '/conditions/dst/accuracy', '/help']) assert.equal(hasDemoPage(event, path), false, path);
});

test('offset is a bounded integer, links retain it and T0 is the precise event time', () => {
  assert.equal(parseOffset(null), -96);
  assert.equal(parseOffset('banana'), -96);
  assert.equal(parseOffset('-12.5'), -96);
  assert.equal(parseOffset('-999'), -96);
  assert.equal(parseOffset('20'), 20);
  assert.equal(parseOffset('999'), 72);
  assert.equal(parseOffset('-48'), -48);
  assert.equal(demoHref('/', 'storm', -48), '/demo/storm?offset=-48');
  assert.equal(demoHref('/conditions/dst', 'storm', 0), '/demo/storm/conditions/dst?offset=0');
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

test('actual outcomes keep missing values and show the archived southward field as Bz', () => {
  const observations = [{ time: '2026-01-19T20:00:00+00:00', values: { v: 420, bs: 12.5 } }, { time: '2026-01-19T21:00:00+00:00', values: { v: null, bs: 0 } },
    { time: '2026-01-19T22:00:00+00:00', values: {} }];
  assert.deepEqual(outcomeReadings(observations, 'v').map(reading => reading.value), [420, null, null]);
  assert.deepEqual(outcomeReadings(observations, 'bz').map(reading => reading.value), [-12.5, 0, null]);
  assert.equal(outcomeReadings(observations, 'v')[0].time, Date.parse('2026-01-19T20:00:00Z'));
});
