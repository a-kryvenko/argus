import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import ts from 'typescript';
const source = await readFile(new URL('../src/app/demo/_lib/replay.ts', import.meta.url), 'utf8');
const compiled = ts.transpileModule(source, { compilerOptions: { module: ts.ModuleKind.ESNext, target: ts.ScriptTarget.ES2022 } }).outputText;
const { parseOffset, replayTime, countdown, demoHref, outcomeReadings } =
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
