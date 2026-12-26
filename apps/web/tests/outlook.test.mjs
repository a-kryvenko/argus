import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import ts from 'typescript';

const moduleUrl = async (path, replace = text => text) => {
  const source = await readFile(new URL(path, import.meta.url), 'utf8');
  const compiled = replace(ts.transpileModule(source, { compilerOptions: { module: ts.ModuleKind.ESNext } }).outputText);
  return `data:text/javascript;base64,${Buffer.from(compiled).toString('base64')}`;
};
const format = await moduleUrl('../src/forecast/format.ts');
const { peakChance, peakMedian, nextCmeArrival, forecastHeadline, dayOutlooks, isOverdue } = await import(
  await moduleUrl('../src/forecast/outlook.ts', text => text.replace("'./format'", `'${format}'`)));

const point = (time, kp, v) => ({ valid_time: time, lead_hours: 1, variables: {
  kp: { continuous: null, binary: [{ threshold: 4, probability: kp * 2 }, { threshold: 5, probability: kp }] },
  ...(v == null ? {} : { v: { continuous: { q10: v - 20, q50: v, q90: v + 20 }, binary: [] } }),
} });

test('peaks pick the highest value at the requested threshold and keep the first time on ties', () => {
  const forecast = { predictions: [point('T1', .01, 350), point('T2', .2, 420), point('T3', .2, null), point('T4', .05, 410)] };
  assert.deepEqual(peakChance(forecast, 'kp', 5), { probability: .2, time: 'T2' });
  assert.deepEqual(peakMedian(forecast, 'v'), { value: 420, time: 'T2' });
  assert.equal(peakChance(forecast, 'kp', 6), null);
  assert.deepEqual(peakMedian(forecast, 'v', 'lowest'), { value: 350, time: 'T1' });
  assert.equal(peakMedian({ predictions: [] }, 'v'), null);
});

test('each UTC day reports its own peaks and says where the storm forecast ends', () => {
  const hour = Date.parse('2026-12-26T18:00:00Z');
  const storm = { predictions: [point('2026-12-26T17:00:00Z', .9), point('2026-12-26T23:00:00Z', .1), point('2026-12-27T00:00:00Z', .3), point('2026-12-27T12:00:00Z', .2)] };
  const wind = { predictions: [point('2026-12-26T20:00:00Z', 0, 400), point('2026-12-29T23:00:00Z', 0, 520), point('2026-12-30T00:00:00Z', 0, 900)] };
  const days = dayOutlooks(storm, wind, hour);
  assert.deepEqual(days.map(day => new Date(day.start).toISOString().slice(0, 10)), ['2026-12-26', '2026-12-27', '2026-12-28', '2026-12-29']);
  assert.deepEqual(days.map(day => day.from - day.start), [18 * 3_600_000, 0, 0, 0]);
  assert.deepEqual(days.map(day => day.storm?.probability ?? null), [.1, .3, null, null]);
  assert.deepEqual(days.map(day => day.stormUntil), [null, '2026-12-27T12:00:00.000Z', null, null]);
  assert.deepEqual(days.map(day => day.wind?.value ?? null), [400, null, null, 520]);
  assert.deepEqual(days.map(day => day.windUntil), ['2026-12-26T20:00:00.000Z', null, null, null]);
  assert.ok(dayOutlooks(undefined, null, hour).every(day => day.storm === null && day.wind === null && day.stormUntil === null));
});

test('a release is overdue once newer hourly ones are clearly missing', () => {
  const issued = Date.parse('2026-12-26T12:00:00Z'), release = { issue_time: '2026-12-26T12:00:00Z' };
  assert.equal(isOverdue(release, issued + 3 * 3_600_000), false);
  assert.equal(isOverdue(release, issued + 4 * 3_600_000), true);
});

test('the next CME arrival ignores elapsed, missed and non-ENLIL events', () => {
  const enlil = (id, status, arrival_at) => ({ event_id: id, status, source: 'DONKI/WSA-ENLIL', arrival_at });
  const events = [
    enlil('past', 'predicted_hit', '2026-12-13T10:00:00Z'),
    enlil('later', 'predicted_hit', '2026-12-16T00:00:00Z'),
    enlil('sooner', 'predicted_hit', '2026-12-14T18:00:00Z'),
    enlil('miss', 'no_predicted_hit', '2026-12-14T00:00:00Z'),
    { event_id: 'donki', status: 'predicted_hit', source: 'DONKI', arrival_at: '2026-12-14T01:00:00Z' },
  ];
  assert.equal(nextCmeArrival(events, '2026-12-13T18:30:00Z').event_id, 'sooner');
  assert.equal(nextCmeArrival(events, '2026-12-17T00:00:00Z'), null);
});

test('headlines read as plain sentences and skip rules without data', () => {
  const at = hours => new Date(Date.UTC(2026, 11, 14, 18 + hours)).toISOString();
  const forecast = { predictions: [point(at(0), .004, 612.6), point(at(3), .31, 480)] };
  assert.equal(forecastHeadline(forecast, [
    { key: 'v', kind: 'highest', unit: 'km/s' },
    { key: 'kp', kind: 'chance', threshold: 5, label: 'a geomagnetic storm (Kp ≥ 5)' },
    { key: 'kp', kind: 'chance', threshold: 9, label: 'never present' },
  ]), 'Most likely value peaks at 613 km/s on Mon 14 Dec, 18:00 UTC. Up to 31% chance of a geomagnetic storm (Kp ≥ 5), highest Mon 14 Dec, 21:00 UTC.');
  assert.equal(forecastHeadline(forecast, [{ key: 'v', kind: 'lowest', unit: 'km/s', prefix: 'Speed: ' }]), 'Speed: Most likely value falls to 480 km/s on Mon 14 Dec, 21:00 UTC.');
  assert.equal(forecastHeadline({ predictions: [] }, [{ key: 'v', kind: 'highest', unit: 'km/s' }]), null);
});
