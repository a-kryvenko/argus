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
const { HOUR, timeWindow, timeToX, xToTime, hourAtX, timeTicks, segments, joinEnds, pointAt, valueDomain, levelBlocks, chanceBlocks, chanceStep } = await load('../src/timeline/timeline.ts');
const { historyReadings } = await load('../src/observations/history.ts');
const midnight = Date.parse('2026-10-19T00:00:00Z');
const usable = point => point.value != null;

test('the period is counted from the hour in progress and time converts to a position and back', () => {
  const window = timeWindow(midnight + 12.4 * HOUR, 72, 96);
  assert.equal(window.hour, midnight + 12 * HOUR);
  assert.equal(window.from, midnight - 60 * HOUR);
  assert.equal(window.to, midnight + 108 * HOUR);
  const time = midnight + 30 * HOUR;
  assert.ok(Math.abs(xToTime(timeToX(time, window, 1000), window, 1000) - time) < 1000);
  // Outside the plot the nearest visible time answers.
  assert.equal(xToTime(0, window, 1000), window.from);
  assert.equal(xToTime(1000, window, 1000), window.to);
});

test('time labels fall on round UTC times and keep their distance', () => {
  const window = timeWindow(midnight + 5 * HOUR, 72, 96);
  for (const width of [390, 900, 1600]) {
    const ticks = timeTicks(window, width, 64);
    assert.ok(ticks.every(tick => tick % (6 * HOUR) === 0));
    assert.ok(timeToX(ticks[1], window, width) - timeToX(ticks[0], window, width) >= 64);
  }
});

test('a line breaks at missing hours and missing values instead of crossing them', () => {
  const points = [[0, 1], [1, 2], [3, 3], [4, null], [5, 4]].map(([hour, value]) => ({ time: hour * HOUR, value }));
  assert.deepEqual(segments(points, usable).map(part => part.map(point => point.value)), [[1, 2], [3], [4]]);
});

test('an hourly value answers for its own hour only', () => {
  const points = [{ time: 0, value: 7 }];
  assert.equal(pointAt(points, .5 * HOUR).value, 7);
  assert.equal(pointAt(points, HOUR), undefined);
});

test('the value axis contains all values and does not magnify calm conditions', () => {
  assert.deepEqual(valueDomain([1, 2], [0, 9]), { low: 0, high: 9, ticks: [0, 3, 6, 9] });
  const { low, high, ticks } = valueDomain([-387, 24], [-60, 30]);
  assert.ok(low <= -387 && high >= 30 && ticks.includes(0));
  assert.deepEqual(valueDomain([], [0, 9]).ticks, [0, 3, 6, 9]);
});

test('a block holds the highest hourly chance, follows UTC hours and leaves gaps empty', () => {
  const points = [[4, .1], [5, .4], [6, 0], [7, .02], [18, .9]].map(([hour, probability]) => ({ time: midnight + hour * HOUR, probability }));
  assert.deepEqual(chanceBlocks(points, 6), [
    { from: midnight + 4 * HOUR, to: midnight + 6 * HOUR, peak: .4 },
    { from: midnight + 6 * HOUR, to: midnight + 8 * HOUR, peak: .02 },
    { from: midnight + 18 * HOUR, to: midnight + 19 * HOUR, peak: .9 },
  ]);
  // Hours missing inside a block are not covered by their neighbours.
  assert.deepEqual(chanceBlocks([0, 5].map(hour => ({ time: midnight + hour * HOUR, probability: .3 })), 6), [
    { from: midnight, to: midnight + HOUR, peak: .3 }, { from: midnight + 5 * HOUR, to: midnight + 6 * HOUR, peak: .3 },
  ]);
});

test('a pointer reads the whole hour it is over and nothing beside the plot', () => {
  const window = timeWindow(midnight, 0, 10), width = 1104; // 100 px per hour from x = 56
  assert.equal(hourAtX(56 + 299, window, width), midnight + 2 * HOUR);
  assert.equal(hourAtX(56 + 1000, window, width), midnight + 9 * HOUR);
  assert.equal(hourAtX(55, window, width), undefined);
  assert.equal(hourAtX(1057, window, width), undefined);
});

test('level blocks leave out hours before the present and beyond the visible period', () => {
  const window = timeWindow(midnight + 6 * HOUR, 24, 24);
  const points = [5, 6, 29, 30].map(hour => ({ time: midnight + hour * HOUR, probability: hour / 100 }));
  assert.deepEqual(levelBlocks(points, window, 1000).map(block => block.peak), [.06, .29]);
});

test('the last measurement is joined to the forecast unless too much is missing between them', () => {
  const at = (hour, value) => ({ time: midnight + hour * HOUR, value });
  assert.deepEqual(joinEnds([at(17, 1), at(18, 2), at(19, null)], [at(20, null), at(21, 5)]), [at(18, 2), at(21, 5)]);
  assert.deepEqual(joinEnds([at(18, 0)], [at(24, 0)]), [at(18, 0), at(24, 0)]);
  assert.equal(joinEnds([at(18, 2)], [at(25, 5)]), undefined);
  assert.equal(joinEnds([], [at(20, 5)]), undefined);
  assert.equal(joinEnds([at(18, 2)], []), undefined);
});

test('chance colors change at 10, 25, 50 and 75 percent', () => {
  assert.deepEqual([0, .099, .1, .25, .5, .75, 1].map(chanceStep), [0, 0, 1, 2, 3, 4, 4]);
});

test('history readings accept both timestamps and drop provider-flagged values', () => {
  const history = { series: {
    bz: { points: [{ observed_at: '2026-10-19T00:00:00Z', value: -2 }, { observed_at: '2026-10-19T01:00:00Z', value: -90, quality: 'flagged' }] },
    kp: { points: [{ interval_start: '2026-10-19T00:00:00Z', value: 0 }] },
  } };
  assert.deepEqual(historyReadings(history, 'bz'), [{ time: midnight, value: -2 }, { time: midnight + HOUR, value: null }]);
  assert.deepEqual(historyReadings(history, 'kp'), [{ time: midnight, value: 0 }]);
  assert.deepEqual(historyReadings(history, 'dst'), []);
  assert.deepEqual(historyReadings(undefined, 'bz'), []);
});
