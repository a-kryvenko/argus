import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { test } from 'node:test';
import ts from 'typescript';

const source = await readFile(new URL('../src/components/gic/gicOutlook.ts', import.meta.url), 'utf8');
const compiled = ts.transpileModule(source, {
  compilerOptions: { module: ts.ModuleKind.ESNext, target: ts.ScriptTarget.ES2022 },
}).outputText;
const { buildGicOutlook } = await import(`data:text/javascript;base64,${Buffer.from(compiled).toString('base64')}`);

const hour = 3_600_000;
const now = Date.parse('2026-11-29T11:30Z');
const start = '2026-11-29T12:00:00.000Z';
const startMs = Date.parse(start);
const issueTime = '2026-11-29T11:00:00Z';
const model = {
  kp_cutoffs: [4, 5, 6],
  current_thresholds_a: [0.5, 1],
  default_threshold_a: 1,
  exceedance_by_kp_band: [[0.03, 0.01], [0.2, 0.1], [0.6, 0.4], [0.95, 0.8]],
};
const query = (predictions, issue_time = issueTime) => ({
  data: { target: 'geomagnetic-activity', issue_time, predictions }, failed: false, loading: false,
});
const point = (valid_time, p4, p5, p6) => ({
  valid_time, variables: { kp: { binary: [
    { threshold: 6, probability: p6 },
    { threshold: 4, probability: p4, operator: 'gte' },
    { threshold: 5, probability: p5 },
  ] } },
});

test('each line-risk interval mixes disjoint geomagnetic probabilities for the selected current threshold', () => {
  const probabilities = point('2026-11-29T13:00+01:00', 0.8, 0.5, 0.3);
  const data = query([point('2026-11-29T09:00Z', 1, 1, 1), probabilities,
    point('2026-11-29T13:00Z', 1, 1, 1), point('2026-11-29T15:00Z', 0, 0, 0)]);
  const result = buildGicOutlook(now, data, model);

  assert.equal(result.status, 'partial');
  assert.equal(result.issuedAt, issueTime);
  assert.equal(result.thresholdA, 1);
  assert.equal(result.rows.length, 8);
  assert.equal(result.rows[0].start, start);
  assert.equal(result.rows[0].end, result.rows[1].start);
  assert.equal(result.rows.at(-1).end, '2026-11-30T12:00:00.000Z');
  assert.ok(Math.abs(result.rows[0].probability - .352) < 1e-12);
  assert.equal(result.rows[1].probability, .01);
  assert.equal(result.rows[2].probability, null);
  assert.equal(result.peak, result.rows[0]);
});

test('a rolling window only shows complete bins with valid forecast inputs', () => {
  const complete = query(Array.from({ length: 8 }, (_, index) => point(
    new Date(startMs + index * 3 * hour).toISOString(), 1, 1, 1,
  )));
  const result = buildGicOutlook(startMs, complete, model);
  assert.equal(result.status, 'available');
  assert.ok(result.rows.every(row => row.probability === 0.8));

  const rolled = buildGicOutlook(startMs + 1, complete, model);
  assert.equal(rolled.status, 'partial');
  assert.equal(rolled.rows[0].start, '2026-11-29T15:00:00.000Z');
  assert.equal(rolled.rows.at(-1).probability, null);

  const incomplete = point(start, .5, .2, .1);
  incomplete.variables.kp.binary.pop();
  const invalid = query([point(start, .2, .5, .1), incomplete, point('2026-11-29T15:00Z', 1.1, .3, .2)]);
  assert.equal(buildGicOutlook(now, invalid, model).status, 'unavailable');
  assert.equal(buildGicOutlook(now, query(complete.data.predictions, '2026-11-29T12:00Z'), model).status, 'unavailable');
  assert.equal(buildGicOutlook(now, { ...complete, failed: true }, model).status, 'unavailable');
  assert.equal(buildGicOutlook(undefined, complete, model).status, 'loading');
});
