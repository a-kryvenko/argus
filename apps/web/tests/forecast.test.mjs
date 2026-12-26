import { URL } from "node:url";
import { Buffer } from "node:buffer";
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import ts from "typescript";
async function load(path) {
  const compiled = ts.transpileModule(await readFile(new URL(path, import.meta.url), "utf8"), {
    compilerOptions: { module: ts.ModuleKind.ESNext, target: ts.ScriptTarget.ES2022 },
  }).outputText;
  return import(`data:text/javascript;base64,${Buffer.from(compiled).toString("base64")}`);
}
const { formatForecastTime, formatProbability, formatMeasurement, formatShortTime } = await load("../src/forecast/format.ts");
const { remainingForecast, quantiles, chanceLevels, cmeScenarios } = await load("../src/forecast/layers.ts");

test('the remaining forecast starts at the hour in progress and keeps the release unchanged', () => {
  const forecast = { issue_time: '2026-01-01T00:00:00Z', horizon_hours: 48,
    predictions: [1, 5, 6].map(hour => ({ valid_time: `2026-01-01T0${hour}:00:00Z`, lead_hours: hour, variables: {} })) };
  const view = remainingForecast(forecast, Date.parse('2026-01-01T05:00:00Z'));
  assert.equal(view.issue_time, forecast.issue_time);
  assert.deepEqual(view.predictions.map(point => point.lead_hours), [5, 6]);
  assert.equal(forecast.predictions.length, 3);
});

test('probabilities distinguish missing, zero and very small positive values', () => {
  assert.equal(formatProbability(undefined), '—');
  assert.equal(formatProbability(null), '—');
  assert.equal(formatProbability(0), '0%');
  assert.equal(formatProbability(1), '100%');
  assert.equal(formatProbability(.725), '73%');
  assert.equal(formatProbability(.0005), '<1%');
  assert.equal(formatProbability(.004), '<1%');
  assert.equal(formatProbability(.997), '>99%');
});

test("forecast timestamps preserve historical dates and normalize offsets to UTC", () => {
  assert.equal(
    formatForecastTime("2025-12-31T23:00:00-02:00"),
    "01 Jan 2026, 01:00 UTC",
  );
  assert.equal(formatForecastTime("invalid"), "Time unavailable");
});
test("missing quantiles leave a gap at the original valid time rather than zero or removing the hour", () => {
  const forecast = {
    predictions: [
      {
        valid_time: "2026-01-01T01:00:00Z",
        variables: {
          v: { continuous: { q10: 390.2, q50: 400.5, q90: 420.8 } },
        },
      },
      { valid_time: "2026-01-01T02:00:00Z", variables: {} },
    ],
  };
  assert.deepEqual(quantiles(forecast, "v"), [
    { time: Date.parse("2026-01-01T01:00:00Z"), low: 390.2, median: 400.5, high: 420.8 },
    { time: Date.parse("2026-01-01T02:00:00Z"), low: null, median: null, high: null },
  ]);
});

const first = Date.parse("2026-01-01T01:00:00Z");
const levels = values => values.map(value => ({ value, label: `≥ ${value}`, axisLabel: `${value}` }));

test("each level keeps its own chances: zero stays, a missing hour or level is left out", () => {
  const forecast = {
    predictions: [
      {
        valid_time: "2026-01-01T01:00:00Z",
        variables: {
          v: {
            binary: [
              { threshold: 600, probability: 0, operator: "gte" },
              { threshold: 450, probability: 0.725, operator: "gte" },
            ],
          },
        },
      },
      { valid_time: "2026-01-01T02:00:00Z", variables: {} },
    ],
  };
  const result = chanceLevels(forecast, { key: "v", thresholds: levels([450, 500, 600]), mainThreshold: 500 });
  assert.deepEqual(result.map(level => level.points), [[{ time: first, probability: 0.725 }], [], [{ time: first, probability: 0 }]]);
  assert.deepEqual(result.map(level => level.main), [false, true, false]);
});

test("levels accept the current API payload without an operator", () => {
  const forecast = {
    predictions: [{ valid_time: "2026-01-01T01:00:00Z", variables: { kp: { binary: [
      { threshold: 4, probability: 0.725 },
      { threshold: 5, probability: 0 },
      { threshold: 6, probability: 0.1, operator: "lt" },
    ] } } }],
  };
  const result = chanceLevels(forecast, { key: "kp", thresholds: levels([4, 5, 6]), mainThreshold: 5 });
  assert.deepEqual(result.map(level => level.points), [[{ time: first, probability: 0.725 }], [{ time: first, probability: 0 }], []]);
});

test('CME scenarios align with the forecast by absolute valid time', () => {
  const time = Date.parse('2026-10-14T13:00:00Z');
  const scenarios = cmeScenarios([{ valid_time: '2026-10-14T15:00:00+02:00', speed_background: 400, speed_nominal: 800,
    speed_early: 600, speed_late: 410, scenario_lower: 390, scenario_upper: 1000 }]);
  assert.deepEqual(scenarios, {
    nominal: [{ time, value: 800 }], early: [{ time, value: 600 }], late: [{ time, value: 410 }],
    range: [{ time, low: 390, median: null, high: 1000 }],
  });
});

test('measurements show only the precision each unit supports', () => {
  assert.equal(formatMeasurement(618.947, 'km/s'), '619');
  assert.equal(formatMeasurement(74972, 'K'), '75,000');
  assert.equal(formatMeasurement(2.894, 'cm⁻³'), '2.9');
  assert.equal(formatMeasurement(-0.04, 'nT'), '0');
  assert.equal(formatMeasurement(104.413, 'sfu'), '104');
  assert.equal(formatMeasurement(2.333), '2.3');
  assert.equal(formatMeasurement(null, 'nT'), '—');
});

test('short times name the weekday and drop the year', () => {
  assert.equal(formatShortTime('2026-12-14T18:00:00Z'), 'Mon 14 Dec, 18:00 UTC');
  assert.equal(formatShortTime('nope'), 'Time unavailable');
});
