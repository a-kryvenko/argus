import { URL } from 'node:url';
import { Buffer } from 'node:buffer';
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import ts from 'typescript';
const source = await readFile(new URL('../src/app/accuracy/_lib/transform.ts', import.meta.url), 'utf8');
const compiled = ts.transpileModule(source, { compilerOptions: { module: ts.ModuleKind.ESNext, target: ts.ScriptTarget.ES2022 } }).outputText;
const { binaryRows, leadHours, continuousKeys, chartRows, metricNumber, metricTitle, accuracyHeadline } = await import(`data:text/javascript;base64,${Buffer.from(compiled).toString('base64')}`);

test('threshold scores align by actual lead hour across unordered and unequal series', () => {
  const variable = { continuous: { by_lead_hour: [{ lead_hours: 48, values: { mae: 4 } }] }, binary: [
    { threshold: 500, by_lead_hour: [{ lead_hours: 6, brier_score: .3 }, { lead_hours: 1, brier_score: 0 }] },
    { threshold: 600, by_lead_hour: [{ lead_hours: 3, brier_score: null }, { lead_hours: 6, brier_score: .2 }] },
  ] };
  assert.deepEqual(binaryRows(variable, 'brier_score'), [
    { lead_hours: 1, values: { 500: 0, 600: null } },
    { lead_hours: 3, values: { 500: null, 600: null } },
    { lead_hours: 6, values: { 500: .3, 600: .2 } },
  ]);
  assert.deepEqual(leadHours(variable), [1, 3, 6, 48]);
});
test('continuous metric choices include keys absent from the first lead', () => {
  assert.deepEqual(continuousKeys({ continuous: { by_lead_hour: [{ values: { n: 20, mae: null } }, { values: { rmse: 4, mae: 2 } }] } }), ['n', 'mae', 'rmse']);
});
test('chart preserves true lead times and breaks omitted hours without mutating rows', () => {
  const rows = [{ lead_hours: 6, values: { score: .2 } }, { lead_hours: 3, values: { score: 0 } }];
  assert.deepEqual(chartRows(rows), [rows[1], { lead_hours: 4, values: {} }, rows[0]]);
  assert.equal(rows[0].lead_hours, 6);
});
test('missing and nonfinite scores differ from zero and negative skill', () => {
  assert.equal(metricNumber(null), '—');
  assert.equal(metricNumber(NaN), '—');
  assert.equal(metricNumber(0), '0');
  assert.equal(metricNumber(-.25), '-0.25');
  assert.deepEqual(leadHours(), []);
  assert.deepEqual(chartRows([]), []);
});

test('metric precision distinguishes tiny nonzero values and retains exact titles', () => {
  assert.equal(metricNumber(15.1433), '15');
  assert.equal(metricNumber(19.538), '20');
  assert.equal(metricNumber(1), '1');
  assert.equal(metricNumber(.123456), '0.123');
  assert.equal(metricNumber(.001), '0.001');
  assert.equal(metricNumber(.000004949486147261768), '<0.001');
  assert.equal(metricTitle(.000004949486147261768), '0.000004949486147261768');
  assert.equal(metricNumber(0), '0');
  assert.equal(metricNumber(-.00001), '>-0.001');
  assert.equal(metricNumber(-12.7), '-13');
  assert.equal(metricTitle(null), undefined);
});

test('accuracy headline scores the quantity the forecast headline reports, keeping labels as written', () => {
  const variables = [{ key: 'v', label: 'Solar Wind Speed' }, { key: 'kp', label: 'Kp Index' }, { key: 'ap', label: 'Ap Index' },
    { key: 't', label: 'Proton Temperature' }, { key: 'f10_7', label: 'F10.7' }];
  const speed = { key: 'v', kind: 'highest', unit: 'km/s' };
  const storm = { key: 'kp', kind: 'chance', threshold: 5, label: 'a geomagnetic storm (Kp ≥ 5)' };
  const scores = values => ({ continuous: { by_lead_hour: [{ lead_hours: 1, values: { mae: 1 } }, { lead_hours: 24, values }] }, binary: [] });
  assert.equal(accuracyHeadline({ variables: { v: scores({ mae: 46.4, coverage80: .823, n: 1770 }) } }, [speed], variables),
    '24 h ahead, Solar Wind Speed forecasts were off by 46 km/s on average across 1,770 forecasts; 82% of outcomes fell inside the likely range.');
  // Ap has continuous scores, but the geomagnetic headline is the Kp ≥ 5 chance: report that, at that threshold.
  const geomagnetic = { variables: { ap: scores({ mae: 5.24 }), kp: { continuous: null, binary: [
    { threshold: 4, by_lead_hour: [{ lead_hours: 24, roc_auc: .99 }] },
    { threshold: 5, by_lead_hour: [{ lead_hours: 24, roc_auc: .846 }] },
  ] } } };
  assert.equal(accuracyHeadline(geomagnetic, [storm], variables),
    '24 h ahead, hours with a geomagnetic storm (Kp ≥ 5) were given a higher chance than other hours 85% of the time.');
  assert.equal(accuracyHeadline({ variables: {} }, [speed, storm], variables), null);
  assert.equal(accuracyHeadline({ variables: { t: scores({ mae: 50133 }) } }, [{ key: 't', kind: 'highest', unit: 'K' }], variables),
    '24 h ahead, Proton Temperature forecasts were off by 50,000 K on average.');
  assert.equal(accuracyHeadline({ variables: { f10_7: scores({ mae: 7.6 }) } }, [{ key: 'f10_7', kind: 'highest', unit: 'sfu' }], variables),
    '24 h ahead, F10.7 forecasts were off by 7.6 sfu on average.');
  assert.equal(accuracyHeadline({ variables: { kp: scores({ mae: .42 }) } }, [{ key: 'kp', kind: 'highest', unit: 'index' }], variables),
    '24 h ahead, Kp Index forecasts were off by 0.42 on average.');
});
