import { captureScreenshot } from "./screenshot";
import { test, expect, type Page } from '@playwright/test';
import { readFileSync } from 'node:fs';
import { products, type ProductConfig } from '../../src/forecast/products';
import type { ForecastMetrics } from '../../src/app/accuracy/_lib/types';

function evaluation(product: ProductConfig, horizon = 48): ForecastMetrics {
  return { target: product.apiTarget, variables: Object.fromEntries(product.variables.map(variable => [variable.key, {
    continuous: variable.quantile ? { quantiles: [.1, .5, .9], by_lead_hour: Array.from({ length: horizon }, (_, i) => ({
      lead_hours: i + 1, values: { mae: i === 5 ? null : 20 + i / 2, rmse: 30 + i / 2, coverage_80: .72 + i / 1000, n: 1000 - i, bias: -2, ...(i ? { q50_pinball: 10 + i / 4 } : {}) },
    })) } : null,
    binary: variable.thresholds.map((threshold, j) => ({ threshold: threshold.value, operator: 'gte' as const,
      by_lead_hour: Array.from({ length: j === 2 ? 24 : 48 }, (_, i) => ({ lead_hours: i + 1,
        brier_score: i === 0 && j === 0 ? 0 : .12 + j * .04 + i / 1000,
        roc_auc: i === 5 ? null : .89 - i / 1000, average_precision: .7 - j * .08,
        threat_score: .6, heidke_skill_score: -.15,
        reliability: i === 5 ? [] : [.1, .3, .5, .7, .9].map(p => ({ predicted_probability: p, observed_frequency: Math.min(1, p + j * .02 + i / 1000) })),
      })).filter(row => !(j === 1 && row.lead_hours === 3)).reverse(),
    })),
  }])) };
}
async function mock(page: Page, state: { failed?: boolean; empty?: boolean; missing?: boolean } = {}) {
  // Operational verification is independent of historical model metrics.
  await page.route('**/api/v1/**/forecasts/**/verification', async route => {
    const path = new URL(route.request().url()).pathname;
    const product = products.find(item => path.endsWith(`/forecasts/${item.apiTarget}/verification`))!;
    expect(path).toBe(`/api/v1/forecasts/${product.apiTarget}/verification`);
    await route.fulfill({ json: { success: true, error: null, data: {
      product: product.apiTarget, start: '2026-09-03T00:00:00Z', end: '2026-10-03T00:00:00Z', groups: [],
    } } });
  });
  await page.route('**/api/v1/**/forecasts/**/metrics', async route => {
    const path = new URL(route.request().url()).pathname;
    const product = products.find(item => path.endsWith(`/forecasts/${item.apiTarget}/metrics`))!;
    expect(path).toBe(`/api/v1/forecasts/${product.apiTarget}/metrics`);
    const data = evaluation(product);
    if (state.empty) data.variables = {};
    if (state.missing) delete data.variables[product.variables[0].key];
    await route.fulfill(state.failed ? { status: 503, json: { success: false, data: null, error: { message: 'Unavailable' } } } : { json: { success: true, data, error: null } });
  });
}
async function screenshot(page: Page, name: string) {
  await captureScreenshot(page, { path: `test-results/${name}.png`, fullPage: true });
}

test('accuracy catalog uses the workspace and links every product to its accuracy tab', async ({ page }) => {
  await page.goto('/accuracy');
  await expect(page.getByRole('heading', { name: 'Accuracy', exact: true })).toBeVisible();
  await expect(page.getByRole('navigation', { name: 'Main navigation' }).getByRole('link', { name: 'Accuracy', exact: true })).toHaveAttribute('aria-current', 'page');
  for (const product of products) await expect(page.getByRole('link').filter({ has: page.getByRole('heading', { name: product.title, exact: true }) })).toHaveAttribute('href', `/conditions/${product.slug}/accuracy`);
  await screenshot(page, 'metrics-catalog-desktop');
});

test('breadcrumbs follow the page hierarchy and the current page is not a link', async ({ page }) => {
  await mock(page);
  await page.goto('/conditions/solar-wind-speed/accuracy');
  const trail = page.getByRole('navigation', { name: 'Breadcrumb', exact: true });
  await expect(trail.getByRole('listitem')).toHaveText(['Argus', 'Conditions & forecast', 'Solar Wind Speed', 'Accuracy']);
  await expect(trail.getByRole('link', { name: 'Argus', exact: true })).toHaveAttribute('href', '/');
  await expect(trail.getByRole('link', { name: 'Conditions & forecast', exact: true })).toHaveAttribute('href', '/conditions');
  await expect(trail.getByRole('link', { name: 'Solar Wind Speed', exact: true })).toHaveAttribute('href', '/conditions/solar-wind-speed');
  await expect(trail.locator('[aria-current="page"]')).toHaveText('Accuracy');
  await expect(trail.getByRole('link', { name: 'Accuracy', exact: true })).toHaveCount(0);
  const tabs = page.getByRole('navigation', { name: 'Solar Wind Speed views' });
  await expect(tabs.getByRole('link', { name: 'Accuracy', exact: true })).toHaveAttribute('aria-current', 'page');
  await tabs.getByRole('link', { name: 'Measured & forecast', exact: true }).click();
  await expect(page).toHaveURL('/conditions/solar-wind-speed');
  await expect(trail.getByRole('listitem')).toHaveText(['Argus', 'Conditions & forecast', 'Solar Wind Speed']);
  await trail.getByRole('link', { name: 'Conditions & forecast', exact: true }).click();
  await expect(page).toHaveURL('/conditions');
  await expect(trail.getByRole('listitem')).toHaveText(['Argus', 'Conditions & forecast']);
  await expect(trail.locator('[aria-current="page"]')).toHaveText('Conditions & forecast');
});

test('continuous and threshold views share selected lead, preserve zero and expose all metrics', async ({ page }) => {
  const errors: string[] = []; page.on('pageerror', error => errors.push(error.message));
  await mock(page); await page.goto('/conditions/solar-wind-speed/accuracy');
  const inspector = page.getByRole('complementary', { name: 'Metrics inspector' });
  await expect(inspector).toContainText('1,000');
  await expect(inspector.getByText('0', { exact: true })).toBeVisible();
  await expect(inspector.getByRole('heading', { name: 'Brier score', exact: true })).toBeVisible();
  await expect(page.getByRole('region', { name: 'Brier score by lead hour', exact: true }).locator('.recharts-line-curve')).toHaveCount(3);
  await expect(page.getByLabel('Continuous metric').locator('option', { hasText: 'q50 pinball' })).toHaveCount(1);
  await screenshot(page, 'metrics-product-desktop');
  const chart = page.getByRole('region', { name: 'MAE by lead hour' });
  await chart.locator('.recharts-line-dot').last().click();
  await expect(inspector.getByLabel('Evaluation lead hour')).toHaveAttribute('aria-valuetext', '+48 hours');
  await expect(page.getByRole('region', { name: 'Reliability at selected lead hour' })).toContainText('Lead +48h');
  const slider = inspector.getByRole('slider', { name: 'Evaluation lead hour' });
  await slider.scrollIntoViewIfNeeded();
  const track = (await slider.boundingBox())!;
  await page.mouse.move(track.x + track.width - 8, track.y + track.height / 2);
  await page.mouse.down();
  await page.mouse.move(track.x + track.width / 2, track.y + track.height / 2, { steps: 8 });
  await page.mouse.up();
  const selectedLead = Number(await slider.inputValue()) + 1;
  expect(selectedLead).toBeGreaterThan(1);
  expect(selectedLead).toBeLessThan(48);
  await expect(page.getByRole('region', { name: 'Selected lead metrics' })).toContainText(`Lead +${selectedLead}h`);
  await inspector.getByLabel('Evaluation lead hour').focus();
  await page.keyboard.press('Home');
  await page.keyboard.press('ArrowRight');
  await page.keyboard.press('ArrowRight');
  await expect(inspector).toContainText('—');
  await expect(page.getByRole('region', { name: 'Reliability at selected lead hour' })).toContainText('Lead +3h');
  await page.getByLabel('Threshold metric').selectOption('heidke_skill_score');
  await expect(inspector).toContainText('-0.15');
  await expect(page.getByRole('region', { name: 'Heidke skill score by lead hour' })).toBeVisible();
  await page.getByLabel('Continuous metric').selectOption('bias');
  await expect(page.getByRole('region', { name: 'Bias by lead hour' })).toBeVisible();
  await page.getByText('Values by lead hour', { exact: false }).first().click();
  await page.getByRole('button', { name: 'Inspect lead 6 hours', exact: true }).click();
  await expect(inspector.getByLabel('Evaluation lead hour')).toHaveAttribute('aria-valuetext', '+6 hours');
  await expect(page.getByRole('region', { name: 'Reliability at selected lead hour' })).toContainText('No reliability points at this lead hour');
  await expect(inspector.getByRole('definition').filter({ hasText: /^—$/ })).toHaveCount(1);
  expect(errors).toEqual([]);
});

test('binary-only HMF uses real lead hours, horizon reset and missing threshold values', async ({ page }) => {
  await mock(page); await page.goto('/conditions/hmf/accuracy');
  const inspector = page.getByRole('complementary', { name: 'Metrics inspector' });
  await inspector.getByLabel('Evaluation lead hour').fill('29');
  await expect(inspector).toContainText('—');
  await expect(page.getByRole('region', { name: 'Reliability at selected lead hour' })).toContainText('Lead +30h');
  await page.getByRole('button', { name: 'First 24 hours', exact: true }).click();
  await expect(inspector.getByLabel('Evaluation lead hour')).toHaveAttribute('aria-valuetext', '+1 hours');
  await expect(inspector.getByLabel('Evaluation lead hour')).toHaveAttribute('max', '23');
  await page.getByRole('button', { name: 'BS Southward Bz', exact: true }).click();
  await expect(inspector).toContainText('Southward Bz');
  await expect(page.getByLabel('Continuous metric')).toHaveCount(0);
});

test('Bt archive metrics compare paired thresholds by data delay and evaluation sample', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await mock(page);
  const archive = new URL('../../../../configs/evaluations/hmf-fast-l1.json', import.meta.url);
  const data: ForecastMetrics = { target: 'hmf', variables: {}, fast_bt_evaluation: JSON.parse(readFileSync(archive, 'utf8')) };
  await page.route('**/api/v1/forecasts/hmf/metrics', route =>
    route.fulfill({ json: { success: true, data, error: null } }));

  await page.goto('/conditions/hmf/accuracy');
  const fast = page.getByRole('region', { name: 'Fast L1 Bt archive evaluation' });
  const delay = fast.getByLabel('Simulated L1 data delay');
  const cohort = fast.getByLabel('Evaluation sample');
  const threshold = fast.getByRole('row').filter({ hasText: '≥ 10 nT' });
  await expect(delay).toHaveValue('15');
  await expect(cohort).toHaveValue('all_triggers');
  await expect(fast).toContainText('264 matched one-hour intervals · 264 with fast forecasts');
  await expect(threshold.getByRole('cell', { name: '0.181 → 0.134', exact: true })).toBeVisible();
  await cohort.selectOption('catalog_strict_45m');
  await expect(fast).toContainText('44 matched one-hour intervals');
  await expect(threshold.getByRole('cell', { name: '0.474 → 0.198', exact: true })).toBeVisible();
  await delay.selectOption('30');
  await expect(fast).toContainText('43 matched one-hour intervals');
  await fast.getByText('Evaluation notes', { exact: true }).click();
  await expect(fast).toContainText('95% interval');
  await expect(page.getByRole('region', { name: 'Last 30 days average accuracy' })).toContainText('Scheduled hourly Bt/Bs forecasts');
  await expect(page.getByRole('heading', { name: /Model evaluation by lead hour/i })).toHaveCount(0);
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
});

test('missing variable can switch to available evaluation without inventing metrics', async ({ page }) => {
  await mock(page, { missing: true }); await page.goto('/conditions/geomagnetic-activity/accuracy');
  await expect(page.getByRole('status').filter({ hasText: 'Kp Index metrics are not available' })).toBeVisible();
  await page.getByRole('button', { name: 'AP Ap Index', exact: true }).click();
  await expect(page.getByRole('region', { name: 'MAE by lead hour' })).toBeVisible();
  await expect(page.getByLabel('Threshold metric')).toHaveCount(0);
});

test('geomagnetic metrics compare hourly and fast L1 scores on the selected archive window', async ({ page }) => {
  await mock(page);
  const product = products.find(item => item.slug === 'geomagnetic-activity')!;
  const data = evaluation(product);
  const baseline = { kp4_brier: .1763, kp5_brier: .1408, kp6_brier: .0835, ap_mae: 20.47,
    ap_coverage_80: .621, ap_interval_width_80: 18.33, alert_threshold: .1364, hits: 4, false_alerts: 0 };
  const candidate = { kp4_brier: .1417, kp5_brier: .1137, kp6_brier: .0668, ap_mae: 17.03,
    ap_coverage_80: .897, ap_interval_width_80: 58.79, alert_threshold: .3612, hits: 4, false_alerts: 1 };
  data.fast_l1_evaluation = { period: 'January–June 2026', sample: 'Full native intervals within six hours of an L1 trigger.',
    notes: ['Cutoffs were selected on 2025 L1 triggers.'],
    by_delay: [
      { delay_minutes: 5, targets: 57, updates: 54, observed_events: 10, baseline, candidate },
      { delay_minutes: 15, targets: 58, updates: 55, observed_events: 10, baseline, candidate, ap_mae_delta_ci95: [-5.52, -.86] },
      { delay_minutes: 30, targets: 58, updates: 55, observed_events: 10, baseline, candidate: { ...candidate, ap_mae: 16.98 } },
    ] };
  await page.route('**/api/v1/forecasts/geomagnetic-activity/metrics', route =>
    route.fulfill({ json: { success: true, data, error: null } }));

  await page.goto('/conditions/geomagnetic-activity/accuracy');
  const fast = page.getByRole('region', { name: 'Fast L1 archive evaluation' });
  const delay = fast.getByLabel('Simulated L1 data delay');
  await expect(delay).toHaveValue('15');
  await expect(fast).toContainText('58 matched 3-hour intervals · 55 fast updates');
  await expect(fast.getByRole('row').filter({ hasText: 'Kp ≥ 5 Brier score' }).getByRole('cell')).toHaveText(['0.141', '0.114']);
  await expect(fast.getByRole('row').filter({ hasText: 'False alerts' }).getByRole('cell')).toHaveText(['0', '1']);
  await fast.getByText('Evaluation notes', { exact: true }).click();
  await expect(fast).toContainText('-5.52 to -0.86');
  await delay.selectOption('30');
  await expect(fast.getByRole('row').filter({ hasText: 'ap mean absolute error' }).getByRole('cell')).toHaveText(['20.47', '16.98']);
  await delay.selectOption('5');
  await expect(fast).toContainText('57 matched 3-hour intervals · 54 fast updates');
  await expect(page.getByRole('region', { name: 'Last 30 days average accuracy' })).toContainText('Scheduled hourly Kp/ap forecasts');
  await expect(page.getByRole('heading', { name: 'Hourly model evaluation by lead hour' })).toBeVisible();
});

for (const slug of ['solar-radiation', 'solar-wind-density', 'dst']) test(`${slug} renders continuous metrics and correct forecast link`, async ({ page }) => {
  await mock(page); await page.goto(`/conditions/${slug}/accuracy`);
  await expect(page.getByRole('region', { name: 'MAE by lead hour' }).locator('.recharts-line-curve')).toBeVisible();
  await expect(page.getByRole('link', { name: 'Open forecast', exact: true }).first()).toHaveAttribute('href', `/conditions/${slug}`);
  if (slug === 'solar-radiation') {
    await page.getByRole('button', { name: 'Y10 Y10', exact: true }).click();
    await expect(page.getByRole('complementary', { name: 'Metrics inspector' })).toContainText('Y10');
  }
});

test('failed metrics retry and empty response remain explicit', async ({ page }) => {
  const state = { failed: true, empty: false }; await mock(page, state); await page.goto('/conditions/dst/accuracy');
  const monthly = page.getByRole('region', { name: 'Last 30 days average accuracy' });
  await expect(monthly).toContainText('No verified forecast data available for this period.');
  await expect(monthly.getByRole('alert')).toHaveCount(0);
  const error = page.getByRole('alert').filter({ hasText: 'Could not load data' });
  await expect(error).toBeVisible();
  state.failed = false; state.empty = true;
  await error.getByRole('button', { name: 'Try again', exact: true }).click();
  await expect(page.getByRole('status').filter({ hasText: 'Dst Index metrics are not available' })).toBeVisible();
  state.empty = false;
  await page.reload();
  await expect(page.getByRole('region', { name: 'MAE by lead hour' })).toBeVisible();
});

test('mobile inspector, metric controls and charts fit narrow screens', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await mock(page); await page.goto('/conditions/solar-wind-speed/accuracy');
  const inspector = page.getByRole('complementary', { name: 'Metrics inspector' });
  await expect(inspector.getByLabel('Evaluation lead hour')).toBeHidden();
  await inspector.getByRole('button', { name: 'Details', exact: true }).click();
  await inspector.getByLabel('Evaluation lead hour').fill('11');
  await expect(page.getByRole('region', { name: 'Reliability at selected lead hour' })).toContainText('Lead +12h');
  await inspector.getByRole('button', { name: 'Details', exact: true }).click();
  await page.getByLabel('Threshold metric').selectOption('average_precision');
  await expect(page.getByRole('region', { name: 'Average precision by lead hour' })).toBeVisible();
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
  await screenshot(page, 'metrics-product-mobile');
});

test('monthly observed accuracy is independent of static metrics and preserves zero', async ({ page }) => {
  await mock(page, { failed: true });
  await page.route('**/api/v1/**/forecasts/**/verification', route => route.fulfill({ json: {
    success: true, error: null, data: {
      product: 'solar-wind-speed', start: '2026-09-03T00:00:00Z', end: '2026-10-03T00:00:00Z',
      groups: [
        { artifact: 'plasma_speed_quantile', model: 'speed-v1', model_sha256: 'a'.repeat(64), last_issue_time: '2026-09-20T00:00:00Z', releases: 48,
          evaluated_at: '2026-10-03T00:00:00Z', counts: { verified: 100, missing: 2, pending: 3 },
          by_lead_hour: [
            { lead_hours: 3, counts: { verified: 80, missing: 2, pending: 3 }, continuous: { mae: 12.5, rmse: 18.5 }, binary: {} },
            { lead_hours: 48, counts: { verified: 20, missing: 0, pending: 0 }, continuous: { mae: 42, rmse: 50 }, binary: {} },
          ] },
        { artifact: 'plasma_speed_threshold', model: 'speed-v1', model_sha256: 'a'.repeat(64), last_issue_time: '2026-09-20T00:00:00Z', releases: 48,
          evaluated_at: '2026-10-03T00:00:00Z', counts: { verified: 100, missing: 2, pending: 3 },
          by_lead_hour: [{ lead_hours: 3, counts: { verified: 100, missing: 2, pending: 3 }, continuous: null, binary: { '450': { brier: 0 }, '500': { brier: .000004949486147261768 } } }] },
        { artifact: 'plasma_speed_threshold', model: 'speed-v1', model_sha256: 'b'.repeat(64), last_issue_time: '2026-10-02T00:00:00Z', releases: 12,
          evaluated_at: '2026-10-03T00:00:00Z', counts: { verified: 10 }, by_lead_hour: [] },
        { artifact: 'plasma_speed_quantile', model: 'speed-v1', model_sha256: 'b'.repeat(64), last_issue_time: '2026-10-02T00:00:00Z', releases: 12,
          evaluated_at: '2026-10-03T00:00:00Z', counts: { verified: 10 },
          by_lead_hour: [{ lead_hours: 3, counts: { verified: 10 }, continuous: { mae: 70, rmse: 80 }, binary: {} }] },
        { artifact: 'plasma_speed_quantile', releases: 1,
          evaluated_at: '2026-10-03T00:00:00Z', counts: { verified: 0 }, by_lead_hour: [] },
      ],
    },
  } }));
  await page.goto('/conditions/solar-wind-speed/accuracy');
  const monthly = page.getByRole('region', { name: 'Last 30 days average accuracy' });
  const tabs = monthly.getByRole('tab');
  await expect(tabs).toHaveText(['speed-v1 · bbbbbbb', 'speed-v1 · aaaaaaa', 'Unknown model']);
  await expect(tabs.nth(0)).toHaveAttribute('aria-selected', 'true');
  await expect(tabs.nth(1)).toHaveAttribute('tabindex', '-1');
  await expect(monthly).not.toContainText('SHA-256');
  await expect(monthly.getByRole('tabpanel').getByRole('heading', { level: 3 })).toHaveText([
    'Solar Wind Speed · Quantile forecast', 'Solar Wind Speed · Threshold probabilities',
  ]);
  await expect(monthly.getByRole('tabpanel').getByTitle('70', { exact: true })).toHaveText('70');
  await tabs.nth(1).click();
  await expect(tabs.nth(1)).toHaveAttribute('aria-selected', 'true');
  await expect(monthly.getByRole('tabpanel').getByRole('heading', { level: 3 })).toHaveText([
    'Solar Wind Speed · Quantile forecast', 'Solar Wind Speed · Threshold probabilities',
  ]);
  await expect(monthly.getByTitle('12.5', { exact: true })).toHaveText('13');
  await expect(monthly.getByTitle('18.5', { exact: true })).toHaveText('19');
  await expect(monthly.getByTitle('0.000004949486147261768', { exact: true })).toHaveText('<0.001');
  await expect(monthly).toContainText('100 verified pairs');
  await expect(monthly.getByRole('heading', { name: 'Solar Wind Speed · Quantile forecast', exact: true })).toHaveCount(1);
  await monthly.getByText('How this average is calculated', { exact: true }).click();
  await expect(monthly).toContainText('separately for each model version');
  await expect(monthly.getByTitle('a'.repeat(64))).toHaveCount(0);
  await expect(monthly).toContainText('2026-09-03 00:00 UTC');
  await expect(monthly.getByRole('tabpanel').getByRole('table').nth(1).getByText('0', { exact: true })).toBeVisible();
  await expect(monthly).toContainText('Brier score · ≥ 450 km/s');
  const continuousTable = monthly.getByRole('table').first();
  await expect(continuousTable.getByRole('row').filter({ hasText: '+3h' })).toContainText('13');
  await expect(continuousTable.getByRole('row').filter({ hasText: '+48h' })).toContainText('42');
  await expect(continuousTable.getByRole('row').filter({ hasText: '+96h' })).toContainText('—');
  await expect(continuousTable.getByRole('row')).toHaveCount(7);
  await expect(monthly.getByRole('columnheader', { name: 'Missing', exact: true })).toHaveCount(0);
  await expect(monthly.getByRole('columnheader', { name: 'Pending', exact: true })).toHaveCount(0);
  await tabs.nth(1).press('End');
  await expect(tabs.nth(2)).toBeFocused();
  await expect(tabs.nth(2)).toHaveAttribute('aria-selected', 'true');
  await tabs.nth(2).press('Home');
  await expect(tabs.nth(0)).toBeFocused();
  await expect(monthly.getByRole('tabpanel')).toContainText('10 verified pairs · 12 releases');
  await tabs.nth(0).press('ArrowRight');
  await expect(tabs.nth(1)).toBeFocused();
  await expect(tabs.nth(1)).toHaveAttribute('aria-selected', 'true');
  await tabs.nth(1).press('ArrowLeft');
  await expect(tabs.nth(0)).toHaveAttribute('aria-selected', 'true');
  await page.setViewportSize({ width: 390, height: 844 });
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
  await screenshot(page, 'metrics-model-tabs-mobile');
  await page.route('**/api/v1/**/forecasts/**/verification', route => route.fulfill({ json: {
    success: true, data: { start: '2026-09-03T00:00:00Z', end: '2026-10-03T00:00:00Z', groups: [] }, error: null,
  } }));
  await page.reload();
  await expect(monthly).toContainText('No verified forecast data available for this period.');
});

for (const calibrated of [false, true]) test(`${calibrated ? 'calibrated' : 'point-only'} evaluation shows its scope and only supplied scores`, async ({ page }) => {
  const report = evaluation(products.find(product => product.slug === 'solar-wind-speed')!, 120);
  report.evaluation = { label: 'Synthetic speed evaluation', period: 'Test period', sample: 'Test cohort', notes: ['Synthetic data'] };
  if (!calibrated) {
    report.variables.v.binary = [];
    report.variables.v.continuous!.quantiles = [];
    for (const row of report.variables.v.continuous!.by_lead_hour) {
      row.values = { mae: row.values.mae, rmse: row.values.rmse, n: row.values.n };
    }
  }
  await mock(page);
  await page.route('**/api/v1/forecasts/solar-wind-speed/metrics', route => route.fulfill({ json: { success: true, data: report, error: null } }));
  await page.goto('/conditions/solar-wind-speed/accuracy');
  const scope = page.locator('details').filter({ hasText: 'Technical details' });
  await scope.getByText(/^Technical details/).click();
  await expect(scope).toContainText('Synthetic speed evaluation');
  await expect(scope).toContainText(report.evaluation!.period);
  await expect(scope).toContainText(report.evaluation!.sample);
  for (const note of report.evaluation!.notes) await expect(scope).toContainText(note);
  await expect(page.getByLabel('Threshold metric')).toHaveCount(calibrated ? 1 : 0);
  await expect(page.getByRole('region', { name: 'Brier score by lead hour' })).toHaveCount(calibrated ? 1 : 0);
  await expect(page.getByLabel('Continuous metric').locator('option[value="coverage_80"]')).toHaveCount(calibrated ? 1 : 0);
  const slider = page.getByRole('slider', { name: 'Evaluation lead hour' });
  await slider.focus();
  await page.keyboard.press('End');
  const last = report.variables.v.continuous!.by_lead_hour.reduce((a, b) => a.lead_hours > b.lead_hours ? a : b);
  const summary = page.getByRole('region', { name: 'Selected lead metrics' });
  await expect(summary).toContainText(`Lead +${last.lead_hours}h`);
  await expect(summary.getByTitle(String(last.values.mae), { exact: true })).toBeVisible();
  await screenshot(page, `metrics-${calibrated ? 'calibrated' : 'point-only'}-evaluation`);
});
