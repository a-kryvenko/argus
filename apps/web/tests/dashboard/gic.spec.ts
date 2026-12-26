import { expect, test, type Page } from '@playwright/test';
import referenceRiskModel from '../../../../configs/models/gic-reference-line-v1.json' with { type: 'json' };
import { expectAccessible } from './axe';

const time = '2026-11-26T12:00:00Z';
const observed = '2026-11-26T11:59:00Z';
const forecastNow = '2026-11-26T12:03:00Z';
const forecastIssue = '2026-11-26T10:00:00Z';
const firstWindow = Date.parse('2026-11-26T15:00:00Z');
const windowStarts = Array.from({ length: 8 }, (_, index) => new Date(firstWindow + index * 10_800_000).toISOString());
const highWindow = 2;
const missingWindow = 3;
const forecastPath = '/api/v1/forecasts/geomagnetic-activity';
const currentThresholdColumn = referenceRiskModel.current_thresholds_a.indexOf(1);
const percentFormat = new Intl.NumberFormat('en-US', { style: 'percent', maximumFractionDigits: 0 });
const expectedRisk = (weights: number[]) => percentFormat.format(weights.reduce((total, weight, index) =>
  total + weight * referenceRiskModel.exceedance_by_kp_band[index][currentThresholdColumn], 0));
const highRisk = expectedRisk([0.04, 0.08, 0.23, 0.65]);
const lowRisk = expectedRisk([0.88, 0.06, 0.04, 0.02]);
const source = { name: 'Example observatory network', url: 'https://example.com', license: 'CC BY 4.0', license_url: 'https://creativecommons.org/licenses/by/4.0/' };
const stations = [
  {
    code: 'NUR', name: 'Nurmijärvi', country: 'Finland', latitude: 60.5, longitude: 24.65,
    source, status: 'fresh', observed_at: observed, current_nt_per_min: 15.2, peak_30m_nt_per_min: 123.1,
    peak_30m_at: '2026-11-26T11:45:00Z', series: [{ time: '2026-11-26T11:45:00Z', nt_per_min: 123.1 }, { time: observed, nt_per_min: 15.2 }],
  },
  {
    code: 'SPT', name: 'San Pablo de los Montes', country: 'Spain', latitude: 39.55, longitude: -4.35,
    source, status: 'unavailable', observed_at: null, current_nt_per_min: null, peak_30m_nt_per_min: null,
    peak_30m_at: null, series: [],
  },
  {
    code: 'NEW', name: 'Newport', country: 'United States', latitude: 48.2649, longitude: -117.1231,
    source: { name: 'USGS Newport', url: 'https://www.usgs.gov/programs/geomagnetism/science/newport-new', license: 'Public domain', license_url: 'https://www.usgs.gov/information-policies-and-instructions/copyrights-and-credits' },
    status: 'fresh', observed_at: observed, current_nt_per_min: 4.1, peak_30m_nt_per_min: 7.3,
    peak_30m_at: observed, series: [{ time: observed, nt_per_min: 4.1 }],
  },
];
const peakTime = '2026-11-26T11:45:00Z';
const referenceLine = {
  station_code: 'NEW', location: 'Western Montana, USA', length_km: 100, bearing_deg: 90,
  loop_resistance_ohm: 5, ground_resistivity_ohm_m: 1 / 0.031, history_minutes: 360,
  status: 'fresh', observed_at: observed, eastward_field_v_per_km: -0.018, induced_voltage_v: 1.8,
  current_a: 0.36, peak_30m_current_a: 1.24, peak_30m_at: peakTime,
  series: [{ time: peakTime, current_a: 1.24 }, { time: observed, current_a: 0.36 }],
};
const snapshot = { generated_at: time, reference_line: referenceLine, stations };
const envelope = (data: unknown) => ({ success: true, data, error: null });

async function mockGeomagneticForecast(page: Page, missingIndex?: number) {
  const predictions = windowStarts.flatMap((valid_time, index) => {
    if (index === missingIndex) return [];
    const probabilities = index === highWindow ? [0.96, 0.88, 0.65] : [0.12, 0.06, 0.02];
    return [{
      valid_time,
      lead_hours: (Date.parse(valid_time) - Date.parse(forecastIssue)) / 3_600_000,
      variables: {
        kp: { binary: [4, 5, 6].map((threshold, index) => ({ threshold, operator: 'gte', probability: probabilities[index] })) },
      },
    }];
  });
  await page.route(`**${forecastPath}`, route => route.fulfill({ json: envelope({
    target: 'geomagnetic-activity', issue_time: forecastIssue, horizon_hours: 48, available_variables: ['kp'], predictions,
  }) }));
}

async function mockSession(page: Page) {
  await page.route('**/api/v1/dashboard/me', route => route.fulfill({
    json: envelope({ id: 2, username: 'member', active: true, groups: ['energy'], permissions: ['gic_risk.access'] }),
  }));
}

test('shows station screening and lets the reader inspect unavailable coverage', async ({ page }) => {
  await mockSession(page);
  await page.route('**/api/v1/dashboard/risk/gic', route => route.fulfill({ json: envelope(snapshot) }));
  await page.goto('/dashboard/risk/gic');
  await expect(page.getByRole('heading', { level: 1, name: 'GIC risk', exact: true })).toBeVisible();
  const model = page.getByRole('region', { name: 'Montana reference line' });
  await expect(model.getByText('Western Montana, USA · Illustrative transmission corridor')).toBeVisible();
  await expect(model.getByText('Estimate available')).toBeVisible();
  await expect(model.getByText('0.36 A', { exact: true })).toBeVisible();
  await expect(model.getByText('1.24 A', { exact: true })).toBeVisible();
  await expect(model.getByText('-0.018 V/km', { exact: true })).toBeVisible();
  await expect(model.getByText('100 km east–west (90°)', { exact: true })).toBeVisible();
  await expect(model.getByText('5 Ω', { exact: true })).toBeVisible();
  await expect(model.getByText('32.3 Ω·m', { exact: true })).toBeVisible();
  await expect(model.locator('.recharts-wrapper')).toBeVisible();
  await expect(page.getByRole('heading', { name: 'Nurmijärvi · NUR' })).toBeVisible();
  await expect(page.getByRole('row', { name: /Nurmijärvi/ })).toContainText('123.1');
  await expect(page.getByRole('row', { name: /San Pablo/ })).toContainText('Unavailable');
  const map = page.getByRole('group', { name: 'European magnetometer station map' });
  await map.getByRole('button', { name: /San Pablo/ }).click();
  await expect(page.getByRole('heading', { name: 'San Pablo de los Montes · SPT' })).toBeVisible();
  await expect(page.getByText('No usable measurements')).toBeVisible();
  await page.getByRole('table').getByRole('button', { name: /Nurmijärvi/ }).click();
  await expect(map.getByRole('button', { name: /Nurmijärvi/ })).toHaveAttribute('aria-pressed', 'true');
  await page.getByText('Method and data sources', { exact: true }).click();
  await expect(page.getByRole('link', { name: source.name })).toHaveAttribute('href', source.url);
  await expect(page.getByRole('link', { name: 'USGS Newport' })).toHaveAttribute('href', stations[2].source.url);
  await expect(page.getByText(/Newport, Washington \(NEW\), as a regional proxy for western Montana/)).toBeVisible();
  await page.setViewportSize({ width: 390, height: 844 });
  const table = page.getByRole('table');
  await expect(table.getByRole('cell', { name: '123.1', exact: true })).toBeVisible();
  expect(await table.evaluate(element => element.getBoundingClientRect().right)).toBeLessThanOrEqual(390);
  expect(await model.evaluate(element => element.getBoundingClientRect().right)).toBeLessThanOrEqual(390);
  await expectAccessible(page);
});

test('keeps history and withdraws current rates when a refresh fails', async ({ page }) => {
  await page.clock.install({ time: new Date(forecastNow) });
  await mockGeomagneticForecast(page);
  await mockSession(page);
  let reads = 0;
  await page.route('**/api/v1/dashboard/risk/gic', route => {
    if (reads++ === 0) return route.fulfill({ json: envelope(snapshot) });
    return route.fulfill({ status: 503, json: { success: false, data: null, error: { message: 'Unavailable' } } });
  });
  await page.goto('/dashboard/risk/gic');
  const outlook = page.getByRole('region', { name: 'GIC risk outlook' });
  await expect(outlook.getByRole('status')).toHaveText('Forecast available');
  const model = page.getByRole('region', { name: 'Montana reference line' });
  await expect(model.getByText('0.36 A', { exact: true })).toBeVisible();
  const row = page.getByRole('row', { name: /Nurmijärvi/ });
  await expect(row).toContainText('15.2');
  await page.clock.fastForward(60_000);
  await expect(page.getByRole('main').getByRole('alert')).toContainText('Refresh failed');
  await expect(outlook.getByRole('status')).toHaveText('Forecast available');
  await expect(outlook.getByRole('region', { name: 'GIC threshold exceedance probability' })).toBeVisible();
  await expect(row).toContainText('Delayed');
  await expect(row).not.toContainText('15.2');
  await expect(page.getByRole('heading', { name: 'Nurmijärvi · NUR' })).toBeVisible();
  await expect(model.getByText('Delayed', { exact: true })).toBeVisible();
  await expect(model.getByText('0.36 A', { exact: true })).toHaveCount(0);
  await expect(model.getByText('1.24 A', { exact: true })).toHaveCount(0);
  await expect(model.locator('.recharts-wrapper')).toBeVisible();
});

test('shows model assumptions when usable input is unavailable', async ({ page }) => {
  await mockSession(page);
  await page.route('**/api/v1/dashboard/risk/gic', route => route.fulfill({
    json: envelope({
      ...snapshot,
      reference_line: {
        ...referenceLine, status: 'unavailable', observed_at: null, eastward_field_v_per_km: null,
        induced_voltage_v: null, current_a: null, peak_30m_current_a: null, peak_30m_at: null, series: [],
      },
    }),
  }));
  await page.goto('/dashboard/risk/gic');
  const model = page.getByRole('region', { name: 'Montana reference line' });
  await expect(model.getByText('Unavailable', { exact: true })).toBeVisible();
  await expect(model.getByText(/6 consecutive hours of usable NEW/)).toBeVisible();
  await expect(model.getByText('5 Ω', { exact: true })).toBeVisible();
  await expect(model.locator('.recharts-wrapper')).toHaveCount(0);
});

test('shows a recent peak while a newer estimate is delayed', async ({ page }) => {
  await page.clock.setFixedTime(new Date(forecastNow));
  await mockGeomagneticForecast(page);
  await mockSession(page);
  await page.route('**/api/v1/dashboard/risk/gic', route => route.fulfill({
    json: envelope({
      ...snapshot,
      reference_line: { ...referenceLine, status: 'stale', eastward_field_v_per_km: null, induced_voltage_v: null, current_a: null },
    }),
  }));
  await page.goto('/dashboard/risk/gic');
  const outlook = page.getByRole('region', { name: 'GIC risk outlook' });
  await expect(outlook.getByRole('status')).toHaveText('Forecast available');
  await expect(outlook.getByRole('region', { name: 'GIC threshold exceedance probability' })).toBeVisible();
  const model = page.getByRole('region', { name: 'Montana reference line' });
  await expect(model.getByText('Delayed', { exact: true })).toBeVisible();
  await expect(model.getByText('0.36 A', { exact: true })).toHaveCount(0);
  await expect(model.getByText('1.24 A', { exact: true })).toBeVisible();
});

test('public GIC shows the dashboard station view without a session', async ({ page }) => {
  const dashboardRequests: string[] = [];
  await page.route('**/api/v1/dashboard/**', route => {
    dashboardRequests.push(new URL(route.request().url()).pathname);
    return route.fulfill({ status: 401, json: { success: false, data: null, error: null } });
  });
  await page.route('**/api/v1/risk/gic', route => route.fulfill({ json: envelope(snapshot) }));
  await page.goto('/impacts/power-grid');
  await expect(page.getByRole('heading', { level: 1, name: 'Power grid', exact: true })).toBeVisible();
  // The dashboard CSS loaded on this page must not reset the shared page footer.
  await expect(page.locator('main footer')).toHaveCSS('border-top-width', '1px');
  const model = page.getByRole('region', { name: 'Montana reference line' });
  await expect(model.getByText('0.36 A', { exact: true })).toBeVisible();
  await expect(model.getByText('1.24 A', { exact: true })).toBeVisible();
  await expect(model.locator('.recharts-wrapper')).toBeVisible();
  await expect(page.getByRole('heading', { name: 'European station coverage' })).toBeVisible();
  const map = page.getByRole('group', { name: 'European magnetometer station map' });
  const table = page.getByRole('table');
  await expect(table.getByRole('row', { name: /Nurmijärvi/ })).toContainText('123.1');
  await map.getByRole('button', { name: /San Pablo/ }).click();
  await expect(page.getByRole('heading', { name: 'San Pablo de los Montes · SPT' })).toBeVisible();
  await expect(page.getByText('No usable measurements')).toBeVisible();
  await table.getByRole('button', { name: /Nurmijärvi/ }).click();
  await expect(map.getByRole('button', { name: /Nurmijärvi/ })).toHaveAttribute('aria-pressed', 'true');
  await page.getByText('Method and data sources', { exact: true }).click();
  await expect(page.getByRole('link', { name: source.name })).toHaveAttribute('href', source.url);
  await expect(page.getByRole('link', { name: 'GIC risk API (JSON)' })).toHaveAttribute('href', '/api/v1/risk/gic');
  await expectAccessible(page);
  await page.setViewportSize({ width: 390, height: 844 });
  await expect(table.getByRole('cell', { name: '123.1', exact: true })).toBeVisible();
  expect(await table.evaluate(element => element.getBoundingClientRect().right)).toBeLessThanOrEqual(390);
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBeTruthy();
  await expectAccessible(page);
  // The menu checks the session once; the page itself reads nothing from the dashboard.
  expect(dashboardRequests).toEqual(['/api/v1/dashboard/me']);
});

test('public GIC keeps history and withdraws current estimates when a refresh fails', async ({ page }) => {
  await page.clock.install({ time: new Date(forecastNow) });
  await mockGeomagneticForecast(page);
  let reads = 0;
  await page.route('**/api/v1/risk/gic', route => reads++ === 0
    ? route.fulfill({ json: envelope(snapshot) })
    : route.fulfill({ status: 503, json: { success: false, data: null, error: null } }));
  await page.goto('/impacts/power-grid');
  const outlook = page.getByRole('region', { name: 'GIC risk outlook' });
  await expect(outlook.getByRole('status')).toHaveText('Forecast available');
  const model = page.getByRole('region', { name: 'Montana reference line' });
  await expect(model.getByText('0.36 A', { exact: true })).toBeVisible();
  const row = page.getByRole('row', { name: /Nurmijärvi/ });
  await expect(row).toContainText('15.2');
  await page.clock.fastForward(60_000);
  await expect(page.getByRole('main').getByRole('alert')).toContainText('Refresh failed');
  await expect(outlook.getByRole('status')).toHaveText('Forecast available');
  await expect(outlook.getByRole('region', { name: 'GIC threshold exceedance probability' })).toBeVisible();
  await expect(model.getByText('Delayed', { exact: true })).toBeVisible();
  await expect(model.getByText('0.36 A', { exact: true })).toHaveCount(0);
  await expect(model.locator('.recharts-wrapper')).toBeVisible();
  await expect(row).toContainText('Delayed');
  await expect(row).not.toContainText('15.2');
});

test('both GIC pages show the line-current forecast above the reference line', async ({ page }) => {
  const errors: string[] = [];
  const forecastRequests = new Set<string>();
  page.on('pageerror', error => errors.push(error.message));
  page.on('request', request => {
    const path = new URL(request.url()).pathname;
    if (path.startsWith('/api/v1/forecasts/')) forecastRequests.add(path);
  });
  await page.clock.setFixedTime(new Date(forecastNow));
  await mockGeomagneticForecast(page, missingWindow);
  await mockSession(page);
  await page.route('**/api/v1/dashboard/risk/gic', route => route.fulfill({ json: envelope(snapshot) }));
  await page.route('**/api/v1/risk/gic', route => route.fulfill({ json: envelope(snapshot) }));

  for (const path of ['/impacts/power-grid', '/dashboard/risk/gic']) {
    await page.goto(path);
    const outlook = page.getByRole('region', { name: 'GIC risk outlook' });
    const model = page.getByRole('region', { name: 'Montana reference line' });
    await expect(outlook.getByRole('status')).toHaveText('Partial forecast');
    await expect(outlook.getByText('Western Montana reference line · Experimental 24-hour forecast')).toBeVisible();
    await expect(outlook.getByText(/historical observations from .*Newport/i)).toBeVisible();
    await expect(model).toBeVisible();
    expect(await outlook.evaluate(element => element.getBoundingClientRect().top))
      .toBeLessThan(await model.evaluate(element => element.getBoundingClientRect().top));
    const threshold = outlook.getByText('Screening threshold', { exact: true }).locator('..');
    await expect(threshold.getByRole('definition')).toHaveText('1 A');
    const issued = outlook.getByText('Forecast issued', { exact: true }).locator('..');
    await expect(issued.locator('time')).toHaveAttribute('datetime', forecastIssue);
    const peak = outlook.getByText('Highest three-hour probability', { exact: true }).locator('..').getByRole('definition').first();
    await expect(peak).toHaveText(highRisk);
    const chart = outlook.getByRole('region', { name: 'GIC threshold exceedance probability', exact: true });
    await expect(chart.locator('.recharts-wrapper > svg.recharts-surface')).toBeVisible();
    await expect(chart.getByRole('application')).toContainText('50%');
    const curve = chart.locator('path.recharts-line-curve');
    await expect(curve).toBeVisible();
    await expect(curve).toHaveAttribute('d', /^M[^M]+M[^M]+$/);
    await expect(chart.locator('circle.recharts-line-dot')).toHaveCount(7);
    const intervalSelect = chart.getByRole('combobox', { name: 'Forecast interval (UTC)' });
    await expect(intervalSelect.locator('option')).toHaveCount(8);
    const probability = chart.getByRole('definition');
    await intervalSelect.selectOption(windowStarts[highWindow]);
    await expect(probability).toHaveText(highRisk);
    await intervalSelect.selectOption(windowStarts[0]);
    await expect(probability).toHaveText(lowRisk);
    await intervalSelect.selectOption(windowStarts[missingWindow]);
    await expect(probability).toHaveText('Unavailable');
    await expect(outlook.getByText(/\b(?:Kp|ap|Dst)\b/)).toHaveCount(0);
  }

  await page.setViewportSize({ width: 390, height: 844 });
  const chart = page.getByRole('region', { name: 'GIC threshold exceedance probability', exact: true });
  expect(await chart.evaluate(element => element.getBoundingClientRect().right)).toBeLessThanOrEqual(390);
  await expect.poll(() => page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true);
  expect([...forecastRequests]).toEqual([forecastPath]);
  expect(errors).toEqual([]);
});

test('a failed geomagnetic forecast keeps the line estimate and stations visible', async ({ page }) => {
  await page.clock.setFixedTime(new Date(forecastNow));
  await page.route(`**${forecastPath}`, route => route.fulfill({
    status: 503, json: { success: false, data: null, error: { message: 'Unavailable' } },
  }));
  await page.route('**/api/v1/risk/gic', route => route.fulfill({ json: envelope(snapshot) }));
  await page.goto('/impacts/power-grid');
  const outlook = page.getByRole('region', { name: 'GIC risk outlook' });
  await expect(outlook.getByRole('status')).toHaveText('Forecast unavailable');
  await expect(outlook.getByRole('region', { name: 'GIC threshold exceedance probability' })).toHaveCount(0);
  const model = page.getByRole('region', { name: 'Montana reference line' });
  await expect(model.getByText('0.36 A', { exact: true })).toBeVisible();
  await expect(page.getByRole('row', { name: /Nurmijärvi/ })).toContainText('15.2');
});


test('a failed initial GIC snapshot still shows the independently available forecast', async ({ page }) => {
  await page.clock.setFixedTime(new Date(forecastNow));
  await mockGeomagneticForecast(page);
  await page.route('**/api/v1/risk/gic', route => route.fulfill({
    status: 503, json: { success: false, data: null, error: { message: 'Unavailable' } },
  }));
  await page.goto('/impacts/power-grid');
  const outlook = page.getByRole('region', { name: 'GIC risk outlook' });
  await expect(outlook.getByRole('status')).toHaveText('Forecast available');
  await expect(page.getByRole('main').getByRole('alert')).toContainText('Magnetometer data could not be loaded');
});


test('a failed refresh switches from the cached server outlook to the independent forecast', async ({ page }) => {
  await page.clock.install({ time: new Date(forecastNow) });
  await mockGeomagneticForecast(page);
  let reads = 0;
  await page.route('**/api/v1/risk/gic', route => {
    if (reads++) return route.fulfill({ status: 503, json: { success: false, data: null, error: null } });
    const row = { start: forecastNow, end: new Date(Date.parse(forecastNow) + 10800000).toISOString(),
      probability: 0.9 };
    return route.fulfill({ json: envelope({ ...snapshot,
      outlook: { status: 'partial', thresholdA: 1, rows: [row], issuedAt: forecastNow, peak: row },
    }) });
  });
  await page.goto('/impacts/power-grid');
  const outlook = page.getByRole('region', { name: 'GIC risk outlook' });
  await expect(outlook.getByRole('status')).toHaveText('Partial forecast');
  await page.clock.fastForward(60_000);
  await expect(page.getByRole('main').getByRole('alert')).toContainText('Refresh failed');
  await expect(outlook.getByRole('status')).toHaveText('Forecast available');
});
