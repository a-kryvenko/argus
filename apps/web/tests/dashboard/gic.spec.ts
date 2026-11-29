import { expect, test, type Page } from '@playwright/test';

const time = '2026-11-26T12:00:00Z';
const observed = '2026-11-26T11:59:00Z';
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
];
const peakTime = '2026-11-26T11:45:00Z';
const referenceLine = {
  station_code: 'NUR', location: 'Nurmijärvi, Finland', length_km: 100, bearing_deg: 90,
  loop_resistance_ohm: 5, ground_resistivity_ohm_m: 1 / 0.031, history_minutes: 360,
  status: 'fresh', observed_at: observed, eastward_field_v_per_km: -0.018, induced_voltage_v: 1.8,
  current_a: 0.36, peak_30m_current_a: 1.24, peak_30m_at: peakTime,
  series: [{ time: peakTime, current_a: 1.24 }, { time: observed, current_a: 0.36 }],
};
const snapshot = { generated_at: time, reference_line: referenceLine, stations };
const envelope = (data: unknown) => ({ success: true, data, error: null });

async function mockSession(page: Page) {
  await page.route('**/api/v1/dashboard/me', route => route.fulfill({
    json: envelope({ id: 2, username: 'member', active: true, groups: [], permissions: [] }),
  }));
}

test('shows station screening and lets the reader inspect unavailable coverage', async ({ page }) => {
  await mockSession(page);
  await page.route('**/api/v1/dashboard/risk/gic', route => route.fulfill({ json: envelope(snapshot) }));
  await page.goto('/dashboard/risk/gic');
  await expect(page.getByRole('heading', { name: 'GIC risk for European power lines' })).toBeVisible();
  const model = page.getByRole('region', { name: 'Nurmijärvi reference line' });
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
  await expect(page.getByRole('link', { name: 'Nurmijärvi conductivity study' })).toHaveAttribute('href', 'https://doi.org/10.1029/2006SW000229');
  await page.setViewportSize({ width: 390, height: 844 });
  const table = page.getByRole('table');
  await expect(table.getByRole('cell', { name: '123.1', exact: true })).toBeVisible();
  expect(await table.evaluate(element => element.getBoundingClientRect().right)).toBeLessThanOrEqual(390);
  expect(await model.evaluate(element => element.getBoundingClientRect().right)).toBeLessThanOrEqual(390);
});

test('keeps history and withdraws current rates when a refresh fails', async ({ page }) => {
  await page.clock.install();
  await mockSession(page);
  let reads = 0;
  await page.route('**/api/v1/dashboard/risk/gic', route => {
    if (reads++ === 0) return route.fulfill({ json: envelope(snapshot) });
    return route.fulfill({ status: 503, json: { success: false, data: null, error: { message: 'Unavailable' } } });
  });
  await page.goto('/dashboard/risk/gic');
  const model = page.getByRole('region', { name: 'Nurmijärvi reference line' });
  await expect(model.getByText('0.36 A', { exact: true })).toBeVisible();
  const row = page.getByRole('row', { name: /Nurmijärvi/ });
  await expect(row).toContainText('15.2');
  await page.clock.fastForward(60_000);
  await expect(page.getByRole('main').getByRole('alert')).toContainText('Refresh failed');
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
  const model = page.getByRole('region', { name: 'Nurmijärvi reference line' });
  await expect(model.getByText('Unavailable', { exact: true })).toBeVisible();
  await expect(model.getByText(/6 consecutive hours of usable NUR/)).toBeVisible();
  await expect(model.getByText('5 Ω', { exact: true })).toBeVisible();
  await expect(model.locator('.recharts-wrapper')).toHaveCount(0);
});

test('shows a recent peak while a newer estimate is delayed', async ({ page }) => {
  await mockSession(page);
  await page.route('**/api/v1/dashboard/risk/gic', route => route.fulfill({
    json: envelope({
      ...snapshot,
      reference_line: { ...referenceLine, status: 'stale', eastward_field_v_per_km: null, induced_voltage_v: null, current_a: null },
    }),
  }));
  await page.goto('/dashboard/risk/gic');
  const model = page.getByRole('region', { name: 'Nurmijärvi reference line' });
  await expect(model.getByText('Delayed', { exact: true })).toBeVisible();
  await expect(model.getByText('0.36 A', { exact: true })).toHaveCount(0);
  await expect(model.getByText('1.24 A', { exact: true })).toBeVisible();
});

test('public GIC shows the dashboard station view without a session', async ({ page }) => {
  const dashboardRequests: string[] = [];
  await page.route('**/api/v1/dashboard/**', route => {
    dashboardRequests.push(route.request().url());
    return route.fulfill({ status: 401, json: { success: false, data: null, error: null } });
  });
  await page.route('**/api/v1/risk/gic', route => route.fulfill({ json: envelope(snapshot) }));
  await page.goto('/risk/gic');
  await expect(page.getByRole('heading', { name: 'GIC risk for European power lines' })).toBeVisible();
  const model = page.getByRole('region', { name: 'Nurmijärvi reference line' });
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
  await page.setViewportSize({ width: 390, height: 844 });
  await expect(table.getByRole('cell', { name: '123.1', exact: true })).toBeVisible();
  expect(await table.evaluate(element => element.getBoundingClientRect().right)).toBeLessThanOrEqual(390);
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBeTruthy();
  expect(dashboardRequests).toEqual([]);
});

test('public GIC keeps history and withdraws current estimates when a refresh fails', async ({ page }) => {
  await page.clock.install();
  let reads = 0;
  await page.route('**/api/v1/risk/gic', route => reads++ === 0
    ? route.fulfill({ json: envelope(snapshot) })
    : route.fulfill({ status: 503, json: { success: false, data: null, error: null } }));
  await page.goto('/risk/gic');
  const model = page.getByRole('region', { name: 'Nurmijärvi reference line' });
  await expect(model.getByText('0.36 A', { exact: true })).toBeVisible();
  const row = page.getByRole('row', { name: /Nurmijärvi/ });
  await expect(row).toContainText('15.2');
  await page.clock.fastForward(60_000);
  await expect(page.getByRole('main').getByRole('alert')).toContainText('Refresh failed');
  await expect(model.getByText('Delayed', { exact: true })).toBeVisible();
  await expect(model.getByText('0.36 A', { exact: true })).toHaveCount(0);
  await expect(model.locator('.recharts-wrapper')).toBeVisible();
  await expect(row).toContainText('Delayed');
  await expect(row).not.toContainText('15.2');
});
