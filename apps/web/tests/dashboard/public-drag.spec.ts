import { expect, test } from '@playwright/test';

const path = '/impacts/satellite-drag';
const api = '**/api/v1/risks/leo-drag';
const density = 8.03e-13;
const issue = '2026-11-29T08:00:00Z';
const hour = 3_600_000;

function assessment(loss = 124, risk = 'elevated') {
  return { success: true, error: null, data: {
    start_time: issue,
    end_time: '2026-11-30T08:00:00Z',
    source: { geomagnetic_observed_at: '2026-11-29T05:00:00Z' },
    meta: { source: { model: 'JB2008' } },
    estimated_altitude_loss_m: loss,
    delta_v_loss_m_s: 0.021,
    mean_density_kg_m3: density,
    drag_risk: risk,
    predictions: Array.from({ length: 25 }, (_, lead) => ({
      valid_time: new Date(Date.parse(issue) + lead * hour).toISOString(), lead_hours: lead,
      estimated_altitude_loss_m: loss * lead / 24, delta_v_loss_m_s: 0.021 * lead / 24, mean_density_kg_m3: density,
    })),
  } };
}

test('public drag assessment shows a reference satellite and hourly model estimates', async ({ page }) => {
  const dashboardRequests: string[] = [];
  page.on('request', request => {
    const { pathname } = new URL(request.url());
    if (pathname.startsWith('/api/v1/dashboard/')) dashboardRequests.push(pathname);
  });
  await page.route(api, async route => {
    expect(route.request().method()).toBe('POST');
    expect(route.request().postDataJSON()).toEqual({
      altitude_km: 450, inclination_deg: 51.6, mass_kg: 100, effective_area_m2: 0.5, drag_coefficient: 2.2,
      horizon_hours: 24, thresholds: { elevated_altitude_loss_m: 100, high_altitude_loss_m: 250 },
    });
    await route.fulfill({ json: assessment() });
  });
  await page.goto(path);
  await expect(page.getByRole('heading', { level: 1, name: 'Satellite drag', exact: true })).toBeVisible();
  const result = page.getByRole('region', { name: 'Drag assessment' });
  await expect(result.getByText('Elevated', { exact: true })).toBeVisible();
  await expect(result.getByText('124 m', { exact: true })).toBeVisible();
  await expect(result.getByText('0.021 m/s', { exact: true })).toBeVisible();
  await expect(page.getByRole('complementary', { name: 'Reference satellite' })).toContainText('JB2008');
  await expect(page.getByRole('region', { name: 'Estimated cumulative altitude loss' }).locator('.recharts-line-curve')).toBeVisible();
  await page.getByText('Hourly estimates', { exact: true }).click();
  await expect(page.getByRole('row').last()).toContainText('+24 h');
  await expect(page.getByRole('link', { name: 'Get this assessment for your spacecraft' })).toHaveAttribute('href', '/access');
  await page.setViewportSize({ width: 390, height: 844 });
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true);
  // The menu checks the session once; the page itself reads nothing from the dashboard.
  expect(dashboardRequests).toEqual(['/api/v1/dashboard/me']);
});

test('retry recovers a public drag assessment and preserves the last result on refresh failure', async ({ page }) => {
  let attempts = 0;
  await page.route(api, async route => {
    attempts++;
    if (attempts === 2) await route.fulfill({ json: assessment(42, 'low') });
    else await route.fulfill({ status: 503, json: { success: false, data: null, error: { message: 'Not ready' } } });
  });
  await page.goto(path);
  const error = page.getByRole('main').getByRole('alert');
  await expect(error).toHaveText('The latest drag assessment is unavailable.');
  await expect(page.getByRole('region', { name: 'Drag assessment' })).toHaveCount(0);
  await page.getByRole('button', { name: 'Refresh', exact: true }).click();
  await expect(page.getByRole('region', { name: 'Drag assessment' }).getByText('42 m', { exact: true })).toBeVisible();
  await page.getByRole('button', { name: 'Refresh', exact: true }).click();
  await expect(error).toContainText(/Showing the assessment from \d\d:\d\d UTC\./);
  await expect(page.getByRole('region', { name: 'Drag assessment' }).getByText('42 m', { exact: true })).toBeVisible();
});

test('impact breadcrumbs name the group without linking it and mark one current page', async ({ page }) => {
  await page.route(api, route => route.fulfill({ json: assessment() }));
  await page.goto(path);
  const trail = page.getByRole('navigation', { name: 'Breadcrumb', exact: true });
  await expect(trail.getByRole('listitem')).toHaveText(['Argus', 'Impacts', 'Satellite drag']);
  await expect(trail.getByRole('link', { name: 'Impacts', exact: true })).toHaveCount(0);
  await expect(trail.locator('[aria-current="page"]')).toHaveText(['Satellite drag']);
});
