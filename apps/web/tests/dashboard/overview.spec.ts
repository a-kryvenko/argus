import { test, expect, type Page } from '@playwright/test';
import { captureScreenshot } from './screenshot';
import { mockSDO, sdoFixture } from '../fixtures/sdo';
import { expectAccessible } from './axe';

const time = '2026-10-30T12:00:00Z';
const image = `https://media.example/forecasts/summary/images/${'a'.repeat(64)}.svg`;
function fixture() {
  const item = (title: string, value: number | null, risk_level: number, measurements = '', image_url: string | null = null) =>
    ({ title, value, risk_level, measurements, image_url, observed_at: value === null ? null : time });
  return {
    generated_at: time, cme_events_available: true, sdo_images: sdoFixture(),
    cme_events: [{ event_id: 'CME-2026-10-29', source_url: 'https://example.org/cme', observed_at: time,
      arrival_window_start: time, arrival_window_end: null }],
    observations: {
      plasma: { title: 'Plasma', risk_level: 2, items: [item('v', 540, 2, 'km/s', image), item('n', 8.25, 0, 'cm⁻³'), item('t', null, 0, 'K')] },
      geo: { title: 'Geomagnetic', risk_level: 4, items: [item('Kp', 5, 1), item('Ap', 48, 1), item('Dst', -160, 4, 'nT')] },
      hmf: { title: 'HMF', risk_level: 3, items: [item('Bt', 16, 3, 'nT'), item('Bz', -8, 1, 'nT')] },
      radio: { title: 'Radio', risk_level: 0, items: [item('F10.7', 155.26, 0, 'sfu')] },
    },
  };
}
const issue = '2026-10-30T12:00:00Z';
const forecastPoint = (hours: number, variables: Record<string, unknown>) =>
  ({ valid_time: new Date(Date.parse(issue) + hours * 3_600_000).toISOString(), lead_hours: hours, variables });
const forecasts = {
  'geomagnetic-activity': { target: 'geomagnetic-activity', issue_time: issue, horizon_hours: 48, available_variables: ['kp'], predictions: [
    forecastPoint(1, { kp: { continuous: null, binary: [{ threshold: 5, probability: .2 }] } }),
    forecastPoint(6, { kp: { continuous: null, binary: [{ threshold: 5, probability: .62 }] } }),
    forecastPoint(12, { kp: { continuous: null, binary: [{ threshold: 5, probability: .4 }] } }),
  ] },
  'solar-wind-speed': { target: 'solar-wind-speed', issue_time: issue, horizon_hours: 96, available_variables: ['v'], predictions: [
    forecastPoint(1, { v: { continuous: { q10: 500, q50: 540, q90: 580 }, binary: [{ threshold: 500, probability: .3 }] } }),
    forecastPoint(9, { v: { continuous: { q10: 560, q50: 610.4, q90: 690 }, binary: [{ threshold: 500, probability: .45 }] } }),
  ] },
  'solar-wind-events': { issue_time: issue, events: [
    { event_id: 'old', status: 'prediction_elapsed', source: 'DONKI/WSA-ENLIL', arrival_at: '2026-10-29T00:00:00Z' },
    { event_id: 'next', status: 'predicted_hit', source: 'DONKI/WSA-ENLIL', arrival_at: '2026-10-31T06:00:00Z', glancing_blow: false },
  ] },
};
async function mock(page: Page, data = fixture()) {
  await mockSDO(page);
  for (const [target, forecast] of Object.entries(forecasts))
    await page.route(`**/api/v1/forecasts/${target}`, route => route.fulfill({ json: { success: true, data: forecast, error: null } }));
  await page.route('**/api/v1/summary', route => route.fulfill({ json: { success: true, data, error: null } }));
  await page.route('https://media.example/forecasts/summary/images/*', route => route.fulfill({ contentType: 'image/svg+xml',
    body: '<svg xmlns="http://www.w3.org/2000/svg" width="480" height="240"><path d="M0 200 L240 120 L480 40" stroke="orange" fill="none"/></svg>' }));
}

test('the Now page opens with the storm level, a plain summary and the outlook', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', error => errors.push(error.message));
  await mock(page);
  await page.goto('/');
  const header = page.locator('main > header');
  await expect(header.getByRole('heading', { level: 1 })).toHaveText('Space weather now');
  await expect(header).toContainText('G1 · Minor storm');
  await expect(header).toContainText('A minor storm (G1) is in progress. The solar wind is fast at 540 km/s with a southward magnetic field that can drive storms.');
  await expect(header).toContainText('Observed 12:00 UTC');
  await expect(page.locator('main h2')).toHaveText(['Outlook', 'Current conditions', 'The Sun today']);

  const storm = page.getByRole('region', { name: 'Geomagnetic storm (Kp ≥ 5)' });
  await expect(storm).toContainText('62%');
  await expect(storm).toContainText('Storm likely');
  await expect(storm).toContainText('Highest Fri 30 Oct, 18:00 UTC · next 48 h');
  const wind = page.getByRole('region', { name: 'Solar wind peak' });
  await expect(wind).toContainText('610');
  await expect(wind).toContainText('Fri 30 Oct, 21:00 UTC · 45% chance of ≥ 500 km/s');
  const cme = page.getByRole('region', { name: 'Next CME arrival' });
  await expect(cme).toContainText('Sat 31 Oct, 06:00 UTC');
  await expect(cme).toContainText('Direct hit');
  await expect(cme).toContainText('1 CME observed in the last 7 days');
  await expect(cme.getByRole('link', { name: 'Solar events' })).toHaveAttribute('href', '/forecasts/solar-events');

  const speed = page.getByRole('region', { name: 'Solar wind speed', exact: true });
  await expect(speed).toHaveAttribute('data-tone', 'warning');
  await expect(speed).toContainText('540');
  await expect(speed).toContainText('High');
  const chart = speed.getByRole('img');
  await expect(chart).toHaveAttribute('src', image);
  await expect.poll(() => chart.evaluate(node => (node as HTMLImageElement).naturalWidth)).toBe(480);
  await expect(page.getByRole('region', { name: 'Solar wind density', exact: true })).toContainText('8.3');
  await expect(page.getByRole('region', { name: 'Kp index', exact: true })).toContainText('Minor storm');
  // The API rates this Kp 5 sample as risk 1 (watch); the tile must follow the G-scale like the badge.
  await expect(page.getByRole('region', { name: 'Kp index', exact: true })).toHaveAttribute('data-tone', 'warning');
  await expect(page.locator('main > header').getByText('G1 · Minor storm')).toHaveAttribute('data-tone', 'warning');
  await expect(page.getByRole('region', { name: 'Dst index', exact: true })).toHaveAttribute('data-tone', 'extreme');
  await expect(page.getByRole('link', { name: 'All observations' })).toHaveAttribute('href', '/observations');
  await captureScreenshot(page, { path: 'test-results/overview-desktop.png', fullPage: true });
  await expectAccessible(page);
  expect(errors).toEqual([]);
});

test('homepage tiles reflow without page overflow', async ({ page }) => {
  await mock(page);
  await page.goto('/');
  const tiles = ['Solar flux F10.7', 'Solar wind speed', 'Solar wind density'].map(name => page.getByRole('region', { name, exact: true }));
  const outlook = ['Geomagnetic storm (Kp ≥ 5)', 'Solar wind peak', 'Next CME arrival'].map(name => page.getByRole('region', { name }));
  await expect(tiles[0]).toBeVisible();
  const navigation = page.getByRole('navigation', { name: 'Main navigation' });
  await expect(navigation.locator('svg')).toHaveCount(0);
  const impacts = page.getByRole('navigation', { name: 'Impacts' });
  await expect(impacts.getByRole('link', { name: 'Satellite drag' })).toHaveAttribute('href', '/impacts/satellite-drag');
  await expect(impacts.getByRole('link', { name: 'Power grid' })).toHaveAttribute('href', '/impacts/power-grid');
  // Expected driver tiles per row at each width; up to 1024 px the navigation is a drawer.
  for (const [width, perRow] of [[1440, 6], [1300, 3], [900, 3], [390, 2], [320, 2]] as const) {
    await page.setViewportSize({ width, height: 1000 });
    if (width > 1024) await expect(navigation.getByRole('link', { name: 'Now', exact: true })).toBeVisible();
    else await expect(page.getByRole('button', { name: 'Menu' })).toBeVisible();
    const [a, b, c] = await Promise.all(tiles.map(async tile => (await tile.boundingBox())!));
    expect(b.y).toBe(a.y);
    if (perRow >= 3) expect(c.y).toBe(a.y); else expect(c.y).toBeGreaterThan(a.y);
    // The outlook is one row or one column, never two tiles and an orphan.
    const [first, second, third] = await Promise.all(outlook.map(async tile => (await tile.boundingBox())!));
    if (width <= 860) expect([second.y > first.y, third.y > second.y]).toEqual([true, true]);
    else expect([second.y, third.y]).toEqual([first.y, first.y]);
    expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
    // The top bar keeps both account links on screen next to the menu button.
    const access = (await page.getByRole('link', { name: 'Get access', exact: true }).boundingBox())!;
    expect(access.x + access.width).toBeLessThanOrEqual(width);
  }
  await captureScreenshot(page, { path: 'test-results/overview-mobile.png', fullPage: true });
  await expectAccessible(page);
});

test('homepage states missing forecasts, CMEs, images and delayed solar wind plainly', async ({ page }) => {
  const data = fixture();
  data.cme_events_available = false;
  data.observations.plasma.items[0].observed_at = '2026-10-30T11:40:00Z';
  await mock(page, data);
  await page.route('**/api/v1/forecasts/geomagnetic-activity', route => route.fulfill({ status: 503, json: { success: false, data: null, error: null } }));
  await page.route('**/api/v1/forecasts/solar-wind-events', route => route.fulfill({ json: { success: true, error: null,
    data: { issue_time: issue, events: [forecasts['solar-wind-events'].events[0]] } } }));
  await page.route('https://media.example/forecasts/summary/images/*', route => route.fulfill({ status: 404 }));
  await page.goto('/');
  const speed = page.getByRole('region', { name: 'Solar wind speed', exact: true });
  await expect(speed).toContainText('540');
  await expect(speed.getByRole('img')).toHaveCount(0);
  await expect(page.locator('main > header')).toContainText('Solar wind data delayed');
  await expect(page.getByRole('region', { name: 'Geomagnetic storm (Kp ≥ 5)' })).toContainText('Forecast unavailable');
  const cme = page.getByRole('region', { name: 'Next CME arrival' });
  await expect(cme).toContainText('None expected');
  await expect(cme).toContainText('ENLIL arrival predictions');
});

test('homepage can retry an unavailable summary', async ({ page }) => {
  await page.route('**/api/v1/summary', route => route.fulfill({ status: 503, json: { success: false, data: null, error: null } }));
  await page.goto('/');
  await expect(page.getByRole('main').getByRole('alert')).toContainText('Could not load data');
  await mock(page);
  await page.getByRole('button', { name: 'Try again', exact: true }).click();
  await expect(page.getByRole('region', { name: 'Solar wind speed', exact: true })).toBeVisible();
});
