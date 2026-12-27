import { expect, test } from '@playwright/test';
import { expectAccessible } from './axe';

// Public pages render their structure and error states here; demo pages add real fixture data.
// Data-backed public and dashboard pages are checked in their own specs with expectAccessible.
const pages = ['/', '/conditions', '/conditions/solar-wind-speed', '/conditions/solar-wind-speed/accuracy',
  '/conditions/solar-events', '/aurora', '/accuracy', '/impacts/satellite-drag', '/impacts/power-grid', '/access', '/help', '/terms-of-service', '/dashboard/login', '/dashboard/register',
  '/dashboard/reset-password', '/dashboard/reset-password#token', '/dashboard/confirm-email', '/dashboard/confirm-email#token',
  '/dashboard/unsubscribe', '/dashboard/unsubscribe#token',
  '/demo?offset=0', '/demo/conditions?offset=0', '/demo/conditions/geomagnetic-activity?offset=0', '/demo/conditions/solar-events?offset=0',
  '/demo/aurora?offset=0', '/demo/impacts/satellite-drag?offset=0', '/demo/impacts/power-grid?offset=0'];

for (const width of [1440, 390]) for (const path of pages) {
  test(`${path} at ${width}px meets WCAG 2.1 AA and fits the screen`, async ({ page }) => {
    await page.setViewportSize({ width, height: 900 });
    await page.goto(path);
    await expect(page.locator('h1').first()).toBeVisible();
    await page.waitForLoadState('networkidle');
    await expectAccessible(page);
    expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
  });
}

test('a CME arrival table with unavailable values scrolls inside its box on a phone', async ({ page }) => {
  const event = (id: string, arrival: string) => ({ event_id: id, kind: 'CME', status: 'predicted_hit', source: 'DONKI/WSA-ENLIL', arrival_at: arrival, source_url: null });
  await page.route('**/api/v1/forecasts/solar-wind-events', route => route.fulfill({ json: { success: true, error: null, data: {
    issue_time: '2026-10-30T12:00:00Z', source_status: {}, cme_speed: null,
    events: [event('2026-10-29T15:48:00-CME-001', '2026-10-31T06:00:00Z'), event('2026-10-27T01:00:00-CME-001', '2026-10-29T00:00:00Z')] } } }));
  await page.setViewportSize({ width: 390, height: 900 });
  await page.goto('/conditions/solar-events');
  const table = page.getByRole('region', { name: 'Expected CME arrivals' });
  await expect(table.getByText('Unavailable').first()).toBeAttached();
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
  await expectAccessible(page);
});
