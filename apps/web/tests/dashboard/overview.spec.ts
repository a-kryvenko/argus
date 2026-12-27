import { test, expect, type Page } from '@playwright/test';
import { captureScreenshot } from './screenshot';
import { mockSDO } from '../fixtures/sdo';
import { expectAccessible } from './axe';
import { mockReleases } from './release';

const HOUR = 3_600_000;
const noon = Date.parse('2026-10-30T12:00:00Z'); // a Friday
const at = (hours: number) => new Date(noon + hours * HOUR).toISOString();
const latest: Record<string, number> = { v: 540, n: 8.25, bz: -8, bt: 9, kp: 3, dst: -40, f10_7: 155.26 };

type Options = { clock?: number; values?: Record<string, number>; windDelayed?: boolean; issue?: string };

/** `clock` hours after a Friday noon, with an hourly history. The mocked storm forecast covers 48 hours, the wind forecast 96. */
async function mock(page: Page, { clock = 0, values = {}, windDelayed, issue = at(Math.floor(clock)) }: Options = {}) {
  await page.clock.install({ time: new Date(noon + clock * HOUR + 10_000) });
  await mockSDO(page);
  await page.route('**/api/v1/observations**', route => {
    const url = new URL(route.request().url());
    const keys = url.searchParams.get('observations')!.split(',');
    const from = Date.parse(url.searchParams.get('from') ?? ''), to = Date.parse(url.searchParams.get('to') ?? '');
    const data = !url.pathname.endsWith('/history')
      ? Object.fromEntries(keys.map(key => [key, { value: values[key] ?? latest[key], observed_at: at(windDelayed && key === 'v' ? clock - 1 : clock) }]))
      : { from: url.searchParams.get('from'), to: url.searchParams.get('to'), series: Object.fromEntries(keys.map(key => [key, {
        points: Array.from({ length: (to - from) / HOUR }, (_, i) => ({ observed_at: new Date(from + i * HOUR).toISOString(), value: latest[key] })),
        coverage: { expected_slots: 1, usable_slots: 1, missing_slots: 0, invalid_slots: 0, percent: 100, resolution_seconds: 3600, gaps: [] },
      }])) };
    return route.fulfill({ json: { success: true, data, error: null } });
  });
  await mockReleases(page, issue);
  await page.route('**/api/v1/forecasts/solar-wind-events', route => route.fulfill({ json: { success: true, error: null, data: { issue_time: at(0), events: [
    { event_id: 'old', status: 'prediction_elapsed', source: 'DONKI/WSA-ENLIL', arrival_at: at(-36) },
    { event_id: 'next', status: 'predicted_hit', source: 'DONKI/WSA-ENLIL', arrival_at: at(18), glancing_blow: false },
  ] } } }));
}
const hero = (page: Page) => page.locator('main header');
const day = (page: Page, name: string) => page.getByRole('group', { name: 'Day', exact: true }).getByRole('button', { name });
const card = (page: Page, name: string) => page.getByRole('region', { name, exact: true });

test('the Now page opens with a conclusion, the next days and the current conditions', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', error => errors.push(error.message));
  await mock(page);
  await page.goto('/');
  await expect(hero(page).getByRole('heading', { level: 1 })).toHaveText('Storm possible on Saturday');
  await expect(hero(page)).toHaveAttribute('data-tone', 'watch');
  await expect(hero(page)).toContainText('G0 · Quiet now');
  await expect(hero(page)).toContainText('Observed 12:00 UTC');
  await expect(hero(page)).toContainText('A CME should reach Earth around Sat 31 Oct, 06:00 UTC. The chance of a geomagnetic storm (Kp ≥ 5) peaks at 47% on Sat 31 Oct, 09:00 UTC.');
  await expect(hero(page)).toContainText('The solar wind is fast at 540 km/s with a southward magnetic field that can drive storms.');
  await expect(hero(page)).not.toContainText('was issued');
  await expect(hero(page).getByRole('link', { name: 'See how it develops' })).toHaveAttribute('href', '/conditions');
  await expect(page.locator('main h2')).toHaveText(['Next four days', 'Conditions now and next', 'The Sun in nine wavelengths']);

  // The page opens on the day with the highest chance.
  await expect(day(page, 'Saturday 31')).toHaveAttribute('aria-pressed', 'true');
  await expect(day(page, 'Saturday 31')).toContainText('47%');
  await expect(day(page, 'Saturday 31')).toContainText('Storm possible');
  await expect(day(page, 'Sunday 1')).toContainText('Storm forecast until 12:00 UTC');
  // The storm forecast is shorter than the wind forecast.
  await expect(day(page, 'Monday 2')).toContainText('—');
  await expect(day(page, 'Monday 2')).toContainText('No storm forecast yet');
  await expect(day(page, 'Monday 2')).toContainText('Wind up to 458 km/s');

  const speed = card(page, 'Solar wind speed');
  await expect(speed).toContainText('540km/s');
  // The peak of the visible 24 hours; the wind forecast itself goes on for four days.
  await expect(speed).toContainText('Up to 445 km/s, Sat 31 Oct, 04:00 UTC');
  await expect(page.getByRole('region', { name: 'Conditions now and next' })).toContainText('Last 24 hoursNext 24 hours');
  await expect(speed.getByRole('link', { name: 'Solar wind speed' })).toHaveAttribute('href', '/conditions/solar-wind-speed');
  await expect(card(page, 'Kp index')).toContainText('Up to 47% chance of Kp ≥ 5, Sat 31 Oct, 09:00 UTC');
  await expect(card(page, 'Magnetic field Bz')).toContainText('-8nT');
  await expect(page.getByRole('main').getByRole('link', { name: 'Conditions & forecast' })).toHaveAttribute('href', '/conditions');
  await captureScreenshot(page, { path: 'test-results/overview-desktop.png', fullPage: true });
  await expectAccessible(page);
  expect(errors).toEqual([]);
});

test('a day shows its own hours, with chance numbers only under the pointer', async ({ page }) => {
  await mock(page);
  await page.goto('/');
  const levels = page.getByRole('img', { name: /^Chance of reaching each Kp level, Saturday 31/ });
  await expect(levels.locator('[data-chance]').first()).toBeVisible();
  await expect(levels.getByText('%')).toHaveCount(0);
  await levels.locator('[data-chance]').first().hover();
  await expect(levels.getByText('%')).toHaveCount(3);
  // Both charts of the day read the same time.
  await expect(page.getByRole('heading', { name: /^Solar wind speed, Saturday 31/ })).toContainText('km/s · Most likely · range');

  await day(page, 'Monday 2').click();
  await expect(day(page, 'Monday 2')).toHaveAttribute('aria-pressed', 'true');
  await expect(page.getByRole('img', { name: /^Chance of reaching each Kp level/ })).toHaveCount(0);
  await expect(page.getByRole('img', { name: /^Solar wind speed, Monday 2/ })).toBeVisible();

  await day(page, 'Today').click();
  await expect(page.getByRole('heading', { name: 'Kp index and the chance of reaching each level, Today' })).toBeVisible();
  // Twelve measured hours, then the forecast.
  await expect(page.getByRole('img', { name: /^Chance of reaching each Kp level, Today/ }).locator('rect[fill="var(--color-observed-bar)"]')).toHaveCount(12);
});

test('a storm in progress leads the page', async ({ page }) => {
  await mock(page, { values: { kp: 6 } });
  await page.goto('/');
  await expect(hero(page).getByRole('heading', { level: 1 })).toHaveText('Moderate storm in progress');
  await expect(hero(page)).toHaveAttribute('data-tone', 'warning');
  await expect(hero(page)).toContainText('G2 · Moderate storm now');
  await expect(hero(page).locator('h1 + p')).toHaveText(/^A moderate storm \(G2\) is in progress\./);
});

test('a CME that was due after the events release but before now is not announced', async ({ page }) => {
  // The events release is from Friday noon and its arrival was due on Saturday at 06:00.
  await mock(page, { clock: 19 });
  const events = page.waitForResponse('**/api/v1/forecasts/solar-wind-events');
  await page.goto('/');
  await (await events).finished();
  await expect(hero(page)).toContainText('The chance of a geomagnetic storm');
  // The chart marks come from the same release, so it has reached the page.
  await expect(card(page, 'Solar wind speed').locator('[data-mark="arrival"]').first()).toBeAttached();
  await expect(hero(page)).not.toContainText('CME');
});

test('the last hour of a day keeps its measurements and says that no forecast is left', async ({ page }) => {
  // The 23:00 release starts at midnight.
  await mock(page, { clock: 11.5 });
  await page.goto('/');
  await expect(day(page, 'Today')).toContainText('No storm forecast hours left today');
  await expect(day(page, 'Today')).toContainText('No wind forecast hours left today');
  await day(page, 'Today').click();
  await expect(page.getByRole('img', { name: /^Chance of reaching each Kp level, Today/ }).locator('rect[fill="var(--color-observed-bar)"]')).toHaveCount(23);
  await expect(page.getByRole('img', { name: /^Solar wind speed, Today/ })).toBeVisible();
});

test('homepage tiles reflow without page overflow', async ({ page }) => {
  await mock(page);
  await page.goto('/');
  const cards = ['Solar flux F10.7', 'Solar wind speed', 'Solar wind density'].map(name => card(page, name));
  const days = page.getByRole('group', { name: 'Day', exact: true }).getByRole('button');
  await expect(cards[0]).toBeVisible();
  await expect(days).toHaveCount(4);
  const navigation = page.getByRole('navigation', { name: 'Main navigation' });
  await expect(navigation.locator('svg')).toHaveCount(0);
  const impacts = page.getByRole('navigation', { name: 'Impacts' });
  await expect(impacts.getByRole('link', { name: 'Satellite drag' })).toHaveAttribute('href', '/impacts/satellite-drag');
  await expect(impacts.getByRole('link', { name: 'Power grid' })).toHaveAttribute('href', '/impacts/power-grid');
  // Cards and days per row at each width; up to 1024 px the navigation is a drawer.
  for (const [width, cardColumns, dayColumns] of [[1440, 3, 4], [1200, 2, 4], [900, 2, 2], [390, 1, 2], [320, 1, 2]] as const) {
    await page.setViewportSize({ width, height: 1000 });
    if (width > 1024) await expect(navigation.getByRole('link', { name: 'Now', exact: true })).toBeVisible();
    else await expect(page.getByRole('button', { name: 'Menu' })).toBeVisible();
    const [a, b, c] = await Promise.all(cards.map(async item => (await item.boundingBox())!));
    expect([b.y === a.y, c.y === a.y]).toEqual([cardColumns >= 2, cardColumns >= 3]);
    const rows = await days.evaluateAll(nodes => nodes.map(node => node.getBoundingClientRect().y));
    expect(rows.filter(y => y === rows[0])).toHaveLength(dayColumns);
    expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
    // The top bar keeps both account links on screen next to the menu button.
    const access = (await page.getByRole('link', { name: 'Get access', exact: true }).boundingBox())!;
    expect(access.x + access.width).toBeLessThanOrEqual(width);
  }
  await captureScreenshot(page, { path: 'test-results/overview-mobile.png', fullPage: true });
  await expectAccessible(page);
});

test('an old forecast and delayed solar wind are named as such', async ({ page }) => {
  await mock(page, { windDelayed: true, issue: at(-5) });
  await page.goto('/');
  await expect(hero(page)).toContainText('Solar wind: delayed');
  // A delayed speed does not describe the present.
  await expect(hero(page)).not.toContainText('540 km/s');
  await expect(hero(page)).toContainText('This forecast was issued Fri 30 Oct, 07:00 UTC; a newer one is not available yet.');
  await expect(card(page, 'Solar wind speed')).toContainText('Delayed');
  await expect(card(page, 'Kp index')).toContainText('forecast issued Fri 30 Oct, 07:00 UTC');
  await page.goto('/conditions');
  await expect(page.getByRole('group', { name: 'Kp index', exact: true })).toContainText('forecast issued Fri 30 Oct, 07:00 UTC');
});

test('missing data makes no claims and recovers by itself', async ({ page }) => {
  await mock(page);
  const down = (url: URL) => url.pathname.startsWith('/api/v1/forecasts/') || url.pathname.startsWith('/api/v1/observations');
  await page.route(down, route => route.fulfill({ status: 503, json: { success: false, data: null, error: null } }));
  await page.goto('/');
  await expect(hero(page)).toContainText('No current storm forecast is available. Current conditions are unavailable.');
  await expect(hero(page).getByRole('heading', { level: 1 })).toHaveText('Space weather now');
  await expect(hero(page)).not.toHaveAttribute('data-tone');
  await expect(page.getByRole('main').getByRole('alert')).toContainText('Measurements could not be refreshed');
  await expect(day(page, 'Today')).toContainText('The storm forecast is unavailable');
  await expect(card(page, 'Kp index')).toContainText('Forecast unavailable');
  await page.unroute(down);
  await page.clock.runFor(61_000);
  await expect(hero(page).getByRole('heading', { level: 1 })).toHaveText('Storm possible on Saturday');
  await expect(page.getByRole('main').getByRole('alert')).toHaveCount(0);
});
