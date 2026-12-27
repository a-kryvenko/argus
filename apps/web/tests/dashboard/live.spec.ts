import { captureScreenshot } from "./screenshot";
import { test, expect, type Locator, type Page } from '@playwright/test';
import { expectAccessible } from './axe';
import { mockReleases } from './release';

const HOUR = 3_600_000;
const start = Date.parse('2026-10-19T12:00:10Z');
const at = (hours: number) => new Date(Date.parse('2026-10-19T12:00:00Z') + hours * HOUR).toISOString();

test('live metadata and dataset description are available without JavaScript', async ({ request }) => {
  const response = await request.get('/conditions');
  expect(response.ok()).toBe(true);
  const html = await response.text();
  expect(html).toContain('<title>Live Solar Wind, Bz &amp; Kp Index | Argus SunWatch</title>');
  expect(html).toContain('rel="canonical" href="https://argussun.com/conditions"');
  expect(html).toContain('property="og:type" content="website"');
  expect(html).toContain('name="twitter:card" content="summary_large_image"');
  expect(html).toContain('Conditions &amp; forecast</h1>');
  const jsonLd = html.match(/<script type="application\/ld\+json">(.*?)<\/script>/s);
  expect(jsonLd).not.toBeNull();
  const dataset = JSON.parse(jsonLd![1]);
  expect(dataset['@type']).toBe('Dataset');
  expect(dataset.variableMeasured.map((variable: { propertyID: string }) => variable.propertyID)).toEqual(['v', 'n', 'bz', 'bt', 'kp', 'dst', 'f10_7']);
  expect(dataset.distribution[0].contentUrl).toBe('https://argussun.com/api/v1/observations');
  expect(dataset).not.toHaveProperty('dateModified');
  const image = await request.get('/conditions/opengraph-image');
  expect(image.ok()).toBe(true);
  expect(image.headers()['content-type']).toContain('image/png');
  const png = await image.body();
  expect([png.readUInt32BE(16), png.readUInt32BE(20)]).toEqual([1200, 630]);
  expect(await (await request.get('/robots.txt')).text()).toContain('Sitemap: https://argussun.com/sitemap.xml');
  expect(await (await request.get('/sitemap.xml')).text()).toContain('<loc>https://argussun.com/conditions</loc>');
  // The overview's address must not become the canonical one of its child pages.
  const product = await (await request.get('/conditions/dst')).text();
  expect(product).not.toContain('rel="canonical" href="https://argussun.com/conditions"');
  expect(product).not.toContain('application/ld+json');
});

type Options = { stale?: boolean; unavailable?: boolean; historyFailure?: boolean };
const latest: Record<string, number> = { v: 420, n: 6.2, bz: -3.6, bt: 5.8, kp: 3, dst: -20, f10_7: 145.2 };

/** Serves measurements up to the page's clock. The last three hours of speed are missing. */
async function conditions(page: Page, options: Options = {}) {
  await page.clock.install({ time: new Date(start) });
  const requests: URL[] = [];
  await page.route('**/api/v1/observations**', async route => {
    const url = new URL(route.request().url());
    requests.push(url);
    const history = url.pathname.endsWith('/history');
    if (options.unavailable || options.historyFailure && history) {
      await route.fulfill({ status: 503, json: { success: false, data: null, error: { message: 'Not ready' } } });
      return;
    }
    const keys = url.searchParams.get('observations')!.split(',');
    const now = Date.now() > start ? start : Date.now();
    let data;
    if (!history) {
      const measured = new Date(start - (options.stale ? 900_000 : 0)).toISOString();
      data = Object.fromEntries(keys.map(key => [key, ['kp', 'dst'].includes(key)
        ? { interval_start: at(-1), interval_end: at(0), value: latest[key], source_product: key === 'dst' ? 'swpc.dst' : 'swpc.kp_1m' }
        : { observed_at: key === 'f10_7' ? at(-24) : measured, value: latest[key], source_product: key === 'f10_7' ? 'celestrak.f107' : 'swpc.rtsw_plasma' }]));
    } else {
      const from = Date.parse(url.searchParams.get('from')!), to = Date.parse(url.searchParams.get('to')!);
      expect(to % HOUR).toBe(0);
      expect(to).toBeLessThanOrEqual(now + HOUR);
      const count = (to - from) / HOUR;
      data = { from: url.searchParams.get('from'), to: url.searchParams.get('to'), series: Object.fromEntries(keys.map(key => {
        const usable = key === 'v' ? count - 3 : count;
        return [key, {
          points: Array.from({ length: usable }, (_, i) => {
            const time = new Date(from + i * HOUR).toISOString();
            return { ...(['kp', 'dst'].includes(key) ? { interval_start: time } : { observed_at: time }), value: latest[key] + (count - i) / 100 };
          }),
          coverage: { expected_slots: count, usable_slots: usable, missing_slots: count - usable, invalid_slots: 0, percent: usable / count * 100, resolution_seconds: 3600,
            gaps: usable < count ? [{ from: new Date(to - 3 * HOUR).toISOString(), to: new Date(to).toISOString(), reason: 'missing', slots: 3 }] : [] },
        }];
      })) };
    }
    await route.fulfill({ json: { success: true, data, error: null } });
  });
  await mockReleases(page, at(0));
  await page.route('**/api/v1/forecasts/solar-wind-events', route => route.fulfill({ json: { success: true, error: null, data: {
    issue_time: at(0), source_status: {}, cme_speed: null, events: [
      { event_id: 'cme-1', kind: 'cme', status: 'predicted_hit', source: 'DONKI/WSA-ENLIL', source_url: null, observed_at: at(-20), arrival_at: at(30),
        arrival_window_start: at(24), arrival_window_end: at(36), glancing_blow: false },
      { event_id: 'run-without-observation', kind: 'cme', status: 'prediction_elapsed', source: 'DONKI/WSA-ENLIL', source_url: null, observed_at: null, arrival_at: at(-10),
        arrival_window_start: null, arrival_window_end: null, glancing_blow: false },
      { event_id: 'elsewhere', kind: 'cme', status: 'no_predicted_hit', source: 'DONKI/WSA-ENLIL', source_url: null, observed_at: at(-5), arrival_at: null,
        arrival_window_start: null, arrival_window_end: null, glancing_blow: false },
    ] } } }));
  return requests;
}

const row = (page: Page, name: string) => page.getByRole('group', { name, exact: true });
const histories = (requests: URL[]) => requests.filter(url => url.pathname.endsWith('/history'));

/** The middle of an hour on a chart showing the past 24 and the next `next` hours. */
async function positionOf(chart: Locator, hours: number, next: number) {
  const { width, height } = (await chart.boundingBox())!;
  return { x: 56 + (24 + hours + .5) / (24 + next) * (width - 56 - 48), y: height / 2 };
}
const pointAt = async (chart: Locator, hours: number, next: number) => chart.hover({ position: await positionOf(chart, hours, next) });
const touchAt = async (chart: Locator, hours: number, next: number) => chart.tap({ position: await positionOf(chart, hours, next) });

test('measured and forecast parts open equally long', async ({ page }) => {
  await conditions(page);
  for (const [path, period] of [['/conditions', '24 hours'], ['/conditions/solar-wind-speed', '24 hours'], ['/conditions/dst', '24 hours'],
    ['/conditions/solar-events', '7 days']]) {
    await page.goto(path);
    await expect(page.getByRole('button', { name: `Past ${period}`, exact: true })).toHaveAttribute('aria-pressed', 'true');
    await expect(page.getByRole('button', { name: `Next ${period}`, exact: true })).toHaveAttribute('aria-pressed', 'true');
  }
});

test('the overview puts every quantity on one time axis and reads them together', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', error => errors.push(error.message));
  const requests = await conditions(page);
  await page.goto('/conditions');
  await expect(page.getByRole('main').getByRole('heading', { level: 3 })).toHaveText(['Solar events', 'Solar flux F10.7', 'Speed', 'Density',
    'Magnetic field Bz', 'Total field Bt', 'Kp index', 'Dst index']);
  const speed = row(page, 'Speed'), kp = row(page, 'Kp index'), bz = row(page, 'Magnetic field Bz');
  await expect(speed).toContainText('420km/s');
  await expect(speed).toContainText('Up to 445 km/s, Tue 20 Oct, 04:00 UTC');
  await expect(bz).toContainText('-3.6nT');
  await expect(kp).toContainText(/Up to \d+% chance of Kp ≥ 5/);
  await expect(row(page, 'Solar events')).toContainText('Next CME arrival Tue 20 Oct, 18:00 UTC');
  await expect(page.getByRole('button', { name: 'Next 24 hours', exact: true })).toHaveAttribute('aria-pressed', 'true');
  await page.getByRole('button', { name: 'Next 96 hours', exact: true }).click();
  // The note names the peak of the visible period; a longer one reaches a higher peak.
  await expect(speed).toContainText('Up to 458 km/s, Thu 22 Oct, 13:00 UTC');
  await expect(row(page, 'Solar events').locator('[data-cme]')).toHaveCount(2);
  await expect(speed.locator('[data-mark="arrival"]')).toHaveCount(2);
  await expect(speed.getByRole('link', { name: 'Speed' })).toHaveAttribute('href', '/conditions/solar-wind-speed');
  await expect(page.getByRole('navigation', { name: 'Main navigation' }).getByRole('link', { name: 'Conditions & forecast' })).toHaveAttribute('aria-current', 'page');

  // One request serves every row.
  expect(requests).toHaveLength(2);
  expect(histories(requests)).toHaveLength(1);
  expect(histories(requests)[0].searchParams.get('observations')).toBe('v,n,bz,bt,kp,dst,f10_7');

  const chart = speed.getByRole('img');
  await expect(kp.getByRole('img').getByText('%')).toHaveCount(0);
  await pointAt(chart, 20, 96);
  await expect(speed).toContainText('Most likely · range');
  await expect(kp).toContainText('Highest chance of Kp ≥ 5 in this block');
  await expect(kp.getByRole('img').getByText('%')).toHaveCount(3);
  await pointAt(chart, -20, 96);
  await expect(speed).toContainText('Measured');
  await expect(row(page, 'Dst index')).toContainText('-19.8nT');
  await expect(kp.getByRole('img').getByText('%')).toHaveCount(0);
  // The hour is missing for the speed only.
  await pointAt(chart, -2, 96);
  await expect(speed).toContainText('No measurement');
  await expect(row(page, 'Density')).toContainText('Measured');
  await page.mouse.move(0, 0);
  await expect(speed).toContainText('420km/s');

  await captureScreenshot(page, { path: 'test-results/live-workspace-desktop.png', fullPage: true });
  await expectAccessible(page);
  expect(errors).toEqual([]);
});

for (const days of [7, 30]) {
  test(`${days} days of history come with one shared request`, async ({ page }) => {
    const requests = await conditions(page);
    await page.goto('/conditions');
    await expect(row(page, 'Speed').getByRole('img')).toBeVisible();
    const button = page.getByRole('button', { name: `Past ${days} days`, exact: true });
    await button.click();
    await expect(button).toHaveAttribute('aria-pressed', 'true');
    await expect.poll(() => histories(requests).length).toBe(2);
    const { searchParams } = histories(requests)[1];
    expect(Date.parse(searchParams.get('to')!) - Date.parse(searchParams.get('from')!)).toBe(days * 24 * HOUR);
  });
}

test('an expected CME beyond the visible period is not denied', async ({ page }) => {
  await conditions(page);
  await page.route('**/api/v1/forecasts/solar-wind-events', route => route.fulfill({ json: { success: true, error: null, data: {
    issue_time: at(0), source_status: {}, cme_speed: null, events: [
      { event_id: 'cme', kind: 'cme', status: 'predicted_hit', source: 'DONKI/WSA-ENLIL', source_url: null, observed_at: null, arrival_at: at(48),
        arrival_window_start: null, arrival_window_end: null, glancing_blow: false },
    ] } } }));
  await page.goto('/conditions');
  const events = row(page, 'Solar events');
  await expect(events).toContainText('Next CME arrival Wed 21 Oct, 12:00 UTC');
  await expect(events).toContainText('No CME arrivals in this period');
  await page.getByRole('button', { name: 'Next 96 hours', exact: true }).click();
  await expect(events.locator('[data-cme]')).toHaveCount(1);
});

test.describe('touch', () => {
  test.use({ hasTouch: true });

  test('a touched time is dropped when the period no longer includes it', async ({ page }) => {
    await conditions(page);
    await page.goto('/conditions');
    const kp = row(page, 'Kp index');
    await expect(kp).toContainText(/Up to \d+% chance of Kp ≥ 5/);
    await page.getByRole('button', { name: 'Next 96 hours', exact: true }).tap();
    await touchAt(kp.getByRole('img'), 40, 96);
    await expect(kp).toContainText('Highest chance of Kp ≥ 5 in this block');
    await page.getByRole('button', { name: 'Next 24 hours', exact: true }).tap();
    await expect(kp).toContainText(/Up to \d+% chance of Kp ≥ 5/);
    await expect(kp).toContainText('3index');
  });

  test('the slider and the table replace a touched time', async ({ page }) => {
    await conditions(page);
    await page.goto('/conditions/solar-wind-speed');
    const inspector = page.getByRole('complementary', { name: 'Selected time' });
    const slider = page.getByRole('slider', { name: 'Time · UTC' });
    const chart = page.getByRole('img', { name: /^Solar Wind Speed measured and forecast/ });
    await expect(slider).toHaveAttribute('max', '44');
    await touchAt(chart, 10, 24);
    await expect(inspector).toContainText('+10 hours from issue');
    await slider.fill('35');
    await expect(inspector).toContainText('+15 hours from issue');
    await touchAt(chart, 10, 24);
    await expect(inspector).toContainText('+10 hours from issue');
    await page.locator('summary').filter({ hasText: 'Hourly forecast values' }).tap();
    await page.getByRole('button', { name: 'Inspect forecast at 20 Oct 2026, 08:00 UTC' }).tap();
    await expect(inspector).toContainText('+20 hours from issue');
  });
});

test('mobile keeps navigation and shared controls without overflow', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await conditions(page);
  await page.goto('/conditions');
  const menu = page.getByRole('complementary', { name: 'Workspace navigation' });
  const menuButton = page.getByRole('button', { name: 'Menu' });
  await expect(menuButton).toHaveAttribute('aria-expanded', 'false');
  await menuButton.click();
  await expect(menuButton).toHaveAttribute('aria-expanded', 'true');
  const current = menu.getByRole('navigation', { name: 'Main navigation' }).getByRole('link', { name: 'Conditions & forecast', exact: true });
  await expect(current).toBeFocused();
  await expect(menu.getByRole('navigation', { name: 'Resources' }).getByRole('link', { name: 'Methodology', exact: true })).toBeVisible();
  await page.keyboard.press('Escape');
  await expect(menu).toBeHidden();
  await expect(menuButton).toBeFocused();
  await menuButton.click();
  await current.click();
  await expect(menu).toBeHidden();
  await expect(menuButton).toHaveAttribute('aria-expanded', 'false');
  await menuButton.click();
  await page.getByRole('link', { name: 'Argus SunWatch home' }).last().focus();
  await expect(menu).toBeHidden();
  await expect(row(page, 'Speed')).toContainText('420km/s');
  await expect(row(page, 'Speed').getByRole('img')).toBeVisible();
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true);
  await expectAccessible(page);
  await captureScreenshot(page, { path: 'test-results/live-workspace-mobile.png', fullPage: true });
});

test('delayed measurements and a failed history stay explicit', async ({ page }) => {
  await conditions(page, { stale: true, historyFailure: true });
  await page.goto('/conditions');
  await expect(row(page, 'Magnetic field Bz')).toContainText('Delayed');
  await expect(row(page, 'Kp index')).not.toContainText('Delayed');
  await expect(page.getByRole('alert').filter({ hasText: 'Measurements could not be refreshed' })).toBeVisible();
});

test('unavailable data stays explicit and never turns into zero readings', async ({ page }) => {
  await conditions(page, { unavailable: true });
  await page.route('**/api/v1/forecasts/**', route => route.fulfill({ status: 503, json: { success: false, data: null, error: null } }));
  await page.goto('/conditions');
  await expect(row(page, 'Speed')).toContainText('—km/s');
  await expect(page.getByRole('alert').filter({ hasText: 'Measurements could not be refreshed' })).toBeVisible();
  await expect(row(page, 'Speed')).toContainText('Forecast unavailable');
  await expect(row(page, 'Solar events')).toContainText('Forecast unavailable');
  await expect(page.getByText('Refresh delayed')).toBeVisible();
});

test('failed refresh keeps the last history, but switching period never relabels old data', async ({ page }) => {
  const options: Options = {};
  const requests = await conditions(page, options);
  await page.goto('/conditions/solar-wind-density');
  const line = page.getByRole('img', { name: /^Plasma Density measured and forecast/ }).locator('path[stroke="var(--color-text-secondary)"]');
  await expect(line).toHaveCount(1);
  const originalCount = histories(requests).length;
  options.historyFailure = true;
  await page.clock.fastForward(60_000);
  await expect.poll(() => histories(requests).length).toBeGreaterThan(originalCount);
  const alert = page.getByRole('alert').filter({ hasText: 'Measurements could not be refreshed' });
  await expect(alert).toContainText('Showing the last response for this period');
  await expect(line).toHaveCount(1);
  await page.getByRole('button', { name: 'Past 7 days', exact: true }).click();
  await expect(alert).toContainText('No measurements available for this period');
  await expect(line).toHaveCount(0);
});

test('a product page continues the measurements into the forecast', async ({ page }) => {
  const requests = await conditions(page);
  await page.goto('/conditions/solar-wind-speed');
  const measured = page.getByRole('region', { name: 'Last measured' });
  await expect(measured).toContainText('420');
  await expect(measured).toContainText('Mon 19 Oct, 12:00 UTC');
  await expect(page.getByRole('region', { name: 'Forecast peak' })).toContainText('km/s most likely');
  // The time of the highest speed, not of the highest chance of 500 km/s, which comes two days earlier.
  await expect(page.getByRole('region', { name: 'Forecast peak' })).toContainText('Thu 22 Oct, 13:00 UTC');
  await expect(page.getByRole('region', { name: 'Highest in the last 24 hours' })).toContainText('420');
  expect(histories(requests)).toHaveLength(1);

  // The inspector starts at the first forecast hour and also reaches the measured hours, without the missing ones.
  const inspector = page.getByRole('complementary', { name: 'Selected time' });
  const slider = page.getByRole('slider', { name: 'Time · UTC' });
  await expect(inspector).toContainText('+1 hours from issue');
  await expect(slider).toHaveAttribute('max', String(21 + 24 - 1));
  await slider.fill('20');
  await expect(inspector).toContainText('Measured');
  await expect(inspector).toContainText('4 h ago');

  await page.locator('summary').filter({ hasText: 'About the measurements' }).click();
  const details = page.locator('details').filter({ hasText: 'About the measurements' });
  await expect(details.getByRole('link', { name: 'NOAA SWPC RTSW' })).toBeVisible();
  await expect(details).toContainText('10 min');
  await expect(details).toContainText('Recent');
  await expectAccessible(page);
});
