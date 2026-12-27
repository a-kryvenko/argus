import { test, expect } from '@playwright/test';
import { readFileSync } from 'node:fs';

const event = 'january-2026';
const archive = new URL(`../fixtures/demo/${event}/`, import.meta.url);
const version = JSON.parse(readFileSync(new URL('event_metadata.json', archive), 'utf8')).generated_at;
const dst = '/demo/january-2026/conditions/dst?offset=0';

test('the data route serves exactly one published snapshot and validates the event, hour and generation', async ({ request }) => {
  const params = { section: '/conditions/dst', offset: '0', version };
  const get = ({ event: id = event, ...changes }: Record<string, string>) =>
    request.get(`/demo/${encodeURIComponent(id)}/data`, { params: { ...params, ...changes } });
  for (const [offset, file] of [['-1', 't-1'], ['0', 't-0'], ['1', 't+1']]) {
    const response = await get({ offset });
    expect(response.ok()).toBe(true);
    expect(await response.text()).toBe(readFileSync(new URL(`snapshots/dst/${file}.json`, archive), 'utf8'));
  }
  const together = await (await get({ section: '/conditions' })).json();
  expect(Object.keys(together.forecasts)).toHaveLength(6);
  expect(together.forecasts.dst).toEqual(JSON.parse(readFileSync(new URL('snapshots/dst/t-0.json', archive), 'utf8')).forecast);
  expect((await get({ event: '../january-2026' })).status()).toBe(400);
  expect((await get({ event: 'missing' })).status()).toBe(404);
  expect((await get({ section: '/conditions/../dst' })).status()).toBe(400);
  expect((await get({ offset: '73' })).status()).toBe(400);
  expect((await get({ offset: '-2' })).status()).toBe(404);
  expect((await get({ version: '2026-01-01T00:00:00Z' })).status()).toBe(409);
  expect((await get({ event: 'replay-copy', offset: '-1' })).status()).toBe(400);
  expect((await request.get('/demo?event=unknown')).status()).toBe(404);
  expect((await request.get('/demo/not-a-page')).status()).toBe(404);
});

test('event selection keeps the section and hour and uses the selected replay limits', async ({ page }) => {
  await page.goto('/demo/january-2026/conditions/dst?offset=0');
  const selector = page.getByLabel('Demo event', { exact: true });
  await expect(selector).toBeEnabled();
  await expect(selector).toHaveValue(event);
  await selector.selectOption('replay-copy');
  await expect(page).toHaveURL('/demo/replay-copy/conditions/dst?offset=0');
  const slider = page.getByRole('slider', { name: 'Hours relative to event' });
  await expect(slider).toHaveAttribute('max', '1');
  const next = page.waitForRequest('**/demo/replay-copy/data?**');
  await slider.press('ArrowRight');
  await next;
  await expect(page.getByText('T+1 h · Since event')).toBeVisible();
  await selector.selectOption(event);
  await expect(page).toHaveURL('/demo/january-2026/conditions/dst?offset=1');
  await expect(slider).toHaveAttribute('max', '72');
});

test('scrubbing preserves the displayed forecast and observations until the latest hour is ready', async ({ page }) => {
  let releaseOlder!: () => void;
  let releaseLatest!: () => void;
  let markOlderReady!: () => void;
  let finishOlder!: () => void;
  const older = new Promise<void>(resolve => { releaseOlder = resolve; });
  const latest = new Promise<void>(resolve => { releaseLatest = resolve; });
  const olderReady = new Promise<void>(resolve => { markOlderReady = resolve; });
  const olderFinished = new Promise<void>(resolve => { finishOlder = resolve; });
  await page.route('**/demo/january-2026/data?*', async route => {
    const offset = new URL(route.request().url()).searchParams.get('offset');
    if (offset === '0') {
      try {
        const response = await route.fetch();
        markOlderReady();
        await older;
        await route.fulfill({ response });
      } finally {
        finishOlder();
      }
      return;
    }
    if (offset === '1') await latest;
    await route.continue();
  });
  const requestFor = (offset: string) => page.waitForRequest(request => {
    const url = new URL(request.url());
    return url.pathname === '/demo/january-2026/data' && url.searchParams.get('offset') === offset;
  });

  try {
    await page.goto('/demo/january-2026/conditions/dst?offset=-1');
    const forecast = page.getByRole('region', { name: 'Dst Index workspace' });
    const issueTime = forecast.getByText('Forecast issued').locator('time');
    const observed = forecast.getByRole('term').filter({ hasText: 'Actual outcome' });
    const chart = forecast.getByRole('region', { name: 'Dst Index measured and forecast' });
    const clock = page.getByRole('region', { name: 'Demo time controls' }).locator('time');
    const slider = page.getByRole('slider', { name: 'Hours relative to event' });
    await expect(chart).toBeVisible();
    const mountedChart = await chart.locator('svg').first().elementHandle();
    await expect(observed).toBeVisible();

    const sliderBounds = await slider.boundingBox();
    await slider.fill('0');
    await olderReady;
    const latestRequested = requestFor('1');
    await slider.fill('1');
    await latestRequested;
    await expect(slider).toHaveValue('1');
    await expect(page).toHaveURL('/demo/january-2026/conditions/dst?offset=1');
    expect(await slider.boundingBox()).toEqual(sliderBounds);
    await expect(clock).toHaveAttribute('datetime', '2026-01-19T18:38:00.000Z');
    await expect(issueTime).toHaveAttribute('datetime', '2026-01-19T18:00:00+00:00');
    expect(await mountedChart.evaluate(node => node.isConnected)).toBe(true);
    await expect(observed).toBeVisible();

    releaseLatest();
    await expect(issueTime).toHaveAttribute('datetime', '2026-01-19T20:00:00+00:00');
    expect(await clock.getAttribute('datetime')).toBe('2026-01-19T20:38:00.000Z');
    await expect(chart).toBeVisible();
    await expect(observed).toBeVisible();

    releaseOlder();
    await olderFinished;
    await page.evaluate(() => new Promise<void>(resolve => requestAnimationFrame(() => requestAnimationFrame(() => resolve()))));
    await expect(issueTime).toHaveAttribute('datetime', '2026-01-19T20:00:00+00:00');
    await expect(clock).toHaveAttribute('datetime', '2026-01-19T20:38:00.000Z');
  } finally {
    releaseOlder();
    releaseLatest();
    await page.unrouteAll({ behavior: 'ignoreErrors' });
  }
});

test('a failed hour keeps the displayed forecast until retry succeeds', async ({ page }) => {
  await page.route(url => url.pathname === '/demo/january-2026/data' && url.searchParams.get('offset') === '1',
    route => route.fulfill({ status: 503 }), { times: 1 });
  await page.goto('/demo/january-2026/conditions/dst?offset=-1');
  const slider = page.getByRole('slider', { name: 'Hours relative to event' });
  const forecast = page.getByRole('region', { name: 'Dst Index workspace' });
  const chart = forecast.getByRole('region', { name: 'Dst Index measured and forecast' });
  const clock = page.getByRole('region', { name: 'Demo time controls' }).locator('time');
  const issueTime = forecast.getByText('Forecast issued').locator('time');

  await slider.fill('1');
  const alert = page.getByRole('alert').filter({ hasText: 'The selected demo hour could not be loaded.' });
  await expect(alert).toBeVisible();
  await expect(chart).toBeVisible();
  await expect(clock).toHaveAttribute('datetime', '2026-01-19T18:38:00.000Z');
  await expect(issueTime).toHaveAttribute('datetime', '2026-01-19T18:00:00+00:00');

  await alert.getByRole('button', { name: 'Try again' }).click();
  await expect(issueTime).toHaveAttribute('datetime', '2026-01-19T20:00:00+00:00');
  await expect(clock).toHaveAttribute('datetime', '2026-01-19T20:38:00.000Z');
  await expect(alert).toHaveCount(0);
});

test('demo exits to the matching product', async ({ page }) => {
  await page.goto('/demo/january-2026/conditions/solar-wind-density?offset=0');
  await expect(page.getByRole('link', { name: 'Exit demo' })).toHaveAttribute('href', '/conditions/solar-wind-density');
  await page.route('**/api/v1/forecasts/solar-wind-density', route => route.fulfill({
    status: 503, json: { success: false, data: null, error: { message: 'No test forecast' } },
  }));
  await page.getByRole('link', { name: 'Exit demo' }).click();
  await expect(page).toHaveURL('/conditions/solar-wind-density');
  await expect(page.getByRole('region', { name: 'Demo time controls' })).toHaveCount(0);
});

test('panel remains visible without covering content on mobile and keyboard changes time', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto('/demo/january-2026?offset=0');
  const panel = page.getByRole('region', { name: 'Demo time controls' });
  const slider = page.getByRole('slider', { name: 'Hours relative to event' });
  await expect(slider).toBeEnabled();
  await expect(slider).not.toBeFocused();
  await page.keyboard.press('ArrowRight');
  await expect(slider).toHaveValue('1');
  await expect(page).toHaveURL(/offset=1$/);
  await expect(page.getByText('T+1 h · Since event', { exact: true })).toBeVisible();
  await panel.getByRole('button', { name: 'Play replay' }).focus();
  await page.keyboard.press('ArrowLeft');
  await expect(slider).toHaveValue('0');
  await slider.press('ArrowRight');
  await expect(slider).toHaveValue('1');
  const panelBounds = await panel.boundingBox();
  const menuBounds = await page.getByRole('button', { name: 'Menu' }).boundingBox();
  expect(menuBounds!.y).toBeGreaterThanOrEqual(panelBounds!.height);
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true);
  await page.evaluate(() => window.scrollTo(0, 800));
  expect((await panel.boundingBox())!.y).toBe(0);
  await expect(page.getByRole('link', { name: 'Exit demo' })).toBeVisible();
});

test('demo controls wait for hydration before accepting replay input', async ({ page }) => {
  let releaseScripts!: () => void;
  const scriptsReady = new Promise<void>(resolve => { releaseScripts = resolve; });
  await page.route('**/_next/**/*.js*', async route => {
    await scriptsReady;
    await route.continue();
  });
  await page.goto('/demo/january-2026/conditions/solar-wind-speed?offset=0', { waitUntil: 'commit' });
  const slider = page.getByRole('slider', { name: 'Hours relative to event' });
  try {
    await expect(slider).toBeVisible();
    await expect(slider).toBeDisabled();
    await expect(page.getByRole('button', { name: 'Play replay' })).toBeDisabled();
    await expect(page.getByLabel('Jump to')).toBeDisabled();
    await expect(page.getByRole('checkbox', { name: 'Show actual future values' })).toHaveCount(0);
  } finally {
    releaseScripts();
  }
  await expect(slider).toBeEnabled();
  await slider.press('ArrowRight');
  await expect(slider).toHaveValue('1');
  await expect(page).toHaveURL(/offset=1$/);
  await expect(page.getByText('T+1 h · Since event', { exact: true })).toBeVisible();
});

test('the replay clock follows the event minute and limits while navigation retains both parameters', async ({ page }) => {
  await page.goto('/demo?offset=bad');
  await expect(page.getByText('T−96 h · Until event')).toBeVisible();
  await page.goto('/demo?offset=999');
  await expect(page.getByText('T+72 h · Since event')).toBeVisible();
  await page.getByLabel('Jump to').selectOption('0');
  await expect(page.getByRole('heading', { level: 1 })).toHaveText(/^Storm \w+ (today|on \w+)$/);
  await expect(page.getByRole('link', { name: 'See how it develops' })).toHaveAttribute('href', '/demo/january-2026/conditions?offset=0');
  await expect(page.getByRole('group', { name: 'Day', exact: true }).getByRole('button')).toHaveText([/^Today/, /^Tuesday 20/, /^Wednesday 21/, /^Thursday 22/]);
  await expect(page.getByRole('region', { name: 'Demo time controls' }).locator('time'))
    .toHaveAttribute('datetime', '2026-01-19T19:38:00.000Z');
  await expect(page.getByText(/The solar wind is calm at 441 km\/s/)).toBeVisible();
  await page.getByRole('navigation', { name: 'Main navigation' }).getByRole('link', { name: 'Conditions & forecast' }).click();
  await expect(page).toHaveURL('/demo/january-2026/conditions?offset=0');
  await expect(page.getByRole('link', { name: /Solar Wind Temperature/ })).toHaveCount(0);
  await page.getByRole('main').getByRole('link', { name: 'Dst index' }).click();
  await expect(page).toHaveURL(dst);
  await expect(page.getByText('26 nT', { exact: true }).first()).toBeVisible();
  await page.getByRole('button', { name: 'Play replay' }).click();
  await expect(page.getByText('T+1 h · Since event')).toBeVisible();
  await page.getByRole('button', { name: 'Pause replay' }).click();
  await expect(page.getByText('-134 nT', { exact: true }).first()).toBeVisible();
});

for (const slug of ['dst', 'solar-wind-speed', 'solar-wind-density', 'solar-radiation', 'hmf', 'geomagnetic-activity', 'solar-events']) {
  test(`archived ${slug} compares the forecast with actual data`, async ({ page }) => {
    await page.goto(`/demo/${event}/conditions/${slug}?offset=0`);
    const chart = page.getByRole('img', { name: slug === 'solar-events' ? /^Solar wind speed at Earth, measured and expected/ : /measured and forecast/ });
    // A constant daily index draws a level line, which has no height and so never counts as visible.
    await expect(chart.locator('[stroke="var(--color-text-secondary)"][stroke-dasharray], circle[fill="var(--color-text-secondary)"]').first()).toBeAttached();
    // A curve and the outcome are each joined to the last measurement; Kp is drawn as bars, and Bt has levels instead of a curve.
    await expect(chart.locator('[data-join]')).toHaveCount(slug === 'geomagnetic-activity' ? 0 : slug === 'hmf' ? 1 : 2);
    await expect(page.getByRole('main').getByText('Actual outcome', { exact: true }).first()).toBeVisible();
    await expect(page.getByRole('checkbox', { name: 'Show actual future values' })).toHaveCount(0);
    if (slug === 'geomagnetic-activity') await expect(page.getByLabel('Fast L1 replay')).toBeVisible();
    if (slug === 'solar-events') await expect(page.getByRole('heading', { name: 'Expected CME arrivals' })).toBeVisible();
  });
}

test('the replay is the site at an earlier hour: same menu and pages, no live API requests', async ({ page }) => {
  const calls: string[] = [];
  const errors: string[] = [];
  page.on('request', request => { if (request.url().includes('/api/v1/')) calls.push(request.url()); });
  page.on('pageerror', error => errors.push(error.message));
  await page.goto('/demo/january-2026?offset=0');
  await expect(page.getByRole('heading', { name: 'Conditions now and next' })).toBeVisible();
  const menu = page.getByRole('navigation', { name: 'Main navigation' });
  await expect(page.getByRole('navigation', { name: 'Resources' }).getByRole('link')).toHaveText(['Storm replay', 'Methodology', 'API documentation', 'Terms of service']);
  await menu.getByRole('link', { name: 'Conditions & forecast' }).click();
  await expect(page.getByRole('group', { name: 'Kp index' })).toContainText('Up to 25% chance of Kp ≥ 5');
  await expect(page.getByRole('main').getByRole('link', { name: 'Speed' })).toHaveAttribute('href', '/demo/january-2026/conditions/solar-wind-speed?offset=0');
  await menu.getByRole('link', { name: 'Aurora' }).click();
  await expect(page).toHaveURL('/demo/january-2026/aurora?offset=0');
  await expect(page.getByRole('heading', { name: 'Best chance by place' })).toBeVisible();
  await page.getByRole('tab', { name: 'Map' }).press('ArrowRight');
  await expect(page.getByRole('tab', { name: 'Globe' })).toHaveAttribute('aria-selected', 'true');
  await expect(page.getByRole('slider', { name: 'Hours relative to event' })).toHaveValue('0');
  const impacts = page.getByRole('navigation', { name: 'Impacts' });
  await impacts.getByRole('link', { name: 'Satellite drag' }).click();
  await expect(page).toHaveURL('/demo/january-2026/impacts/satellite-drag?offset=0');
  await expect(page.getByRole('region', { name: 'Drag assessment' })).toBeVisible();
  await expect(page.getByText('JB2008')).toBeVisible();
  await expect(page.getByRole('button', { name: 'Refresh' })).toHaveCount(0);
  await page.getByText('Hourly estimates').click();
  await expect(page.locator('tbody tr')).toHaveCount(25); // Includes the issue time and leads 1–24.
  await impacts.getByRole('link', { name: 'Power grid' }).click();
  await expect(page).toHaveURL('/demo/january-2026/impacts/power-grid?offset=0');
  await expect(page.getByRole('heading', { name: 'GIC risk outlook' })).toBeVisible();
  await expect(page.getByLabel('Fast L1 replay')).toBeVisible();
  await expect(page.getByRole('region', { name: 'Montana reference line' }).getByText('1.72 A')).toBeVisible();
  await expect(page.getByText('European station coverage')).toHaveCount(0);
  await page.reload(); // The server render must match the browser's.
  await expect(page.getByRole('slider', { name: 'Hours relative to event' })).toBeEnabled();
  expect(errors).toEqual([]);
  expect(calls).toEqual([]);
});

test('a replaced event keeps the last displayed snapshot and asks for a reload', async ({ page }) => {
  await page.route('**/demo/january-2026/data?*', route => route.fulfill({ status: 409 }));
  await page.goto(dst);
  const slider = page.getByRole('slider', { name: 'Hours relative to event' });
  await expect(slider).toBeEnabled();
  await slider.press('ArrowRight');
  await expect(page.getByRole('button', { name: 'Reload demo' })).toBeVisible();
  await expect(page.locator('output[for=demo-time]')).toHaveText('T0 · Event begins');
  await expect(page.getByText('26 nT', { exact: true }).first()).toBeVisible();
});

test('daily radiation forecasts stay visible across gaps and respect the selected horizon', async ({ page }) => {
  await page.goto('/demo/january-2026/conditions/solar-radiation?offset=0');
  await page.getByRole('button', { name: /S10/ }).click();
  const points = page.getByRole('img', { name: /^S10 measured and forecast/ }).locator('circle[fill="var(--color-chart-1)"]');
  await page.getByRole('button', { name: 'Next 48 hours' }).click();
  await expect(points).toHaveCount(2);
  await expect(points.first()).toBeVisible();
  await expect(points.last()).toBeVisible();
  await page.getByRole('button', { name: 'Next 24 hours' }).click();
  await expect(points).toHaveCount(1);
});
