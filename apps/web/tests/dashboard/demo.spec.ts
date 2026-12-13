import { test, expect } from '@playwright/test';

test('demo renders one issue from hourly files and reads the requested hour and version', async ({ request }) => {
  const response = await request.get('/demo?offset=-48');
  expect(response.ok()).toBe(true);
  expect((await response.body()).byteLength).toBeLessThan(200_000);

  const endpoint = '/demo/data?section=%2Fforecasts%2Fdst';
  const issue = await request.get(`${endpoint}&offset=-47&version=browser-test-only`);
  expect(issue.ok()).toBe(true);
  expect((await issue.json()).forecast.issue_time).toBe('2026-01-17T20:00:00.000Z');
  const gap = await request.get(`${endpoint}&offset=-96&version=browser-test-only`);
  expect(gap.ok()).toBe(true);
  expect((await gap.json()).forecast).toBeNull();
  const last = await request.get(`${endpoint}&offset=71&version=browser-test-only`);
  expect(last.ok()).toBe(true);
  expect((await last.json()).forecast.issue_time).toBe('2026-01-22T18:00:00.000Z');
  expect((await request.get(`${endpoint}&offset=72&version=browser-test-only`)).status()).toBe(400);
  const previous = await request.get(`${endpoint}&offset=72&version=previous-version`);
  expect(previous.ok()).toBe(true);
  expect((await previous.json()).forecast.issue_time).toBe('2026-01-22T19:00:00.000Z');
  expect((await request.get(`${endpoint}&offset=-47&version=expired-version`)).status()).toBe(409);
  expect((await request.get(`${endpoint}&offset=-47&version=pruned-version`)).status()).toBe(409);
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
  await page.route('**/demo/data?*', async route => {
    const offset = new URL(route.request().url()).searchParams.get('offset');
    if (offset === '-47') {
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
    if (offset === '-46') await latest;
    await route.continue();
  });
  const requestFor = (offset: string) => page.waitForRequest(request => {
    const url = new URL(request.url());
    return url.pathname === '/demo/data' && url.searchParams.get('offset') === offset;
  });

  try {
    await page.goto('/demo/forecasts/dst?offset=-48');
    await page.getByRole('checkbox', { name: 'Show actual future values' }).uncheck();
    const forecast = page.getByRole('region', { name: 'Dst Index forecast workspace' });
    const issueTime = forecast.locator('time');
    const observed = forecast.getByText('Hidden nT', { exact: true }).first();
    const chart = forecast.getByRole('region', { name: 'Dst Index forecast and observations' });
    const clock = page.getByRole('region', { name: 'Demo time controls' }).locator('time');
    const slider = page.getByRole('slider', { name: 'Hours relative to event' });
    await expect(chart).toBeVisible();
    const mountedChart = await chart.locator('svg').first().elementHandle();
    await expect(observed).toBeVisible();

    await slider.fill('-47');
    await olderReady;
    const latestRequested = requestFor('-46');
    await slider.fill('-46');
    await latestRequested;
    await expect(slider).toHaveValue('-46');
    await expect(page).toHaveURL('/demo/forecasts/dst?offset=-46');
    await expect(page.getByRole('region', { name: 'Demo time controls' }).getByText('Loading…', { exact: true })).toBeVisible();
    await expect(clock).toHaveAttribute('datetime', '2026-01-17T19:38:00.000Z');
    await expect(issueTime).toHaveAttribute('datetime', '2026-01-17T19:00:00.000Z');
    expect(await mountedChart.evaluate(node => node.isConnected)).toBe(true);
    await expect(observed).toBeVisible();

    releaseLatest();
    await expect(issueTime).toHaveAttribute('datetime', '2026-01-17T21:00:00.000Z');
    expect(await clock.getAttribute('datetime')).toBe('2026-01-17T21:38:00.000Z');
    await expect(chart).toBeVisible();
    await expect(observed).toBeVisible();

    releaseOlder();
    await olderFinished;
    await page.evaluate(() => new Promise<void>(resolve => requestAnimationFrame(() => requestAnimationFrame(() => resolve()))));
    await expect(issueTime).toHaveAttribute('datetime', '2026-01-17T21:00:00.000Z');
    await expect(clock).toHaveAttribute('datetime', '2026-01-17T21:38:00.000Z');
  } finally {
    releaseOlder();
    releaseLatest();
    await page.unrouteAll({ behavior: 'ignoreErrors' });
  }
});

test('a failed hour keeps the displayed forecast until retry succeeds', async ({ page }) => {
  await page.route(url => url.pathname === '/demo/data' && url.searchParams.get('offset') === '-46',
    route => route.fulfill({ status: 503 }), { times: 1 });
  await page.goto('/demo/forecasts/dst?offset=-48');
  const slider = page.getByRole('slider', { name: 'Hours relative to event' });
  const forecast = page.getByRole('region', { name: 'Dst Index forecast workspace' });
  const chart = forecast.getByRole('region', { name: 'Dst Index forecast and observations' });
  const clock = page.getByRole('region', { name: 'Demo time controls' }).locator('time');
  const issueTime = forecast.locator('time');

  await slider.fill('-46');
  const alert = page.getByRole('alert').filter({ hasText: 'The selected demo hour could not be loaded.' });
  await expect(alert).toBeVisible();
  await expect(chart).toBeVisible();
  await expect(clock).toHaveAttribute('datetime', '2026-01-17T19:38:00.000Z');
  await expect(issueTime).toHaveAttribute('datetime', '2026-01-17T19:00:00.000Z');

  await alert.getByRole('button', { name: 'Try again' }).click();
  await expect(issueTime).toHaveAttribute('datetime', '2026-01-17T21:00:00.000Z');
  await expect(clock).toHaveAttribute('datetime', '2026-01-17T21:38:00.000Z');
  await expect(alert).toHaveCount(0);
});

test('demo replays forecasts and preserves time between products', async ({ page }) => {
  const requests: string[] = [];
  page.on('request', request => { if (request.url().includes('/api/v1/')) requests.push(request.url()); });
  await page.goto('/demo?offset=-48');
  await expect(page.getByRole('region', { name: 'Demo time controls' })).toBeVisible();
  await expect(page.getByText('T−48 h · Until event', { exact: true })).toBeVisible();
  await expect(page.getByText('17 Jan 2026, 19:38 UTC · Simulated now')).toBeVisible();
  await page.getByRole('slider', { name: 'Hours relative to event' }).fill('-24');
  await expect(page).toHaveURL(/offset=-24$/);
  await expect(page.getByText('T−24 h · Until event', { exact: true })).toBeVisible();
  await page.getByRole('navigation', { name: 'Main navigation' }).getByRole('link', { name: 'Forecasts', exact: true }).click();
  await expect(page).toHaveURL('/demo/forecasts?offset=-24');
  await page.getByRole('link', { name: /^Solar Wind Plasma Density/ }).click();
  await expect(page).toHaveURL('/demo/forecasts/solar-wind-density?offset=-24');
  await expect(page.getByRole('heading', { name: 'Solar Wind Plasma Density', exact: true }).first()).toBeVisible();
  await page.getByRole('checkbox', { name: 'Show actual future values' }).uncheck();
  await expect(page.getByText('Hidden cm⁻³')).toHaveCount(2);
  await page.getByLabel('Jump to').selectOption('0');
  await expect(page.getByText('T0 · Event begins', { exact: true })).toBeVisible();
  await expect(page.getByText('19 Jan 2026, 19:38 UTC · Simulated now')).toBeVisible();
  expect(requests).toEqual([]);
});

test('legacy demo links redirect to the corresponding sections and preserve the replay clock', async ({ page }) => {
  await page.goto('/demo/live?offset=0');
  await expect(page).toHaveURL('/demo/forecasts?offset=0');
  await expect(page.getByRole('slider', { name: 'Hours relative to event' })).toHaveValue('0');
  await page.goto('/demo/leo?offset=-48');
  await expect(page).toHaveURL('/demo/impacts/satellite-drag?offset=-48');
  await expect(page.getByRole('heading', { level: 1, name: 'Satellite drag', exact: true })).toBeVisible();
  await expect(page.getByRole('slider', { name: 'Hours relative to event' })).toHaveValue('-48');
});

test('the replay applies the fast L1 update to Kp, ap and GIC only while its target is in the future', async ({ page }) => {
  await page.goto('/demo/forecasts/geomagnetic-activity?offset=-1');
  const front = page.getByRole('complementary', { name: 'Fast L1 replay' });
  const forecast = page.getByRole('region', { name: 'Geomagnetic Activity forecast workspace' });
  const target = page.getByRole('button', { name: 'Inspect forecast at 19 Jan 2026, 21:00 UTC' });
  const row = forecast.getByRole('row').filter({ has: target });

  await expect(front).toHaveCount(0);
  await forecast.getByText(/^Hourly forecast values/).click();
  await expect(row.getByRole('cell', { name: '25%', exact: true })).toBeVisible();
  await page.getByLabel('Jump to').selectOption('0');
  await expect(front).toContainText('15-minute assumed data receipt delay');
  await expect(front.locator('time')).toHaveText(['19 Jan 2026, 18:54 UTC', '19 Jan 2026, 19:14 UTC', '19 Jan 2026, 19:14 UTC']);
  await expect(row.getByRole('cell', { name: '60%', exact: true })).toBeVisible();
  await target.click();
  await expect(forecast.getByText('L1 update · UTC', { exact: true })).toBeVisible();
  await page.getByRole('button', { name: 'AP Ap Index' }).click();
  await expect(row.getByRole('cell', { name: '51', exact: true })).toBeVisible();

  await page.getByRole('navigation', { name: 'Impacts' }).getByRole('link', { name: 'Power grid', exact: true }).click();
  await expect(page).toHaveURL('/demo/impacts/power-grid?offset=0');
  await expect(front).toContainText('Kp/ap update issued');
  const outlook = page.getByRole('region', { name: 'GIC risk outlook' });
  const peak = outlook.getByText('Highest three-hour probability', { exact: true }).locator('..').getByRole('definition').first();
  const updatedPeak = Number.parseFloat(await peak.innerText());

  await page.getByRole('slider', { name: 'Hours relative to event' }).fill('2');
  await expect(page.getByText('19 Jan 2026, 21:38 UTC · Simulated now')).toBeVisible();
  await expect(front).not.toContainText('Kp/ap update issued');
  expect(Number.parseFloat(await peak.innerText())).toBeLessThan(updatedPeak);
});

test('demo navigation mirrors the live site without observation history, and impact outlooks follow the replay', async ({ page }) => {
  const operationalRequests: string[] = [];
  page.on('request', request => { if (request.url().includes('/api/v1/')) operationalRequests.push(request.url()); });
  await page.goto('/demo?offset=-48');
  const navigation = page.getByRole('navigation', { name: 'Main navigation' });
  const impacts = page.getByRole('navigation', { name: 'Impacts' });
  await expect(navigation.getByRole('link')).toHaveText(['Now', 'Forecasts']);
  await expect(navigation.getByRole('link', { name: 'Now', exact: true })).toHaveAttribute('aria-current', 'page');
  await expect(impacts.getByRole('link')).toHaveText(['Satellite drag', 'Power grid']);
  await expect(navigation.getByRole('link', { name: 'Forecasts', exact: true })).toHaveAttribute('href', '/demo/forecasts?offset=-48');
  await expect(impacts.getByRole('link', { name: 'Satellite drag', exact: true })).toHaveAttribute('href', '/demo/impacts/satellite-drag?offset=-48');
  await expect(impacts.getByRole('link', { name: 'Power grid', exact: true })).toHaveAttribute('href', '/demo/impacts/power-grid?offset=-48');
  await expect(page.getByRole('link', { name: 'Client sign in', exact: true })).toHaveCount(0);

  await impacts.getByRole('link', { name: 'Power grid', exact: true }).click();
  await expect(page).toHaveURL('/demo/impacts/power-grid?offset=-48');
  await expect(page.getByRole('heading', { level: 1, name: 'Power grid', exact: true })).toBeVisible();
  const outlook = page.getByRole('region', { name: 'GIC risk outlook' });
  const plot = outlook.getByRole('region', { name: 'GIC threshold exceedance probability' });
  const clock = page.getByRole('region', { name: 'Demo time controls' }).locator('time');
  const issueTime = outlook.locator('time');
  await expect(outlook.getByRole('status')).toHaveText('Forecast available');
  await expect(plot.locator('svg').first()).toBeVisible();
  await expect(issueTime).toHaveAttribute('datetime', '2026-01-17T19:00:00.000Z');

  let releaseHour!: () => void;
  const hourReady = new Promise<void>(resolve => { releaseHour = resolve; });
  const isSelectedHour = (url: URL) => url.pathname === '/demo/data' && url.searchParams.get('section') === '/impacts/power-grid' &&
    url.searchParams.get('offset') === '-46';
  await page.route(isSelectedHour, async route => {
    await hourReady;
    await route.continue();
  });
  try {
    const requested = page.waitForRequest(request => isSelectedHour(new URL(request.url())));
    await page.getByRole('slider', { name: 'Hours relative to event' }).fill('-46');
    expect((await requested).method()).toBe('GET');
    await expect(page).toHaveURL('/demo/impacts/power-grid?offset=-46');
    await expect(clock).toHaveAttribute('datetime', '2026-01-17T19:38:00.000Z');
    await expect(issueTime).toHaveAttribute('datetime', '2026-01-17T19:00:00.000Z');
    releaseHour();
    await expect(issueTime).toHaveAttribute('datetime', '2026-01-17T21:00:00.000Z');
    await expect(clock).toHaveAttribute('datetime', '2026-01-17T21:38:00.000Z');
    await expect(plot.locator('svg').first()).toBeVisible();
    expect(operationalRequests).toEqual([]);
  } finally {
    releaseHour();
    await page.unrouteAll({ behavior: 'ignoreErrors' });
  }
});

test('demo exits to the matching product', async ({ page }) => {
  await page.goto('/demo/forecasts/solar-wind-density?offset=-24');
  await expect(page.getByRole('link', { name: 'Exit demo' })).toHaveAttribute('href', '/forecasts/solar-wind-density');
  await page.route('**/api/v1/forecasts/solar-wind-density', route => route.fulfill({
    status: 503, json: { success: false, data: null, error: { message: 'No test forecast' } },
  }));
  await page.getByRole('link', { name: 'Exit demo' }).click();
  await expect(page).toHaveURL('/forecasts/solar-wind-density');
  await expect(page.getByRole('region', { name: 'Demo time controls' })).toHaveCount(0);
});

test('panel remains visible without covering content on mobile and keyboard changes time', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto('/demo?offset=-96');
  const panel = page.getByRole('region', { name: 'Demo time controls' });
  const slider = page.getByRole('slider', { name: 'Hours relative to event' });
  await expect(slider).toBeEnabled();
  await expect(slider).not.toBeFocused();
  await page.keyboard.press('ArrowLeft');
  await expect(page).toHaveURL(/offset=-96$/);
  await page.keyboard.press('ArrowRight');
  await expect(slider).toHaveValue('-95');
  await expect(page).toHaveURL(/offset=-95$/);
  await expect(page.getByText('T−95 h · Until event', { exact: true })).toBeVisible();
  await panel.getByRole('button', { name: 'Play replay' }).focus();
  await page.keyboard.press('ArrowLeft');
  await expect(slider).toHaveValue('-96');
  await slider.press('ArrowRight');
  await expect(slider).toHaveValue('-95');
  const panelBounds = await panel.boundingBox();
  const menuBounds = await page.getByRole('button', { name: 'Menu' }).boundingBox();
  expect(menuBounds!.y).toBeGreaterThanOrEqual(panelBounds!.height);
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true);
  await page.evaluate(() => window.scrollTo(0, 800));
  expect((await panel.boundingBox())!.y).toBe(0);
  await expect(page.getByRole('link', { name: 'Exit demo' })).toBeVisible();
});

test('invalid offsets recover safely, unavailable products do not show a different forecast', async ({ page }) => {
  await page.goto('/demo/forecasts/dst?offset=oops');
  await expect(page.getByRole('slider', { name: 'Hours relative to event' })).toHaveValue('-96');
  await expect(page.getByRole('heading', { name: 'Dst Index', exact: true })).toBeVisible();
  await expect(page.getByText('No demo release is available at this time.')).toBeVisible();
  await page.goto('/demo?offset=999');
  await expect(page.getByRole('slider', { name: 'Hours relative to event' })).toHaveValue('71');
  await page.goto('/demo/not-a-page');
  await expect(page.getByRole('region', { name: 'Demo time controls' })).toHaveCount(0);
});

test('playback advances each replay hour after 500 milliseconds', async ({ page }) => {
  await page.clock.install({ time: new Date('2026-01-19T00:00:00Z') });
  await page.goto('/demo/forecasts?offset=-12');
  const slider = page.getByRole('slider', { name: 'Hours relative to event' });
  const play = page.getByRole('button', { name: 'Play replay' });
  await expect(play).toBeEnabled();
  await page.clock.pauseAt(new Date('2026-01-19T00:01:00Z'));
  await play.dispatchEvent('click');
  await expect(page.getByRole('button', { name: 'Pause replay' })).toBeVisible();

  await page.clock.runFor(499);
  expect(await slider.inputValue()).toBe('-12');
  await page.clock.runFor(1);
  await expect(slider).toHaveValue('-11');
  await page.clock.runFor(499);
  expect(await slider.inputValue()).toBe('-11');
  await page.clock.runFor(1);
  await expect(slider).toHaveValue('-10');
});

test('playback stops at the published replay limit and can restart from the beginning', async ({ page }) => {
  await page.goto('/demo?offset=70');
  await page.getByRole('button', { name: 'Play replay' }).click();
  await expect(page.getByRole('slider', { name: 'Hours relative to event' })).toHaveValue('71');
  await expect(page.getByRole('button', { name: 'Play replay' })).toBeVisible();
  await expect(page.getByText('T+71 h · Since event', { exact: true })).toBeVisible();
  await page.getByRole('button', { name: 'Play replay' }).click();
  await expect(page.getByRole('slider', { name: 'Hours relative to event' })).toHaveValue('-96');
  await page.getByRole('button', { name: 'Pause replay' }).click();
  await expect(page.getByRole('button', { name: 'Play replay' })).toBeVisible();
});

test('demo catalog links geomagnetic forecasts and replays probabilities', async ({ page }) => {
  const operationalRequests: string[] = [];
  page.on('request', request => { if (request.url().includes('/api/v1/')) operationalRequests.push(request.url()); });
  await page.goto('/demo/forecasts?offset=-48');
  await expect(page.getByRole('link', { name: /Geomagnetic Activity.*Explore forecast/ })).toBeVisible();
  await page.goto('/demo/forecasts/geomagnetic-activity?offset=-48');
  const outcomes = page.getByRole('region', { name: 'Kp Index forecast and observations' });
  await expect(outcomes.getByText('┄ Actual outcome', { exact: true })).toBeVisible();
  await expect(outcomes.getByText('━ Observed history', { exact: true })).toHaveCount(0);
  await expect(page.getByText('Median · q50', { exact: true })).toHaveCount(0);
  await page.getByRole('checkbox', { name: 'Show actual future values' }).uncheck();
  await expect(outcomes).toHaveCount(0);
  await expect(page.getByRole('region', { name: 'Kp Index · chance of reaching each level' })).toBeVisible();
  await page.getByRole('button', { name: 'AP Ap Index' }).click();
  await expect(page.getByRole('region', { name: 'Ap Index forecast and observations' })).toBeVisible();
  expect(operationalRequests).toEqual([]);
});

for (const product of [
  { slug: 'dst', chart: 'Dst Index', value: '-45' },
  { slug: 'hmf', chart: 'Total HMF', tab: 'BS Southward Bz', missing: 'Southward Bz' },
  { slug: 'solar-radiation', chart: 'F10.7', tab: 'S10 S10', missing: 'S10' },
]) test(`demo ${product.slug} preserves signed values and partial model availability`, async ({ page }) => {
  const requests: string[] = [];
  page.on('request', request => { if (request.url().includes('/api/v1/')) requests.push(request.url()); });
  await page.goto(`/demo/forecasts/${product.slug}?offset=-48`);
  await expect(page.getByRole('region', { name: `${product.chart} forecast and observations` })).toBeVisible();
  if (product.value) await expect(page.getByText(product.value, { exact: false }).first()).toBeVisible();
  if (product.tab) {
    await page.getByRole('button', { name: product.tab }).click();
    await expect(page.getByText(`${product.missing} is not available in this release.`)).toBeVisible();
  }
  expect(requests).toEqual([]);
});

test('demo controls wait for hydration before accepting replay input', async ({ page }) => {
  let releaseScripts!: () => void;
  const scriptsReady = new Promise<void>(resolve => { releaseScripts = resolve; });
  await page.route('**/_next/**/*.js*', async route => {
    await scriptsReady;
    await route.continue();
  });
  await page.goto('/demo/forecasts/solar-wind-speed?offset=-96', { waitUntil: 'commit' });
  const slider = page.getByRole('slider', { name: 'Hours relative to event' });
  try {
    await expect(slider).toBeVisible();
    await expect(slider).toBeDisabled();
    await expect(page.getByRole('button', { name: 'Play replay' })).toBeDisabled();
    await expect(page.getByLabel('Jump to')).toBeDisabled();
    await expect(page.getByRole('checkbox', { name: 'Show actual future values' })).toBeDisabled();
  } finally {
    releaseScripts();
  }
  await expect(slider).toBeEnabled();
  await slider.press('ArrowRight');
  await expect(slider).toHaveValue('-95');
  await expect(page).toHaveURL(/offset=-95$/);
  await expect(page.getByText('T−95 h · Until event', { exact: true })).toBeVisible();
});

test('LEO scenario switches chains, hides future outcomes and preserves the replay clock', async ({ page }) => {
  const requests: string[] = [];
  page.on('request', request => { if (request.url().includes('/api/v1/')) requests.push(request.url()); });
  await page.goto('/demo?offset=-48');
  await page.getByRole('navigation', { name: 'Impacts' }).getByRole('link', { name: 'Satellite drag', exact: true }).click();
  await expect(page).toHaveURL('/demo/impacts/satellite-drag?offset=-48');
  await expect(page.getByRole('heading', { level: 1, name: 'Satellite drag', exact: true })).toBeVisible();
  await expect(page.getByRole('status', { name: 'Density attention' })).toHaveText('Below review threshold');
  await page.getByLabel('Geomagnetic drivers').selectOption('forecast');
  await expect(page.getByRole('status', { name: 'Density attention' })).toHaveText('Review');
  await page.getByLabel('Atmosphere model').selectOption('dtm2020');
  await expect(page.getByRole('status', { name: 'Density attention' })).toHaveText('High');
  await expect(page.getByRole('region', { name: 'Atmospheric density forecast and observations' })).toBeVisible();
  await expect(page.getByText('Full replay evaluation · Includes future outcomes and later issues')).toBeVisible();
  await page.getByRole('checkbox', { name: 'Show actual future values' }).uncheck();
  await expect(page.getByText('Full replay evaluation · Includes future outcomes and later issues')).toHaveCount(0);
  await expect(page.getByText(/Gold: actual future \(hidden\)/)).toBeVisible();
  await expect(page.getByRole('link', { name: 'Exit demo' })).toHaveAttribute('href', '/impacts/satellite-drag');
  expect(requests).toEqual([]);
});

test('LEO missing issue remains unavailable and mobile content does not overflow', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto('/demo/impacts/satellite-drag?offset=-95');
  await page.getByLabel('Atmosphere model').selectOption('dtm2020');
  await page.getByLabel('Geomagnetic drivers').selectOption('forecast');
  await expect(page.getByRole('status', { name: 'Density attention' })).toHaveText('No release for this hour');
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true);
});

test('historical ENLIL arrivals appear only after publication and revisions follow the clock', async ({ page }) => {
  const requests: string[] = [];
  page.on('request', request => { if (request.url().includes('/api/v1/')) requests.push(request.url()); });
  await page.goto('/demo/forecasts?offset=-22');
  await page.getByRole('link', { name: /^Solar events/ }).click();
  await expect(page).toHaveURL('/demo/forecasts/solar-events?offset=-22');
  await expect(page.getByText('CME synthetic', { exact: true })).toHaveCount(0);
  await page.getByRole('slider', { name: 'Hours relative to event' }).fill('-21');
  await expect(page.getByText('CME synthetic', { exact: true })).toBeVisible();
  await expect(page.getByText('20 Jan 2026, 02:18 UTC', { exact: true })).toBeVisible();
  await page.getByRole('slider', { name: 'Hours relative to event' }).fill('-11');
  await expect(page.getByText('20 Jan 2026, 01:07 UTC', { exact: true })).toBeVisible();
  await page.getByRole('navigation', { name: 'Impacts' }).getByRole('link', { name: 'Satellite drag', exact: true }).click();
  await expect(page).toHaveURL('/demo/impacts/satellite-drag?offset=-11');
  await expect(page.getByRole('region', { name: 'Historical CME arrival context' })).toBeVisible();
  expect(requests).toEqual([]);
});


test('GIC switches modelled outcomes without hiding the estimate at simulated now', async ({ page }) => {
  const cutoff = { start: '2026-01-19T18:00:00Z', end: '2026-01-19T21:00:00Z', probability: 0.1, peakCurrentA: 2.4 };
  await page.route(url => url.pathname === '/demo/data' && url.searchParams.get('section') === '/impacts/power-grid',
    async route => {
      const response = await route.fetch();
      const issue = await response.json();
      await route.fulfill({ json: { ...issue, gic: {
        currentA: 0.31, currentAt: '2026-01-19T19:37:00Z',
        outlook: { status: 'available', thresholdA: 1, issuedAt: '2026-01-19T19:00:00Z', rows: [cutoff], peak: cutoff },
      } } });
    });
  await page.goto('/demo/impacts/power-grid?offset=-1');
  await page.getByLabel('Jump to').selectOption('0');
  const plot = page.getByRole('region', { name: 'GIC threshold exceedance probability' });
  await expect(plot.getByText('2.4 A · Threshold reached')).toBeVisible();
  await expect(page.getByText('0.31 A')).toBeVisible();
  const showFuture = page.getByRole('checkbox', { name: 'Show actual future values' });
  await showFuture.uncheck();
  await expect(plot.getByText('Modelled current peak', { exact: true })).toHaveCount(0);
  await expect(plot.getByText('10%', { exact: true }).last()).toBeVisible();
  await expect(page.getByText('0.31 A')).toBeVisible();
  await showFuture.check();
  await expect(plot.getByText('2.4 A · Threshold reached')).toBeVisible();
});

test('the replay Now page summarises the simulated hour from archived observations and releases', async ({ page, request }) => {
  const operationalRequests: string[] = [];
  page.on('request', request => { if (request.url().includes('/api/v1/')) operationalRequests.push(request.url()); });
  await page.goto('/demo?offset=0');
  const header = page.locator('main > header');
  await expect(header.getByRole('heading', { level: 1 })).toHaveText('Space weather now');
  await expect(header).toContainText('G1 · Minor storm');
  await expect(page.locator('main h2')).toHaveText(['Outlook', 'Current conditions']);
  // The outlook reads the geomagnetic, speed and CME releases of this hour, never the live API.
  const storm = page.getByRole('region', { name: 'Geomagnetic storm (Kp ≥ 5)' });
  // At T0 the archived fast L1 update has raised the Kp ≥ 5 chance from 25% to 60%.
  await expect(storm).toContainText('60%');
  await expect(storm).toContainText('Storm likely');
  await expect(storm.getByRole('link', { name: 'Geomagnetic forecast' })).toHaveAttribute('href', '/demo/forecasts/geomagnetic-activity?offset=0');
  await expect(page.getByRole('region', { name: 'Solar wind peak' })).toContainText('km/s most likely');
  // The synthetic CME was predicted for 01:07, after the simulated now of 19:38.
  const cme = page.getByRole('region', { name: 'Next CME arrival' });
  await expect(cme).toContainText('Tue 20 Jan, 01:07 UTC');
  await page.getByLabel('Jump to').selectOption('12');
  await expect(cme).toContainText('None expected');
  expect(operationalRequests).toEqual([]);

  const issue = await (await request.get('/demo/data?section=%2F&offset=0&version=browser-test-only')).json();
  expect(issue.forecast).toBeNull();
  expect(issue.outlook.geomagnetic.target).toBe('geomagnetic-activity');
  expect(issue.outlook.speed.target).toBe('solar-wind-speed');
  expect(issue.solarEvents.issue_time).toBe('2026-01-19T19:00:00.000Z');
});
