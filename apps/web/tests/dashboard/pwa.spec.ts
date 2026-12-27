import { expect, test, type Page } from '@playwright/test';
import { expectAccessible } from './axe';

test.use({ serviceWorkers: 'allow' });

async function openWithServiceWorker(page: Page) {
  await page.goto('/help');
  await page.evaluate(async () => { await navigator.serviceWorker.ready; });
}

test('the app is installable and starts on the public overview', async ({ page }) => {
  await page.goto('/');
  const href = await page.locator('link[rel="manifest"]').getAttribute('href');
  const manifest = await (await page.request.get(href!)).json();
  expect(manifest).toMatchObject({ id: '/', start_url: '/', scope: '/', display: 'standalone' });
  for (const icon of manifest.icons) {
    const size = await page.evaluate(async src => {
      const image = new Image();
      image.src = src;
      await image.decode();
      return `${image.naturalWidth}x${image.naturalHeight}`;
    }, icon.src);
    expect(size).toBe(icon.sizes);
  }
  const background = await page.evaluate(() => getComputedStyle(document.body).backgroundColor);
  for (const color of [manifest.theme_color, manifest.background_color,
    await page.locator('meta[name="theme-color"]').getAttribute('content')]) {
    expect(await page.evaluate(value => {
      const probe = document.body.appendChild(document.createElement('i'));
      probe.style.color = value;
      return getComputedStyle(probe).color;
    }, color)).toBe(background);
  }
});

test('navigation without a network shows the offline page and retry reopens the address', async ({ page, context }) => {
  await openWithServiceWorker(page);
  await context.setOffline(true);
  await page.goto('/access?from=offline');
  await expect(page.getByRole('heading', { name: "You're offline" })).toBeVisible();
  await expectAccessible(page);
  await context.setOffline(false);
  await page.getByRole('link', { name: 'Try again' }).click();
  await expect(page.getByRole('heading', { name: "You're offline" })).toBeHidden();
  await expect(page).toHaveURL('/access?from=offline');
  await expect(page.locator('h1').first()).toBeVisible();
});

test('only the offline page is stored on the device', async ({ page }) => {
  await openWithServiceWorker(page);
  await page.goto('/conditions');
  await page.waitForLoadState('networkidle');
  expect(await page.evaluate(() => navigator.serviceWorker.controller !== null)).toBe(true);
  const cached = await page.evaluate(async () => {
    const stores = await Promise.all((await caches.keys()).map(async name => (await caches.open(name)).keys()));
    return stores.flat().map(request => new URL(request.url).pathname);
  });
  expect(cached).toEqual(['/offline.html']);
});

test('a push message is shown with the time in the reader\'s time zone', async ({ page, context }) => {
  const devtools = await context.newCDPSession(page);
  const registrationId = new Promise<string>(resolve => devtools.on('ServiceWorker.workerRegistrationUpdated',
    ({ registrations }) => { if (registrations.length) resolve(registrations[0].registrationId); }));
  await devtools.send('ServiceWorker.enable');
  await openWithServiceWorker(page);
  const deliver = async (message: object) => devtools.send('ServiceWorker.deliverPushMessage', {
    origin: new URL(page.url()).origin, registrationId: await registrationId, data: JSON.stringify(message),
  });
  // The headless browser never allows notifications, so record what the worker asks it to show.
  const [worker] = context.serviceWorkers();
  await worker.evaluate(() => {
    const scope = self as unknown as { shown: unknown[]; registration: { showNotification: unknown } };
    scope.shown = [];
    scope.registration.showNotification = async (title: string, { body, tag, data }: { body: string; tag: string; data: { url: string } }) => {
      scope.shown.push({ title, body, tag, url: data.url });
    };
  });
  const shown = () => worker.evaluate(() => (self as unknown as { shown: unknown[] }).shown);

  await deliver({ title: 'CME expected', body: 'Estimated arrival: {time}, give or take a day.', at: '2026-12-27T12:00:00Z', url: '/conditions/solar-events', tag: 'cme' });
  const cme = { title: 'CME expected', tag: 'cme', url: '/conditions/solar-events',
    body: expect.stringMatching(/^Estimated arrival: Sunday.*\d:\d\d.*, give or take a day\.$/) };
  await expect.poll(shown).toEqual([cme]);
  await deliver({ title: 'Test notification', body: 'It works.', at: null, url: '/dashboard/settings', tag: 'test' });
  await expect.poll(shown).toEqual([cme, { title: 'Test notification', tag: 'test', url: '/dashboard/settings', body: 'It works.' }]);
});

test('server errors are not replaced by the offline page', async ({ page }) => {
  await openWithServiceWorker(page);
  const response = await page.goto('/missing-page');
  expect(response?.status()).toBe(404);
  await expect(page.getByRole('heading', { name: 'Page not found' })).toBeVisible();
});
