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
  await page.goto('/observations');
  await page.waitForLoadState('networkidle');
  expect(await page.evaluate(() => navigator.serviceWorker.controller !== null)).toBe(true);
  const cached = await page.evaluate(async () => {
    const stores = await Promise.all((await caches.keys()).map(async name => (await caches.open(name)).keys()));
    return stores.flat().map(request => new URL(request.url).pathname);
  });
  expect(cached).toEqual(['/offline.html']);
});

test('server errors are not replaced by the offline page', async ({ page }) => {
  await openWithServiceWorker(page);
  const response = await page.goto('/missing-page');
  expect(response?.status()).toBe(404);
  await expect(page.getByRole('heading', { name: 'Page not found' })).toBeVisible();
});
