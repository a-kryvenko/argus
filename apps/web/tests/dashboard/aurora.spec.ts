import { expect, test, type Page } from '@playwright/test';
import { expectAccessible } from './axe';
import { mockReleases } from './release';
import { captureScreenshot } from './screenshot';

const now = Date.parse('2026-12-21T12:20:00Z'); // a Monday
const at = (hours: number) => new Date(Date.parse('2026-12-21T12:00:00Z') + hours * 3_600_000).toISOString();

async function open(page: Page, { time = now, issue = at(0), failed = false } = {}) {
  await page.clock.install({ time });
  const state = { failed };
  await mockReleases(page, issue, state);
  await page.goto('/aurora');
  await expect(page.getByRole('heading', { level: 1, name: 'Aurora forecast' })).toBeVisible();
  return state;
}
const view = (page: Page) => page.getByRole('tabpanel');
const panel = (page: Page) => page.getByRole('region', { name: 'Place', exact: true });
const map = (page: Page) => page.getByRole('img', { name: /^Map of where aurora may be seen/ });
const globe = (page: Page) => page.getByRole('img', { name: /^Globe with the aurora oval/ });

test('the page opens at the best dark hour of the first place', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', error => errors.push(error.message));
  await open(page);
  // The mocked chance of Kp ≥ 5 peaks at 47% on Tuesday at 09:00, in daylight; the best dark hour is 06:00.
  await expect(panel(page)).toContainText('46%');
  await expect(panel(page)).toContainText('Chance of Kp ≥ 5, which brings aurora here, at this hour');
  await expect(panel(page)).toContainText('Needs Kp of about4.8');
  await expect(page.getByRole('slider', { name: 'Forecast time' })).toHaveAttribute('aria-valuetext', 'Tue 22 Dec, 06:00 UTC');
  await expect(map(page).locator('[data-level]')).toHaveCount(3);

  const nights = page.getByRole('region', { name: 'Next nights, Stockholm' }).getByRole('listitem');
  await expect(nights.getByRole('heading')).toHaveText(['Monday night', 'Tuesday night']);
  await expect(nights.first()).toContainText('Best around 06:00 UTC');
  await expect(nights.first()).toContainText('Dark from about 16:00 to 07:00 UTC');

  const rows = page.getByRole('region', { name: 'Best chance by place' }).locator('tbody tr');
  await expect(rows.first()).toContainText('Common');
  await expect(rows.last()).toContainText('Above Kp 6');
  // The Kp scale ends at 9.
  await expect(rows.filter({ hasText: 'Kyiv' })).toContainText('Above 9');
  await captureScreenshot(page, { path: 'test-results/aurora-desktop.png', fullPage: true });
  await expectAccessible(page);
  expect(errors).toEqual([]);
});

test('a place is chosen by name, from the table or by a click on the map', async ({ page }) => {
  await open(page);
  await expect(map(page)).toBeVisible();
  await panel(page).getByLabel('Place').selectOption('Tromsø');
  await expect(panel(page)).toContainText('Aurora reaches this far without a storm.');
  await expect(page.getByRole('region', { name: 'Next nights, Tromsø' }).getByRole('listitem').first()).toContainText('Common');

  // A southern place turns the map to its hemisphere.
  await page.getByRole('button', { name: 'Hobart' }).click();
  await expect(page.getByRole('group', { name: 'Hemisphere' }).getByRole('button', { name: 'South' })).toHaveAttribute('aria-pressed', 'true');
  await expect(panel(page)).toContainText('Look towardssouth');
  await expect(map(page).locator('[data-place]')).toHaveCount(1);

  await panel(page).getByLabel('Place').selectOption('Edinburgh');
  const box = (await map(page).locator('[data-place="Edinburgh"] circle').boundingBox())!;
  await page.mouse.click(box.x + box.width / 2 + 40, box.y + box.height / 2);
  await expect(panel(page).getByLabel('Place').locator('option:checked')).toHaveText(/^5[56]\.\d° N, [34]\.\d° E$/);

  // A drag moves the map and keeps the place.
  const chosen = await panel(page).getByLabel('Place').locator('option:checked').textContent();
  const before = (await map(page).boundingBox())!.x;
  await page.mouse.move(box.x, box.y + 60);
  await page.mouse.down();
  await page.mouse.move(box.x - 150, box.y + 60, { steps: 5 });
  await page.mouse.up();
  expect(Math.round((await map(page).boundingBox())!.x - before)).toBe(-150);
  await expect(panel(page).getByLabel('Place').locator('option:checked')).toHaveText(chosen!);

  // Choosing the same city again brings the map back to it.
  await page.getByRole('button', { name: 'Edinburgh' }).click();
  expect(Math.round((await map(page).boundingBox())!.x - before)).toBe(0);
});

test('without motion a point picked on the globe is marked at once, and the map follows its hemisphere', async ({ page }) => {
  await page.emulateMedia({ reducedMotion: 'reduce' });
  await open(page, { failed: true });
  await panel(page).getByLabel('Place').selectOption('Hobart');
  await panel(page).getByLabel('Place').selectOption('Edinburgh');
  await page.getByRole('tab', { name: 'Globe' }).click();
  const marker = view(page).locator('div[data-selected="true"]');
  await expect(marker).toHaveCSS('transform', /matrix/);
  const box = (await globe(page).boundingBox())!;
  const point = { x: box.x + box.width * .6, y: box.y + box.height * .75 };
  await page.mouse.click(point.x, point.y);
  await expect(marker).toHaveText(/^\d/);
  await expect.poll(async () => {
    const at = (await marker.evaluate(element => { const { x, y } = element.getBoundingClientRect(); return { x, y }; }));
    return Math.hypot(at.x - point.x, at.y - point.y);
  }).toBeLessThan(2);

  await panel(page).getByLabel('Place').selectOption('Hobart');
  await panel(page).getByLabel('Place').selectOption('Edinburgh');
  await page.mouse.move(point.x, point.y);
  await page.mouse.down();
  await page.mouse.move(point.x, point.y - 230, { steps: 5 });
  await page.mouse.up();
  await page.mouse.click(point.x, point.y);
  await expect(marker).toHaveText(/° S,/);
  await page.getByRole('tab', { name: 'Map' }).click();
  await expect(page.getByRole('group', { name: 'Hemisphere' }).getByRole('button', { name: 'South' })).toHaveAttribute('aria-pressed', 'true');
});

test('the time controls move the forecast hour and daylight is named', async ({ page }) => {
  await open(page);
  const slider = page.getByRole('slider', { name: 'Forecast time' });
  // The 12:00 release starts at 13:00, in daylight in Stockholm.
  await slider.fill('0');
  await expect(slider).toHaveAttribute('aria-valuetext', 'Mon 21 Dec, 13:00 UTC');
  await expect(panel(page)).toContainText('Too light');
  await page.getByRole('button', { name: 'Play' }).click();
  await expect.poll(async () => { await page.clock.runFor(300); return Number(await slider.inputValue()); }).toBeGreaterThan(2);
  await page.getByRole('button', { name: 'Pause' }).click();
  const paused = await slider.inputValue();
  await page.clock.runFor(1_000);
  await expect(slider).toHaveValue(paused);
});

test('the globe loads only on request and keeps the place and the hour', async ({ page }) => {
  // Drawing without a graphics card is slow, so only the phone test animates the globe.
  await page.emulateMedia({ reducedMotion: 'reduce' });
  let scripts = 0;
  page.on('request', request => { if (request.resourceType() === 'script') scripts++; });
  await open(page);
  await expect(map(page)).toBeVisible();
  const before = scripts;
  await page.getByRole('tab', { name: 'Map' }).press('ArrowRight');
  await expect(page.getByRole('tab', { name: 'Globe' })).toHaveAttribute('aria-selected', 'true');
  await expect(globe(page)).toBeVisible();
  expect(scripts).toBeGreaterThan(before);
  await expect(view(page).locator('span', { hasText: 'Stockholm' })).toBeVisible();
  await page.getByRole('group', { name: 'Aurora oval at' }).getByRole('button', { name: 'Kp 6' }).click();
  await expect(globe(page)).toHaveAccessibleName(/oval at Kp 6, Tue 22 Dec, 06:00 UTC/);
  await expect(view(page)).toContainText('chance of Kp ≥ 6 at this hour');
  await expectAccessible(page);
  await captureScreenshot(page, { path: 'test-results/aurora-globe.png' });
});

test('the mouse wheel zooms the globe and scrolls the page once the globe cannot zoom further', async ({ page }) => {
  await page.emulateMedia({ reducedMotion: 'reduce' });
  await page.setViewportSize({ width: 1440, height: 800 });
  await open(page);
  await page.getByRole('tab', { name: 'Globe' }).click();
  await expect(view(page).locator('div[data-selected="true"]')).toHaveCSS('transform', /matrix/);
  const markers = view(page).locator('div[data-selected]');
  // Zooming in moves the two places apart.
  const spread = async () => {
    const [a, b] = await Promise.all(['Stockholm', 'Reykjavík'].map(async name => markers.filter({ hasText: name }).evaluate(element => {
      const { x, y } = element.getBoundingClientRect();
      return { x, y };
    })));
    return Math.hypot(a.x - b.x, a.y - b.y);
  };
  const scrolled = () => page.evaluate(() => scrollY);
  const box = (await globe(page).boundingBox())!;
  await page.mouse.move(box.x + box.width * .6, box.y + box.height * .5);
  const initial = await spread();
  await page.mouse.wheel(0, -200);
  await expect.poll(spread).toBeGreaterThan(initial * 1.2);
  const near = await spread();
  await page.mouse.wheel(0, 200);
  await expect.poll(spread).toBeLessThan(near * .9);
  expect(await scrolled()).toBe(0);
  await expect.poll(async () => { await page.mouse.wheel(0, 400); return scrolled(); }).toBeGreaterThan(0);
  expect(await spread()).toBeLessThan(initial);
});

test('the globe stops moving on a device that draws it too slowly', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 900 });
  await page.addInitScript(() => {
    let frames = 0;
    window.requestAnimationFrame = callback => window.setTimeout(() => { frames++; callback(performance.now()); }, 200);
    Object.defineProperty(window, 'frames_drawn', { get: () => frames });
    Object.defineProperty(document, 'hidden', { value: true, configurable: true });
  });
  await mockReleases(page, at(0), { failed: true });
  await page.goto('/aurora');
  await page.getByRole('tab', { name: 'Globe' }).click();
  await expect(view(page).locator('div[data-selected="true"]')).toHaveCSS('transform', /matrix/);
  const frames = () => page.evaluate(() => Reflect.get(window, 'frames_drawn') as number);
  // Slow frames in a hidden tab say nothing about the device.
  const hidden = await frames();
  await expect.poll(frames).toBeGreaterThan(hidden + 6);
  await page.evaluate(() => Object.defineProperty(document, 'hidden', { value: false }));
  await expect.poll(async () => { const before = await frames(); await page.waitForTimeout(1_000); return await frames() - before; }).toBe(0);
  // It still answers the reader.
  const before = await frames();
  await page.getByRole('button', { name: 'Zoom in' }).click();
  await expect.poll(frames).toBeGreaterThan(before);
});

test('a browser without WebGL keeps the map', async ({ page }) => {
  await page.addInitScript(() => {
    const original = HTMLCanvasElement.prototype.getContext;
    HTMLCanvasElement.prototype.getContext = function (this: HTMLCanvasElement, type: string, ...rest: unknown[]) {
      return type.startsWith('webgl') ? null : Reflect.apply(original, this, [type, ...rest]);
    } as typeof original;
  });
  await open(page);
  await page.getByRole('tab', { name: 'Globe' }).click();
  await expect(view(page).getByRole('alert')).toContainText('The globe could not be shown in this browser');
  await page.getByRole('tab', { name: 'Map' }).click();
  await expect(map(page)).toBeVisible();
});

test('without a forecast the page makes no claims and recovers by itself', async ({ page }) => {
  const state = await open(page, { failed: true });
  await expect(page.getByRole('main').getByRole('alert')).toContainText('No current Kp forecast is available');
  await expect(panel(page)).not.toContainText('%');
  await expect(map(page).locator('[data-level]')).toHaveCount(0);
  await expect(page.getByRole('region', { name: 'Best chance by place' })).toHaveCount(0);
  state.failed = false;
  await page.clock.runFor(61_000);
  await expect(panel(page)).toContainText('46%');
  await expect(page.getByRole('main').getByRole('alert')).toHaveCount(0);
});

test('an old forecast is named and midsummer has no nights', async ({ page }) => {
  await open(page, { time: Date.parse('2026-06-21T12:20:00Z'), issue: '2026-06-21T06:00:00Z' });
  await expect(page.getByText('Old forecast · issued Sun 21 Jun, 06:00 UTC')).toBeVisible();
  await panel(page).getByLabel('Place').selectOption('Reykjavík');
  await expect(page.getByRole('region', { name: /^Next nights/ })).toContainText('It does not get dark enough here');
});

test('the page fits a phone', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 900 });
  await open(page);
  await expect(map(page)).toBeVisible();
  await expect(panel(page)).toContainText('46%');
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
  await captureScreenshot(page, { path: 'test-results/aurora-mobile.png', fullPage: true });
  await page.getByRole('tab', { name: 'Globe' }).click();
  await expect(globe(page)).toBeVisible();
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
  await expectAccessible(page);
});
