import { captureScreenshot } from "./screenshot";
import { test, expect, type Page } from '@playwright/test';
import { products } from '../../src/forecast/products';
import { expectAccessible } from './axe';
import { mockReleases, release } from './release';

const issue = '2026-09-30T00:00:00.000Z';

test('a product slug that matches an object property is not a product page', async ({ request }) => {
  expect((await request.get('/conditions/constructor')).status()).toBe(404);
  expect((await request.get('/conditions/constructor/accuracy')).status()).toBe(404);
});

/** Serves releases issued just now and no measurements, so only the forecast can be inspected. */
async function mockForecasts(page: Page, state: { failed?: boolean } = {}) {
  await page.clock.install({ time: new Date(Date.parse(issue) + 10_000) });
  await page.route('**/api/v1/observations**', route => route.fulfill({ json: { success: true, error: null,
    data: route.request().url().includes('/history') ? { from: issue, to: issue, series: {} } : {} } }));
  await mockReleases(page, issue, state);
}
const inspectorOf = (page: Page) => page.getByRole('complementary', { name: 'Selected time' });
const sliderOf = (page: Page) => page.getByRole('slider', { name: 'Time · UTC', exact: true });
const variables = (page: Page) => page.getByRole('group', { name: 'Variable', exact: true });
async function screenshot(page: Page, name: string) {
  await captureScreenshot(page, { path: `test-results/${name}.png`, fullPage: true });
}

test('forecast product links horizon, quantile interval and time inspector', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', error => errors.push(error.message));
  await mockForecasts(page);
  await page.goto('/conditions/solar-wind-speed');
  await expect(page.getByRole('heading', { name: 'Solar Wind Speed', exact: true })).toBeVisible();
  // Once the release loads, the header leads with the outlook and still says what the product is.
  const lead = page.locator('header p').filter({ hasText: 'Most likely value' });
  await expect(lead).toContainText('How fast the solar wind reaching Earth will be over the next four days');
  const inspector = inspectorOf(page);
  await expect(inspector).toContainText('0%');
  await expect(inspector).toContainText('—');
  await expect(page.getByRole('img', { name: /^Solar Wind Speed measured and forecast/ })).toBeVisible();
  await expect(page.getByRole('img', { name: 'Solar Wind Speed, chance of reaching each level' }).locator('[data-chance]').first()).toBeVisible();
  await screenshot(page, 'forecast-product-desktop');
  await page.getByRole('button', { name: 'Next 24 hours', exact: true }).click();
  await expect(sliderOf(page)).toHaveAttribute('max', '23');
  await sliderOf(page).fill('11');
  await expect(inspector).toContainText('+12 hours from issue');
  await page.locator('summary').filter({ hasText: 'Hourly forecast values' }).click();
  await page.getByRole('button', { name: 'Inspect forecast at 30 Sept 2026, 02:00 UTC' }).click();
  await expect(sliderOf(page)).toHaveValue('1');
  await page.getByRole('navigation', { name: 'Conditions', exact: true }).getByRole('link', { name: 'Geomagnetic Activity' }).click();
  await expect(page).toHaveURL('/conditions/geomagnetic-activity');
  await expect(variables(page).getByRole('button', { name: 'Ap Index' })).toBeVisible();
  await expect(page.getByRole('img', { name: /^Kp Index measured and forecast/ }).locator('[data-chance]').first()).toBeVisible();
  await expectAccessible(page);
  expect(errors).toEqual([]);
});

test('chance numbers appear only for the block under the pointer', async ({ page }) => {
  await mockForecasts(page);
  await page.goto('/conditions/geomagnetic-activity');
  const chart = page.getByRole('img', { name: /^Kp Index measured and forecast/ });
  const block = chart.locator('[data-chance]').first();
  await expect(block).toBeVisible();
  await expect(chart.getByText('%')).toHaveCount(0);
  await expect(chart.getByText('≥ 5')).toBeVisible();
  // One row per level, all covering the same time.
  await chart.locator('[data-chance]').nth(2).hover();
  await expect(chart.getByText('%')).toHaveCount(3);
  const peak = Number(await chart.locator('[data-chance]').nth(2).getAttribute('data-chance'));
  await expect(chart.getByText(`${Math.round(peak * 100)}%`, { exact: true }).first()).toBeVisible();
  await page.mouse.move(0, 0);
  await expect(chart.getByText('%')).toHaveCount(0);
});

test('the time slider supports the keyboard and chart clicks do not take focus', async ({ page }) => {
  await mockForecasts(page);
  await page.goto('/conditions/solar-wind-speed');
  const slider = sliderOf(page);
  await page.getByRole('button', { name: 'Next 96 hours', exact: true }).click();
  await expect(slider).toHaveAttribute('max', '95');
  await slider.press('End');
  await expect(slider).toHaveValue('95');
  await expect(slider).toHaveAttribute('aria-valuetext', /\+96 hours$/);
  await slider.press('Home');
  await slider.press('ArrowRight');
  await expect(slider).toHaveValue('1');
  await expect(slider).toHaveAttribute('aria-valuetext', /02:00 UTC · \+2 hours$/);
  const chart = page.getByRole('img', { name: /^Solar Wind Speed measured and forecast/ });
  await chart.click({ position: { x: 700, y: 100 } });
  await expect(slider).toBeFocused();
  await expect(slider).not.toHaveValue('1');
  const pinned = await slider.inputValue();
  await page.getByRole('img', { name: 'Solar Wind Speed, chance of reaching each level' }).click({ position: { x: 760, y: 30 } });
  await expect(slider).toBeFocused();
  await expect(slider).not.toHaveValue(pinned);
});

test('the time slider follows available times with gaps and disables a single or empty timeline', async ({ page }) => {
  await mockForecasts(page);
  const forecast = release(products[0], issue);
  forecast.predictions = forecast.predictions.filter(point => [1, 5, 12].includes(point.lead_hours));
  await page.route('**/api/v1/forecasts/solar-wind-speed', route => route.fulfill({ json: { success: true, data: forecast, error: null } }));
  await page.goto('/conditions/solar-wind-speed');
  const slider = sliderOf(page);
  await expect(slider).toHaveAttribute('max', '2');
  await slider.fill('1');
  await expect(slider).toHaveAttribute('aria-valuetext', /05:00 UTC · \+5 hours$/);
  await slider.press('End');
  await expect(slider).toHaveAttribute('aria-valuetext', /12:00 UTC · \+12 hours$/);
  forecast.predictions = forecast.predictions.slice(0, 1);
  await page.reload();
  await expect(slider).toHaveAttribute('aria-valuetext', /\+1 hours$/);
  await expect(slider).toBeDisabled();
  await expect(slider).toHaveValue('0');
  forecast.predictions = [];
  await page.reload();
  await expect(slider).toBeDisabled();
  await expect(slider).toHaveAttribute('aria-valuetext', 'No times to inspect');
});

test('a release that has ended is not shown as a forecast', async ({ page }) => {
  await mockForecasts(page);
  await page.clock.setSystemTime(new Date('2026-10-05T12:00:10Z'));
  await page.goto('/conditions/solar-wind-speed');
  await expect(page.getByRole('status').filter({ hasText: 'The latest forecast was issued 30 Sept 2026, 00:00 UTC and has ended' })).toBeVisible();
  await expect(page.getByRole('region', { name: 'Forecast peak' })).toContainText('No current forecast');
  await expect(page.getByRole('img', { name: /^Solar Wind Speed measured and forecast/ })).toContainText('No current forecast');
  await expect(page.locator('[data-chance]')).toHaveCount(0);
  await expect(page.locator('header p').filter({ hasText: 'Most likely value' })).toHaveCount(0);
});

test('hours of the release that have passed are left out', async ({ page }) => {
  await mockForecasts(page);
  await page.clock.setSystemTime(new Date('2026-09-30T10:20:00Z'));
  await page.goto('/conditions/dst');
  await page.getByRole('button', { name: 'Next 48 hours', exact: true }).click();
  await expect(sliderOf(page)).toHaveAttribute('aria-valuetext', /10:00 UTC · \+10 hours$/);
  await expect(sliderOf(page)).toHaveAttribute('max', '38');
});

test('density preserves unavailable quantiles instead of substituting zero', async ({ page }) => {
  await mockForecasts(page);
  await page.goto('/conditions/solar-wind-density');
  const inspector = inspectorOf(page);
  await expect(inspector).toContainText('6.3 cm⁻³');
  await sliderOf(page).fill('1');
  await expect(inspector).toContainText('No values for Plasma Density at this forecast time');
  await expect(inspector).toContainText('— cm⁻³');
  await page.locator('summary').filter({ hasText: 'Hourly forecast values' }).click();
  const row = page.getByRole('row').filter({ hasText: '2026-09-30 02:00' });
  await expect(row.getByRole('cell', { name: '—', exact: true })).toHaveCount(3);
});

test('HMF retains different variable horizons and resets selected time when filtered out', async ({ page }) => {
  await mockForecasts(page);
  await page.goto('/conditions/hmf');
  const inspector = inspectorOf(page);
  await expect(inspector).toContainText('Bz ≤ −10 nT');
  await variables(page).getByRole('button', { name: 'Total HMF' }).click();
  await page.getByRole('button', { name: 'Next 48 hours', exact: true }).click();
  await sliderOf(page).fill('29');
  await expect(inspector).toContainText('No values for Total HMF at this forecast time');
  await expect(inspector).not.toContainText('Bt ≥ 5 nT');
  await variables(page).getByRole('button', { name: 'Southward Bz' }).click();
  await expect(inspector).not.toContainText('No values for');
  await expect(inspector).toContainText('+30 hours from issue');
  await page.getByRole('button', { name: 'Next 24 hours', exact: true }).click();
  await expect(sliderOf(page)).toHaveValue('0');
  await expect(sliderOf(page)).toHaveAttribute('max', '23');
});

test('solar radiation switches all four quantile variables and retains units', async ({ page }) => {
  await mockForecasts(page);
  await page.goto('/conditions/solar-radiation');
  const inspector = inspectorOf(page);
  await expect(inspector).toContainText('155 sfu');
  await variables(page).getByRole('button', { name: 'M10', exact: true }).click();
  await expect(inspector).toContainText('100 sfu');
  await expect(page.getByRole('region', { name: 'M10 measured and forecast', exact: true })).toBeVisible();
});

test('geomagnetic product switches from Kp probabilities to Ap quantiles', async ({ page }) => {
  await mockForecasts(page);
  await page.goto('/conditions/geomagnetic-activity');
  await expect(page.getByRole('region', { name: 'Kp Index measured and forecast', exact: true })).toBeVisible();
  await variables(page).getByRole('button', { name: 'Ap Index' }).click();
  await expect(page.getByRole('region', { name: 'Ap Index measured and forecast', exact: true })).toBeVisible();
  await expect(page.locator('[data-chance]')).toHaveCount(0);
  await expect(inspectorOf(page)).toContainText('14 index');
});

test('Dst shows signed values and the actual release timestamp', async ({ page }) => {
  await mockForecasts(page);
  await page.goto('/conditions/dst');
  await expect(inspectorOf(page)).toContainText('-20 nT');
  await expect(page.getByText('Forecast issued')).toContainText('30 Sept 2026, 00:00 UTC');
});

test('failed release read stays explicit and retries without inventing values', async ({ page }) => {
  const state = { failed: true };
  await mockForecasts(page, state);
  await page.goto('/conditions/solar-wind-speed');
  const alert = page.getByRole('alert').filter({ hasText: 'Could not load data' });
  await expect(alert).toBeVisible();
  await expect(inspectorOf(page)).toContainText('— km/s');
  state.failed = false;
  await page.getByRole('button', { name: 'Try again', exact: true }).click();
  await expect(inspectorOf(page)).toContainText('420 km/s');
  await expect(alert).toHaveCount(0);
});

test('mobile product navigation, time inspector and charts fit the screen', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await mockForecasts(page);
  await page.goto('/conditions/solar-wind-speed');
  const inspector = inspectorOf(page);
  const slider = inspector.getByLabel('Time · UTC');
  await expect(slider).toBeEnabled();
  await expect(slider).toBeHidden();
  await inspector.getByRole('button', { name: 'Details', exact: true }).click();
  await expect(slider).toBeVisible();
  await slider.fill('5');
  await expect(inspector).toContainText('+6 hours from issue');
  await inspector.getByRole('button', { name: 'Details', exact: true }).click();
  const menu = page.getByRole('complementary', { name: 'Workspace navigation' });
  await page.getByRole('button', { name: 'Menu' }).click();
  await expect(menu.getByRole('navigation', { name: 'Resources' }).getByRole('link', { name: 'Methodology', exact: true })).toBeVisible();
  await page.keyboard.press('Escape');
  await expect(menu).toBeHidden();
  await expect(page.getByRole('button', { name: 'Menu' })).toBeFocused();
  await expect(page.getByRole('img', { name: /^Solar Wind Speed measured and forecast/ })).toBeVisible();
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
  await expectAccessible(page);
  await screenshot(page, 'forecast-product-mobile');
});
