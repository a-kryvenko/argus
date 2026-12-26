import { expect, test, type Page } from '@playwright/test';

const member = { id: 2, username: 'member', active: true, groups: [], permissions: [] };
const envelope = (data: unknown) => ({ success: true, data, error: null });

/** Answers every API request and counts them by path. */
async function mockApi(page: Page, session: { user: typeof member | null }) {
  const requests: string[] = [];
  const count = (path: string) => requests.filter(item => item === path).length;
  await page.route('**/api/v1/**', route => {
    const path = new URL(route.request().url()).pathname.replace('/api/v1', '');
    requests.push(path);
    if (path === '/dashboard/login') session.user = member;
    if (path === '/dashboard/me' || path === '/dashboard/login') return session.user
      ? route.fulfill({ json: envelope(session.user) })
      : route.fulfill({ status: 401, json: { success: false, data: null, error: { message: 'Sign in' } } });
    if (path === '/dashboard/logout') return route.fulfill({ status: 503, json: { success: false, data: null, error: { message: 'Sign-out is unavailable' } } });
    if (path === '/dashboard/density-advisory') return route.fulfill({ json: envelope([]) });
    if (path === '/observations') return route.fulfill({ json: envelope({}) });
    if (path === '/forecasts/solar-wind-events') return route.fulfill({ json: envelope({ issue_time: '2026-10-30T12:00:00Z', events: [], source_status: {} }) });
    return route.fulfill({ status: 503, json: { success: false, data: null, error: null } });
  });
  return { count };
}

const sidebar = (page: Page) => page.getByRole('complementary', { name: 'Workspace navigation' });
const banner = (page: Page) => page.getByRole('banner').first();

test('the menu stays mounted from public pages into the dashboard and back', async ({ page }) => {
  await mockApi(page, { user: member });
  await page.goto('/forecasts');
  await sidebar(page).evaluate(element => { element.dataset.kept = 'yes'; });
  await sidebar(page).getByRole('link', { name: 'Accuracy', exact: true }).click();
  await expect(page.getByRole('heading', { level: 1, name: 'Accuracy' })).toBeVisible();
  await expect(sidebar(page).getByRole('link', { name: 'Accuracy', exact: true })).toHaveAttribute('aria-current', 'page');
  await banner(page).getByRole('link', { name: 'Dashboard', exact: true }).click();
  await expect(page.getByRole('heading', { level: 1, name: 'My overview' })).toBeVisible();
  await expect(page.getByRole('navigation', { name: 'My workspace' })).toBeVisible();
  await sidebar(page).getByRole('link', { name: 'Methodology' }).click();
  await expect(page.getByRole('heading', { level: 1, name: 'Reading charts and data' })).toBeVisible();
  await expect(sidebar(page)).toHaveAttribute('data-kept', 'yes');
});

test('public pages offer sign-in to a guest and the dashboard to a signed-in user', async ({ page }) => {
  const session: { user: typeof member | null } = { user: null };
  const { count } = await mockApi(page, session);
  await page.goto('/help');
  await expect.poll(() => count('/dashboard/me')).toBe(1);
  await expect(banner(page).getByRole('link', { name: 'Get access', exact: true })).toBeVisible();
  await expect(page).toHaveURL('/help');

  await banner(page).getByRole('link', { name: 'Sign in', exact: true }).click();
  await expect(page).toHaveURL('/dashboard/login');
  await page.getByLabel('Username').fill('member');
  await page.getByLabel('Password').fill('correct password');
  await page.getByRole('main').getByRole('button', { name: 'Sign in' }).click();
  await expect(page.getByRole('heading', { level: 1, name: 'My overview' })).toBeVisible();
  await sidebar(page).getByRole('link', { name: 'Methodology' }).click();
  await expect(banner(page).getByRole('link', { name: 'Dashboard', exact: true })).toHaveAttribute('href', '/dashboard');
  await expect(banner(page).getByRole('link', { name: 'Sign in', exact: true })).toHaveCount(0);
});

test('a failed sign-out keeps the user signed in and says why', async ({ page }) => {
  await mockApi(page, { user: member });
  await page.goto('/dashboard');
  await sidebar(page).getByRole('button', { name: 'Account menu' }).click();
  await sidebar(page).getByRole('button', { name: 'Sign out', exact: true }).click();
  await expect(sidebar(page).getByRole('alert')).toHaveText('Sign-out is unavailable');
  await expect(page).toHaveURL('/dashboard');
});

test('returning to a page within a minute reuses public data; older data is requested again', async ({ page }) => {
  await page.clock.install();
  const { count } = await mockApi(page, { user: null });
  const events = '/forecasts/solar-wind-events';
  const open = async (link: string, heading: string) => {
    await sidebar(page).getByRole('link', { name: link, exact: true }).click();
    await expect(page.getByRole('heading', { level: 1, name: heading })).toBeVisible();
    await page.clock.runFor(100);
  };
  await page.goto('/forecasts');
  await expect(page.getByText('No CME arrivals expected')).toBeVisible();
  await page.clock.runFor(100);
  await open('Observations', 'Observations');
  await expect.poll(() => count('/observations')).toBe(1);
  await open('Forecasts', 'Forecasts');
  await expect(page.getByText('No CME arrivals expected')).toBeVisible();
  await open('Observations', 'Observations');
  expect(count(events)).toBe(1);
  expect(count('/observations')).toBe(1);

  await open('Methodology', 'Reading charts and data');
  await page.clock.runFor(61_000);
  await open('Forecasts', 'Forecasts');
  await expect.poll(() => count(events)).toBe(2);
  await open('Observations', 'Observations');
  await expect.poll(() => count('/observations')).toBe(2);
});

test('account data is never reused between visits', async ({ page }) => {
  const { count } = await mockApi(page, { user: member });
  const overview = page.getByRole('heading', { level: 1, name: 'My overview' });
  await page.goto('/dashboard');
  await expect(overview).toBeVisible();
  await expect.poll(() => count('/dashboard/density-advisory')).toBe(1);
  await sidebar(page).getByRole('link', { name: 'Methodology' }).click();
  await banner(page).getByRole('link', { name: 'Dashboard', exact: true }).click();
  await expect(overview).toBeVisible();
  await expect.poll(() => count('/dashboard/density-advisory')).toBe(2);
});

test('the skip link names the page and unknown addresses keep the menu', async ({ page }) => {
  await mockApi(page, { user: null });
  await page.goto('/access');
  await expect(page.getByRole('link', { name: 'Skip to client access' })).toHaveAttribute('href', '#content');
  await expect(page.locator('#content').getByRole('main')).toHaveCount(1);
  for (const path of ['/missing-page', '/demo/not-a-page']) {
    await page.goto(path);
    await expect(page.getByRole('heading', { level: 1, name: 'Page not found' })).toBeVisible();
    await expect(sidebar(page)).toHaveCount(1);
  }
});
