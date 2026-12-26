import { expect, test, type Page } from '@playwright/test';
import { expectAccessible } from './axe';
import { captureScreenshot } from './screenshot';

type User = { id: number; username: string; active: boolean; groups: string[]; permissions: string[] };
const member: User = { id: 2, username: 'member', active: true, groups: ['constellations'], permissions: ['drag_risk.access'] };
const envelope = (data: unknown) => ({ success: true, data, error: null });

/** Answers every API request and counts them by path. */
async function mockApi(page: Page, session: { user: User | null }) {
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
  await page.goto('/conditions');
  await sidebar(page).evaluate(element => { element.dataset.kept = 'yes'; });
  await sidebar(page).getByRole('link', { name: 'Accuracy', exact: true }).click();
  await expect(page.getByRole('heading', { level: 1, name: 'Accuracy' })).toBeVisible();
  await expect(sidebar(page).getByRole('link', { name: 'Accuracy', exact: true })).toHaveAttribute('aria-current', 'page');
  await banner(page).getByRole('link', { name: 'Dashboard', exact: true }).click();
  await expect(page.getByRole('heading', { level: 1, name: 'Dashboard' })).toBeVisible();
  await expect(page.getByRole('navigation', { name: 'My workspace' })).toBeVisible();
  await sidebar(page).getByRole('link', { name: 'Methodology' }).click();
  await expect(page.getByRole('heading', { level: 1, name: 'Reading charts and data' })).toBeVisible();
  await expect(sidebar(page)).toHaveAttribute('data-kept', 'yes');
});

test('public pages offer sign-in to a guest and the dashboard to a signed-in user', async ({ page }) => {
  const session: { user: User | null } = { user: null };
  const { count } = await mockApi(page, session);
  await page.goto('/help');
  await expect.poll(() => count('/dashboard/me')).toBe(1);
  await expect(banner(page).getByRole('link', { name: 'Get access', exact: true })).toBeVisible();
  await expect(page).toHaveURL('/help');

  await banner(page).getByRole('link', { name: 'Sign in', exact: true }).click();
  await expect(page).toHaveURL('/dashboard/login');
  await page.getByLabel('Email or username').fill('member');
  await page.getByLabel('Password').fill('correct password');
  await page.getByRole('main').getByRole('button', { name: 'Sign in' }).click();
  await expect(page.getByRole('heading', { level: 1, name: 'Dashboard' })).toBeVisible();
  await sidebar(page).getByRole('link', { name: 'Methodology' }).click();
  await expect(banner(page).getByRole('link', { name: 'Dashboard', exact: true })).toHaveAttribute('href', '/dashboard');
  await expect(banner(page).getByRole('link', { name: 'Sign in', exact: true })).toHaveCount(0);
});

test('a failed sign-out keeps the user signed in and says why', async ({ page }) => {
  await mockApi(page, { user: member });
  await page.goto('/dashboard');
  await banner(page).getByRole('button', { name: 'Account menu' }).click();
  await banner(page).getByRole('button', { name: 'Sign out', exact: true }).click();
  await expect(banner(page).getByRole('alert')).toHaveText('Sign-out is unavailable');
  await expect(page).toHaveURL('/dashboard');
});

test('the account in the top bar opens a menu that closes on Escape, outside clicks and navigation', async ({ page }) => {
  await mockApi(page, { user: member });
  for (const width of [1440, 360]) {
    await page.setViewportSize({ width, height: 800 });
    await page.goto('/help');
    const account = banner(page).getByRole('button', { name: 'Account menu' });
    const signOut = banner(page).getByRole('button', { name: 'Sign out', exact: true });
    await account.click();
    await expect(signOut).toBeVisible();
    await expect(banner(page).getByText('Member', { exact: true })).toBeVisible();
    await expectAccessible(page);
    await captureScreenshot(page, { path: `/tmp/argus-account-${width}.png` });
    await page.keyboard.press('Escape');
    await expect(signOut).toBeHidden();
    await expect(account).toBeFocused();
    await account.click();
    // On a phone the menu covers the middle of the heading.
    await page.getByRole('heading', { level: 1 }).click({ position: { x: 5, y: 5 } });
    await expect(signOut).toBeHidden();
    await account.click();
    await banner(page).getByRole('link', { name: 'Settings' }).click();
    await expect(page.getByRole('heading', { level: 1, name: 'Settings' })).toBeVisible();
    await expect(signOut).toBeHidden();
    await expect(account).toBeVisible();
    expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
  }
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
  await page.goto('/conditions');
  await expect(page.getByText('No CME arrivals expected')).toBeVisible();
  await page.clock.runFor(100);
  await expect.poll(() => count('/observations')).toBe(1);
  await open('Methodology', 'Reading charts and data');
  await open('Conditions & forecast', 'Conditions & forecast');
  await expect(page.getByText('No CME arrivals expected')).toBeVisible();
  expect(count(events)).toBe(1);
  expect(count('/observations')).toBe(1);

  await open('Methodology', 'Reading charts and data');
  await page.clock.runFor(61_000);
  await open('Conditions & forecast', 'Conditions & forecast');
  await expect.poll(() => count(events)).toBe(2);
  await expect.poll(() => count('/observations')).toBe(2);
});

test('account data is never reused between visits', async ({ page }) => {
  const { count } = await mockApi(page, { user: member });
  const overview = page.getByRole('heading', { level: 1, name: 'Dashboard' });
  await page.goto('/dashboard');
  await expect(overview).toBeVisible();
  await expect.poll(() => count('/dashboard/density-advisory')).toBe(1);
  await sidebar(page).getByRole('link', { name: 'Methodology' }).click();
  await banner(page).getByRole('link', { name: 'Dashboard', exact: true }).click();
  await expect(overview).toBeVisible();
  await expect.poll(() => count('/dashboard/density-advisory')).toBe(2);
});

const menuLinks = async (page: Page, name: string) => {
  const group = sidebar(page).getByRole('navigation', { name, exact: true });
  return await group.count() ? group.getByRole('link').allTextContents() : null;
};

for (const { name, groups, permissions, workspace, examples } of [
  { name: 'free', groups: ['free'], permissions: [], workspace: ['Dashboard', 'Settings'], examples: ['Satellite drag', 'Power grid'] },
  { name: 'constellations', groups: ['constellations'], permissions: ['drag_risk.access'], workspace: ['Dashboard', 'Drag risk', 'Settings'], examples: ['Power grid'] },
  { name: 'energy', groups: ['energy'], permissions: ['gic_risk.access'], workspace: ['Dashboard', 'GIC risk', 'Settings'], examples: ['Satellite drag'] },
  { name: 'both', groups: ['constellations', 'energy'], permissions: ['drag_risk.access', 'gic_risk.access'], workspace: ['Dashboard', 'Drag risk', 'GIC risk', 'Settings'], examples: null },
]) test(`menu, overview and sections follow the groups: ${name}`, async ({ page }) => {
  const { count } = await mockApi(page, { user: { ...member, groups, permissions } });
  for (const path of ['/help', '/dashboard']) {
    await page.goto(path);
    await expect(sidebar(page).getByRole('navigation', { name: 'My workspace' })).toBeVisible();
    expect(await menuLinks(page, 'My workspace')).toEqual(workspace);
    expect(await menuLinks(page, 'Space weather')).toEqual(['Now', 'Conditions & forecast', 'Aurora', 'Accuracy']);
    expect(await menuLinks(page, 'Impacts')).toEqual(examples);
    expect(await menuLinks(page, 'Administration')).toBeNull();
    expect(await menuLinks(page, 'Resources')).toEqual(['Storm replay', 'Methodology', 'API documentation', 'Terms of service']);
  }
  const drag = permissions.includes('drag_risk.access'), gic = permissions.includes('gic_risk.access');
  await expect(page.getByRole('heading', { level: 1, name: 'Dashboard' })).toBeVisible();
  await expect(page.getByRole('region', { name: 'Geomagnetic storm (Kp ≥ 5)' })).toBeVisible();
  await expect(page.getByRole('region', { name: 'Your assets' })).toHaveCount(drag || gic ? 1 : 0);
  await expect(page.getByRole('region', { name: 'Spacecraft', exact: true })).toHaveCount(drag ? 1 : 0);
  await expect(page.getByRole('region', { name: 'Power line · western Montana reference' })).toHaveCount(gic ? 1 : 0);
  for (const [path, title, allowed] of [['/dashboard/risk/leo', 'Drag risk', drag], ['/dashboard/risk/gic', 'GIC risk', gic]] as const) {
    await page.goto(path);
    if (allowed) await expect(page.getByRole('heading', { level: 1, name: title })).toBeVisible();
    else await expect(page.getByRole('main').getByRole('alert')).toHaveText('You do not have access to this section.');
  }
  // A closed section is not requested at all, neither by the overview nor by its own address.
  expect(count('/dashboard/density-advisory') > 0).toBe(drag);
  expect(count('/dashboard/risk/gic') > 0).toBe(gic);
});

test('a session changed in another tab updates a public page when the reader returns', async ({ page }) => {
  const session: { user: User | null } = { user: member };
  await mockApi(page, session);
  await page.goto('/help');
  const account = banner(page).getByRole('button', { name: 'Account menu' });
  await expect(account).toContainText('member');
  session.user = { ...member, id: 3, username: 'colleague', groups: ['energy'], permissions: ['gic_risk.access'] };
  await page.evaluate(() => window.dispatchEvent(new Event('focus')));
  await expect(account).toContainText('colleague');
  await expect(sidebar(page).getByRole('link', { name: 'GIC risk', exact: true })).toBeVisible();
  session.user = null;
  await page.evaluate(() => window.dispatchEvent(new Event('focus')));
  await expect(banner(page).getByRole('link', { name: 'Sign in', exact: true })).toBeVisible();
  await expect(account).toHaveCount(0);
});

test('another account does not inherit data loaded for the previous one', async ({ page }) => {
  const session: { user: User | null } = { user: member };
  const { count } = await mockApi(page, session);
  await page.goto('/dashboard');
  await expect(page.getByRole('region', { name: 'Spacecraft', exact: true })).toContainText('None yet');
  const before = count('/dashboard/density-advisory');
  session.user = { ...member, id: 3, username: 'colleague' };
  await page.evaluate(() => window.dispatchEvent(new Event('focus')));
  await expect(banner(page).getByRole('button', { name: 'Account menu' })).toContainText('colleague');
  await expect.poll(() => count('/dashboard/density-advisory')).toBe(before + 1);
});

test('a failing dashboard service leaves public pages unaffected', async ({ page }) => {
  await mockApi(page, { user: null });
  await page.route('**/api/v1/dashboard/me', route => route.fulfill({ status: 500, body: 'Internal Server Error' }));
  const checked = page.waitForResponse(response => response.url().endsWith('/dashboard/me'));
  await page.goto('/conditions');
  await checked;
  await expect(page.getByText('No CME arrivals expected')).toBeVisible();
  await expect(banner(page).getByRole('link', { name: 'Sign in', exact: true })).toBeVisible();
  await expect(page.getByText('not responding')).toHaveCount(0);
  await expect(page).toHaveURL('/conditions');
});

test('a clock moved back does not keep an old response current', async ({ page }) => {
  await page.clock.install();
  const { count } = await mockApi(page, { user: null });
  await page.goto('/conditions');
  await expect(page.getByText('No CME arrivals expected')).toBeVisible();
  await sidebar(page).getByRole('link', { name: 'Methodology' }).click();
  await expect(page.getByRole('heading', { level: 1, name: 'Reading charts and data' })).toBeVisible();
  const before = count('/forecasts/solar-wind-events');
  await page.clock.setSystemTime(Date.now() - 3_600_000);
  await sidebar(page).getByRole('link', { name: 'Conditions & forecast', exact: true }).click();
  await expect.poll(async () => { await page.clock.runFor(100); return count('/forecasts/solar-wind-events'); }).toBe(before + 1);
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
