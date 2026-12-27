import { expect, test, type Page } from '@playwright/test';
import { expectAccessible } from './axe';
import { captureScreenshot } from './screenshot';

const visitor = {
  id: 7, username: 'visitor@example.com', active: true, email: 'visitor@example.com', email_verified: true,
  created_at: '2026-12-27T10:00:00Z', groups: ['free'], permissions: [] as string[],
};
type Device = { id: number; endpoint: string; name: string; kinds: string[] };
const phone: Device = { id: 5, endpoint: 'https://push.example/phone', name: 'Chrome on Android', kinds: ['storm', 'wind'] };

/** Answers the account API. `writes` holds every change sent. */
async function mockNotifications(page: Page, { user = visitor, devices = [] as Device[], email = [] as string[], pushKey = 'server-key' as string | null } = {}) {
  const state = { email, devices, writes: [] as { method: string; path: string; body: unknown }[], failure: '' };
  await page.route('**/api/v1/**', route => {
    const request = route.request(), method = request.method();
    const url = new URL(request.url());
    const path = url.pathname.replace('/api/v1/dashboard', '') + url.search;
    const succeed = (data: unknown) => route.fulfill({ json: { success: true, data, error: null } });
    const body = request.postDataJSON();
    if (method !== 'GET') state.writes.push({ method, path, body });
    if (path === '/me' || path === '/login') return succeed(user);
    if (method !== 'GET' && state.failure) {
      const message = state.failure;
      state.failure = '';
      return route.fulfill({ status: 503, json: { success: false, data: null, error: { message } } });
    }
    if (path === '/logout') return succeed({ done: true });
    if (path === '/notifications/test') return succeed({ queued: 1 });
    if (path === '/notifications/unsubscribe?token=secret') return succeed({ kind: 'storm' });
    if (path === '/notifications/email') state.email = body.kinds;
    if (path === '/notifications/device') {
      state.devices = state.devices.filter(device => device.endpoint !== body.endpoint);
      if (body.kinds.length) state.devices.push({ id: 9, endpoint: body.endpoint, name: body.name, kinds: body.kinds });
    }
    if (path === '/notifications/devices/5') state.devices = state.devices.filter(device => device.id !== 5);
    if (path.startsWith('/notifications')) return succeed({ email: state.email, devices: state.devices, push_key: pushKey });
    return route.fulfill({ status: 503, json: { success: false, data: null, error: { message: 'Not mocked' } } });
  });
  return state;
}

/** Replaces the browser's push service: a real subscription needs the network. */
const mockPush = (page: Page, { answer = 'granted', subscribed = false } = {}) => page.addInitScript(({ answer, subscribed }) => {
  const log: string[] = [];
  let count = 0;
  const create = (key: string) => {
    const endpoint = `https://push.example/${key}-${++count}`;
    return {
      endpoint,
      toJSON: () => ({ endpoint, keys: { p256dh: 'browser-key', auth: 'browser-secret' } }),
      unsubscribe: async () => { log.push(`unsubscribe ${endpoint}`); current = null; return true; },
    };
  };
  let current: ReturnType<typeof create> | null = subscribed ? create('old') : null;
  const registration = { pushManager: {
    getSubscription: async () => current,
    subscribe: async ({ applicationServerKey }: { applicationServerKey: string }) => current = create(applicationServerKey),
  } };
  const permission = { value: subscribed ? 'granted' : 'default' };
  Object.assign(window, { pushLog: log, PushManager: class {}, Notification: {
    get permission() { return permission.value; },
    requestPermission: async () => permission.value = answer,
  } });
  Object.defineProperty(navigator, 'serviceWorker', { value: {
    register: async () => registration, ready: Promise.resolve(registration), getRegistration: async () => registration,
  } });
}, { answer, subscribed });
const pushLog = (page: Page) => page.evaluate(() => (window as unknown as { pushLog: string[] }).pushLog);

const section = (page: Page) => page.getByRole('region', { name: 'Notifications', exact: true }).first();
const choice = (page: Page, name: string) => section(page).getByRole('checkbox', { name, exact: true });

test('a user turns on email and push, then tests them', async ({ page }) => {
  await mockPush(page);
  const state = await mockNotifications(page);
  await page.goto('/dashboard/settings');
  const test = section(page).getByRole('button', { name: 'Send a test message' });
  await expect(choice(page, 'Geomagnetic storm: email')).not.toBeChecked();
  await expect(test).toHaveCount(0);

  await choice(page, 'Geomagnetic storm: email').click();
  await expect(choice(page, 'Geomagnetic storm: email')).toBeChecked();
  await choice(page, 'CME arrival: push on this device').click();
  await expect(choice(page, 'CME arrival: push on this device')).toBeChecked();
  await choice(page, 'High-speed solar wind: push on this device').click();
  await expect(choice(page, 'High-speed solar wind: push on this device')).toBeChecked();
  await expect(section(page)).not.toContainText('other devices');
  await test.click();
  await expect(section(page).getByRole('status')).toHaveText('Test message sent. It arrives within a minute.');

  const device = { endpoint: 'https://push.example/server-key-1', p256dh: 'browser-key', auth: 'browser-secret', name: expect.stringMatching(/^Chrome on /) };
  expect(state.writes).toEqual([
    { method: 'PUT', path: '/notifications/email', body: { kinds: ['storm'] } },
    { method: 'PUT', path: '/notifications/device', body: { ...device, kinds: ['cme'] } },
    { method: 'PUT', path: '/notifications/device', body: { ...device, kinds: ['cme', 'wind'] } },
    { method: 'POST', path: '/notifications/test', body: null },
  ]);
  await expectAccessible(page);
});

test('a change that was not saved leaves the choice as it was', async ({ page }) => {
  await mockPush(page);
  const state = await mockNotifications(page);
  await page.goto('/dashboard/settings');
  await expect(choice(page, 'CME arrival: email')).toBeVisible();
  state.failure = 'Try again later';
  await choice(page, 'CME arrival: email').click();
  await expect(section(page).getByRole('alert')).toHaveText('Try again later');
  await expect(choice(page, 'CME arrival: email')).not.toBeChecked();
});

test('a browser the server forgot gets a new subscription', async ({ page }) => {
  await mockPush(page, { subscribed: true });
  const state = await mockNotifications(page);
  await page.goto('/dashboard/settings');
  await choice(page, 'Geomagnetic storm: push on this device').click();
  await expect(choice(page, 'Geomagnetic storm: push on this device')).toBeChecked();
  expect(await pushLog(page)).toEqual(['unsubscribe https://push.example/old-1']);
  expect(state.devices.map(device => device.endpoint)).toEqual(['https://push.example/server-key-2']);
});

test('refused permission blocks push and explains why', async ({ page }) => {
  await mockPush(page, { answer: 'denied' });
  const state = await mockNotifications(page);
  await page.goto('/dashboard/settings');
  await choice(page, 'Geomagnetic storm: push on this device').click();
  await expect(section(page).getByRole('alert')).toHaveText('Allow notifications in the browser to turn on push.');
  await expect(section(page)).toContainText('Push is blocked for this site in the browser settings.');
  await expect(choice(page, 'Geomagnetic storm: push on this device')).toBeDisabled();
  expect(state.writes).toEqual([]);
});

test('an unconfirmed email and a server without a push key offer neither', async ({ page }) => {
  await mockPush(page);
  await mockNotifications(page, { user: { ...visitor, email_verified: false }, pushKey: null });
  await page.goto('/dashboard/settings');
  await expect(section(page)).toContainText('Confirm your email below');
  await expect(section(page)).toContainText('Push messages are unavailable right now.');
  for (const checkbox of await section(page).getByRole('checkbox').all()) await expect(checkbox).toBeDisabled();
});

test('an iPhone browser asks to add the site to the Home Screen', async ({ browser }) => {
  const context = await browser.newContext({ userAgent: 'Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X) Version/18.0 Mobile/15E148 Safari/604.1' });
  const page = await context.newPage();
  await page.addInitScript(() => { delete (window as { PushManager?: unknown }).PushManager; });
  await mockNotifications(page);
  await page.goto('/dashboard/settings');
  await expect(section(page)).toContainText('add this site to the Home Screen');
  await context.close();
});

test('another device can be removed on a phone screen', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 900 });
  await mockPush(page);
  await mockNotifications(page, { devices: [phone] });
  await page.goto('/dashboard/settings');
  await expect(section(page)).toContainText('Geomagnetic storm, High-speed solar wind');
  await expectAccessible(page);
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
  // Every choice is reachable without scrolling the table sideways.
  expect(await section(page).getByRole('table').evaluate(table => table.scrollWidth <= table.parentElement!.clientWidth)).toBe(true);
  await captureScreenshot(page, { path: '/tmp/argus-notifications-mobile.png', fullPage: true });
  await section(page).getByRole('button', { name: 'Remove Chrome on Android' }).click();
  await expect(section(page)).not.toContainText('Chrome on Android');
});

test('signing out turns push off in this browser even when the server cannot be told', async ({ page }) => {
  await mockPush(page, { subscribed: true });
  const state = await mockNotifications(page, { devices: [{ ...phone, endpoint: 'https://push.example/old-1' }] });
  await page.goto('/dashboard/settings');
  await expect(choice(page, 'Geomagnetic storm: push on this device')).toBeChecked();
  await captureScreenshot(page, { path: '/tmp/argus-notifications.png', fullPage: true });
  state.failure = 'Unavailable';
  await page.getByRole('button', { name: 'Account menu' }).click();
  await page.getByRole('button', { name: 'Sign out', exact: true }).click();
  await expect(page).toHaveURL('/dashboard/login');
  expect(await pushLog(page)).toEqual(['unsubscribe https://push.example/old-1']);
  expect(state.writes.map(({ path }) => path)).toEqual(['/notifications/device', '/logout']);
  expect(state.writes[0].body).toMatchObject({ endpoint: 'https://push.example/old-1', kinds: [] });
});

for (const [owner, devices, log] of [
  ['another account', [phone], ['unsubscribe https://push.example/old-1']],
  ['the same account', [{ ...phone, endpoint: 'https://push.example/old-1' }], []],
] as const) {
  test(`signing in to a browser with push of ${owner} ${log.length ? 'turns it off' : 'keeps it'}`, async ({ page }) => {
    await mockPush(page, { subscribed: true });
    await mockNotifications(page, { devices: [...devices] });
    await page.goto('/dashboard/login');
    await page.getByLabel('Email or username').fill('visitor@example.com');
    await page.getByLabel('Password').fill('long-enough-password');
    await page.getByRole('main').getByRole('button', { name: 'Sign in' }).click();
    await expect(page).toHaveURL('/dashboard');
    expect(await pushLog(page)).toEqual(log);
  });
}

test('an emailed link stops one type of email after a click', async ({ page }) => {
  const state = await mockNotifications(page);
  await page.goto('/dashboard/unsubscribe#secret');
  const stop = page.getByRole('button', { name: 'Stop emails about this event type' });
  await expect(stop).toBeVisible();
  // Mail scanners open links, so opening one must change nothing.
  expect(state.writes).toEqual([]);
  state.failure = 'Unavailable';
  await stop.click();
  await expect(page.locator('.dashboard').getByRole('alert')).toHaveText('Unavailable');
  await stop.click();
  await expect(page.locator('.dashboard').getByRole('status')).toHaveText('You will no longer get emails about geomagnetic storms.');
  await expect(stop).toHaveCount(0);
});
