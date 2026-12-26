import { expect, test, type Page } from '@playwright/test';
import { expectAccessible } from './axe';
import { captureScreenshot } from './screenshot';

const visitor = {
  id: 7, username: 'visitor@example.com', active: true, email: 'visitor@example.com', email_verified: false,
  created_at: '2026-12-27T10:00:00Z', groups: ['free'], permissions: [] as string[],
};
type Failure = { status: number; message: string };

/** Answers the account API. `failures` holds the next error for a path, `writes` every change sent. */
async function mockAccount(page: Page, initial: typeof visitor | null) {
  const state = { user: initial, failures: {} as Record<string, Failure>, writes: [] as { path: string; body: unknown }[] };
  await page.route('**/api/v1/**', route => {
    const request = route.request();
    const path = new URL(request.url()).pathname.replace('/api/v1', '');
    const succeed = (data: unknown) => route.fulfill({ json: { success: true, data, error: null } });
    const fail = ({ status, message }: Failure) => route.fulfill({ status, json: { success: false, data: null, error: { message } } });
    if (request.method() !== 'GET') state.writes.push({ path, body: request.postDataJSON() });
    const failure = state.failures[path];
    if (failure) { delete state.failures[path]; return fail(failure); }
    if (path === '/dashboard/registration') return succeed({ site_key: 'site-key' });
    if (path === '/dashboard/register') state.user = visitor;
    if (path === '/dashboard/me/sign-out-everywhere' || path === '/dashboard/me/delete') {
      state.user = null;
      return succeed({ done: true });
    }
    if (path === '/dashboard/me' || path === '/dashboard/register') {
      if (!state.user) return fail({ status: 401, message: 'Please sign in' });
      if (request.method() === 'PATCH') {
        const { email } = request.postDataJSON();
        if (email) state.user = { ...state.user, email, username: email };
      }
      return succeed(state.user);
    }
    return fail({ status: 503, message: 'Not mocked' });
  });
  return state;
}

/** Replaces Cloudflare's script with one that passes each check after a click. */
const mockTurnstile = (page: Page) => page.route('https://challenges.cloudflare.com/**', route => route.fulfill({
  contentType: 'text/javascript',
  body: `let count = 0;
    window.turnstile = {
      render(box, options) {
        const button = document.createElement('button');
        button.type = 'button';
        button.textContent = 'I am human';
        button.onclick = () => options.callback(options.sitekey + '-token-' + ++count);
        box.append(button);
        return button;
      },
      remove(button) { button.remove(); },
    };`,
}));

const create = (page: Page) => page.getByRole('button', { name: 'Create account' });
const section = (page: Page, name: string) => page.getByRole('region', { name, exact: true });

test('a visitor registers after the security check and lands in the dashboard', async ({ page }) => {
  await mockTurnstile(page);
  const state = await mockAccount(page, null);
  await page.goto('/dashboard/register');
  const email = page.getByLabel('Email');
  await email.fill('visitor@example');
  expect(await email.evaluate((input: HTMLInputElement) => input.validity.patternMismatch)).toBe(true);
  await email.fill('visitor@example.com');
  expect(await email.evaluate((input: HTMLInputElement) => input.validity.valid)).toBe(true);
  await page.getByLabel('Password').fill('long-enough-password');
  await expect(create(page)).toBeDisabled();
  await page.getByRole('button', { name: 'I am human' }).click();
  await expectAccessible(page);
  await captureScreenshot(page, { path: '/tmp/argus-register.png' });

  // A token works once: after a rejected attempt the check starts again and the entered data stays.
  state.failures['/dashboard/register'] = { status: 409, message: 'An account with this email already exists' };
  await create(page).click();
  await expect(page.locator('.dashboard').getByRole('alert')).toHaveText('An account with this email already exists');
  await expect(create(page)).toBeDisabled();
  await page.getByRole('button', { name: 'I am human' }).click();
  await create(page).click();
  await expect(page.getByRole('heading', { level: 1, name: 'Dashboard' })).toBeVisible();
  const body = (token: string) => ({ email: 'visitor@example.com', password: 'long-enough-password', turnstile_token: token });
  expect(state.writes).toEqual([
    { path: '/dashboard/register', body: body('site-key-token-1') },
    { path: '/dashboard/register', body: body('site-key-token-2') },
  ]);
});

test('registration explains a closed service and a blocked security check', async ({ page }) => {
  const state = await mockAccount(page, null);
  state.failures['/dashboard/registration'] = { status: 503, message: 'Closed' };
  await page.goto('/dashboard/register');
  const alert = page.locator('.dashboard').getByRole('alert');
  await expect(alert).toHaveText('Registration is temporarily unavailable. Try again later.');
  await expect(page.getByLabel('Email')).toHaveCount(0);

  await page.route('https://challenges.cloudflare.com/**', route => route.abort());
  await page.reload();
  await expect(alert).toHaveText('The security check did not load. Turn off content blocking for this page and reload it.');
  await expect(create(page)).toBeDisabled();
});

test('settings change the email and the password with the current password', async ({ page }) => {
  const state = await mockAccount(page, visitor);
  await page.goto('/dashboard/settings');
  await expect(page.getByRole('heading', { level: 1, name: 'Settings' })).toBeVisible();
  await expectAccessible(page);
  await captureScreenshot(page, { path: '/tmp/argus-settings.png', fullPage: true });

  const email = section(page, 'Email');
  await expect(email).toContainText('visitor@example.com · not confirmed yet');
  state.failures['/dashboard/me'] = { status: 403, message: 'Current password is incorrect' };
  await email.getByLabel('New email').fill('new@example.com');
  await email.getByLabel('Current password').fill('wrong');
  await email.getByRole('button', { name: 'Save email' }).click();
  await expect(email.getByRole('alert')).toHaveText('Current password is incorrect');
  await email.getByLabel('Current password').fill('long-enough-password');
  await email.getByRole('button', { name: 'Save email' }).click();
  await expect(email.getByRole('status')).toHaveText('Email saved.');
  await expect(email).toContainText('new@example.com · not confirmed yet');
  await expect(page.getByRole('button', { name: 'Account menu' })).toContainText('new@example.com');

  const password = section(page, 'Password');
  await password.getByLabel('Current password').fill('long-enough-password');
  await password.getByLabel('New password').fill('another-long-password');
  await password.getByRole('button', { name: 'Change password' }).click();
  await expect(password.getByRole('status')).toHaveText('Password changed.');
  await expect(password.getByLabel('Current password')).toHaveValue('');
  expect(state.writes.at(-1)).toEqual({ path: '/dashboard/me', body: { current_password: 'long-enough-password', password: 'another-long-password' } });
});

test('signing out everywhere returns to sign-in', async ({ page }) => {
  const state = await mockAccount(page, visitor);
  await page.goto('/dashboard/settings');
  await page.getByRole('button', { name: 'Sign out on all devices' }).click();
  await expect(page).toHaveURL('/dashboard/login');
  expect(state.writes.map(write => write.path)).toEqual(['/dashboard/me/sign-out-everywhere']);
});

test('a free account can be deleted; an account with assigned access asks to contact us', async ({ page }) => {
  const state = await mockAccount(page, { ...visitor, permissions: ['drag_risk.access'] });
  await page.goto('/dashboard/settings');
  const deletion = section(page, 'Delete account');
  await expect(deletion.getByRole('link')).toHaveAttribute('href', /^mailto:/);
  await expect(deletion.getByRole('button')).toHaveCount(0);

  state.user = visitor;
  await page.reload();
  await deletion.getByLabel('Current password').fill('long-enough-password');
  await deletion.getByRole('button', { name: 'Delete account' }).click();
  await expect(page).toHaveURL('/');
  await expect(page.getByRole('banner').first().getByRole('link', { name: 'Sign in', exact: true })).toBeVisible();
  expect(state.writes).toEqual([{ path: '/dashboard/me/delete', body: { current_password: 'long-enough-password' } }]);
});

test('registration and settings fit a phone', async ({ page }) => {
  await page.setViewportSize({ width: 360, height: 800 });
  await mockTurnstile(page);
  await mockAccount(page, { ...visitor, username: `${'long-address-'.repeat(8)}@example.com` });
  for (const path of ['/dashboard/register', '/dashboard/settings']) {
    await page.goto(path);
    await expect(page.getByLabel('Email').or(page.getByLabel('New email')).first()).toBeVisible();
    expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), path).toBe(true);
  }
});
