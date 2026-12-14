import { expect, test } from '@playwright/test';

test('prospects reach client access from the top bar and can request it by email', async ({ page }) => {
  await page.goto('/access');
  const bar = page.getByRole('banner').first();
  await expect(bar.getByRole('link', { name: 'Sign in', exact: true })).toHaveAttribute('href', '/dashboard');
  await expect(bar.getByRole('link', { name: 'Get access', exact: true })).toHaveAttribute('href', '/access');
  await expect(page.getByRole('heading', { level: 1, name: 'Client access' })).toBeVisible();
  const request = page.getByRole('link', { name: 'Request access', exact: true });
  await expect(request).toHaveAttribute('href', /^mailto:[^?]+@[^?]+\?subject=Argus%20client%20access$/);
  await expect(page.getByRole('heading', { level: 3 })).toHaveText(['Spacecraft drag', 'Power-grid GIC', 'Team accounts']);
  await expect(page.getByRole('link', { name: 'See the reference example' })).toHaveCount(2);
  await expect(page.getByRole('navigation', { name: 'Breadcrumb' })).toContainText('Client access');
});

test('the login page sends people without an account to client access', async ({ page }) => {
  await page.goto('/dashboard/login');
  await expect(page.getByRole('link', { name: 'Request client access' })).toHaveAttribute('href', '/access');
});
