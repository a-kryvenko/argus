import { expect, test } from '@playwright/test';

// Every URL published before the 2026 restructure must permanently point at its new page.
const moved: Array<[string, string]> = [
  ['/live', '/observations'],
  ['/live/opengraph-image', '/observations/opengraph-image'],
  ['/forecast', '/forecasts'],
  ['/forecast/solar-wind-speed', '/forecasts/solar-wind-speed'],
  ['/forecast/solar-events', '/forecasts/solar-events'],
  ['/products/dst', '/forecasts/dst'],
  ['/metrics', '/accuracy'],
  ['/metrics/hmf', '/forecasts/hmf/accuracy'],
  ['/risk/drag', '/impacts/satellite-drag'],
  ['/risk/gic', '/impacts/power-grid'],
  ['/demo/forecast', '/demo/forecasts'],
  ['/demo/forecast/dst?offset=-12', '/demo/forecasts/dst?offset=-12'],
  ['/demo/products/dst', '/demo/forecasts/dst'],
  ['/demo/live', '/demo/forecasts'],
  ['/demo/risk/drag?offset=4', '/demo/impacts/satellite-drag?offset=4'],
  ['/demo/leo', '/demo/impacts/satellite-drag'],
  ['/demo/risk/gic', '/demo/impacts/power-grid'],
];

for (const [from, to] of moved) {
  test(`${from} permanently redirects to ${to}`, async ({ request }) => {
    const response = await request.get(from, { maxRedirects: 0 });
    expect(response.status()).toBe(308);
    expect(response.headers().location).toBe(to);
  });
}

test('a product slug that matches an object property is not a forecast page', async ({ request }) => {
  expect((await request.get('/forecasts/constructor')).status()).toBe(404);
  expect((await request.get('/forecasts/constructor/accuracy')).status()).toBe(404);
});
