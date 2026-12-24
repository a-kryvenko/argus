import type { Page } from '@playwright/test';

export const sdoChannels = ['094', '131', '171', '193', '211', '304', '335', '1600', '1700'];

const sun = { contentType: 'image/svg+xml',
  body: '<svg xmlns="http://www.w3.org/2000/svg" width="256" height="256"><rect width="256" height="256" fill="black"/><circle cx="128" cy="128" r="103" fill="#d87714"/></svg>' };

export async function mockSDO(page: Page) {
  await page.route('https://sdo.gsfc.nasa.gov/assets/img/latest/*.jpg*',route => route.fulfill(sun));
}
