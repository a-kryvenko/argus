import type { Page } from '@playwright/test';
import { products, type ProductConfig } from '../../src/forecast/products';
import type { Forecast, ForecastPoint } from '../../src/forecast/types';

const HOUR = 3_600_000;

/** An hourly release with every variable of a product, including the gaps real releases have. */
export function release(product: ProductConfig, issue: string): Forecast {
  const horizon = product.apiTarget.startsWith('solar-wind') ? 96 : 48;
  const base: Record<string, number> = { v: 420, n: 6.25, t: 90000, bt: 7, bs: 3, kp: 3, ap: 14, dst: -20, f10_7: 155, s10: 95, m10: 100, y10: 110 };
  return { target: product.apiTarget, issue_time: issue, horizon_hours: horizon,
    available_variables: product.variables.map(variable => variable.key),
    predictions: Array.from({ length: horizon }, (_, i) => {
      const variables: ForecastPoint['variables'] = {};
      for (const variable of product.variables) {
        if (variable.key === 'bt' && i >= 24 || variable.key === 'n' && i === 1) continue;
        const amplitude = variable.key === 'v' ? 22 : variable.key === 'dst' ? 8 : 1;
        const median = base[variable.key] + (Math.sin(i / 9) + i / 96) * amplitude;
        variables[variable.key] = {
          continuous: variable.quantile ? { q10: median - amplitude * 1.5, q50: median, q90: median + amplitude * 1.5 } : null,
          binary: variable.thresholds.filter(threshold => !(variable.key === 'v' && threshold.value === 600 && i === 0)).map((threshold, j) => ({
            threshold: threshold.value,
            probability: variable.key === 'v' && threshold.value === 500 && i === 0 ? 0 : Math.max(0, Math.min(1, .4 - j * .15 + Math.sin(i / 13) * .22)),
          })),
        };
      }
      return { valid_time: new Date(Date.parse(issue) + (i + 1) * HOUR).toISOString(), lead_hours: i + 1, variables };
    }),
  };
}

/** Serves every product's release. Paths without a product answer 404. */
export async function mockReleases(page: Page, issue: string, state: { failed?: boolean } = {}) {
  await page.route('**/api/v1/**/forecasts/**', async route => {
    const path = new URL(route.request().url()).pathname;
    const product = products.find(item => path === `/api/v1/forecasts/${item.apiTarget}`);
    if (!product) { await route.fulfill({ status: 404, json: {} }); return; }
    await route.fulfill(state.failed ? { status: 503, json: { success: false, data: null, error: { message: 'Not ready' } } }
      : { json: { success: true, data: release(product, issue), error: null } });
  });
}
