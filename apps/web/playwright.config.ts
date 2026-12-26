import { defineConfig } from "@playwright/test";
import { fileURLToPath } from 'node:url';

const demoDirectory = fileURLToPath(new URL('./tests/fixtures/demo', import.meta.url));

export default defineConfig({
  testDir: "./tests/dashboard",
  fullyParallel: true,
  // The CI machine has 4 processors and draws the aurora globe without a graphics card.
  workers: process.env.CI ? 4 : 8,
  timeout: 30000,
  expect: { timeout: 10000 },
  use: {
    baseURL: "http://localhost:3100",
    viewport: { width: 1440, height: 1000 },
    // page.route does not see requests handled by a service worker; pwa.spec.ts opts in.
    serviceWorkers: "block",
    launchOptions: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE
      ? { executablePath: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE }
      : {},
    screenshot: "only-on-failure",
  },
  webServer: {
    command: [
      "pnpm run build",
      "cp -R public .next/playwright/standalone/public",
      "cp -R .next/playwright/static .next/playwright/standalone/.next/playwright/static",
      "node tests/support/start-standalone.mjs .next/playwright/standalone/server.js",
    ].join(' && '),
    url: "http://localhost:3100",
    reuseExistingServer: false,
    env: { NEXT_DIST_DIR: ".next/playwright", DEMO_PATH: demoDirectory, PORT: '3100', HOSTNAME: '127.0.0.1' },
    timeout: 120000,
  },
});
