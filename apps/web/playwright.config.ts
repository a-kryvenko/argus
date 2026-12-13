import { defineConfig } from "@playwright/test";
import { execFileSync } from 'node:child_process';
import { mkdtempSync, unlinkSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { demoFixture } from './tests/fixtures/demo';

const demoDirectory = mkdtempSync(path.join(tmpdir(), 'argus-demo-test-'));
const demoBundle = path.join(demoDirectory, 'current.json');
const demoHourly = path.join(demoDirectory, 'hourly');
const demoExporter = fileURLToPath(new URL('../../scripts/deployment/demo_archive.py', import.meta.url));
const fixture = demoFixture();
writeFileSync(demoBundle, JSON.stringify({ ...fixture, version: 'pruned-version', replay_offsets: [-47, 0] }));
execFileSync('python3', [demoExporter, demoBundle, demoHourly]);
unlinkSync(path.join(demoHourly, 'pruned-version/dst/-47.json'));
writeFileSync(demoBundle, JSON.stringify({ ...fixture, version: 'previous-version' }));
execFileSync('python3', [demoExporter, demoBundle, demoHourly]);
writeFileSync(demoBundle, JSON.stringify({ ...fixture, replay_offsets: [-96, 71] }));
execFileSync('python3', [demoExporter, demoBundle, demoHourly]);
unlinkSync(demoBundle);

export default defineConfig({
  testDir: "./tests/dashboard",
  fullyParallel: true,
  workers: 8,
  timeout: 30000,
  expect: { timeout: 10000 },
  use: {
    baseURL: "http://localhost:3100",
    viewport: { width: 1440, height: 1000 },
    launchOptions: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE
      ? { executablePath: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE }
      : {},
    screenshot: "only-on-failure",
  },
  webServer: {
    command: [
      "pnpm run build",
      "cp -R public .next/playwright/standalone/apps/web/public",
      "cp -R .next/playwright/static .next/playwright/standalone/apps/web/.next/playwright/static",
      "node tests/support/start-standalone.mjs .next/playwright/standalone/apps/web/server.js",
    ].join(' && '),
    url: "http://localhost:3100",
    reuseExistingServer: false,
    env: { NEXT_DIST_DIR: ".next/playwright", DEMO_HOURLY_PATH: demoHourly, PORT: '3100', HOSTNAME: '127.0.0.1' },
    timeout: 120000,
  },
});
