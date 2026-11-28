import { defineConfig, devices } from "@playwright/test";
import {
  API_PORT,
  API_URL,
  BACKEND,
  FAKE_SCRIPT,
  PYTHON,
  UI_PORT,
  UI_URL,
  dataDir,
  pythonEnv,
} from "./e2e/env";

// End-to-end tests of the agent panel. The backend runs with the scripted
// fake model (`fake:scripted`, script in backend/tests/fixtures/e2e), over a
// new temporary data directory; each test seeds its own `paper` Project with
// `python -m prismtex.agent.testing seed`. The UI runs `next dev` with /api
// proxied to that backend.
const data = dataDir();

export default defineConfig({
  testDir: "./e2e",
  globalTeardown: "./e2e/global-teardown.ts",
  // One backend and one Turn per Project at a time: run the specs in order.
  workers: 1,
  fullyParallel: false,
  forbidOnly: !!process.env.CI,
  retries: process.env.CI ? 1 : 0,
  timeout: 120_000,
  expect: { timeout: 45_000 },
  reporter: process.env.CI ? [["list"], ["github"]] : [["list"]],
  use: {
    baseURL: UI_URL,
    trace: "retain-on-failure",
  },
  projects: [
    {
      name: "chromium",
      use: { ...devices["Desktop Chrome"], viewport: { width: 1440, height: 900 } },
    },
  ],
  webServer: [
    {
      name: "backend",
      command: `"${PYTHON}" -m prismtex serve --port ${API_PORT}`,
      cwd: BACKEND,
      url: `${API_URL}/api/health`,
      env: {
        ...pythonEnv(),
        PRISMTEX_DATA_DIR: data,
        PRISMTEX_FAKE_SCRIPT: FAKE_SCRIPT,
        PRISMTEX_DEFAULT_MODEL: "fake:scripted",
        PRISMTEX_HOST: "127.0.0.1",
        PRISMTEX_ACCESS_TOKEN: "",
      },
      reuseExistingServer: false,
      timeout: 60_000,
    },
    {
      name: "ui",
      command: `npm run dev -- --port ${UI_PORT}`,
      url: UI_URL,
      env: { PRISMTEX_API_URL: API_URL, NEXT_TELEMETRY_DISABLED: "1" },
      reuseExistingServer: false,
      timeout: 180_000,
    },
  ],
});
