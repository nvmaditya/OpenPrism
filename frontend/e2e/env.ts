// Where the end-to-end run finds the backend, and the servers it starts.
// Shared by playwright.config.ts and the test fixtures.

import { existsSync, mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";

export const REPO = path.resolve(__dirname, "..", "..");
export const BACKEND = path.join(REPO, "backend");
export const FAKE_SCRIPT = path.join(BACKEND, "tests", "fixtures", "e2e", "agent-script.json");

// Ports apart from the development defaults (8000, 3000), so a running dev
// server is never mistaken for the test servers.
export const API_PORT = 8790;
export const UI_PORT = 3790;
export const API_URL = `http://127.0.0.1:${API_PORT}`;
export const UI_URL = `http://127.0.0.1:${UI_PORT}`;

/** PRISMTEX_E2E_PYTHON, else the repository's .venv, else python on PATH. */
function findPython(): string {
  const venv = [
    path.join(REPO, ".venv", "Scripts", "python.exe"),
    path.join(REPO, ".venv", "bin", "python"),
  ];
  const onPath = process.platform === "win32" ? "python" : "python3";
  return venv.find((candidate) => existsSync(candidate)) ?? onPath;
}

export const PYTHON = process.env.PRISMTEX_E2E_PYTHON || findPython();

/**
 * The backend's data directory: one new temporary folder per run. The runner
 * creates it when it loads the config, and its workers inherit the variable.
 */
export function dataDir(): string {
  if (!process.env.PRISMTEX_E2E_DATA_DIR) {
    process.env.PRISMTEX_E2E_DATA_DIR = mkdtempSync(path.join(tmpdir(), "prismtex-e2e-"));
  }
  return process.env.PRISMTEX_E2E_DATA_DIR;
}

/** The environment for Python: this checkout's backend sources come first on the path. */
export function pythonEnv(): Record<string, string> {
  const env: Record<string, string> = {};
  for (const [key, value] of Object.entries(process.env)) {
    if (value !== undefined) env[key] = value;
  }
  const sources = path.join(BACKEND, "src");
  env.PYTHONPATH = env.PYTHONPATH ? `${sources}${path.delimiter}${env.PYTHONPATH}` : sources;
  env.PYTHONUTF8 = "1";
  return env;
}
