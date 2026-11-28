import { execFileSync } from "node:child_process";
import { readFileSync } from "node:fs";
import path from "node:path";
import { test as base, expect, type Page, type Request, type Response } from "@playwright/test";
import { PYTHON, dataDir, pythonEnv } from "./env";

/** Seeds the `paper` fixture into the backend's data directory; returns the Project id. */
function seedPaper(): string {
  const out = execFileSync(
    PYTHON,
    ["-m", "prismtex.agent.testing", "seed", "paper", "--data-dir", dataDir()],
    { env: { ...process.env, ...pythonEnv() }, encoding: "utf8" },
  );
  return out.trim();
}

/** Each test gets a Project of its own, fresh from the fixture. */
export const test = base.extend<{ projectId: string }>({
  projectId: async ({}, provide) => {
    await provide(seedPaper());
  },
});

export { expect };

/** A Project file as it is on disk now. */
export function readProjectFile(projectId: string, file: string): string {
  return readFileSync(path.join(dataDir(), "projects", projectId, file), "utf8");
}

export const REQUEST = "Tighten two sentences.";
// The outcome line of the scripted Turn. The compile check reads "Compiles with no
// new errors." with TeX installed and "Not compile-checked: ..." without it.
export const PROPOSED = /^Proposed 2 changes in main\.tex\. /;

function isTurnPost(method: string, url: string): boolean {
  return method === "POST" && /\/api\/projects\/[^/]+\/turns$/.test(new URL(url).pathname);
}

export const startsTurn = (r: Request) => isTurnPost(r.method(), r.url());
export const startedTurn = (r: Response) => isTurnPost(r.request().method(), r.url());

/** Opens the Project's IDE with the agent panel, once main.tex is in the editor. */
export async function openProject(page: Page, projectId: string) {
  await page.goto(`/project/${projectId}`);
  const editor = page.getByLabel("Source editor");
  await expect(editor).toHaveValue(/learn from structured data\./);
  const card = page.getByRole("region", { name: "Proposed changes" });
  return {
    editor,
    composer: page.getByLabel("Message to the agent"),
    send: page.getByRole("button", { name: "Send" }),
    stop: page.getByRole("button", { name: "Stop" }),
    status: page.getByTestId("agent-status"),
    tools: page.getByRole("list", { name: "Tool calls" }),
    outcome: page.getByTestId("agent-outcome"),
    reply: page.getByTestId("agent-reply"),
    card,
    hunk: (line: number) => card.getByRole("group", { name: `Change at main.tex line ${line}` }),
  };
}
