import { PROPOSED, REQUEST, expect, openProject, startedTurn, startsTurn, test } from "./fixtures";

// A page reload (or a second tab) during a Turn must follow that Turn to its
// end, never start another one that the server refuses as busy.
test("reloading mid-turn reattaches to the active turn and shows its outcome line", async ({
  page,
  projectId,
}) => {
  const ui = await openProject(page, projectId);
  const started = page.waitForResponse(startedTurn);
  await ui.composer.fill(REQUEST);
  await ui.send.click();
  const turnId = (await (await started).json()).turn_id as string;
  await expect(ui.status).toContainText("Working");

  const posted: string[] = [];
  page.on("request", (request) => {
    if (startsTurn(request)) posted.push(request.url());
  });
  const agentState = page.waitForResponse(
    (r) => new URL(r.url()).pathname === `/api/projects/${projectId}/agent`,
  );
  const attached = page.waitForRequest(
    (r) => new URL(r.url()).pathname === `/api/projects/${projectId}/turns/${turnId}/events`,
  );
  await page.reload();

  // The reloaded page found the Turn still running and replayed it from the start.
  const state = await (await agentState).json();
  expect(state.active_turn?.turn_id).toBe(turnId);
  expect(new URL((await attached).url()).searchParams.get("after")).toBe("0");

  await expect(ui.tools).toContainText("Replaced text in main.tex L14");
  await expect(ui.outcome).toHaveText(PROPOSED);
  await expect(ui.reply).toContainText("Tightened two sentences.");
  await expect(ui.hunk(8)).toBeVisible();
  expect(posted).toEqual([]);
});
