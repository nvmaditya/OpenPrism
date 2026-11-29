import {
  PROPOSED,
  REQUEST,
  expect,
  openProject,
  readProjectFile,
  startedTurn,
  test,
} from "./fixtures";

test("a fake:scripted turn streams, shows the proposal card, and accepting one hunk and rejecting the other updates main.tex on disk", async ({
  page,
  projectId,
}) => {
  const ui = await openProject(page, projectId);
  await ui.composer.fill(REQUEST);
  await ui.send.click();

  // Streaming: the status line, then a tool card per scripted edit.
  await expect(ui.status).toContainText("Working");
  await expect(ui.tools).toContainText("Replaced text in main.tex L8");
  await expect(ui.tools).toContainText("Replaced text in main.tex L14");
  await expect(ui.outcome).toHaveText(PROPOSED);
  await expect(ui.reply).toContainText("Tightened two sentences.");
  await expect(ui.status).toHaveCount(0);

  // Nothing is written until a Hunk is accepted.
  expect(readProjectFile(projectId, "main.tex")).toContain("learn from structured data.");
  await expect(ui.hunk(8)).toContainText("Graph neural networks learn from graph-structured data.");
  await expect(ui.hunk(14)).toContainText("We summarize the method");

  await ui.hunk(8).getByRole("button", { name: "Accept" }).click();
  await expect(ui.hunk(8)).toHaveCount(0);
  await expect(ui.hunk(14)).toBeVisible();
  // The clean editor buffer shows the accepted text.
  await expect(ui.editor).toHaveValue(/learn from graph-structured data\./);

  await ui.hunk(14).getByRole("button", { name: "Reject" }).click();
  await expect(ui.card).toHaveCount(0);

  const onDisk = readProjectFile(projectId, "main.tex");
  expect(onDisk).toContain("Graph neural networks learn from graph-structured data.");
  expect(onDisk).toContain("We summarized the method");
  expect(onDisk).not.toContain("We summarize the method");
});

test("accepting with unsaved edits saves them first, then resolves on top of them", async ({
  page,
  projectId,
}) => {
  const ui = await openProject(page, projectId);
  await ui.composer.fill(REQUEST);
  await ui.send.click();
  await expect(ui.outcome).toHaveText(PROPOSED);

  // An unsaved edit to another line of the file the Proposal changes.
  const text = await ui.editor.inputValue();
  await ui.editor.fill(text.replace("for Molecules}", "for Small Molecules}"));
  await expect(page.getByText("Unsaved")).toBeVisible();

  const saved = page.waitForRequest(
    (r) => r.method() === "PUT" && new URL(r.url()).pathname.endsWith("/files/main.tex"),
  );
  const resolved = page.waitForRequest((r) => new URL(r.url()).pathname.endsWith("/resolve"));
  await ui.hunk(8).getByRole("button", { name: "Accept" }).click();

  // resolve carries the version the save returned, so it ran after the save.
  const savedVersion = (await (await (await saved).response())!.json()).version as string;
  expect((await resolved).postDataJSON()).toEqual({
    accept: [expect.stringMatching(/^h/)],
    reject: [],
    base_versions: { "main.tex": savedVersion },
  });
  await expect(ui.hunk(8)).toHaveCount(0);

  const onDisk = readProjectFile(projectId, "main.tex");
  expect(onDisk).toContain("\\title{Graph Networks for Small Molecules}");
  expect(onDisk).toContain("learn from graph-structured data.");
  await expect(ui.editor).toHaveValue(/for Small Molecules\}[\s\S]*graph-structured data\./);
  await expect(page.getByText("Unsaved")).toHaveCount(0);
});

test('Stop ends the turn with "Stopped." and the next message starts a new turn', async ({
  page,
  projectId,
}) => {
  const ui = await openProject(page, projectId);
  const first = page.waitForResponse(startedTurn);
  await ui.composer.fill(REQUEST);
  await ui.send.click();
  const firstTurn = (await (await first).json()).turn_id as string;

  await expect(ui.status).toContainText("Working");
  await ui.stop.click();
  await expect(ui.outcome).toHaveText(/^Stopped\./);
  await expect(ui.card).toHaveCount(0);
  expect(readProjectFile(projectId, "main.tex")).toContain("learn from structured data.");

  // The slot is free again: the next message is a new Turn, not a 409.
  const second = page.waitForResponse(startedTurn);
  await ui.composer.fill(REQUEST);
  await ui.send.click();
  const response = await second;
  expect(response.status()).toBe(202);
  expect((await response.json()).turn_id).not.toBe(firstTurn);
  await expect(ui.outcome).toHaveText(PROPOSED);
  await expect(ui.card).toBeVisible();
});
