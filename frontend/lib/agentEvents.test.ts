import { readFileSync } from "node:fs";
import { expect, test } from "vitest";
import { EVENT_TYPES, initialPanel, reduce, startPanel, type AgentEvent } from "./agentEvents";

const base = { v: 1 as const, turn_id: "t_1", at: "2026-11-25T00:00:00Z" };
const PROPOSAL = {
  id: "t_1",
  thread_id: "th_1",
  turn_ids: ["t_1"],
  supersedes: null,
  model: "fake:scripted",
  profile: "guided" as const,
  created_at: "2026-11-25T00:00:01Z",
  files: [
    {
      path: "main.tex",
      op: "modify" as const,
      base_version: "0123456789abcdef".repeat(4),
      base_source: "disk" as const,
      added: 1,
      removed: 1,
      hunks: [
        {
          id: "h0123456789ab",
          old_start: 9,
          old_lines: ["In this paper ..."],
          new_lines: ["We propose a simpler method."],
          origin: "model" as const,
        },
      ],
    },
  ],
  notes: [],
  verification: {
    verdict: "clean" as const,
    reason: null,
    rounds: 0,
    baseline_errors: 0,
    errors: 0,
    new: [],
    fixed: [],
    new_warnings: 0,
    host_fixes: [],
    pdf: true,
  },
  undecided: ["h0123456789ab"],
  auto_accept_eligible: false,
  truncated: false,
};
const USAGE = {
  steps: 1,
  input_tokens: 900,
  output_tokens: 40,
  cache_read_tokens: 0,
  cache_write_tokens: 0,
  cost_usd: 0,
  estimated: false,
};
const events: AgentEvent[] = [
  {
    ...base,
    seq: 1,
    type: "turn_started",
    thread_id: "th_1",
    profile: "guided",
    model: "fake:scripted",
    intent: "edit",
    limits: { max_steps: 8, max_wall_s: 180, max_cost_usd: null },
  },
  { ...base, seq: 2, type: "status", state: "locating" },
  {
    ...base,
    seq: 3,
    type: "region",
    index: 0,
    path: "main.tex",
    start_line: 9,
    end_line: 9,
    kind: "selection",
    label: "Introduction, paragraph 2",
  },
  { ...base, seq: 4, type: "rewrite_delta", index: 0, delta: "We propose " },
  { ...base, seq: 5, type: "rewrite_delta", index: 0, delta: "a simpler method." },
  { ...base, seq: 6, type: "proposal", proposal: PROPOSAL },
  {
    ...base,
    seq: 7,
    type: "done",
    status: "completed",
    outcome: "proposed",
    verdict: "clean",
    summary: "Proposed 1 change in main.tex. Compiles with no new errors.",
    reply: "Shortened the sentence.",
    proposal_id: "t_1",
    usage: USAGE,
  },
];

test("folds a guided Turn into one proposal card and a summary line", () => {
  const s = events.reduce(reduce, initialPanel);
  expect(s.status).toBe("done");
  expect(s.proposal?.id).toBe("t_1");
  expect(s.regions).toEqual([
    {
      index: 0,
      path: "main.tex",
      startLine: 9,
      endLine: 9,
      label: "Introduction, paragraph 2",
      preview: "We propose a simpler method.",
    },
  ]);
  expect(s.summary).toBe("Proposed 1 change in main.tex. Compiles with no new errors.");
  expect(events.concat(events).reduce(reduce, initialPanel)).toEqual(s); // replayed seqs are ignored
});

test("tool_call and tool_result pair into one card in call order", () => {
  const agentic: AgentEvent[] = [
    { ...events[0], profile: "agentic" } as AgentEvent,
    { ...base, seq: 2, type: "status", state: "working", detail: "Thinking…" },
    { ...base, seq: 3, type: "message_started", message_id: "m1", step: 1 },
    { ...base, seq: 4, type: "token", message_id: "m1", delta: "Looking at " },
    { ...base, seq: 5, type: "token", message_id: "m1", delta: "the file." },
    { ...base, seq: 6, type: "message_completed", message_id: "m1", text: "Looking at the file.", stop: "tool_use" },
    {
      ...base,
      seq: 7,
      type: "tool_call",
      call_id: "call_1",
      message_id: "m1",
      name: "view",
      args: { path: "main.tex" },
      recovered: false,
    },
    {
      ...base,
      seq: 8,
      type: "tool_call",
      call_id: "call_2",
      message_id: "m1",
      name: "str_replace",
      args: { path: "main.tex", old_str: "We summarized", new_str: "We summarize" },
      recovered: false,
    },
    { ...base, seq: 9, type: "tool_result", call_id: "call_1", ok: true, summary: "main.tex lines 1-17", changed: [] },
    {
      ...base,
      seq: 10,
      type: "tool_result",
      call_id: "call_2",
      ok: false,
      summary: "str_replace failed: old_str was not found in main.tex (17 lines).",
      error_code: "not_found",
      changed: [],
    },
  ];
  const s = agentic.reduce(reduce, initialPanel);
  expect(s.tools).toEqual([
    {
      callId: "call_1",
      name: "view",
      args: { path: "main.tex" },
      state: "ok",
      summary: "main.tex lines 1-17",
      errorCode: null,
      changed: [],
    },
    {
      callId: "call_2",
      name: "str_replace",
      args: { path: "main.tex", old_str: "We summarized", new_str: "We summarize" },
      state: "failed",
      summary: "str_replace failed: old_str was not found in main.tex (17 lines).",
      errorCode: "not_found",
      changed: [],
    },
  ]);
  expect(s.messages).toEqual([{ id: "m1", text: "Looking at the file." }]);
  expect(s.status).toBe("running");
  expect(s.state).toBe("working");
  expect(s.detail).toBe("Thinking…");

  // A result before its call is out of order (agent design §9.4) and opens no card.
  const orphan = reduce(initialPanel, {
    ...base,
    seq: 1,
    type: "tool_result",
    call_id: "call_9",
    ok: true,
    summary: "",
    changed: [],
  });
  expect(orphan.tools).toEqual([]);
});

type SchemaDef = {
  properties: Record<string, { const?: string }>;
  required: string[];
};
type Schema = { oneOf: { $ref: string }[]; $defs: Record<string, SchemaDef> };

function loadSchema(): Schema {
  const url = new URL("../../backend/tests/agent/snapshots/events.schema.json", import.meta.url);
  return JSON.parse(readFileSync(url, "utf8")) as Schema;
}

// One event of every v1 type, typed as AgentEvent so the hand-written union is checked too.
const SAMPLES: AgentEvent[] = [
  events[0],
  { ...base, seq: 2, type: "status", state: "working", detail: "Thinking…" },
  events[2],
  { ...base, seq: 4, type: "message_started", message_id: "m1", step: 1 },
  { ...base, seq: 5, type: "token", message_id: "m1", delta: "I propose " },
  { ...base, seq: 6, type: "message_completed", message_id: "m1", text: "I propose ", stop: "end" },
  { ...base, seq: 7, type: "rewrite_delta", index: 0, delta: "We" },
  { ...base, seq: 8, type: "tool_call", call_id: "c1", message_id: "m1", name: "view", args: {}, recovered: false },
  { ...base, seq: 9, type: "tool_result", call_id: "c1", ok: true, summary: "ok", changed: [] },
  { ...base, seq: 10, type: "compile", stage: "baseline", round: 0, state: "started" },
  {
    ...base,
    seq: 11,
    type: "diagnostics",
    round: 0,
    new: [{ file: "main.tex", line: 3, severity: "error", kind: "undefined_control_sequence", message: "Undefined control sequence.", excerpt: null }],
    fixed: [],
    persisting_errors: 0,
    host_fixes: [],
  },
  { ...base, seq: 12, type: "proposal", proposal: PROPOSAL },
  {
    ...base,
    seq: 13,
    type: "resolved",
    proposal_id: "t_1",
    applied: ["h0123456789ab"],
    stale: [],
    files: [{ path: "main.tex", version: "f".repeat(64) }],
    checkpoint_id: "c0ffee",
    by: "auto",
  },
  {
    ...base,
    seq: 14,
    type: "usage",
    step: 1,
    step_usage: { input_tokens: 900, output_tokens: 40, cache_read_tokens: 0, cache_write_tokens: 0, served_model: "scripted" },
    totals: USAGE,
    remaining: { steps: 7, tokens: 15000, cost_usd: null, wall_s: 170 },
  },
  { ...base, seq: 15, type: "notice", code: "budget_near", message: "80% of the step limit is used." },
  { ...base, seq: 16, type: "error", code: "internal", message: "Something went wrong.", retryable: false, fatal: false },
  { ...events[6], seq: 17 } as AgentEvent,
];

test("knows every type in the backend event schema snapshot and ignores unknown ones", () => {
  const schema = loadSchema();
  const defs = schema.oneOf.map((ref) => schema.$defs[ref.$ref.replace("#/$defs/", "")]);
  const schemaTypes = defs.map((def) => def.properties.type.const);
  expect([...EVENT_TYPES].sort()).toEqual([...schemaTypes].sort());
  expect(SAMPLES.map((e) => e.type).sort()).toEqual([...schemaTypes].sort());

  // Each sample carries exactly the fields the schema allows, and every required one.
  for (const sample of SAMPLES) {
    const def = defs.find((d) => d.properties.type.const === sample.type)!;
    const keys = Object.keys(sample);
    for (const required of def.required) expect(keys, `${sample.type}.${required}`).toContain(required);
    for (const key of keys) expect(Object.keys(def.properties), `${sample.type}.${key}`).toContain(key);
  }

  // Every known type is folded in: each one moves lastSeq on.
  let state = initialPanel;
  for (const sample of SAMPLES) {
    state = reduce(state, sample);
    expect(state.lastSeq).toBe(sample.seq);
  }

  // An unknown type, as a newer server may send, leaves the state untouched.
  const unknown = { ...base, seq: 18, type: "brand_new_type", whatever: 1 } as unknown as AgentEvent;
  expect(reduce(state, unknown)).toBe(state);
});

test("ignores events of another Turn and starts a new Turn with the open Proposal kept", () => {
  const s = events.reduce(reduce, initialPanel);
  const other = { ...events[1], turn_id: "t_2", seq: 8 } as AgentEvent;
  expect(reduce(s, other)).toBe(s);

  const next = startPanel(s, "t_2");
  expect(next.turnId).toBe("t_2");
  expect(next.status).toBe("running");
  expect(next.lastSeq).toBe(0);
  expect(next.summary).toBeNull();
  expect(next.proposal?.id).toBe("t_1");
});

test("an auto-accept resolved event closes a fully applied Proposal", () => {
  const upToProposal = events.slice(0, 6).reduce(reduce, initialPanel);
  const resolved = reduce(upToProposal, SAMPLES[12]);
  expect(resolved.proposal).toBeNull();
  expect(resolved.autoApplied).toEqual({
    proposalId: "t_1",
    files: [{ path: "main.tex", version: "f".repeat(64) }],
  });
});
