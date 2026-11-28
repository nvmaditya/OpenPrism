import { afterEach, expect, test, vi } from "vitest";
import {
  AgentApiError,
  acceptHunks,
  editorBody,
  followTurn,
  getAgentHealth,
  startTurn,
  toSelection,
  type ResolveBody,
  type ResolveResult,
} from "./agentApi";
import type { AgentEvent, ProposalView } from "./agentEvents";

afterEach(() => {
  vi.unstubAllGlobals();
});

type Call = { url: string; method: string; body: unknown };

/** Stubs fetch with `answer`, recording every request. */
function stubFetch(answer: (call: Call) => Response): Call[] {
  const calls: Call[] = [];
  vi.stubGlobal(
    "fetch",
    vi.fn(async (url: string, init: RequestInit = {}) => {
      const call = {
        url,
        method: init.method ?? "GET",
        body: typeof init.body === "string" ? JSON.parse(init.body) : undefined,
      };
      calls.push(call);
      return answer(call);
    }),
  );
  return calls;
}

function json(status: number, body: unknown): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

const VERSION = "a".repeat(64);

function hunk(id: string, oldStart: number) {
  return { id, old_start: oldStart, old_lines: ["old"], new_lines: ["new"], origin: "model" as const };
}

const PROPOSAL: ProposalView = {
  id: "t_1",
  thread_id: "th_1",
  turn_ids: ["t_1"],
  supersedes: null,
  model: "fake:scripted",
  profile: "agentic",
  created_at: "2026-11-25T00:00:01Z",
  files: [
    {
      path: "main.tex",
      op: "modify",
      base_version: VERSION,
      base_source: "disk",
      added: 2,
      removed: 2,
      hunks: [hunk("h_main_1", 8), hunk("h_main_2", 14)],
    },
    {
      path: "sections/method.tex",
      op: "modify",
      base_version: VERSION,
      base_source: "disk",
      added: 1,
      removed: 1,
      hunks: [hunk("h_method", 3)],
    },
    {
      path: "refs.bib",
      op: "modify",
      base_version: VERSION,
      base_source: "disk",
      added: 1,
      removed: 1,
      hunks: [hunk("h_refs", 1)],
    },
  ],
  notes: [],
  verification: {
    verdict: "clean",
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
  undecided: ["h_main_1", "h_main_2", "h_method", "h_refs"],
  auto_accept_eligible: false,
  truncated: false,
};

const RESULT: ResolveResult = {
  proposal_id: "t_1",
  applied: ["h_main_1"],
  rejected: ["h_method"],
  undecided: ["h_main_2", "h_refs"],
  stale: [],
  files: [{ path: "main.tex", version: "c".repeat(64), text: "..." }],
  checkpoint_id: null,
  closed: false,
};

test("acceptHunks saves dirty buffers of affected files first, then resolves with base_versions", async () => {
  const order: string[] = [];
  const dirty = new Set(["main.tex", "sections/method.tex", "notes.tex"]);
  let sent: ResolveBody | null = null;
  const result = await acceptHunks(
    {
      dirty: (path) => dirty.has(path),
      save: async (path) => {
        order.push(`save ${path}`);
        return "b".repeat(64);
      },
      resolve: async (body) => {
        order.push("resolve");
        sent = body;
        return RESULT;
      },
    },
    PROPOSAL,
    { accept: ["h_main_1"], reject: ["h_method"] },
  );
  // method.tex is dirty but only rejected, notes.tex is dirty but not in the Proposal:
  // neither is saved. refs.bib is affected by nothing.
  expect(order).toEqual(["save main.tex", "resolve"]);
  expect(sent).toEqual({
    accept: ["h_main_1"],
    reject: ["h_method"],
    base_versions: { "main.tex": "b".repeat(64) },
  });
  expect(result).toBe(RESULT);
});

test("acceptHunks with accept all saves every dirty file that has an undecided Hunk", async () => {
  const saved: string[] = [];
  let sent: ResolveBody | null = null;
  await acceptHunks(
    {
      dirty: (path) => path !== "refs.bib",
      save: async (path) => {
        saved.push(path);
        return `v-${path}`;
      },
      resolve: async (body) => {
        sent = body;
        return RESULT;
      },
    },
    { ...PROPOSAL, undecided: ["h_main_2", "h_refs"] },
    { accept: "all", reject: [] },
  );
  expect(saved).toEqual(["main.tex"]);
  expect(sent).toEqual({ accept: "all", reject: [], base_versions: { "main.tex": "v-main.tex" } });
});

test("acceptHunks stops before resolving when a save is refused", async () => {
  const resolve = vi.fn(async () => RESULT);
  const refused = new Error("main.tex changed on disk");
  await expect(
    acceptHunks(
      {
        dirty: () => true,
        save: async () => {
          throw refused;
        },
        resolve,
      },
      PROPOSAL,
      { accept: "all", reject: [] },
    ),
  ).rejects.toBe(refused);
  expect(resolve).not.toHaveBeenCalled();
});

test("startTurn maps 409 busy to an attach on active_turn_id", async () => {
  const calls = stubFetch(() =>
    json(409, {
      detail: {
        code: "busy",
        message: "The agent is already working on this project.",
        active_turn_id: "t_1",
      },
    }),
  );
  const started = await startTurn("p 1", { message: "Tighten the introduction." });
  expect(calls).toEqual([
    {
      url: "/api/projects/p%201/turns",
      method: "POST",
      body: { message: "Tighten the introduction." },
    },
  ]);
  expect(started).toEqual({
    turn_id: "t_1",
    thread_id: null,
    events_url: "/api/projects/p%201/turns/t_1/events",
    attached: true,
  });
});

test("startTurn returns the new Turn, and other errors carry the envelope's detail", async () => {
  stubFetch(() => json(202, { turn_id: "t_2", thread_id: "th_2", events_url: "/api/projects/p1/turns/t_2/events" }));
  expect(await startTurn("p1", { message: "Fix the typo." })).toEqual({
    turn_id: "t_2",
    thread_id: "th_2",
    events_url: "/api/projects/p1/turns/t_2/events",
    attached: false,
  });

  stubFetch(() =>
    json(422, {
      detail: {
        code: "invalid_request",
        message: "Unknown model 'ollama:gone'.",
        field: "model",
        reason: "unknown_model",
      },
    }),
  );
  const error = await startTurn("p1", { message: "Fix the typo.", model: "ollama:gone" }).catch((e) => e);
  expect(error).toBeInstanceOf(AgentApiError);
  expect(error.status).toBe(422);
  expect(error.code).toBe("invalid_request");
  expect(error.message).toBe("Unknown model 'ollama:gone'.");
  expect(error.detail.reason).toBe("unknown_model");
});

test("getAgentHealth sends no probe by default and returns the issues of an ok: false report", async () => {
  const report = {
    ok: false,
    default_model: "ollama:qwen3:4b-instruct-2507-q4_K_M",
    providers: [{ provider: "ollama", configured: true, reachable: false, detail: "Connection refused." }],
    issues: [
      {
        code: "ollama_unreachable",
        message: "Ollama could not be reached. Start Ollama, or set PRISMTEX_OLLAMA_URL.",
      },
    ],
  };
  const calls = stubFetch(() => json(200, report));
  const health = await getAgentHealth();
  expect(calls.map((c) => c.url)).toEqual(["/api/agent/health"]);
  expect(health.ok).toBe(false);
  expect(health.issues).toEqual(report.issues);

  await getAgentHealth({ probe: true });
  expect(calls.map((c) => c.url)).toEqual(["/api/agent/health", "/api/agent/health?probe=true"]);
});

test("toSelection converts UTF-16 offsets to 1-based code-point columns", () => {
  // Line 2 starts with U+1D4B3 (two UTF-16 code units, one code point).
  const text = "a\n\u{1D4B3}yz\nend";
  expect(text.indexOf("y")).toBe(4);
  expect(toSelection(text, 4, 6)).toEqual({ start_line: 2, start_col: 2, end_line: 2, end_col: 4 });
  expect(toSelection(text, 2, 4)).toEqual({ start_line: 2, start_col: 1, end_line: 2, end_col: 2 });
  // Up to the start of line 3; offsets given backwards are put in order.
  expect(toSelection(text, 7, 0)).toEqual({ start_line: 1, start_col: 1, end_line: 3, end_col: 1 });
  // Offsets past the end are clamped.
  expect(toSelection(text, 0, 99)).toEqual({ start_line: 1, start_col: 1, end_line: 3, end_col: 4 });
});

test("editorBody sends the buffer only when it is dirty, and a selection only when one is made", () => {
  const text = "line one\nline two\n";
  expect(editorBody({ path: "main.tex", version: VERSION, text, dirty: false }, { start: 12, end: 12 })).toEqual({
    path: "main.tex",
    version: VERSION,
    cursor_line: 2,
    selection: null,
    buffer: null,
  });
  expect(editorBody({ path: "main.tex", version: VERSION, text, dirty: true }, { start: 0, end: 4 })).toEqual({
    path: "main.tex",
    version: VERSION,
    cursor_line: 1,
    selection: { start_line: 1, start_col: 1, end_line: 1, end_col: 5 },
    buffer: text,
  });
  expect(editorBody({ path: "main.tex", version: VERSION, text, dirty: false }, null).cursor_line).toBeNull();
});

/** A stand-in for the browser's EventSource that the test drives by hand. */
class FakeEventSource {
  static instances: FakeEventSource[] = [];
  readonly url: string;
  readyState = 0;
  onerror: ((event: Event) => void) | null = null;
  readonly listeners = new Map<string, ((event: MessageEvent<string>) => void)[]>();

  constructor(url: string) {
    this.url = url;
    FakeEventSource.instances.push(this);
  }

  addEventListener(type: string, listener: (event: MessageEvent<string>) => void) {
    this.listeners.set(type, [...(this.listeners.get(type) ?? []), listener]);
  }

  close() {
    this.readyState = 2;
  }

  emit(type: string, data: unknown) {
    const event = { data: JSON.stringify(data) } as MessageEvent<string>;
    for (const listener of this.listeners.get(type) ?? []) listener(event);
  }
}

test("followTurn listens per event type, from `after`, and closes after done", () => {
  FakeEventSource.instances = [];
  vi.stubGlobal("EventSource", FakeEventSource);
  const seen: AgentEvent[] = [];
  const stop = followTurn("/api/projects/p1/turns/t_1/events", (e) => seen.push(e), { after: 0 });
  const source = FakeEventSource.instances[0];
  expect(source.url).toBe("/api/projects/p1/turns/t_1/events?after=0");
  expect([...source.listeners.keys()]).toContain("token");
  expect([...source.listeners.keys()]).toContain("done");

  const envelope = { v: 1, turn_id: "t_1", at: "2026-11-25T00:00:00Z" };
  source.emit("status", { ...envelope, seq: 2, type: "status", state: "working" });
  source.emit("done", {
    ...envelope,
    seq: 3,
    type: "done",
    status: "cancelled",
    outcome: "nothing",
    verdict: "no_change",
    summary: "Stopped. Nothing was changed.",
    reply: "",
    usage: { steps: 0, input_tokens: 0, output_tokens: 0, cache_read_tokens: 0, cache_write_tokens: 0, cost_usd: 0, estimated: false },
  });
  expect(seen.map((e) => e.seq)).toEqual([2, 3]);
  expect(source.readyState).toBe(2);
  // Nothing is delivered after done, and closing again is harmless.
  source.emit("status", { ...envelope, seq: 4, type: "status", state: "working" });
  expect(seen).toHaveLength(2);
  stop();
});

test("followTurn reports a stream the browser gave up on", () => {
  FakeEventSource.instances = [];
  vi.stubGlobal("EventSource", FakeEventSource);
  const lost = vi.fn();
  followTurn("/api/projects/p1/turns/t_9/events", () => {}, { onLost: lost });
  const source = FakeEventSource.instances[0];
  source.onerror?.(new Event("error")); // reconnecting: readyState stays CONNECTING
  expect(lost).not.toHaveBeenCalled();
  source.readyState = 2; // a 404 or a wrong content type ends the stream for good
  source.onerror?.(new Event("error"));
  expect(lost).toHaveBeenCalledOnce();
});
