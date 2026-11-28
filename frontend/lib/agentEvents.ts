// Turn events, v1 (agent design §9), and the reducer that folds them into what
// the agent panel shows.
//
// The types are written by hand from the backend's JSON Schema snapshot
// (backend/tests/agent/snapshots/events.schema.json); agentEvents.test.ts
// fails when the two disagree on the set of event types. New event types and
// new optional fields keep `v` at 1, so the reducer ignores types it does not
// know and never relies on fields it does not read.

export type ProfileName = "agentic" | "guided";
export type Intent = "question" | "edit" | "unknown";
export type TurnStatus = "completed" | "cancelled" | "failed" | "budget_exhausted" | "interrupted";
export type Outcome = "answered" | "proposed" | "applied" | "no_change" | "clarify" | "nothing";
export type Verdict = "clean" | "regressed" | "unverified" | "no_change";
/** The Turn state machine of agent design §8.1. */
export type TurnState =
  | "accepted"
  | "preparing"
  | "locating"
  | "working"
  | "verifying"
  | "repairing"
  | "finalizing"
  | "done";
export type StatusState = Exclude<TurnState, "accepted" | "done">;
export type RegionKind =
  | "selection"
  | "previous"
  | "paragraph"
  | "environment"
  | "section"
  | "diagnostic"
  | "insertion"
  | "file";
export type StopReason = "end" | "tool_use" | "max_tokens" | "refusal";
export type Severity = "error" | "warning" | "info";
export type StaleReason = "version_mismatch" | "context_changed" | "file_missing" | "file_exists";
export type UnverifiedReason =
  | "cancelled"
  | "tex_unavailable"
  | "timeout"
  | "masked"
  | "no_root_file";

/** `error.code` (agent design §9.3). */
export type ErrorCode =
  | "provider_auth"
  | "provider_not_found"
  | "provider_rate_limited"
  | "provider_overloaded"
  | "provider_unreachable"
  | "provider_timeout"
  | "provider_bad_request"
  | "provider_refused"
  | "history_rejected"
  | "context_overflow"
  | "budget_exhausted"
  | "interrupted"
  | "internal";

/** `notice.code` (agent design §9.3). */
export type NoticeCode =
  | "editor_context_dropped"
  | "region_split"
  | "continued_later"
  | "prompt_trimmed"
  | "proposal_carried_partially"
  | "malformed_reply"
  | "text_tool_call_recovered"
  | "history_reset"
  | "unknown_model"
  | "compile_unavailable"
  | "budget_near"
  | "auto_accept_skipped"
  | "previous_turn_stopped";

/** `tool_result.error_code`: what the model was told, never an `error` event. */
export type ToolErrorCode =
  | "unknown_tool"
  | "invalid_args"
  | "read_only_turn"
  | "escape_damage"
  | "control_char"
  | "path_denied"
  | "write_denied"
  | "not_found"
  | "ambiguous"
  | "exists"
  | "binary"
  | "too_large"
  | "stale_view"
  | "out_of_range"
  | "repeated"
  | "check_limit"
  | "truncated_args"
  | "cancelled";

// -- objects nested in events and in the API shapes (agent design §10.3) --------

export type Usage = {
  steps: number;
  input_tokens: number;
  output_tokens: number;
  cache_read_tokens: number;
  cache_write_tokens: number;
  cost_usd: number;
  estimated: boolean;
};

export type StepUsage = {
  input_tokens: number;
  output_tokens: number;
  cache_read_tokens: number;
  cache_write_tokens: number;
  served_model: string;
};

export type Remaining = { steps: number; tokens: number; cost_usd: number | null; wall_s: number };

export type TurnLimits = { max_steps: number; max_wall_s: number; max_cost_usd: number | null };

/** A compile problem with its source line (`excerpt`). */
export type AgentDiagnostic = {
  file: string | null;
  line: number | null;
  severity: Severity;
  kind: string;
  message: string;
  excerpt: string | null;
};

export type StaleHunk = { hunk_id: string; path: string; reason: StaleReason };

export type ResolvedFile = { path: string; version: string | null };

export type HunkView = {
  id: string;
  /** 1-based first base line replaced; for a pure insertion, the line it follows (0: the top). */
  old_start: number;
  old_lines: string[];
  new_lines: string[];
  origin: "model" | "host";
};

export type FileChangeView = {
  path: string;
  op: "modify" | "create" | "delete";
  /** The content version every Hunk of the file is relative to; null for a create. */
  base_version: string | null;
  base_source: "disk" | "buffer";
  added: number;
  removed: number;
  hunks: HunkView[];
};

export type NoteKind =
  | "heading_removed"
  | "heading_renamed"
  | "heading_added"
  | "input_removed"
  | "input_added"
  | "label_removed"
  | "package_added"
  | "package_removed"
  | "documentclass_changed"
  | "preamble_changed"
  | "file_created"
  | "file_deleted"
  | "not_included"
  | "bib_entry_added"
  | "wrapper_stripped"
  | "equation_no_relation";

export type ChangeNote = {
  kind: NoteKind;
  path: string;
  line: number | null;
  before: string | null;
  after: string | null;
  dangling_refs: number;
  origin: "model" | "host";
};

export type Verification = {
  verdict: Verdict;
  reason: UnverifiedReason | null;
  rounds: number;
  baseline_errors: number;
  errors: number;
  new: AgentDiagnostic[];
  fixed: AgentDiagnostic[];
  new_warnings: number;
  host_fixes: string[];
  pdf: boolean;
};

/**
 * A Proposal as the `proposal` event and `GET .../agent` carry it: no
 * `new_text`, and cut at 256 KiB with `truncated` set. `undecided` lists the
 * Hunks not yet accepted or rejected.
 */
export type ProposalView = {
  id: string;
  thread_id: string;
  turn_ids: string[];
  supersedes: string | null;
  model: string;
  profile: ProfileName;
  created_at: string;
  files: FileChangeView[];
  notes: ChangeNote[];
  verification: Verification;
  undecided: string[];
  auto_accept_eligible: boolean;
  truncated: boolean;
};

// -- the event union (agent design §9.2) ----------------------------------------

export type AgentEvent = { v: 1; seq: number; turn_id: string; at: string } & (
  | {
      type: "turn_started";
      thread_id: string;
      profile: ProfileName;
      model: string;
      intent: Intent;
      limits: TurnLimits;
    }
  | { type: "status"; state: StatusState; detail?: string }
  | {
      type: "region";
      index: number;
      path: string;
      start_line: number;
      end_line: number;
      kind: RegionKind;
      label: string;
    }
  | { type: "message_started"; message_id: string; step: number }
  | { type: "token"; message_id: string; delta: string }
  | { type: "message_completed"; message_id: string; text: string; stop: StopReason }
  | { type: "rewrite_delta"; index: number; delta: string }
  | {
      type: "tool_call";
      call_id: string;
      message_id: string;
      name: string;
      /** String values are cut at 200 characters. */
      args: Record<string, unknown>;
      recovered: boolean;
    }
  | {
      type: "tool_result";
      call_id: string;
      ok: boolean;
      summary: string;
      error_code?: ToolErrorCode;
      /** Staged paths only: nothing reaches the disk during a Turn. */
      changed: string[];
    }
  | {
      type: "compile";
      stage: "baseline" | "proposal";
      round: number;
      state: "started" | "finished" | "cached";
      ok?: boolean;
      errors?: number;
      warnings?: number;
      duration_ms?: number;
    }
  | {
      type: "diagnostics";
      round: number;
      new: AgentDiagnostic[];
      fixed: AgentDiagnostic[];
      persisting_errors: number;
      host_fixes: string[];
    }
  | { type: "proposal"; proposal: ProposalView }
  | {
      type: "resolved";
      proposal_id: string;
      applied: string[];
      stale: StaleHunk[];
      files: ResolvedFile[];
      checkpoint_id?: string;
      by: "auto";
    }
  | {
      type: "usage";
      step: number;
      step_usage: StepUsage | null;
      totals: Usage;
      remaining: Remaining;
    }
  | { type: "notice"; code: NoticeCode; message: string }
  | {
      type: "error";
      code: ErrorCode;
      message: string;
      retryable: boolean;
      fatal: boolean;
      detail?: Record<string, unknown>;
    }
  | {
      type: "done";
      status: TurnStatus;
      outcome: Outcome;
      verdict: Verdict;
      /** The host-written outcome line. */
      summary: string;
      /** The model's own reply. */
      reply: string;
      proposal_id?: string;
      usage: Usage;
      error_code?: ErrorCode;
    }
);

export type AgentEventType = AgentEvent["type"];

/** Every v1 event type; the panel listens for exactly these. */
export const EVENT_TYPES: readonly AgentEventType[] = [
  "turn_started",
  "status",
  "region",
  "message_started",
  "token",
  "message_completed",
  "rewrite_delta",
  "tool_call",
  "tool_result",
  "compile",
  "diagnostics",
  "proposal",
  "resolved",
  "usage",
  "notice",
  "error",
  "done",
];

const KNOWN: ReadonlySet<string> = new Set(EVENT_TYPES);

export function isKnownEventType(type: string): type is AgentEventType {
  return KNOWN.has(type);
}

// -- the panel state ----------------------------------------------------------------

/** A guided Region with the replacement text streamed so far. */
export type RegionMark = {
  index: number;
  path: string;
  startLine: number;
  endLine: number;
  label: string;
  preview: string;
};

/** One tool call and, once it arrives, its result. */
export type ToolCard = {
  callId: string;
  name: string;
  args: Record<string, unknown>;
  state: "running" | "ok" | "failed";
  summary: string | null;
  errorCode: string | null;
  changed: string[];
};

export type CompileLine = {
  stage: "baseline" | "proposal";
  round: number;
  state: "started" | "finished" | "cached";
  ok: boolean | null;
  errors: number | null;
};

export type TurnInfo = { threadId: string; profile: ProfileName; model: string; intent: Intent };

export type DoneInfo = {
  status: TurnStatus;
  outcome: Outcome;
  verdict: Verdict;
  proposalId: string | null;
  errorCode: string | null;
  usage: Usage;
};

export type PanelState = {
  turnId: string | null;
  status: "idle" | "running" | "done";
  /** The Turn's state (§8.1), from `status` events; "done" once it ended. */
  state: string | null;
  detail: string | null;
  lastSeq: number;
  turn: TurnInfo | null;
  messages: { id: string; text: string }[];
  tools: ToolCard[];
  regions: RegionMark[];
  compile: CompileLine | null;
  newProblems: AgentDiagnostic[];
  /** The open Proposal: the last one a Turn published, or the one open when the panel loaded. */
  proposal: ProposalView | null;
  /** Set by an auto-accept `resolved` event: the files it wrote. */
  autoApplied: { proposalId: string; files: ResolvedFile[] } | null;
  usage: Usage | null;
  summary: string | null;
  reply: string;
  done: DoneInfo | null;
  notices: { code: string; message: string }[];
  error: { code: string; message: string } | null;
};

export const initialPanel: PanelState = {
  turnId: null,
  status: "idle",
  state: null,
  detail: null,
  lastSeq: 0,
  turn: null,
  messages: [],
  tools: [],
  regions: [],
  compile: null,
  newProblems: [],
  proposal: null,
  autoApplied: null,
  usage: null,
  summary: null,
  reply: "",
  done: null,
  notices: [],
  error: null,
};

/**
 * The state for following Turn `turnId` from its first event. The open
 * Proposal is kept: a Turn that changes nothing leaves it open (§6.3).
 */
export function startPanel(previous: PanelState, turnId: string): PanelState {
  return { ...initialPanel, turnId, status: "running", proposal: previous.proposal };
}

/**
 * Folds one event into the panel state, following the ordering of agent
 * design §9.4. Pure. Events with `seq <= lastSeq` (a replay after a
 * reconnect), events of another Turn and unknown types return `state` as is.
 */
export function reduce(state: PanelState, e: AgentEvent): PanelState {
  if (!isKnownEventType(e.type)) return state;
  if (e.seq <= state.lastSeq) return state;
  if (state.turnId !== null && e.turn_id !== state.turnId) return state;
  const next: PanelState = {
    ...state,
    turnId: e.turn_id,
    lastSeq: e.seq,
    status: state.status === "done" ? "done" : "running",
  };
  switch (e.type) {
    case "turn_started":
      return {
        ...next,
        turn: { threadId: e.thread_id, profile: e.profile, model: e.model, intent: e.intent },
      };
    case "status":
      return { ...next, state: e.state, detail: e.detail ?? null };
    case "region": {
      const mark: RegionMark = {
        index: e.index,
        path: e.path,
        startLine: e.start_line,
        endLine: e.end_line,
        label: e.label,
        preview: "",
      };
      const regions = [...next.regions.filter((r) => r.index !== e.index), mark];
      return { ...next, regions: regions.sort((a, b) => a.index - b.index) };
    }
    case "rewrite_delta":
      return {
        ...next,
        regions: next.regions.map((r) =>
          r.index === e.index ? { ...r, preview: r.preview + e.delta } : r,
        ),
      };
    case "message_started":
      if (next.messages.some((m) => m.id === e.message_id)) return next;
      return { ...next, messages: [...next.messages, { id: e.message_id, text: "" }] };
    case "token":
      return {
        ...next,
        messages: setMessage(next.messages, e.message_id, (text) => text + e.delta),
      };
    case "message_completed":
      return { ...next, messages: setMessage(next.messages, e.message_id, () => e.text) };
    case "tool_call":
      if (next.tools.some((t) => t.callId === e.call_id)) return next;
      return {
        ...next,
        tools: [
          ...next.tools,
          {
            callId: e.call_id,
            name: e.name,
            args: e.args,
            state: "running",
            summary: null,
            errorCode: null,
            changed: [],
          },
        ],
      };
    case "tool_result":
      return {
        ...next,
        tools: next.tools.map((t) =>
          t.callId === e.call_id
            ? {
                ...t,
                state: e.ok ? "ok" : "failed",
                summary: e.summary,
                errorCode: e.error_code ?? null,
                changed: e.changed,
              }
            : t,
        ),
      };
    case "compile":
      return {
        ...next,
        compile: {
          stage: e.stage,
          round: e.round,
          state: e.state,
          ok: e.ok ?? null,
          errors: e.errors ?? null,
        },
      };
    case "diagnostics":
      return { ...next, newProblems: e.new };
    case "proposal":
      return { ...next, proposal: e.proposal };
    case "resolved": {
      const autoApplied = { proposalId: e.proposal_id, files: e.files };
      const open = next.proposal;
      if (!open || open.id !== e.proposal_id) return { ...next, autoApplied };
      const applied = new Set(e.applied);
      const undecided = open.undecided.filter((id) => !applied.has(id));
      return {
        ...next,
        autoApplied,
        proposal: undecided.length ? { ...open, undecided } : null,
      };
    }
    case "usage":
      return { ...next, usage: e.totals };
    case "notice":
      return { ...next, notices: [...next.notices, { code: e.code, message: e.message }] };
    case "error":
      return { ...next, error: { code: e.code, message: e.message } };
    case "done":
      return {
        ...next,
        status: "done",
        state: "done",
        detail: null,
        summary: e.summary,
        reply: e.reply,
        usage: e.usage,
        done: {
          status: e.status,
          outcome: e.outcome,
          verdict: e.verdict,
          proposalId: e.proposal_id ?? null,
          errorCode: e.error_code ?? null,
          usage: e.usage,
        },
      };
  }
}

function setMessage(
  messages: PanelState["messages"],
  id: string,
  update: (text: string) => string,
): PanelState["messages"] {
  if (!messages.some((m) => m.id === id)) return [...messages, { id, text: update("") }];
  return messages.map((m) => (m.id === id ? { ...m, text: update(m.text) } : m));
}
