// The agent's part of the PrismTeX API (agent design §10), built on the one
// request helper in api.ts. Turn events stream over the browser's native
// EventSource, which resends Last-Event-ID when it reconnects, so the server
// replays exactly what was missed (§9.5).

import { ApiError, projectUrl, request, type ErrorDetail, type RequestOptions } from "@/lib/api";
import {
  EVENT_TYPES,
  type AgentEvent,
  type FileChangeView,
  type Outcome,
  type ProfileName,
  type ProposalView,
  type StaleReason,
  type TurnState,
  type TurnStatus,
  type Usage,
  type Verdict,
} from "@/lib/agentEvents";

/**
 * An error answer of an agent route, read from the envelope
 * `{"detail": {"code", "message", ...}}`: `detail` holds the other fields,
 * such as `active_turn_id`, `current_version` or `reason`.
 */
export class AgentApiError extends ApiError {
  constructor(status: number, detail: ErrorDetail) {
    super(status, detail);
    this.name = "AgentApiError";
  }
}

async function call<T>(path: string, options?: RequestOptions): Promise<T> {
  try {
    return await request<T>(path, options);
  } catch (error) {
    if (error instanceof ApiError) throw new AgentApiError(error.status, error.detail);
    throw error;
  }
}

// -- shapes (agent design §10.3) ------------------------------------------------------

/** 1-based lines and code-point columns of the editor's LF text; `end_col` is exclusive. */
export type Selection = {
  start_line: number;
  start_col: number;
  end_line: number;
  end_col: number;
};

export type EditorBody = {
  path: string;
  version: string;
  cursor_line: number | null;
  selection: Selection | null;
  /** The unsaved LF text, sent only when the buffer is dirty. */
  buffer: string | null;
};

export type TurnBody = {
  message: string;
  /** null starts a new Thread. */
  thread_id?: string | null;
  editor?: EditorBody | null;
  model?: string | null;
  profile?: ProfileName | null;
};

export type TurnStarted = {
  turn_id: string;
  /** null when this attached to a Turn already running; its `turn_started` names the Thread. */
  thread_id: string | null;
  events_url: string;
  /** True when another Turn was running and this is that Turn, not a new one. */
  attached: boolean;
};

export type AgentSettings = {
  model: string | null;
  profile: ProfileName | null;
  auto_accept: boolean;
};

export type AgentStateBody = {
  active_turn: { turn_id: string; thread_id: string; state: TurnState } | null;
  open_proposal: ProposalView | null;
  settings: AgentSettings;
};

export type HealthIssue = { code: string; message: string };

export type HealthReport = {
  /** Whether a Turn can start; `issues` also lists warnings that do not stop one. */
  ok: boolean;
  default_model: string | null;
  providers: {
    provider: string;
    configured: boolean;
    reachable: boolean | null;
    detail: string | null;
  }[];
  issues: HealthIssue[];
};

export type ModelInfo = {
  ref: string;
  provider: string;
  model: string;
  label: string;
  default_profile: ProfileName;
  context_window: number;
  input_cap: number | null;
  max_output: number;
  native_tools: boolean;
  paid: boolean;
  price: { input: number; output: number; cache_read: number; cache_write: number } | null;
  available: boolean;
};

export type ModelList = { default_model: string | null; models: ModelInfo[] };

export type ThreadInfo = {
  thread_id: string;
  title: string;
  created_at: string;
  updated_at: string;
  turns: number;
  last_summary: string | null;
};

export type ThreadTurn = {
  turn_id: string;
  at: string;
  message: string;
  reply: string;
  summary: string;
  status: TurnStatus;
  outcome: Outcome;
  verdict: Verdict;
  proposal_id: string | null;
  model: string;
  profile: ProfileName;
};

export type ThreadView = { thread_id: string; title: string; turns: ThreadTurn[] };

export type HunkDecision = "all" | string[];

export type ResolveBody = {
  accept: HunkDecision;
  reject: HunkDecision;
  base_versions: Record<string, string>;
};

export type ResolveResult = {
  proposal_id: string;
  applied: string[];
  rejected: string[];
  undecided: string[];
  stale: { hunk_id: string; path: string; reason: StaleReason }[];
  /** Every file written, with its new version and LF text; null for a deleted file. */
  files: { path: string; version: string | null; text: string | null }[];
  checkpoint_id: string | null;
  closed: boolean;
};

/** The whole Proposal of `GET .../proposals/{id}`: every Hunk, and each file's proposed text. */
export type ProposalFull = Omit<ProposalView, "files" | "truncated"> & {
  files: (FileChangeView & { new_text: string | null })[];
  truncated: false;
};

export type TurnView = {
  turn_id: string;
  thread_id: string;
  state: TurnState;
  status: TurnStatus | null;
  outcome: Outcome | null;
  verdict: Verdict | null;
  summary: string | null;
  reply: string;
  model: string;
  profile: ProfileName;
  started_at: string;
  finished_at: string | null;
  usage: Usage;
  proposal_id: string | null;
  error: { code: string; message: string; retryable: boolean } | null;
};

// -- health, models and settings -------------------------------------------------------

/** The agent's configuration. Only `probe: true` makes the server contact anything (Ollama). */
export function getAgentHealth(opts: { probe?: boolean } = {}): Promise<HealthReport> {
  return call(`/api/agent/health${opts.probe ? "?probe=true" : ""}`);
}

export function getModels(): Promise<ModelList> {
  return call("/api/agent/models");
}

/** The active Turn to reattach to, the open Proposal and the agent settings. */
export function getAgentState(projectId: string): Promise<AgentStateBody> {
  return call(projectUrl(projectId, "/agent"));
}

// -- Turns -----------------------------------------------------------------------------

export function eventsUrl(projectId: string, turnId: string): string {
  return projectUrl(projectId, `/turns/${encodeURIComponent(turnId)}/events`);
}

/**
 * Starts a Turn. When the project already has one running (409 `busy`), the
 * result is that Turn with `attached: true`, so the caller follows it
 * instead of failing (agent design §8.3).
 */
export async function startTurn(projectId: string, body: TurnBody): Promise<TurnStarted> {
  try {
    const started = await call<{ turn_id: string; thread_id: string; events_url: string }>(
      projectUrl(projectId, "/turns"),
      { method: "POST", json: body },
    );
    return { ...started, attached: false };
  } catch (error) {
    const busy = error instanceof AgentApiError && error.code === "busy";
    const active = busy ? error.detail.active_turn_id : null;
    if (typeof active !== "string") throw error;
    return {
      turn_id: active,
      thread_id: null,
      events_url: eventsUrl(projectId, active),
      attached: true,
    };
  }
}

const CLOSED = 2; // EventSource.CLOSED

export type FollowOptions = {
  /** Replay every event after this seq first; the server's default is 0, the whole Turn. */
  after?: number;
  /** Called when the browser gives up on the stream (an error answer, not a dropped connection). */
  onLost?: () => void;
};

/**
 * Follows a Turn's events until `done`, then closes the stream: the server
 * ends it after `done`, and an EventSource left open would reconnect to an
 * empty stream again and again. Returns a function that stops following.
 */
export function followTurn(
  url: string,
  onEvent: (e: AgentEvent) => void,
  options: FollowOptions = {},
): () => void {
  const target =
    options.after === undefined
      ? url
      : `${url}${url.includes("?") ? "&" : "?"}after=${options.after}`;
  const source = new EventSource(target);
  let closed = false;
  const close = () => {
    if (closed) return;
    closed = true;
    source.close();
  };
  const listener = (message: MessageEvent<string>) => {
    if (closed) return;
    let event: AgentEvent;
    try {
      event = JSON.parse(message.data) as AgentEvent;
    } catch {
      return;
    }
    onEvent(event);
    if (event.type === "done") close();
  };
  for (const type of EVENT_TYPES) source.addEventListener(type, listener as EventListener);
  source.onerror = () => {
    // While the browser reconnects, readyState is CONNECTING; CLOSED means it gave up.
    if (closed || source.readyState !== CLOSED) return;
    closed = true;
    options.onLost?.();
  };
  return close;
}

/** Asks the Turn to stop; false when its work was already over. */
export async function cancelTurn(projectId: string, turnId: string): Promise<boolean> {
  const result = await call<{ cancelled: boolean }>(
    projectUrl(projectId, `/turns/${encodeURIComponent(turnId)}/cancel`),
    { method: "POST" },
  );
  return result.cancelled;
}

export function getTurn(projectId: string, turnId: string): Promise<TurnView> {
  return call(projectUrl(projectId, `/turns/${encodeURIComponent(turnId)}`));
}

// -- Threads ---------------------------------------------------------------------------

/** The project's Threads, most recently updated first. */
export async function listThreads(projectId: string): Promise<ThreadInfo[]> {
  const data = await call<{ threads: ThreadInfo[] }>(projectUrl(projectId, "/threads"));
  return data.threads;
}

export function createThread(projectId: string, title?: string): Promise<ThreadInfo> {
  return call(projectUrl(projectId, "/threads"), {
    method: "POST",
    json: title === undefined ? {} : { title },
  });
}

export function getThread(projectId: string, threadId: string): Promise<ThreadView> {
  return call(projectUrl(projectId, `/threads/${encodeURIComponent(threadId)}`));
}

// -- Proposals -------------------------------------------------------------------------

/** The open Proposal whole; 410 `proposal_closed` once it was resolved or replaced. */
export function getProposal(projectId: string, proposalId: string): Promise<ProposalFull> {
  return call(projectUrl(projectId, `/proposals/${encodeURIComponent(proposalId)}`));
}

export function resolveProposal(
  projectId: string,
  proposalId: string,
  body: ResolveBody,
): Promise<ResolveResult> {
  return call(projectUrl(projectId, `/proposals/${encodeURIComponent(proposalId)}/resolve`), {
    method: "POST",
    json: body,
  });
}

export type AcceptDeps = {
  /** Saves the buffer of `path` through the normal save path; resolves to the new version. */
  save: (path: string) => Promise<string>;
  /** Whether the editor holds unsaved text for `path`. */
  dirty: (path: string) => boolean;
  resolve: (body: ResolveBody) => Promise<ResolveResult>;
};

/**
 * Accepts and rejects Hunks, saving first (agent design §6.7): every dirty
 * buffer of a file with an accepted Hunk is saved through the normal save
 * path, then `resolve` runs with `base_versions` set to the versions those
 * saves returned, so the server rebases onto the text the user sees. A
 * refused save (a version conflict) throws before anything is resolved.
 */
export async function acceptHunks(
  deps: AcceptDeps,
  proposal: Pick<ProposalView, "files" | "undecided">,
  decision: { accept: HunkDecision; reject: HunkDecision },
): Promise<ResolveResult> {
  const accepted = new Set(decision.accept === "all" ? proposal.undecided : decision.accept);
  const baseVersions: Record<string, string> = {};
  for (const file of proposal.files) {
    if (!file.hunks.some((h) => accepted.has(h.id)) || !deps.dirty(file.path)) continue;
    baseVersions[file.path] = await deps.save(file.path);
  }
  return deps.resolve({
    accept: decision.accept,
    reject: decision.reject,
    base_versions: baseVersions,
  });
}

// -- the editor context of a Turn -------------------------------------------------------

function position(text: string, offset: number): { line: number; col: number } {
  const at = Math.max(0, Math.min(offset, text.length));
  let line = 1;
  let lineStart = 0;
  for (let i = text.indexOf("\n"); i !== -1 && i < at; i = text.indexOf("\n", i + 1)) {
    line += 1;
    lineStart = i + 1;
  }
  // Spreading a string walks code points, so a surrogate pair counts once, as in Python.
  return { line, col: [...text.slice(lineStart, at)].length + 1 };
}

/** Textarea offsets (UTF-16 code units) to 1-based lines and code-point columns, start first. */
export function toSelection(text: string, start: number, end: number): Selection {
  const from = position(text, Math.min(start, end));
  const to = position(text, Math.max(start, end));
  return { start_line: from.line, start_col: from.col, end_line: to.line, end_col: to.col };
}

/**
 * `TurnBody.editor` for the open file. The buffer goes along only when it
 * is dirty; the server then works on exactly the text the user sees.
 */
export function editorBody(
  file: { path: string; version: string; text: string; dirty: boolean },
  selection: { start: number; end: number } | null,
): EditorBody {
  const made = selection !== null && selection.start !== selection.end;
  const caret = selection ? Math.min(selection.start, selection.end) : null;
  return {
    path: file.path,
    version: file.version,
    cursor_line: caret === null ? null : position(file.text, caret).line,
    selection: made ? toSelection(file.text, selection.start, selection.end) : null,
    buffer: file.dirty ? file.text : null,
  };
}
