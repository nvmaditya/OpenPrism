"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { CircleCheck, CircleX, LoaderCircle, Plus, RefreshCw, Send, Square } from "lucide-react";
import { errorMessage } from "@/lib/api";
import {
  AgentApiError,
  acceptHunks,
  cancelTurn,
  eventsUrl,
  followTurn,
  getAgentHealth,
  getAgentState,
  getModels,
  getProposal,
  getThread,
  getTurn,
  listThreads,
  resolveProposal,
  startTurn,
  type EditorBody,
  type HealthReport,
  type ModelList,
  type ProposalFull,
  type ResolveResult,
  type ThreadInfo,
  type ThreadTurn,
  type TurnBody,
} from "@/lib/agentApi";
import {
  initialPanel,
  reduce,
  startPanel,
  type PanelState,
  type ProposalView,
  type ResolvedFile,
  type ToolCard,
} from "@/lib/agentEvents";
import { ProposalCard, type Decision } from "@/components/ProposalCard";

type Props = {
  projectId: string;
  /** The open file as a Turn's editor context, read when a request is sent; null if none. */
  editor: () => EditorBody | null;
  /** Reloads the open file from disk, after the server said the editor is out of date. */
  reloadEditor: () => Promise<void>;
  /** Whether the editor holds unsaved text for `path`. */
  dirty: (path: string) => boolean;
  /** Saves the editor buffer of `path`; resolves to the version now on disk, throws if refused. */
  save: (path: string) => Promise<string>;
  /** The files an accept wrote, with their new text. */
  onResolved: (result: ResolveResult) => void;
  /** The files an auto-accept wrote (versions only). */
  onAutoApplied: (files: ResolvedFile[]) => void;
  onOpenLocation: (path: string, line: number) => void;
};

const STATE_LABEL: Record<string, string> = {
  accepted: "Starting",
  preparing: "Reading the project",
  locating: "Finding the place to change",
  working: "Working",
  verifying: "Compiling to check the changes",
  repairing: "Fixing new compile errors",
  finalizing: "Finishing",
};

// Issues that do not stop a Turn but make its results weaker (shown even when health is ok).
const WARNING_CODES = new Set(["git_missing", "tex_missing"]);

type Note = { tone: "info" | "error"; text: string };

function plural(count: number, word: string): string {
  return `${count} ${word}${count === 1 ? "" : "s"}`;
}

function startError(error: unknown, model: string | null): string {
  if (
    error instanceof AgentApiError &&
    error.code === "invalid_request" &&
    error.detail.reason === "unknown_model"
  ) {
    return `The server does not know the model “${model ?? ""}”. Pick another model.`;
  }
  return errorMessage(error);
}

function resolveNote(result: ResolveResult): Note {
  const parts: string[] = [];
  if (result.applied.length) parts.push(`Accepted ${plural(result.applied.length, "change")}.`);
  if (result.rejected.length) parts.push(`Rejected ${plural(result.rejected.length, "change")}.`);
  if (result.stale.length === 1) {
    parts.push(
      "1 change could not be applied because the text around it changed. " +
        "Reject it, or ask for the change again.",
    );
  } else if (result.stale.length > 1) {
    parts.push(
      `${result.stale.length} changes could not be applied because the text around them ` +
        "changed. Reject them, or ask for the changes again.",
    );
  }
  return { tone: result.stale.length ? "error" : "info", text: parts.join(" ") };
}

/** The card's view of the open Proposal: the whole one when the streamed view was cut. */
function reviewed(proposal: ProposalView | null, full: ProposalFull | null) {
  if (!proposal) return null;
  if (proposal.truncated && full && full.id === proposal.id) {
    return { ...full, undecided: proposal.undecided };
  }
  return proposal;
}

function ToolCardRow({ card }: { card: ToolCard }) {
  const path = typeof card.args.path === "string" ? card.args.path : null;
  return (
    <li className="flex items-start gap-1.5">
      {card.state === "running" ? (
        <LoaderCircle className="mt-0.5 h-3 w-3 shrink-0 animate-spin text-zinc-500" aria-hidden />
      ) : card.state === "ok" ? (
        <CircleCheck className="mt-0.5 h-3 w-3 shrink-0 text-emerald-400" aria-hidden />
      ) : (
        <CircleX className="mt-0.5 h-3 w-3 shrink-0 text-red-400" aria-hidden />
      )}
      <span className="min-w-0">
        <span className="font-mono text-zinc-300">{card.name}</span>
        {path && <span className="text-zinc-500"> {path}</span>}
        {card.summary && <span className="block break-words text-zinc-500">{card.summary}</span>}
      </span>
    </li>
  );
}

function Reply({ label, text, testId }: { label: string; text: string; testId?: string }) {
  return (
    <div data-testid={testId} className="rounded-md bg-zinc-900/70 px-2.5 py-1.5">
      <p className="text-[11px] text-zinc-500">{label}</p>
      <p className="whitespace-pre-wrap break-words text-zinc-200">{text}</p>
    </div>
  );
}

/** A model ref as the picker shows it: its label when the server lists it. */
type LabelOf = (ref: string) => string;

function PastTurn({ turn, labelOf }: { turn: ThreadTurn; labelOf: LabelOf }) {
  return (
    <div className="space-y-1.5">
      <p className="whitespace-pre-wrap break-words text-zinc-300">
        <span className="text-zinc-500">You: </span>
        {turn.message}
      </p>
      {turn.reply && <Reply label={`Reply from ${labelOf(turn.model)}`} text={turn.reply} />}
      <p className="text-zinc-400">{turn.summary}</p>
    </div>
  );
}

function LiveTurn({
  panel,
  request,
  labelOf,
}: {
  panel: PanelState;
  request: string | null;
  labelOf: LabelOf;
}) {
  const done = panel.status === "done";
  const model = panel.turn ? labelOf(panel.turn.model) : "the model";
  // After `done` the reply is shown once, labelled, so its streamed copy is dropped.
  const messages = panel.messages.filter((m) => m.text && !(done && m.text === panel.reply));
  return (
    <div className="space-y-2">
      {request && (
        <p className="whitespace-pre-wrap break-words text-zinc-300">
          <span className="text-zinc-500">You: </span>
          {request}
        </p>
      )}
      {!done && (
        <p
          data-testid="agent-status"
          role="status"
          className="flex items-center gap-1.5 text-zinc-400"
        >
          <LoaderCircle className="h-3 w-3 shrink-0 animate-spin" aria-hidden />
          <span>
            {STATE_LABEL[panel.state ?? "accepted"] ?? "Working"}
            {panel.detail && ` · ${panel.detail}`}
          </span>
        </p>
      )}
      {panel.regions.map((region) => (
        <div key={region.index} className="rounded-md border border-zinc-800 px-2.5 py-1.5">
          <p className="text-zinc-400">
            Changing {region.label}{" "}
            <span className="text-zinc-600">
              ({region.path} line {region.startLine}
              {region.endLine !== region.startLine && `–${region.endLine}`})
            </span>
          </p>
          {region.preview && (
            <pre className="mt-1 whitespace-pre-wrap break-words font-mono text-[12px] text-zinc-300">
              {region.preview}
            </pre>
          )}
        </div>
      ))}
      {panel.tools.length > 0 && (
        <ul aria-label="Tool calls" className="space-y-1">
          {panel.tools.map((card) => (
            <ToolCardRow key={card.callId} card={card} />
          ))}
        </ul>
      )}
      {messages.map((m) => (
        <Reply key={m.id} label={model} text={m.text} />
      ))}
      {panel.notices.map((n, i) => (
        <p key={i} className="text-amber-200">
          {n.message}
        </p>
      ))}
      {panel.error && (
        <p role="alert" className="text-red-300">
          {panel.error.message}
        </p>
      )}
      {done && (
        <>
          {panel.reply && (
            <Reply testId="agent-reply" label={`Reply from ${model}`} text={panel.reply} />
          )}
          <p data-testid="agent-outcome" className="font-medium text-zinc-100">
            {panel.summary}
          </p>
          {panel.usage && panel.usage.cost_usd > 0 && (
            <p className="text-[11px] text-zinc-500">
              Cost {panel.usage.estimated ? "about " : ""}${panel.usage.cost_usd.toFixed(4)}
            </p>
          )}
        </>
      )}
    </div>
  );
}

/**
 * The agent panel: Threads, the model, a running Turn's events, the open
 * Proposal to review, and the composer. On mount it reattaches to the
 * project's active Turn, so a reload or a second tab follows the same Turn
 * instead of starting another one (agent design §9.5).
 */
export function AgentPanel({
  projectId,
  editor,
  reloadEditor,
  dirty,
  save,
  onResolved,
  onAutoApplied,
  onOpenLocation,
}: Props) {
  const [panel, setPanel] = useState<PanelState>(initialPanel);
  const [health, setHealth] = useState<HealthReport | null>(null);
  const [checking, setChecking] = useState(false);
  const [models, setModels] = useState<ModelList | null>(null);
  // undefined until the project's agent settings are read; null when they name no model.
  const [settingsModel, setSettingsModel] = useState<string | null | undefined>(undefined);
  const [model, setModel] = useState("");
  const [threads, setThreads] = useState<ThreadInfo[]>([]);
  const [threadId, setThreadId] = useState<string | null>(null);
  const [history, setHistory] = useState<ThreadTurn[]>([]);
  const [request, setRequest] = useState<string | null>(null);
  const [draft, setDraft] = useState("");
  const [sending, setSending] = useState(false);
  const [stopping, setStopping] = useState(false);
  const [deciding, setDeciding] = useState(false);
  const [note, setNote] = useState<Note | null>(null);
  const [full, setFull] = useState<ProposalFull | null>(null);
  const stopFollowing = useRef<(() => void) | null>(null);
  const handledTurn = useRef<string | null>(null);
  const scroller = useRef<HTMLDivElement>(null);
  // The selected Thread, for effects that must not re-run when it changes.
  const selectedThread = useRef<string | null>(null);
  useEffect(() => {
    selectedThread.current = threadId;
  }, [threadId]);

  const running = panel.status === "running";
  const labelOf = useCallback(
    (ref: string) => models?.models.find((m) => m.ref === ref)?.label ?? ref,
    [models],
  );

  const refreshThreads = useCallback(async () => {
    try {
      setThreads(await listThreads(projectId));
    } catch {
      // The list keeps its last state; the next Turn refreshes it.
    }
  }, [projectId]);

  const loadThread = useCallback(
    async (id: string | null) => {
      if (id === null) {
        setHistory([]);
        return;
      }
      try {
        setHistory((await getThread(projectId, id)).turns);
      } catch {
        setHistory([]);
      }
    },
    [projectId],
  );

  /** After the stream ended without `done`: show how the Turn ended, if it did. */
  const recover = useCallback(
    async (turnId: string) => {
      try {
        const view = await getTurn(projectId, turnId);
        if (view.status === null) {
          setNote({
            tone: "error",
            text:
              "The connection to the running request was lost. " +
              "Reload the page to follow it again.",
          });
          return;
        }
        setPanel((p) =>
          p.turnId === turnId && p.status !== "done"
            ? { ...p, status: "done", state: "done", summary: view.summary, reply: view.reply }
            : p,
        );
      } catch (error) {
        setNote({ tone: "error", text: errorMessage(error) });
      }
    },
    [projectId],
  );

  const follow = useCallback(
    (url: string, turnId: string) => {
      stopFollowing.current?.();
      setPanel((p) => startPanel(p, turnId));
      setStopping(false);
      stopFollowing.current = followTurn(url, (e) => setPanel((p) => reduce(p, e)), {
        after: 0,
        onLost: () => void recover(turnId),
      });
    },
    [recover],
  );

  // Reattach: read the project's agent state and follow its active Turn from the start.
  useEffect(() => {
    let cancelled = false;
    getAgentHealth().then(
      (report) => !cancelled && setHealth(report),
      () => {},
    );
    getModels().then(
      (list) => !cancelled && setModels(list),
      () => {},
    );
    void (async () => {
      try {
        const [state, list] = await Promise.all([getAgentState(projectId), listThreads(projectId)]);
        if (cancelled) return;
        setThreads(list);
        setSettingsModel(state.settings.model);
        setPanel((p) => ({ ...p, proposal: state.open_proposal }));
        const active = state.active_turn;
        const thread = active?.thread_id ?? list[0]?.thread_id ?? null;
        setThreadId(thread);
        void loadThread(thread);
        if (active) follow(eventsUrl(projectId, active.turn_id), active.turn_id);
      } catch (error) {
        if (!cancelled) setNote({ tone: "error", text: errorMessage(error) });
      }
    })();
    return () => {
      cancelled = true;
      stopFollowing.current?.();
      stopFollowing.current = null;
    };
  }, [projectId, follow, loadThread]);

  // The model picker starts on the project's model, else the server's default.
  useEffect(() => {
    if (!models || model || settingsModel === undefined) return;
    const preferred = settingsModel ?? models.default_model;
    const pick =
      models.models.find((m) => m.ref === preferred) ?? models.models.find((m) => m.available);
    if (pick) setModel(pick.ref);
    else if (preferred) setModel(preferred);
  }, [models, model, settingsModel]);

  // A Turn names its Thread in `turn_started`: select it (a Turn attached to after a
  // 409 may belong to another Thread), and list it if it is new.
  const liveThread = panel.turn?.threadId ?? null;
  useEffect(() => {
    if (!liveThread) return;
    if (liveThread !== selectedThread.current) {
      selectedThread.current = liveThread;
      setThreadId(liveThread);
      void loadThread(liveThread);
    }
    void refreshThreads();
  }, [liveThread, refreshThreads, loadThread]);

  // Once a Turn ends: refresh the Thread, and reload what an auto-accept wrote.
  useEffect(() => {
    if (panel.status !== "done" || !panel.turnId || handledTurn.current === panel.turnId) return;
    handledTurn.current = panel.turnId;
    if (panel.autoApplied) onAutoApplied(panel.autoApplied.files);
    void refreshThreads();
    if (panel.turn) void loadThread(panel.turn.threadId);
  }, [
    panel.status,
    panel.turnId,
    panel.autoApplied,
    panel.turn,
    onAutoApplied,
    refreshThreads,
    loadThread,
  ]);

  // A view cut at 256 KiB is replaced by the whole Proposal for review.
  const proposal = panel.proposal;
  useEffect(() => {
    if (!proposal?.truncated) return;
    let cancelled = false;
    getProposal(projectId, proposal.id).then(
      (whole) => !cancelled && setFull(whole),
      () => {},
    );
    return () => {
      cancelled = true;
    };
  }, [projectId, proposal]);

  const card = useMemo(() => reviewed(proposal, full), [proposal, full]);

  useEffect(() => {
    const el = scroller.current;
    if (el) el.scrollTop = el.scrollHeight;
  }, [panel.lastSeq, history, card, note]);

  function selectThread(id: string | null) {
    if (running) return;
    setThreadId(id);
    setRequest(null);
    setNote(null);
    setPanel((p) => ({ ...initialPanel, proposal: p.proposal }));
    void loadThread(id);
  }

  async function send() {
    const message = draft.trim();
    if (!message || sending || running) return;
    setSending(true);
    setNote(null);
    const body: TurnBody = { message, thread_id: threadId, editor: editor(), model: model || null };
    try {
      let started;
      try {
        started = await startTurn(projectId, body);
      } catch (error) {
        // The open file changed on disk since it was loaded: reload it and send once more.
        if (!(error instanceof AgentApiError && error.code === "editor_out_of_date")) throw error;
        await reloadEditor();
        started = await startTurn(projectId, { ...body, editor: editor() });
      }
      if (started.attached) {
        setRequest(null);
        setNote({
          tone: "info",
          text:
            "A request was already running in this project, so it is shown here. " +
            "Send yours when it has finished.",
        });
      } else {
        setDraft("");
        setRequest(message);
      }
      follow(started.events_url, started.turn_id);
    } catch (error) {
      setNote({ tone: "error", text: startError(error, body.model ?? null) });
      if (error instanceof AgentApiError && error.detail.reason === "unknown_model") {
        getModels().then(setModels, () => {});
      }
    } finally {
      setSending(false);
    }
  }

  async function stop() {
    if (!panel.turnId || stopping) return;
    setStopping(true);
    try {
      await cancelTurn(projectId, panel.turnId);
    } catch (error) {
      setStopping(false);
      setNote({ tone: "error", text: errorMessage(error) });
    }
  }

  async function decide(decision: Decision) {
    if (!card || deciding || running) return;
    setDeciding(true);
    setNote(null);
    try {
      const result = await acceptHunks(
        { dirty, save, resolve: (body) => resolveProposal(projectId, card.id, body) },
        card,
        decision,
      );
      onResolved(result);
      setNote(resolveNote(result));
      const open = result.closed ? null : (await getAgentState(projectId)).open_proposal;
      setPanel((p) => ({ ...p, proposal: open }));
    } catch (error) {
      setNote({ tone: "error", text: errorMessage(error) });
      if (error instanceof AgentApiError && error.code === "proposal_closed") {
        getAgentState(projectId).then(
          (state) => setPanel((p) => ({ ...p, proposal: state.open_proposal })),
          () => {},
        );
      }
    } finally {
      setDeciding(false);
    }
  }

  async function checkAgain() {
    setChecking(true);
    try {
      setHealth(await getAgentHealth({ probe: true }));
      setModels(await getModels());
    } catch (error) {
      setNote({ tone: "error", text: errorMessage(error) });
    } finally {
      setChecking(false);
    }
  }

  const blocked = health !== null && !health.ok;
  const warnings = health?.ok ? health.issues.filter((i) => WARNING_CODES.has(i.code)) : [];
  const shownHistory = history.filter((turn) => turn.turn_id !== panel.turnId);
  const empty = !shownHistory.length && !panel.turnId && !card;

  return (
    <div className="flex h-full min-h-0 flex-col text-xs">
      <div className="flex items-center gap-1.5 border-b border-zinc-800 px-3 py-2">
        <select
          aria-label="Thread"
          value={threadId ?? ""}
          disabled={running}
          onChange={(event) => selectThread(event.target.value || null)}
          className="min-w-0 flex-1 truncate rounded border border-zinc-700 bg-zinc-900 px-1.5 py-1 text-zinc-200 disabled:opacity-50"
        >
          <option value="">New thread</option>
          {threads.map((t) => (
            <option key={t.thread_id} value={t.thread_id}>
              {t.title}
            </option>
          ))}
        </select>
        <button
          type="button"
          title="Start a new thread"
          disabled={running}
          onClick={() => selectThread(null)}
          className="inline-flex h-6 w-6 items-center justify-center rounded text-zinc-400 hover:bg-zinc-800 hover:text-zinc-100 disabled:opacity-40"
        >
          <Plus className="h-3.5 w-3.5" aria-hidden />
          <span className="sr-only">New thread</span>
        </button>
        <select
          aria-label="Model"
          value={model}
          disabled={running || !models}
          onChange={(event) => setModel(event.target.value)}
          className="w-36 shrink-0 truncate rounded border border-zinc-700 bg-zinc-900 px-1.5 py-1 text-zinc-200 disabled:opacity-50"
        >
          {!models && <option value="">Loading models…</option>}
          {models?.models.map((m) => (
            <option key={m.ref} value={m.ref}>
              {m.label}
              {m.available ? "" : " (not set up)"}
              {m.paid ? " · paid" : ""}
            </option>
          ))}
        </select>
      </div>

      <div ref={scroller} className="min-h-0 flex-1 space-y-3 overflow-y-auto px-3 py-2">
        {empty && (
          <p className="text-zinc-500">
            Ask for a change to the open file, or ask a question about the project. Changes come
            back as a proposal: nothing is written until you accept it.
          </p>
        )}
        {shownHistory.map((turn) => (
          <PastTurn key={turn.turn_id} turn={turn} labelOf={labelOf} />
        ))}
        {panel.turnId && <LiveTurn panel={panel} request={request} labelOf={labelOf} />}
        {card && (
          <ProposalCard
            proposal={card}
            disabled={running || deciding}
            disabledReason={
              running
                ? "Wait for the agent to finish, or stop it."
                : deciding
                  ? "Applying…"
                  : null
            }
            onDecide={(decision) => void decide(decision)}
            onOpenLocation={onOpenLocation}
          />
        )}
        {note && (
          <p
            role={note.tone === "error" ? "alert" : "status"}
            className={note.tone === "error" ? "text-red-300" : "text-zinc-400"}
          >
            {note.text}
          </p>
        )}
      </div>

      {blocked ? (
        <div className="space-y-2 border-t border-zinc-800 px-3 py-2">
          <p className="text-zinc-300">The agent cannot start yet:</p>
          <ul className="list-disc space-y-1 pl-4 text-amber-200">
            {health.issues.map((issue) => (
              <li key={issue.code}>{issue.message}</li>
            ))}
          </ul>
          <button
            type="button"
            disabled={checking}
            onClick={() => void checkAgain()}
            className="inline-flex items-center gap-1.5 rounded border border-zinc-600 px-2 py-1 text-zinc-200 hover:bg-zinc-800 disabled:opacity-50"
          >
            <RefreshCw className={`h-3 w-3 ${checking ? "animate-spin" : ""}`} aria-hidden />
            Check again
          </button>
        </div>
      ) : (
        <form
          className="space-y-1.5 border-t border-zinc-800 px-3 py-2"
          onSubmit={(event) => {
            event.preventDefault();
            void send();
          }}
        >
          {warnings.map((issue) => (
            <p key={issue.code} className="text-[11px] text-amber-200/80">
              {issue.message}
            </p>
          ))}
          <textarea
            aria-label="Message to the agent"
            value={draft}
            rows={3}
            placeholder="Ask for a change, or ask a question"
            onChange={(event) => setDraft(event.target.value)}
            onKeyDown={(event) => {
              if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
                event.preventDefault();
                void send();
              }
            }}
            className="w-full resize-none rounded border border-zinc-700 bg-zinc-900 px-2 py-1.5 text-zinc-100 outline-none placeholder:text-zinc-600 focus:border-zinc-500"
          />
          <div className="flex items-center justify-end gap-2">
            <span className="mr-auto text-[11px] text-zinc-600">
              Enter sends, Shift+Enter adds a line
            </span>
            {running ? (
              <button
                type="button"
                disabled={stopping}
                onClick={() => void stop()}
                className="inline-flex items-center gap-1.5 rounded border border-zinc-600 px-3 py-1 text-zinc-100 hover:bg-zinc-800 disabled:opacity-50"
              >
                <Square className="h-3 w-3" aria-hidden />
                {stopping ? "Stopping…" : "Stop"}
              </button>
            ) : (
              <button
                type="submit"
                disabled={!draft.trim() || sending}
                className="inline-flex items-center gap-1.5 rounded bg-zinc-100 px-3 py-1 font-medium text-zinc-900 hover:bg-white disabled:opacity-40"
              >
                <Send className="h-3 w-3" aria-hidden />
                Send
              </button>
            )}
          </div>
        </form>
      )}
    </div>
  );
}
