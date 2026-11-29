"use client";

import { Check, X } from "lucide-react";
import type {
  ChangeNote,
  FileChangeView,
  HunkView,
  ProposalView,
  Verification,
} from "@/lib/agentEvents";

/** One accept or reject decision: every undecided Hunk, or the listed ones. */
export type Decision = { accept: "all" | string[]; reject: "all" | string[] };

type Props = {
  proposal: Pick<ProposalView, "files" | "notes" | "verification" | "undecided">;
  /** Review is disabled while a Turn runs or a decision is being applied. */
  disabled: boolean;
  disabledReason: string | null;
  onDecide: (decision: Decision) => void;
  onOpenLocation: (path: string, line: number) => void;
};

const UNVERIFIED: Record<string, string> = {
  tex_unavailable: "TeX was not found",
  no_root_file: "the project has no Root file",
  timeout: "the check ran out of time",
  masked: "an earlier error stops the compile before the changed text",
  cancelled: "the check was stopped",
};

function plural(count: number, word: string): string {
  return `${count} ${word}${count === 1 ? "" : "s"}`;
}

function verificationLine(v: Verification): string {
  if (v.verdict === "clean") return "Compiles with no new errors.";
  if (v.verdict === "regressed") {
    const first = v.new[0];
    const where = first?.file ? ` at ${first.file}${first.line ? `:${first.line}` : ""}` : "";
    const head = `${plural(v.new.length, "new problem")} after the change`;
    return first ? `${head}: ${first.message.replace(/\.$/, "")}${where}.` : `${head}.`;
  }
  if (v.verdict === "unverified") {
    const why = (v.reason && UNVERIFIED[v.reason]) || "the check did not run";
    return `Not compile-checked: ${why}.`;
  }
  return "Nothing to check.";
}

/** A note on the change in plain words; destructive ones are worth reading before accepting. */
export function noteText(note: ChangeNote): string {
  const before = note.before ?? "";
  const after = note.after ?? "";
  switch (note.kind) {
    case "heading_removed":
      return `Removes the heading “${before}”.`;
    case "heading_renamed":
      return `Renames the heading “${before}” to “${after}”.`;
    case "heading_added":
      return `Adds the heading “${after}”.`;
    case "input_removed":
      return `Removes \\input{${before}}.`;
    case "input_added":
      return `Adds \\input{${after}}.`;
    case "label_removed":
      return note.dangling_refs
        ? `Removes the label ${before}; ${plural(note.dangling_refs, "reference")} still ` +
            `point to it.`
        : `Removes the label ${before}.`;
    case "package_added":
      return `Adds the package ${after}.`;
    case "package_removed":
      return `Removes the package ${before}.`;
    case "documentclass_changed":
      return `Changes the document class from ${before} to ${after}.`;
    case "preamble_changed":
      return "Changes the preamble.";
    case "file_created":
      return `Creates ${note.path}.`;
    case "file_deleted":
      return `Deletes ${note.path}.`;
    case "not_included":
      return `${note.path} is not included from the Root file, so the compile does not check it.`;
    case "bib_entry_added":
      return `Adds the bibliography entry ${after}. Check that this work exists before accepting.`;
    case "wrapper_stripped":
      return `Removed document wrappers from ${note.path}.`;
    case "equation_no_relation":
      return `A new equation in ${note.path} has no relation sign such as =.`;
  }
}

function hunkLine(hunk: HunkView): number {
  return Math.max(hunk.old_start, 1);
}

function HunkBlock({
  file,
  hunk,
  disabled,
  disabledReason,
  onDecide,
  onOpenLocation,
}: {
  file: FileChangeView;
  hunk: HunkView;
} & Omit<Props, "proposal">) {
  const line = hunkLine(hunk);
  return (
    <div
      role="group"
      aria-label={`Change at ${file.path} line ${line}`}
      className="overflow-hidden rounded border border-zinc-800"
    >
      <div className="flex items-center gap-2 bg-zinc-900 px-2 py-1 text-[11px] text-zinc-500">
        <button
          type="button"
          onClick={() => onOpenLocation(file.path, line)}
          className="min-w-0 flex-1 truncate text-left hover:text-zinc-300 hover:underline"
          title={`Open ${file.path} at line ${line}`}
        >
          {hunk.old_lines.length ? `Line ${line}` : `After line ${hunk.old_start}`}
          {hunk.origin === "host" && " · added by PrismTeX"}
        </button>
        <button
          type="button"
          disabled={disabled}
          title={disabledReason ?? "Write this change to the file"}
          onClick={() => onDecide({ accept: [hunk.id], reject: [] })}
          className="inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-emerald-300 hover:bg-emerald-950/60 disabled:opacity-40"
        >
          <Check className="h-3 w-3" aria-hidden />
          Accept
        </button>
        <button
          type="button"
          disabled={disabled}
          title={disabledReason ?? "Drop this change"}
          onClick={() => onDecide({ accept: [], reject: [hunk.id] })}
          className="inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-zinc-300 hover:bg-zinc-800 disabled:opacity-40"
        >
          <X className="h-3 w-3" aria-hidden />
          Reject
        </button>
      </div>
      <pre className="overflow-x-auto whitespace-pre-wrap break-words font-mono text-[12px] leading-relaxed">
        {hunk.old_lines.map((text, i) => (
          <div key={`o${i}`} className="bg-red-950/40 px-2 text-red-200">
            <span className="select-none text-red-400/70">− </span>
            {text}
          </div>
        ))}
        {hunk.new_lines.map((text, i) => (
          <div key={`n${i}`} className="bg-emerald-950/40 px-2 text-emerald-100">
            <span className="select-none text-emerald-400/70">+ </span>
            {text}
          </div>
        ))}
      </pre>
    </div>
  );
}

/** The open Proposal: each undecided Hunk with its old and new lines, to accept or reject. */
export function ProposalCard({ proposal, disabled, disabledReason, onDecide, onOpenLocation }: Props) {
  const undecided = new Set(proposal.undecided);
  const files = proposal.files
    .map((file) => ({ file, hunks: file.hunks.filter((h) => undecided.has(h.id)) }))
    .filter((entry) => entry.hunks.length > 0);
  const count = files.reduce((n, entry) => n + entry.hunks.length, 0);
  return (
    <section
      aria-label="Proposed changes"
      className="flex flex-col gap-2 rounded-md border border-sky-900/60 bg-sky-950/20 p-2"
    >
      <div className="flex items-center gap-2">
        <h3 className="min-w-0 flex-1 text-xs font-medium text-zinc-200">
          {plural(count, "proposed change")}
        </h3>
        <button
          type="button"
          disabled={disabled}
          title={disabledReason ?? "Write every change to the files"}
          onClick={() => onDecide({ accept: "all", reject: [] })}
          className="rounded bg-emerald-200 px-2 py-0.5 text-xs font-medium text-emerald-950 hover:bg-emerald-100 disabled:opacity-40"
        >
          Accept all
        </button>
        <button
          type="button"
          disabled={disabled}
          title={disabledReason ?? "Drop every change"}
          onClick={() => onDecide({ accept: [], reject: "all" })}
          className="rounded border border-zinc-600 px-2 py-0.5 text-xs text-zinc-200 hover:bg-zinc-800 disabled:opacity-40"
        >
          Reject all
        </button>
      </div>
      <p className="text-[11px] text-zinc-400">{verificationLine(proposal.verification)}</p>
      {proposal.notes.length > 0 && (
        <ul className="list-disc space-y-0.5 pl-4 text-[11px] text-amber-200">
          {proposal.notes.map((note, i) => (
            <li key={i}>{noteText(note)}</li>
          ))}
        </ul>
      )}
      {files.map(({ file, hunks }) => (
        <div key={file.path} className="flex flex-col gap-1.5">
          <div className="flex items-center gap-2 text-[11px] text-zinc-400">
            <span className="min-w-0 flex-1 truncate font-medium text-zinc-300" title={file.path}>
              {file.path}
              {file.op !== "modify" && ` (${file.op === "create" ? "new file" : "deleted"})`}
            </span>
            <span className="text-emerald-400">+{file.added}</span>
            <span className="text-red-400">−{file.removed}</span>
          </div>
          {hunks.map((hunk) => (
            <HunkBlock
              key={hunk.id}
              file={file}
              hunk={hunk}
              disabled={disabled}
              disabledReason={disabledReason}
              onDecide={onDecide}
              onOpenLocation={onOpenLocation}
            />
          ))}
        </div>
      ))}
    </section>
  );
}
