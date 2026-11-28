"""The JSON shapes of the agent API, field for field as agent design §10.3.

Request bodies convert to the agent's requests (`to_request`); response
models are built from the agent's records (`of`), mostly through the
`to_dict` the record already has, so the wire shape has one definition.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from prismtex.agent import (
    EditorContext,
    ProfileName,
    ResolveRequest,
    ResolveResult,
    Selection,
    TurnRequest,
)
from prismtex.agent import Outcome as OutcomeName
from prismtex.agent import TurnStatus as TurnStatusName
from prismtex.agent import Verdict as VerdictName
from prismtex.agent.engine import MAX_BUFFER_BYTES, MAX_MESSAGE_CHARS
from prismtex.agent.proposals import BaseSource, FileOp, NoteKind, Origin
from prismtex.agent.proposals import Proposal as AgentProposal
from prismtex.agent.providers import HealthReport as AgentHealthReport
from prismtex.agent.providers import ModelInfo as AgentModelInfo
from prismtex.agent.providers import ProviderName
from prismtex.agent.reader import AgentState as AgentStateRecord
from prismtex.agent.reader import proposal_view
from prismtex.agent.threads import TITLE_CHARS
from prismtex.agent.types import StaleReason, TurnState
from prismtex.agent.verify import Severity, UnverifiedReason

# -- requests --------------------------------------------------------------------------


class SelectionBody(BaseModel):
    """1-based lines and code-point columns; `end_col` is exclusive."""

    start_line: int = Field(ge=1)
    start_col: int = Field(ge=1)
    end_line: int = Field(ge=1)
    end_col: int = Field(ge=1)


class EditorBody(BaseModel):
    """The editor's file. `buffer` is its unsaved LF text, sent only when it is dirty."""

    path: str = Field(min_length=1, max_length=4096)
    version: str = Field(min_length=1, max_length=128)
    cursor_line: int | None = Field(default=None, ge=1)
    selection: SelectionBody | None = None
    buffer: str | None = None

    @field_validator("buffer")
    @classmethod
    def _buffer_fits(cls, value: str | None) -> str | None:
        if value is not None and len(value.encode("utf-8", "surrogatepass")) > MAX_BUFFER_BYTES:
            raise ValueError("The editor buffer is larger than 2 MiB.")
        return value

    def to_context(self) -> EditorContext:
        selection = self.selection
        return EditorContext(
            path=self.path,
            version=self.version,
            cursor_line=self.cursor_line,
            selection=(
                Selection(
                    selection.start_line,
                    selection.start_col,
                    selection.end_line,
                    selection.end_col,
                )
                if selection is not None
                else None
            ),
            buffer=self.buffer,
        )


class TurnBody(BaseModel):
    """`POST /api/projects/{id}/turns`. `thread_id` null starts a new Thread."""

    message: str = Field(min_length=1, max_length=MAX_MESSAGE_CHARS)
    thread_id: str | None = Field(default=None, max_length=128)
    editor: EditorBody | None = None
    model: str | None = Field(default=None, min_length=1, max_length=512)
    profile: ProfileName | None = None

    def to_request(self, project_id: str) -> TurnRequest:
        return TurnRequest(
            project_id=project_id,
            message=self.message,
            thread_id=self.thread_id,
            editor=self.editor.to_context() if self.editor is not None else None,
            model=self.model,
            profile=self.profile,
        )


HunkIds = Literal["all"] | list[str]


class ResolveBody(BaseModel):
    """Accept and reject Hunks in one call: `"all"` or a list of Hunk ids for each."""

    accept: HunkIds = Field(default_factory=list[str])
    reject: HunkIds = Field(default_factory=list[str])
    base_versions: dict[str, str] = Field(default_factory=dict[str, str])

    def to_request(self, project_id: str, proposal_id: str) -> ResolveRequest:
        return ResolveRequest(
            project_id=project_id,
            proposal_id=proposal_id,
            accept=_decision(self.accept),
            reject=_decision(self.reject),
            base_versions=dict(self.base_versions),
        )


def _decision(ids: HunkIds) -> Literal["all"] | frozenset[str]:
    return "all" if ids == "all" else frozenset(ids)


class AgentSettingsPatch(BaseModel):
    """`PATCH .../agent/settings`: only the fields present change; null means the default."""

    model: str | None = Field(default=None, min_length=1, max_length=512)
    profile: ProfileName | None = None
    auto_accept: bool = False


class ThreadCreate(BaseModel):
    title: str | None = Field(default=None, min_length=1, max_length=TITLE_CHARS)


class ThreadRename(BaseModel):
    title: str = Field(min_length=1, max_length=TITLE_CHARS)


# -- Turns -----------------------------------------------------------------------------


class TurnStarted(BaseModel):
    turn_id: str
    thread_id: str
    events_url: str


class CancelResult(BaseModel):
    cancelled: bool


class UsageOut(BaseModel):
    steps: int
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int
    cache_write_tokens: int
    cost_usd: float
    estimated: bool


class ErrorInfoOut(BaseModel):
    code: str
    message: str
    retryable: bool


class TurnView(BaseModel):
    """`GET .../turns/{turn_id}`; `events` only with `trace=true`."""

    turn_id: str
    thread_id: str
    state: TurnState
    status: TurnStatusName | None
    outcome: OutcomeName | None
    verdict: VerdictName | None
    summary: str | None
    reply: str
    model: str
    profile: ProfileName
    started_at: str
    finished_at: str | None
    usage: UsageOut
    proposal_id: str | None
    error: ErrorInfoOut | None
    events: list[dict[str, Any]] | None = None


# -- Proposals -------------------------------------------------------------------------


class HunkView(BaseModel):
    id: str
    old_start: int
    old_lines: list[str]
    new_lines: list[str]
    origin: Origin


class FileChangeView(BaseModel):
    path: str
    op: FileOp
    base_version: str | None
    base_source: BaseSource
    added: int
    removed: int
    hunks: list[HunkView]


class FileChangeFull(FileChangeView):
    """A file of the whole Proposal: `new_text` is the proposed LF text (null: a delete)."""

    new_text: str | None


class ChangeNoteView(BaseModel):
    kind: NoteKind
    path: str
    line: int | None
    before: str | None
    after: str | None
    dangling_refs: int
    origin: Origin


class DiagnosticOut(BaseModel):
    file: str | None
    line: int | None
    severity: Severity
    kind: str
    message: str
    excerpt: str | None


class VerificationView(BaseModel):
    verdict: VerdictName
    reason: UnverifiedReason | None
    rounds: int
    baseline_errors: int
    errors: int
    new: list[DiagnosticOut]
    fixed: list[DiagnosticOut]
    new_warnings: int
    host_fixes: list[str]
    pdf: bool


class _ProposalFields(BaseModel):
    id: str
    thread_id: str
    turn_ids: list[str]
    supersedes: str | None
    model: str
    profile: ProfileName
    created_at: str
    notes: list[ChangeNoteView]
    verification: VerificationView
    undecided: list[str]
    auto_accept_eligible: bool


class ProposalView(_ProposalFields):
    """A Proposal without `new_text`, cut at 256 KiB of JSON (`truncated`)."""

    files: list[FileChangeView]
    truncated: bool

    @classmethod
    def of(cls, proposal: AgentProposal, *, cap_bytes: int = 256 * 1024) -> ProposalView:
        return cls.model_validate(proposal_view(proposal, cap_bytes=cap_bytes))


class ProposalFull(_ProposalFields):
    """The whole Proposal, `new_text` included and never cut."""

    files: list[FileChangeFull]
    truncated: Literal[False] = False

    @classmethod
    def of(cls, proposal: AgentProposal) -> ProposalFull:
        whole = proposal.to_dict()
        return cls.model_validate(
            {
                **{key: whole[key] for key in _ProposalFields.model_fields},
                "files": whole["files"],
            }
        )


class StaleHunkOut(BaseModel):
    hunk_id: str
    path: str
    reason: StaleReason


class FileStateOut(BaseModel):
    """A file after `resolve`; `version` and `text` are null when it was deleted."""

    path: str
    version: str | None
    text: str | None


class ResolveResultOut(BaseModel):
    proposal_id: str
    applied: list[str]
    rejected: list[str]
    undecided: list[str]
    stale: list[StaleHunkOut]
    files: list[FileStateOut]
    checkpoint_id: str | None
    closed: bool

    @classmethod
    def of(cls, result: ResolveResult) -> ResolveResultOut:
        return cls(
            proposal_id=result.proposal_id,
            applied=list(result.applied),
            rejected=list(result.rejected),
            undecided=list(result.undecided),
            stale=[
                StaleHunkOut(hunk_id=s.hunk_id, path=s.path, reason=s.reason) for s in result.stale
            ],
            files=[FileStateOut(path=f.path, version=f.version, text=f.text) for f in result.files],
            checkpoint_id=result.checkpoint_id,
            closed=result.closed,
        )


# -- Project agent state ---------------------------------------------------------------


class AgentSettings(BaseModel):
    model: str | None
    profile: ProfileName | None
    auto_accept: bool


class ActiveTurnOut(BaseModel):
    turn_id: str
    thread_id: str
    state: TurnState


class AgentStateOut(BaseModel):
    """`GET /api/projects/{id}/agent`."""

    active_turn: ActiveTurnOut | None
    open_proposal: ProposalView | None
    settings: AgentSettings

    @classmethod
    def of(cls, state: AgentStateRecord) -> AgentStateOut:
        return cls.model_validate(state.to_dict())


# -- Threads ---------------------------------------------------------------------------


class ThreadInfo(BaseModel):
    thread_id: str
    title: str
    created_at: str
    updated_at: str
    turns: int
    last_summary: str | None


class ThreadList(BaseModel):
    threads: list[ThreadInfo]


class ThreadTurn(BaseModel):
    turn_id: str
    at: str
    message: str
    reply: str
    summary: str
    status: TurnStatusName
    outcome: OutcomeName
    verdict: VerdictName
    proposal_id: str | None
    model: str
    profile: ProfileName


class ThreadView(BaseModel):
    thread_id: str
    title: str
    turns: list[ThreadTurn]


# -- models and health -----------------------------------------------------------------


class PriceOut(BaseModel):
    """USD per million tokens."""

    input: float
    output: float
    cache_read: float
    cache_write: float


class ModelInfo(BaseModel):
    ref: str
    provider: ProviderName
    model: str
    label: str
    default_profile: ProfileName
    context_window: int
    input_cap: int | None
    max_output: int
    native_tools: bool
    paid: bool
    price: PriceOut | None
    available: bool

    @classmethod
    def of(cls, info: AgentModelInfo) -> ModelInfo:
        price = info.price
        return cls(
            ref=info.ref,
            provider=info.provider,
            model=info.model,
            label=info.label,
            default_profile=info.default_profile,
            context_window=info.context_window,
            input_cap=info.input_cap,
            max_output=info.max_output,
            native_tools=info.native_tools,
            paid=info.paid,
            price=(
                PriceOut(
                    input=price.input,
                    output=price.output,
                    cache_read=price.cache_read,
                    cache_write=price.cache_write,
                )
                if price is not None
                else None
            ),
            available=info.available,
        )


class ModelList(BaseModel):
    default_model: str | None
    models: list[ModelInfo]


class ProviderHealthOut(BaseModel):
    provider: str
    configured: bool
    reachable: bool | None
    detail: str | None


class HealthIssueOut(BaseModel):
    code: str
    message: str


class HealthReport(BaseModel):
    """`ok` says whether a Turn can start; `issues` also lists warnings that do not stop one."""

    ok: bool
    default_model: str | None
    providers: list[ProviderHealthOut]
    issues: list[HealthIssueOut]

    @classmethod
    def of(
        cls, report: AgentHealthReport, *, extra_issues: Mapping[str, str] | None = None
    ) -> HealthReport:
        issues = [HealthIssueOut(code=i.code, message=i.message) for i in report.issues]
        issues.extend(HealthIssueOut(code=c, message=m) for c, m in (extra_issues or {}).items())
        return cls(
            ok=report.ok,
            default_model=report.default_model,
            providers=[
                ProviderHealthOut(
                    provider=p.provider,
                    configured=p.configured,
                    reachable=p.reachable,
                    detail=p.detail,
                )
                for p in report.providers
            ],
            issues=issues,
        )
