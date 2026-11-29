"""Guided recipes: remove, rename, insert and cite, planned by the host (agent design §4.3)."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import pytest

from prismtex.agent import EditorContext, Selection, TurnOutcome, TurnRequest, testing
from prismtex.agent.context import PromptSet
from prismtex.agent.events import Envelope
from prismtex.agent.latex import parse_bib_entry
from prismtex.agent.profiles.locate import Plan, locate, parse_new_title
from prismtex.agent.profiles.protocol import bibtex_block
from prismtex.agent.profiles.recipes import BIBTEX_OUTPUT, ground_entry, renamed_heading
from prismtex.agent.proposals import Proposal
from prismtex.agent.providers import ModelCall, TextBlock, catalog
from prismtex.agent.providers.fake import FakeModel, Step, say, step
from prismtex.agent.staging import Staging, capture_base
from prismtex.agent.threads import ThreadMemory
from prismtex.layout import DataLayout
from prismtex.outline import build_outline
from prismtex.workspace import ProjectStore

QWEN = catalog.spec("ollama:qwen3:4b-instruct-2507-q4_K_M")


def proposal_of(outcome: TurnOutcome) -> Proposal:
    assert isinstance(outcome.proposal, Proposal), outcome.summary
    return outcome.proposal


def text_of(call: ModelCall, index: int = -1) -> str:
    block = call.messages[index].blocks[0]
    assert isinstance(block, TextBlock)
    return block.text


def block(text: str, prose: str = "") -> Step:
    return step(say(f"<<<REPLACEMENT\n{text}\nREPLACEMENT>>>\n{prose}".rstrip("\n")))


async def run_turn(
    tmp_path: Path,
    script: list[Step],
    message: str,
    *,
    fixture: str | Mapping[str, str] = "paper",
    lines: tuple[str, int, int] | None = None,
) -> tuple[TurnOutcome, list[Envelope], FakeModel, testing.TestEnv]:
    model = FakeModel(script, spec=QWEN)
    agent, env = testing.make_test_agent(tmp_path, model=model, fixture=fixture, profile="guided")
    async with agent:
        editor = None
        if lines is not None:
            path, first, last = lines
            version = env.store.read(env.pid, path).version
            editor = EditorContext(path, version, selection=Selection(first, 1, last + 1, 1))
        handle = await agent.submit(TurnRequest(env.pid, message, editor=editor))
        events = [e async for e in handle.events()]
        outcome = await handle.outcome()
    return outcome, events, model, env


# -- remove ----------------------------------------------------------------------------


@pytest.mark.anyio
async def test_remove_section_recipe_proposes_input_removal_with_no_model_step(tmp_path: Path):
    model = FakeModel([], spec=QWEN)
    agent, env = testing.make_test_agent(
        tmp_path, model=model, fixture="resume_modular", profile="guided"
    )
    async with agent:
        outcome = await (
            await agent.submit(
                TurnRequest(env.pid, "Remove the Skills section from my resume entirely.")
            )
        ).outcome()
    assert model.calls == []
    assert outcome.outcome == "proposed" and outcome.verdict == "clean"
    proposal = proposal_of(outcome)
    [change] = proposal.files
    [hunk] = change.hunks
    assert change.path == "main.tex" and hunk.old_lines == ("\\input{sections/skills}",)
    assert hunk.new_lines == ()
    assert [n.kind for n in proposal.notes] == ["input_removed"]


@pytest.mark.anyio
async def test_remove_inline_section_deletes_heading_to_end_line_and_counts_dangling_refs(
    tmp_path: Path,
) -> None:
    outcome, _, model, env = await run_turn(tmp_path, [], "Delete the Introduction section.")
    assert model.calls == []
    proposal = proposal_of(outcome)
    [change] = proposal.files
    [hunk] = change.hunks
    main = env.read("main.tex").decode().split("\n")
    assert change.path == "main.tex" and hunk.old_start == 7
    assert hunk.old_lines == tuple(main[6:11]) and hunk.new_lines == ()
    assert hunk.old_lines[0] == "\\section{Introduction}\\label{sec:intro}"
    notes = {n.kind: n for n in proposal.notes}
    assert set(notes) == {"heading_removed", "label_removed"}
    assert notes["heading_removed"].before == "\\section{Introduction}"
    assert notes["label_removed"].dangling_refs == 1  # the Conclusion still refers to it
    assert "(1 reference to it remains)" in outcome.summary
    assert outcome.reply == "Removed the Introduction section (main.tex lines 7-11)."


@pytest.mark.anyio
async def test_remove_of_a_part_of_a_paragraph_is_a_rewrite(tmp_path: Path) -> None:
    script = [block("We propose a method that is simpler.")]
    outcome, _, model, _ = await run_turn(
        tmp_path, script, "Remove the part about consideration", lines=("main.tex", 9, 9)
    )
    assert len(model.calls) == 1
    [change] = proposal_of(outcome).files
    [hunk] = change.hunks
    assert hunk.new_lines == ("We propose a method that is simpler.",)


# -- rename ----------------------------------------------------------------------------

RENAMED_DOC = (
    "\\documentclass{article}\n"
    "\\begin{document}\n"
    "\\section{Introduction}\n"
    "We study graphs, as Section~\\ref{sec:method} explains.\n"
    "\n"
    "\\section[Meth.]{Method}\\label{sec:method} % the core\n"
    "We aggregate neighbour features.\n"
    "\\end{document}\n"
)


@pytest.mark.anyio
async def test_rename_section_rewrites_only_the_heading_and_keeps_label_and_short_title(
    tmp_path: Path,
) -> None:
    outcome, _, model, _ = await run_turn(
        tmp_path,
        [],
        'Rename the Method section to "Our Approach".',
        fixture={"main.tex": RENAMED_DOC},
    )
    assert model.calls == []
    proposal = proposal_of(outcome)
    [change] = proposal.files
    [hunk] = change.hunks
    assert (hunk.old_start, hunk.old_lines, hunk.new_lines) == (
        6,
        ("\\section[Meth.]{Method}\\label{sec:method} % the core",),
        ("\\section[Meth.]{Our Approach}\\label{sec:method} % the core",),
    )
    [note] = proposal.notes
    assert (note.kind, note.before, note.after) == (
        "heading_renamed",
        "\\section{Method}",
        "\\section{Our Approach}",
    )
    assert outcome.verdict == "clean"


@pytest.mark.anyio
async def test_rename_without_a_parsed_title_takes_one_step_and_keeps_the_label(
    tmp_path: Path,
) -> None:
    # The model drops the short title and the label; the host puts back all but the title.
    script = [block("\\section{Neighbour Aggregation}", "Renamed the section.")]
    outcome, events, model, _ = await run_turn(
        tmp_path,
        script,
        "Rename the Method section to something more descriptive.",
        fixture={"main.tex": RENAMED_DOC},
    )
    [call] = model.calls
    assert call.system == PromptSet.load().text("guided_rewrite")
    assert '<region file="main.tex" lines="6-6">' in text_of(call)
    [region] = [e.data for e in events if e.type == "region"]
    assert (region["start_line"], region["end_line"], region["kind"]) == (6, 6, "section")
    [change] = proposal_of(outcome).files
    [hunk] = change.hunks
    assert hunk.new_lines == (
        "\\section[Meth.]{Neighbour Aggregation}\\label{sec:method} % the core",
    )
    assert outcome.reply == "Renamed the section."


@pytest.mark.anyio
async def test_a_new_title_that_names_another_section_still_renames_the_one_asked_for(
    tmp_path: Path,
) -> None:
    outcome, _, model, _ = await run_turn(
        tmp_path, [], "Rename the Method section to Introduction", fixture={"main.tex": RENAMED_DOC}
    )
    assert model.calls == []
    [change] = proposal_of(outcome).files
    [hunk] = change.hunks
    assert hunk.new_lines == ("\\section[Meth.]{Introduction}\\label{sec:method} % the core",)


def test_recipe_shapes_need_a_whole_section_or_a_heading(tmp_path: Path) -> None:
    layout = DataLayout(tmp_path / "data")
    layout.ensure()
    store = ProjectStore(layout)
    pid = testing.seed(store, {"main.tex": RENAMED_DOC})
    staging, _ = Staging.open(capture_base(store, pid, None), None)
    outline = build_outline(lambda p: staging.read(p).text, staging.paths(), "main.tex")
    memory = ThreadMemory("th_1", (), None, (), ())

    def action(message: str) -> str:
        found = locate(staging, outline, TurnRequest(pid, message), memory, ())
        assert isinstance(found, Plan), message
        return found.action

    assert action("Remove the Method section") == "remove"
    assert action("Remove the first paragraph of the Method section") == "rewrite"
    assert action("Delete the table in the Method section") == "rewrite"
    assert action("Rename the Method section to Approach") == "rename"
    assert action("Rename Method to Approach") == "rename"
    assert action("Rename the variable x to y in the Method section") == "rewrite"


def test_new_title_is_parsed_from_the_end_of_the_message_or_a_quoted_phrase() -> None:
    assert parse_new_title("Rename the Method section to Approach") == "Approach"
    assert parse_new_title("Rename the Method section to Our Approach.") == "Our Approach"
    assert parse_new_title('Rename the Method section to "Results and Discussion".') == (
        "Results and Discussion"
    )
    assert parse_new_title("Rename the section about getting to market to Strategy") == "Strategy"
    assert parse_new_title("Rename Methods to R&D, please") == "R&D"
    assert parse_new_title("Rename the Method section") is None
    assert parse_new_title("Rename the Method section to something more descriptive") is None
    assert parse_new_title("Rename the intro to be shorter") is None


def test_renamed_heading_keeps_star_short_title_label_and_comment() -> None:
    line = "\\section*[Short]{Old \\emph{title}\\label{sec:x}} % keep"
    assert renamed_heading(line, "New") == "\\section*[Short]{New\\label{sec:x}} % keep"
    assert (
        renamed_heading("\\subsection{A}\\label{a}", "R&D_2") == "\\subsection{R\\&D\\_2}\\label{a}"
    )
    assert renamed_heading("\\subsection{A}", "$k$-NN") == "\\subsection{$k$-NN}"
    assert renamed_heading("\\section{A title that goes on", "B") is None  # a title over two lines
    assert renamed_heading("Plain text.", "B") is None


# -- insert ----------------------------------------------------------------------------

TABLE = (
    "\\begin{table}[h]\n"
    "\\centering\n"
    "\\begin{tabular}{lr}\n"
    "\\toprule\n"
    "Pooling & Score \\\\\n"
    "\\midrule\n"
    "Sum & -- \\\\\n"
    "\\bottomrule\n"
    "\\end{tabular}\n"
    "\\end{table}"
)


@pytest.mark.anyio
async def test_add_table_inserts_at_the_end_of_the_section_and_ensures_booktabs(
    tmp_path: Path,
) -> None:
    outcome, events, model, _ = await run_turn(
        tmp_path,
        [block(TABLE, "Added a table.")],
        "Add a table of pooling choices to the Method section",
    )
    [call] = model.calls
    assert '<region file="sections/method.tex" after="3">\n\n</region>' in text_of(call)
    [region] = [e.data for e in events if e.type == "region"]
    assert (region["path"], region["start_line"], region["end_line"], region["kind"]) == (
        "sections/method.tex",
        4,
        3,
        "insertion",
    )
    proposal = proposal_of(outcome)
    method = next(c for c in proposal.files if c.path == "sections/method.tex")
    [hunk] = method.hunks
    assert hunk.old_lines == () and hunk.new_lines == ("", *TABLE.split("\n"))
    assert hunk.origin == "model"
    main = next(c for c in proposal.files if c.path == "main.tex")
    [host] = main.hunks
    assert (host.origin, host.new_lines) == ("host", ("\\usepackage{booktabs}",))
    assert [(n.kind, n.after, n.origin) for n in proposal.notes] == [
        ("package_added", "booktabs", "host")
    ]


# -- cite ------------------------------------------------------------------------------

UNWIRED = (
    "\\documentclass{article}\n"
    "\\begin{document}\n"
    "\\section{Introduction}\n"
    "Message passing networks predict molecular properties.\n"
    "\n"
    "\\section{Conclusion}\n"
    "They work well.\n"
    "\\end{document}\n"
)
PASTED = (
    "@article{gilmer2017,\n"
    "  author = {Gilmer, Justin and Schoenholz, Samuel S.},\n"
    '  title = "Neural Message Passing for Quantum Chemistry",\n'
    "  year = 2017\n"
    "}"
)


@pytest.mark.anyio
async def test_cite_recipe_uses_a_pasted_entry_and_wires_the_bibliography(tmp_path: Path) -> None:
    cited = "Message passing networks predict molecular properties \\cite{gilmer2017}."
    outcome, _, model, _ = await run_turn(
        tmp_path,
        [block(cited, "Cited the paper.")],
        f"Cite this paper in the Introduction:\n{PASTED}",
        fixture={"main.tex": UNWIRED},
    )
    [call] = model.calls  # the entry was pasted, so no Step writes one
    assert call.system == PromptSet.load().text("guided_rewrite")
    assert "<cite_key>\ngilmer2017\n</cite_key>" in text_of(call)
    proposal = proposal_of(outcome)
    bib = next(c for c in proposal.files if c.path == "refs.bib")
    assert bib.op == "create" and bib.new_text == PASTED + "\n"
    main = next(c for c in proposal.files if c.path == "main.tex")
    model_hunks = [h for h in main.hunks if h.origin == "model"]
    host_hunks = [h for h in main.hunks if h.origin == "host"]
    assert [h.new_lines for h in model_hunks] == [(cited,)]
    assert [h.new_lines for h in host_hunks] == [
        ("\\bibliographystyle{plain}", "\\bibliography{refs}")
    ]
    entry = next(n for n in proposal.notes if n.kind == "bib_entry_added")
    assert (entry.path, entry.after, entry.origin) == ("refs.bib", "gilmer2017", "host")
    assert outcome.reply == "Cited the paper."


MODEL_ENTRY = (
    "Here is the entry.\n"
    "```bibtex\n"
    "<<<BIBTEX\n"
    "@inproceedings{gilmer2017,\n"
    "  author = {Gilmer, Justin and Schoenholz, Samuel S. and Riley, Patrick F.},\n"
    "  title = {Neural Message Passing for Quantum Chemistry},\n"
    "  booktitle = {International Conference on Machine Learning},\n"
    "  year = {2017},\n"
    "  doi = {10.5555/3305381.3305512},\n"
    "}\n"
    "</BIBTEX>>>\n"
    "```"
)
GROUNDED = (
    "@inproceedings{gilmer2017,",
    "  author = {Gilmer and Schoenholz and others},",
    "  year = {2017},",
    "}",
)


@pytest.mark.anyio
async def test_cite_recipe_flags_a_model_written_entry_bib_entry_added(tmp_path: Path) -> None:
    cited = "Graph neural networks learn from structured data \\cite{gilmer2017}."
    outcome, events, model, _ = await run_turn(
        tmp_path,
        [step(say(MODEL_ENTRY)), block(cited, "Added the citation.")],
        "Cite the message passing paper by Gilmer and Schoenholz from 2017 here.",
        lines=("main.tex", 8, 8),
    )
    entry_call, rewrite_call = model.calls
    assert entry_call.system == PromptSet.load().text("bibtex")
    assert entry_call.max_output_tokens == BIBTEX_OUTPUT and entry_call.tools == ()
    assert text_of(entry_call).endswith(
        "<request>\nCite the message passing paper by Gilmer and Schoenholz from 2017 here.\n"
        "</request>"
    )
    assert "<cite_key>\ngilmer2017\n</cite_key>" in text_of(rewrite_call)
    proposal = proposal_of(outcome)
    bib = next(c for c in proposal.files if c.path == "refs.bib")
    [bib_hunk] = bib.hunks
    assert bib_hunk.new_lines == ("", *GROUNDED) and bib_hunk.origin == "model"
    entry = next(n for n in proposal.notes if n.kind == "bib_entry_added")
    assert (entry.after, entry.origin) == ("gilmer2017", "model")
    assert "written by the model; check it" in outcome.summary
    # Nothing the request did not give reaches the entry, and the reply says what was left out.
    assert outcome.reply == (
        "Added the citation.\n"
        "The new bibliography entry gilmer2017 holds only what the request gives: "
        "it leaves out the title, booktitle and doi fields and 1 author."
    )
    tokens = "".join(e.data["delta"] for e in events if e.type == "token")
    assert "@inproceedings" not in tokens and "Here is the entry" not in tokens


@pytest.mark.anyio
async def test_a_follow_up_after_a_citation_rewrites_the_cited_text_not_the_entry(
    tmp_path: Path,
) -> None:
    cited = "Graph neural networks learn from structured data \\cite{gilmer2017}."
    shorter = "Graph networks learn from structure \\cite{gilmer2017}."
    script = [step(say(MODEL_ENTRY)), block(cited), block(shorter)]
    model = FakeModel(script, spec=QWEN)
    agent, env = testing.make_test_agent(tmp_path, model=model, fixture="paper", profile="guided")
    async with agent:
        version = env.store.read(env.pid, "main.tex").version
        editor = EditorContext("main.tex", version, selection=Selection(8, 1, 9, 1))
        message = "Cite the message passing paper by Gilmer and Schoenholz from 2017 here."
        first = await (await agent.submit(TurnRequest(env.pid, message, editor=editor))).outcome()
        handle = await agent.submit(
            TurnRequest(env.pid, "Make it shorter", thread_id=first.thread_id)
        )
        events = [e async for e in handle.events()]
        await handle.outcome()
    regions = [(e.data["path"], e.data["start_line"]) for e in events if e.type == "region"]
    assert regions == [("main.tex", 8)]


@pytest.mark.anyio
async def test_cite_recipe_reuses_a_key_the_message_names_with_no_entry_step(
    tmp_path: Path,
) -> None:
    cited = "Graph neural networks learn from structured data \\cite{kipf2017}."
    outcome, _, model, _ = await run_turn(
        tmp_path,
        [block(cited)],
        "Cite kipf2017 here.",
        lines=("main.tex", 8, 8),
    )
    [call] = model.calls
    assert "<cite_key>\nkipf2017\n</cite_key>" in text_of(call)
    [change] = proposal_of(outcome).files
    assert change.path == "main.tex"
    [hunk] = change.hunks
    assert hunk.new_lines == (cited,)


@pytest.mark.anyio
async def test_a_named_key_in_a_bib_file_the_document_never_reads_gets_it_wired(
    tmp_path: Path,
) -> None:
    cited = "Message passing networks predict molecular properties \\cite{gilmer2017}."
    outcome, _, model, _ = await run_turn(
        tmp_path,
        [block(cited)],
        "Cite gilmer2017 in the Introduction.",
        fixture={"main.tex": UNWIRED, "refs.bib": PASTED + "\n"},
    )
    assert len(model.calls) == 1
    proposal = proposal_of(outcome)
    [main] = proposal.files  # the entry is there already: refs.bib does not change
    host = [h.new_lines for h in main.hunks if h.origin == "host"]
    assert host == [("\\bibliographystyle{plain}", "\\bibliography{refs}")]


@pytest.mark.anyio
async def test_cite_rewrite_that_leaves_out_the_key_is_reasked_once_then_no_change(
    tmp_path: Path,
) -> None:
    plain = "Graph neural networks learn from structured graphs."
    outcome, _, model, _ = await run_turn(
        tmp_path,
        [block(plain), block(plain)],
        f"Cite this here: {PASTED.replace(chr(10), ' ')}",
        lines=("main.tex", 8, 8),
    )
    assert len(model.calls) == 2
    assert "\\cite{gilmer2017}" in text_of(model.calls[1])
    assert (outcome.outcome, outcome.proposal) == ("no_change", None)  # no entry without its cite


@pytest.mark.anyio
async def test_cite_request_that_names_no_work_is_a_question_back(tmp_path: Path) -> None:
    script = [step(say("Which paper should I cite? Give its authors and title."))]
    outcome, _, model, env = await run_turn(
        tmp_path, script, "Add a citation here.", lines=("main.tex", 8, 8)
    )
    assert len(model.calls) == 1
    assert (outcome.outcome, outcome.reply) == (
        "clarify",
        "Which paper should I cite? Give its authors and title.",
    )
    assert [p for _, p in env.compiler.calls].count("proposal") == 0


@pytest.mark.anyio
async def test_a_model_entry_under_a_taken_key_reuses_that_entry_when_its_facts_agree(
    tmp_path: Path,
) -> None:
    same = (
        "<<<BIBTEX\n"
        "@article{kipf2017,\n  author = {Kipf, Thomas and Welling, Max},\n  year = {2017},\n}\n"
        "BIBTEX>>>"
    )
    cited = "Graph neural networks learn from structured data \\cite{kipf2017}."
    outcome, _, model, _ = await run_turn(
        tmp_path,
        [step(say(same)), block(cited)],
        "Cite the paper by Kipf and Welling from 2017 here.",
        lines=("main.tex", 8, 8),
    )
    assert "<cite_key>\nkipf2017\n</cite_key>" in text_of(model.calls[1])
    assert [c.path for c in proposal_of(outcome).files] == ["main.tex"]  # no second entry


@pytest.mark.anyio
async def test_a_model_entry_under_a_taken_key_gets_a_free_key_when_its_facts_differ(
    tmp_path: Path,
) -> None:
    other = (
        "<<<BIBTEX\n@article{kipf2017,\n  author = {Kipf, Thomas},\n  year = {2018},\n}\nBIBTEX>>>"
    )
    cited = "Graph neural networks learn from structured data \\cite{kipf2017a}."
    outcome, _, model, _ = await run_turn(
        tmp_path,
        [step(say(other)), block(cited)],
        "Cite the 2018 paper by Kipf here.",
        lines=("main.tex", 8, 8),
    )
    assert "<cite_key>\nkipf2017a\n</cite_key>" in text_of(model.calls[1])
    bib = next(c for c in proposal_of(outcome).files if c.path == "refs.bib")
    [hunk] = bib.hunks
    assert hunk.new_lines == (
        "",
        "@article{kipf2017a,",
        "  author = {Kipf},",
        "  year = {2018},",
        "}",
    )


AMBIGUOUS = (
    "\\documentclass{article}\n"
    "\\begin{document}\n"
    "\\section{Results}\n"  # 3
    "First results.\n"
    "\n"
    "\\section{Experiments}\n"
    "\\subsection{Results}\n"  # 7
    "Second results.\n"
    "\\end{document}\n"
)


@pytest.mark.anyio
async def test_ambiguous_section_name_gives_clarify_with_the_candidates(tmp_path: Path) -> None:
    outcome, _, model, env = await run_turn(
        tmp_path, [], "Remove the Results section", fixture={"main.tex": AMBIGUOUS}
    )
    assert model.calls == [] and env.compiler.calls == []
    assert (outcome.outcome, outcome.reply) == (
        "clarify",
        "Which section do you mean: \\section{Results} (main.tex line 3) or "
        "\\subsection{Results} (main.tex line 7)? Select it, or name it by its label or number.",
    )


def test_ground_entry_keeps_only_what_the_message_gives() -> None:
    entry = parse_bib_entry(bibtex_block(MODEL_ENTRY) or "")
    grounded = ground_entry(
        entry, "Cite the message passing paper by Gilmer and Schoenholz from 2017 here."
    )
    assert grounded.text is not None and tuple(grounded.text.split("\n")) == GROUNDED
    assert grounded.dropped == ("title", "booktitle", "doi")
    assert grounded.dropped_authors == 1
    message = (
        "Cite Justin Gilmer, Neural Message Passing for Quantum Chemistry, ICML 2017, "
        "https://doi.org/10.5555/3305381.3305512"
    )
    full = ground_entry(entry, message)
    assert full.text is not None
    assert "author = {Gilmer, Justin and others}" in full.text
    assert "title = {Neural Message Passing for Quantum Chemistry}" in full.text
    assert "doi = {10.5555/3305381.3305512}" in full.text
    assert full.dropped == ("booktitle",)
    # With no author, title or identifier left, there is no entry to add.
    assert ground_entry(entry, "Cite the paper from 2017.").text is None


def test_bibtex_block_tolerates_prose_fences_and_drifted_markers() -> None:
    entry = "@misc{a1,\n  title = {T},\n}"
    assert bibtex_block(f"<<<BIBTEX\n{entry}\nBIBTEX>>>") == entry
    assert bibtex_block(f"Sure:\n<<<BIBTEX\n```bibtex\n{entry}\n```\n</BIBTEX>>") == entry
    assert bibtex_block(f"<<<BIBTEX\n{entry}\n</BIBTEX>") == entry
    assert bibtex_block(f"<<<BIBTEX\n{entry}") == entry  # never closed: the rest is the body
    assert bibtex_block(f"```bibtex\n{entry}\n```\nThat is the entry.") == entry  # no markers
    assert bibtex_block("Which paper do you mean?") is None
