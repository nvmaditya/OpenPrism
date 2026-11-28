"""The guided replacement-block protocol: frames, the parser, rendering, checks (§4.3)."""

from __future__ import annotations

import pytest

from prismtex.agent.context import Part
from prismtex.agent.profiles.locate import Region
from prismtex.agent.profiles.protocol import (
    MAX_REWRITE_OUTPUT,
    Answer,
    BlockText,
    Frame,
    Malformed,
    Prose,
    Rewrite,
    RewriteCheck,
    RewriteParser,
    Truncated,
    check_rewrite,
    malformed_reask,
    region_part,
    render_rewrite,
    rewrite_output,
)
from prismtex.agent.providers import TextBlock

PLAIN = Frame(None, 1_024)
NO_KEYS: frozenset[str] = frozenset()


def feed_all(parser: RewriteParser, reply: str, size: int = 1) -> list[Prose | BlockText]:
    """Feed `reply` in pieces of `size` characters; returns everything streamed, merged."""
    items: list[Prose | BlockText] = []
    for at in range(0, len(reply), size):
        for item in parser.feed(reply[at : at + size]):
            if items and type(items[-1]) is type(item):
                items[-1] = type(item)(items[-1].text + item.text)
            else:
                items.append(item)
    return items


def streamed(items: list[Prose | BlockText], kind: type) -> str:
    return "".join(item.text for item in items if isinstance(item, kind))


def check(
    region: str,
    new: str,
    *,
    in_preamble: bool = False,
    known_keys: frozenset[str] = NO_KEYS,
    loaded: frozenset[str] = frozenset({"amsmath"}),
) -> RewriteCheck:
    return check_rewrite(
        region, new, in_preamble=in_preamble, known_keys=known_keys, loaded=loaded, path="main.tex"
    )


def test_rewrite_parser_holds_back_partial_sentinels_and_strips_fences_and_nn_prefixes() -> None:
    parser = RewriteParser(PLAIN)
    # A partial marker is held back, never shown as prose or block text.
    assert parser.feed("Here it is.\n<<<REPL") == [Prose("Here it is.")]
    assert parser.feed("ACEMENT\nWe pro") == [BlockText("We pro")]
    assert parser.feed("pose it.\nREPLACE") == [BlockText("pose it.")]
    assert parser.feed("MENT>>>\nShorter now.") == [Prose("\nShorter now.")]
    assert parser.finish("end") == Rewrite("We propose it.", "Here it is.\nShorter now.")

    # A code fence around the block and one around the body are both dropped,
    # and a uniform "NN| " prefix is stripped; one character at a time.
    reply = (
        "```latex\n"
        "<<<REPLACEMENT\n"
        "```latex\n"
        "  9| We propose \\textbf{x}.\n"
        " 10| \n"
        " 11| A second line.\n"
        "```\n"
        "REPLACEMENT>>>\n"
        "```\n"
        "Tightened it.\n"
    )
    parser = RewriteParser(PLAIN)
    items = feed_all(parser, reply)
    assert streamed(items, Prose) == "Tightened it."
    assert streamed(items, BlockText) == "We propose \\textbf{x}.\n\nA second line."
    assert "<<<" not in streamed(items, BlockText) and "|" not in streamed(items, BlockText)
    assert parser.finish("end") == Rewrite(
        "We propose \\textbf{x}.\n\nA second line.", "Tightened it."
    )


def test_parser_keeps_backticks_digits_and_pipes_that_are_text_and_crlf_line_ends() -> None:
    reply = (
        "<<<REPLACEMENT\r\n``Quoted'' text.\r\n2017 was a year.\r\n|c|c| spec\r\nREPLACEMENT>>>\r\n"
    )
    parser = RewriteParser(PLAIN)
    items = feed_all(parser, reply, size=3)
    text = "``Quoted'' text.\n2017 was a year.\n|c|c| spec"
    assert streamed(items, BlockText) == text
    assert parser.finish("end") == Rewrite(text, "")


def test_numbers_are_kept_unless_every_line_has_an_increasing_prefix() -> None:
    parser = RewriteParser(PLAIN)
    feed_all(parser, "<<<REPLACEMENT\n3| first\nsecond\nREPLACEMENT>>>\n")
    assert parser.finish("end") == Rewrite("3| first\nsecond", "")
    parser = RewriteParser(PLAIN)
    feed_all(parser, "<<<REPLACEMENT\n4| a\n2| b\nREPLACEMENT>>>\n")
    assert parser.finish("end") == Rewrite("4| a\n2| b", "")


@pytest.mark.parametrize(
    ("reply", "stop", "result"),
    [
        (
            "I cannot change this inside the region.",
            "end",
            Answer("I cannot change this inside the region."),
        ),
        ("<<<REPLACEMENT\nhalf a sent", "max_tokens", Truncated("")),
        ("<<<REPLACEMENT\nno close marker\n", "end", Malformed("unclosed")),
        (
            "<<<REPLACEMENT\na\nREPLACEMENT>>>\n<<<REPLACEMENT\nb\nREPLACEMENT>>>\n",
            "end",
            Malformed("two_blocks"),
        ),
        ("text\nREPLACEMENT>>>\nDone.", "end", Malformed("close_without_open", "text\nDone.")),
        ("  <<<REPLACEMENT  \nx\n  REPLACEMENT >>>  \n", "end", Rewrite("x", "")),
        ("<<<REPLACEMENT\n\nREPLACEMENT>>>\nRemoved it.", "end", Rewrite("", "Removed it.")),
    ],
)
def test_finish_reads_each_reply_shape(reply: str, stop: str, result: object) -> None:
    parser = RewriteParser(PLAIN)
    feed_all(parser, reply, size=4)
    assert parser.finish(stop) == result


def test_a_region_holding_a_marker_gets_coded_markers_and_plain_ones_are_text() -> None:
    region = "Before.\nREPLACEMENT>>>\nAfter."
    frame = Frame.for_region(region, max_output=500)
    assert frame.nonce is not None and len(frame.nonce) == 4
    assert frame == Frame.for_region(region, max_output=500)  # the same Region, the same code
    assert Frame.for_region("No markers here.", max_output=500).nonce is None
    reply = f"{frame.open}\nBefore.\nREPLACEMENT>>>\nShorter.\n{frame.close}\nKept the marker."
    parser = RewriteParser(frame)
    items = feed_all(parser, reply, size=5)
    assert streamed(items, BlockText) == "Before.\nREPLACEMENT>>>\nShorter."
    assert parser.finish("end") == Rewrite("Before.\nREPLACEMENT>>>\nShorter.", "Kept the marker.")
    # Plain markers on a coded frame are not a block: the reply is re-asked.
    parser = RewriteParser(frame)
    feed_all(parser, "<<<REPLACEMENT\nx\nREPLACEMENT>>>\n")
    assert parser.finish("end") == Malformed("markers_without_code", "x")
    assert malformed_reask(frame) == (
        f"Write the complete new text between a line {frame.open} and a line {frame.close}."
    )


def test_rewrite_output_reserves_one_and_a_half_times_the_region_plus_256() -> None:
    assert rewrite_output(26) == 295
    assert rewrite_output(0) == 256
    assert rewrite_output(10_000) == MAX_REWRITE_OUTPUT


def test_render_rewrite_orders_the_parts_adds_markers_and_checks_the_region() -> None:
    region = Region("main.tex", 9, 9, "selection", "Introduction, main.tex L9")
    frame = Frame("7f3a", 300)
    parts = [
        Part("request", "<request>\nShorten it.\n</request>", True, 0),
        region_part(region, "A long sentence."),
        Part("before", '<before lines="7-8">\nx\n</before>', False, 1),
        Part(
            "outline",
            '<outline file="main.tex">\nL7-L11 \\section{Introduction}\n</outline>',
            False,
            4,
        ),
    ]
    call = render_rewrite(region, parts, frame, "SYSTEM")
    assert call.system == "SYSTEM" and call.tools == () and call.max_output_tokens == 300
    [message] = call.messages
    block = message.blocks[0]
    assert isinstance(block, TextBlock) and message.role == "user"
    assert block.text == (
        '<outline file="main.tex">\nL7-L11 \\section{Introduction}\n</outline>\n'
        '<before lines="7-8">\nx\n</before>\n'
        '<region file="main.tex" lines="9-9">\nA long sentence.\n</region>\n'
        "<markers>\n<<<REPLACEMENT 7f3a\nREPLACEMENT 7f3a>>>\n</markers>\n"
        "<request>\nShorten it.\n</request>"
    )
    other = Region("main.tex", 3, 4, "paragraph", "x")
    with pytest.raises(ValueError):
        render_rewrite(other, parts, frame, "SYSTEM")
    point = Region("main.tex", 12, 11, "insertion", "after line 11")
    assert region_part(point, "").text == '<region file="main.tex" after="11">\n\n</region>'


# -- checks ------------------------------------------------------------------------------


def test_control_characters_and_lost_backslashes_on_new_lines_are_reasked() -> None:
    result = check("Old.", "We use \x08eta here.")
    assert result.reask is not None and "U+0008" in result.reask and "\\beta" in result.reask
    result = check("Old.", "Make it \textbf{bold}.")
    assert result.reask is not None and "\\textbf" in result.reask and "TAB" in result.reask
    result = check("Old.", "One\\n two.")
    assert result.reask is not None and "literal \\n" in result.reask
    # A line the Region already held is not checked, and LF before letters is a line break.
    held = "Keep \x08 this."
    result = check(held, f"{held}\nnabla is fine on its own line.")
    assert result.reask is None and not result.unchanged


def test_wrappers_the_region_lacked_are_stripped_and_noted() -> None:
    result = check("Some text.", "Some text, shorter.\n\\end{document}")
    assert result.reask is None and result.text == "Some text, shorter."
    [note] = result.notes
    assert (note.kind, note.path, note.before, note.origin) == (
        "wrapper_stripped",
        "main.tex",
        "\\end{document}",
        "host",
    )
    # A Region that holds the wrapper keeps it.
    kept = check("Last line.\n\\end{document}", "Final line.\n\\end{document}")
    assert kept.text == "Final line.\n\\end{document}" and kept.notes == ()


def test_usepackage_lines_leave_a_body_region_for_the_root_file() -> None:
    result = check("Plain.", "\\usepackage[table]{xcolor}\nNow \\textcolor{red}{red}.")
    assert result.text == "Now \\textcolor{red}{red}." and result.packages == (("xcolor", "table"),)
    kept = check(
        "\\usepackage{amsmath}", "\\usepackage{amsmath}\n\\usepackage{xcolor}", in_preamble=True
    )
    assert kept.text == "\\usepackage{amsmath}\n\\usepackage{xcolor}" and kept.packages == ()


def test_a_new_unknown_cite_key_is_reasked_with_the_known_keys() -> None:
    known = frozenset({"kipf2017", "velickovic2018"})
    result = check(
        "As shown \\cite{old2010}.", "As shown \\cite{old2010,smith2020}.", known_keys=known
    )
    assert result.reask is not None
    assert "smith2020" in result.reask and "kipf2017, velickovic2018" in result.reask
    ok = check("As shown.", "As shown \\cite{kipf2017}.", known_keys=known)
    assert ok.reask is None
    none = check("As shown.", "As shown \\cite{x}.")
    assert none.reask is not None and "no entries" in none.reask


def test_an_environment_the_new_text_leaves_open_is_reasked_by_name() -> None:
    region = "\\begin{itemize}\n\\item A.\n\\end{itemize}"
    result = check(region, "\\begin{itemize}\n\\item A, shorter.")
    assert result.reask is not None and "itemize" in result.reask
    # An unbalanced Region (a selection cut through an environment) is not held to it.
    assert check("\\item A.\n\\end{itemize}", "\\item B.\n\\end{itemize}").reask is None


def test_identical_text_is_unchanged_and_needed_packages_and_bare_equations_are_found() -> None:
    assert check("Same.\n", "Same.").unchanged
    result = check(
        "A table.",
        "A table.\n\\begin{tabular}{ll}\\toprule a & b \\\\ \\bottomrule\\end{tabular}\n"
        "\\begin{equation}\n  x + y\n\\end{equation}\n\\[ a = b \\]",
    )
    assert not result.unchanged and result.packages == (("booktabs", ""),)
    [note] = result.notes
    assert (note.kind, note.line) == ("equation_no_relation", 3)
    # A package the Region used already, or one that is loaded, is not added again.
    again = check("Uses \\toprule here.", "Uses \\toprule there.")
    assert again.packages == ()
    loaded = check("x", "y \\toprule", loaded=frozenset({"booktabs"}))
    assert loaded.packages == ()


@pytest.mark.parametrize(
    "close",
    ["</REPLACEMENT>>>", "</REPLACEMENT>>", "</REPLACEMENT>", "/REPLACEMENT>>>", "REPLACEMENT>>"],
)
def test_rewrite_parser_accepts_xml_style_close_markers(close: str) -> None:
    # qwen3 4B closed its block this way in a live Turn, every time it was asked.
    body = "Prior work relies on message passing \\cite{kipf2017}. The method is evaluated."
    reply = f"<<<REPLACEMENT\n{body}\n{close}\nAdded one sentence."
    parser = RewriteParser(PLAIN)
    items = feed_all(parser, reply)
    result = parser.finish("end")
    assert isinstance(result, Rewrite)
    assert result.text == body
    assert close not in streamed(items, BlockText)


def test_an_xml_style_open_tag_is_not_a_close_marker() -> None:
    parser = RewriteParser(PLAIN)
    feed_all(parser, "<<<REPLACEMENT\nText with <REPLACEMENT> in it.\nREPLACEMENT>>>\n")
    result = parser.finish("end")
    assert isinstance(result, Rewrite)
    assert result.text == "Text with <REPLACEMENT> in it."
