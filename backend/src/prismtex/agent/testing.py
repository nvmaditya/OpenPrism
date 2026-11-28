"""Test and eval helpers: temporary data roots, fixture Projects and fakes wired together.

`make_deps` builds `AgentDeps` over a data directory; `make_test_agent` builds an
Agent over a seeded fixture Project with a fixed model and the fake compiler;
`seed` creates a Project from a fixture; `read_tree` reads a Project's text
files back. The eval harness and the API tests use the same helpers, so a
Turn runs the same way in every lane (agent design §3.2, §13).

As a command, `python -m prismtex.agent.testing seed <fixture> --data-dir <dir>`
seeds a Project into a server's data directory and prints its id; the UI's
end-to-end tests use it.

A fixture is the name of a built-in fixture (`blank`, `blank_crlf`, `paper`,
`resume_modular`, under `testing_fixtures/`), a folder, or a mapping of path to
text or bytes. Bytes are written as given, so line endings and encodings are
exactly the fixture's.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from importlib import resources
from pathlib import Path
from typing import ClassVar, Literal

from prismtex.agent.engine import Agent, AgentConfig, AgentDeps, build_agent
from prismtex.agent.providers import ModelPort, ModelResolver
from prismtex.agent.providers.fake import FakeResolver
from prismtex.agent.types import ProfileName
from prismtex.compile import Compiler
from prismtex.compile.fake import FakeRule, FakeTreeCompiler
from prismtex.compile.tree import ScratchTreeCompiler, TreeCompiler
from prismtex.errors import NotText
from prismtex.history import GitShadowHistory, History, NullHistory
from prismtex.layout import DataLayout
from prismtex.workspace import AgentSettings, ProjectStore, detect_root_file

__all__ = [
    "FIXTURES",
    "TestEnv",
    "fixture_files",
    "main",
    "make_deps",
    "make_test_agent",
    "read_tree",
    "seed",
]

# The built-in fixtures under testing_fixtures/.
FIXTURES = ("blank", "blank_crlf", "paper", "resume_modular")

Fixture = str | Path | Mapping[str, str | bytes]

# Folder entries a fixture folder may hold that are not Project files.
_SKIPPED_NAMES = frozenset({"__pycache__", ".gitattributes"})


def make_deps(
    tmp: Path,
    *,
    models: ModelResolver,
    compiler: Literal["fake", "tex"] | TreeCompiler = "fake",
    history: Literal["git", "null"] = "git",
) -> AgentDeps:
    """AgentDeps over the data directory `tmp`, created if needed.

    `compiler` "fake" is a FakeTreeCompiler with no rules and "tex" the
    ScratchTreeCompiler over a real Compiler; a TreeCompiler is used as given.
    `history` "git" is the git shadow History under the layout's history
    folder (RuntimeError when git is not installed); "null" keeps none.
    """
    layout = DataLayout(tmp)
    layout.ensure()
    projects = ProjectStore(layout)
    tree: TreeCompiler
    if compiler == "fake":
        tree = FakeTreeCompiler(projects)
    elif compiler == "tex":
        tree = ScratchTreeCompiler(Compiler(projects), layout)
    else:
        tree = compiler
    kept: History
    if history == "git":
        found = GitShadowHistory.detect(layout.history_root, projects)
        if found is None:
            raise RuntimeError("git is not installed; pass history='null'")
        kept = found
    else:
        kept = NullHistory()
    return AgentDeps(projects=projects, compiler=tree, history=kept, models=models)


@dataclass
class TestEnv:
    """The Project a test agent works on, and where to look at it.

    `compiler` is the FakeTreeCompiler the agent compiles with; its `calls`
    list every compile that was not a cache hit.
    """

    __test__: ClassVar[bool] = False  # not a pytest test class

    pid: str
    store: ProjectStore
    compiler: FakeTreeCompiler
    data_dir: Path

    def project_bytes(self) -> dict[str, bytes]:
        """Every file under `projects/<pid>/`, by its `/`-separated relative path."""
        root = self.store.layout.project_dir(self.pid)
        return {
            path.relative_to(root).as_posix(): path.read_bytes()
            for path in sorted(root.rglob("*"))
            if path.is_file()
        }

    def read(self, path: str) -> bytes:
        """The bytes of one Project file."""
        return self.store.read_bytes(self.pid, path)[0]


def make_test_agent(
    tmp_path: Path,
    *,
    model: ModelPort,
    fixture: Fixture = "blank",
    profile: ProfileName | None = None,
    compile_rules: Sequence[FakeRule] = (),
    config: AgentConfig | None = None,
) -> tuple[Agent, TestEnv]:
    """An Agent with `model` for every Turn, over one seeded fixture Project.

    The data directory is `config.data_dir` when a config is given, else
    `tmp_path / "data"`. `profile` is the Project's agent setting.
    `compile_rules` drive the FakeTreeCompiler; History is real git.
    """
    data_dir = config.data_dir if config is not None else tmp_path / "data"
    deps = make_deps(data_dir, models=FakeResolver(model))
    compiler = FakeTreeCompiler(deps.projects, *compile_rules)
    deps = replace(deps, compiler=compiler)
    pid = seed(deps.projects, fixture)
    if profile is not None:
        deps.projects.update_settings(pid, agent=AgentSettings(profile=profile))
    agent = build_agent(config or AgentConfig(data_dir=data_dir), deps)
    return agent, TestEnv(pid=pid, store=deps.projects, compiler=compiler, data_dir=data_dir)


def seed(projects: ProjectStore, fixture: Fixture) -> str:
    """Create a Project holding exactly the fixture's files; returns the project id.

    The Root file is `main.tex` when there is one, else the `.tex` file with
    a `\\documentclass` that `detect_root_file` picks, else none.
    """
    files = fixture_files(fixture)
    info = projects.create(kind="blank")
    pid = info.id
    for entry in projects.list_files(pid):
        if entry.path not in files:
            projects.delete_file(pid, entry.path)
    for path, data in files.items():
        projects.write_bytes(pid, path, data)

    def read(path: str) -> str:
        try:
            return files[path].decode("utf-8")
        except UnicodeDecodeError:
            return ""

    root = detect_root_file(sorted(files), read)
    projects.update(pid, root_file=root)
    return pid


def fixture_files(fixture: Fixture) -> dict[str, bytes]:
    """The files of a fixture, by `/`-separated path, as bytes."""
    if isinstance(fixture, Mapping):
        return {
            path: data.encode("utf-8") if isinstance(data, str) else bytes(data)
            for path, data in fixture.items()
        }
    if isinstance(fixture, Path):
        return _folder_files(fixture)
    if fixture not in FIXTURES:
        raise ValueError(
            f"unknown fixture {fixture!r}; the built-in ones are {', '.join(FIXTURES)}"
        )
    folder = resources.files("prismtex.agent").joinpath("testing_fixtures", fixture)
    with resources.as_file(folder) as path:
        files = _folder_files(path)
    # A checkout may have changed the line endings: `_crlf` fixtures are CRLF, the rest LF.
    eol = b"\r\n" if fixture.endswith("_crlf") else b"\n"
    return {rel: data.replace(b"\r\n", b"\n").replace(b"\n", eol) for rel, data in files.items()}


def read_tree(projects: ProjectStore, project_id: str) -> dict[str, str]:
    """The LF text of every text Source file of a Project, by path."""
    tree: dict[str, str] = {}
    for entry in projects.list_files(project_id):
        if entry.kind != "source":
            continue
        try:
            tree[entry.path] = projects.read(project_id, entry.path).text
        except NotText:
            continue
    return tree


def _folder_files(root: Path) -> dict[str, bytes]:
    if not root.is_dir():
        raise ValueError(f"fixture folder {root} does not exist")
    files: dict[str, bytes] = {}
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root)
        if any(part in _SKIPPED_NAMES for part in rel.parts) or not path.is_file():
            continue
        files[rel.as_posix()] = path.read_bytes()
    return files


# -- the command line ---------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    """`seed <fixture> --data-dir <dir>`: create a Project there and print its id.

    `fixture` is a built-in fixture name or a folder. The data directory is
    created if needed; a running server over it sees the new Project at once.
    """
    parser = argparse.ArgumentParser(
        prog="python -m prismtex.agent.testing", description="PrismTeX test helpers."
    )
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")
    seed_command = commands.add_parser("seed", help="create a Project from a fixture")
    seed_command.add_argument(
        "fixture", help=f"a built-in fixture ({', '.join(FIXTURES)}) or a folder of files"
    )
    seed_command.add_argument(
        "--data-dir", required=True, type=Path, help="the data directory of the server"
    )
    args = parser.parse_args(argv)
    fixture: Fixture = args.fixture if args.fixture in FIXTURES else Path(args.fixture)
    layout = DataLayout(args.data_dir)
    layout.ensure()
    try:
        project_id = seed(ProjectStore(layout), fixture)
    except ValueError as exc:
        parser.error(str(exc))
    print(project_id)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
