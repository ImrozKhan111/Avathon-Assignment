"""The module map is generated, so it cannot drift.

A hand-written "which file does what" list is wrong within a month and nobody notices,
because nothing checks it. This one is derived from the import graph and asserted here, so
adding a module to the online path and forgetting to say so is a failing test rather than a
document that quietly lies.
"""
import os

import pytest

import tools_map

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAP = os.path.join(ROOT, "docs", "MODULE_MAP.md")


def test_the_checked_in_map_matches_the_code():
    """Regenerate and compare. `python tools_map.py --write` is the fix."""
    assert open(MAP).read() == tools_map.render(), \
        "docs/MODULE_MAP.md is stale — run `python tools_map.py --write`"


def test_every_module_is_classified():
    c = tools_map.classify()
    covered = c["online"] | c["build"] | c["shared"] | c["unused"]
    assert covered == set(c["paths"]), "a module escaped classification"


def test_the_build_never_reaches_an_agent():
    """The split that matters. If the offline build could reach the gate or the synthesizer,
    building the corpus would depend on a model being available — and the build is meant to
    be free and offline once the extraction cache covers it."""
    c = tools_map.classify()
    reachable_from_build = c["build"] | c["shared"]
    for agent in ("gate", "planner", "sql_agent", "synthesizer", "executor", "docs_agent"):
        assert agent not in reachable_from_build, f"the build can reach {agent}"


def test_the_online_path_never_reaches_document_parsing():
    """The other direction. Chunking, extraction and entity resolution happen once, offline;
    if a question could reach them it would be re-doing build work per request."""
    c = tools_map.classify()
    reachable_online = c["online"] | c["shared"]
    for build_only in ("doctree", "extract", "mentions", "resolver", "normalize"):
        assert build_only not in reachable_online, f"a question can reach {build_only}"


ROLE_DIR = {"online": "serve", "build": "build", "shared": "core"}


def test_the_folder_a_module_sits_in_matches_when_it_runs():
    """The point of the packages. `triage/serve` means per question, `triage/build` means
    offline, `triage/core` means both — and the import graph decides, not the person who
    moved the file. A module that drifts into being used by the other path fails HERE, with
    the folder it should move to named, rather than the layout quietly becoming decorative."""
    c = tools_map.classify()
    wrong = []
    for role, want in ROLE_DIR.items():
        for m in c[role]:
            got = tools_map.declared_package(m, c["paths"])
            if got != want:
                wrong.append(f"{c['paths'][m]} is used by the {role} path — move to triage/{want}")
    assert not wrong, "\n".join(wrong)


def test_nothing_is_unreachable():
    """A module no entry point can reach is dead, and dead code becomes permanent the moment
    it stops being noticed. `concepts.py` was 215 lines kept for a design argument a comment
    cited; the argument now lives in the comment and the file is gone."""
    assert tools_map.classify()["unused"] == set()


# ---------------------------------------------------------------- the build stays light
# Heavy, serve-only dependencies. The offline build runs on four packages and no
# network; either of these reaching `core` or `build` would end that quietly.
HEAVY = ("langgraph", "langchain_core", "langsmith",
         "sentence_transformers", "torch", "transformers")


def test_the_offline_build_never_imports_a_heavy_serve_dependency():
    """LangGraph orchestrates the ONLINE path only. `python -m data.build` needs four
    packages and no network, and that is a property worth keeping: the build is what makes a
    clean clone reproducible, and it should not inherit 24 transitive dependencies because
    the question path wanted a graph engine. Asserted rather than intended — an import added
    to `core` would leak it into the build with nothing to notice."""
    import ast
    import os

    c = tools_map.classify()
    for module in sorted(c["build"] | c["shared"]):
        path = os.path.join(ROOT, c["paths"][module])
        tree = ast.parse(open(path).read())
        for n in ast.walk(tree):
            names = []
            if isinstance(n, ast.Import):
                names = [a.name for a in n.names]
            elif isinstance(n, ast.ImportFrom) and n.module:
                names = [n.module]
            for name in names:
                assert not name.startswith(HEAVY), \
                    f"{c['paths'][module]} imports {name} — that leaks into the build"


def test_the_build_entry_point_is_clean_too():
    """`python -m data.build` is the invariant, not every file in `data/`. Embedding and
    fetching are separate opt-in commands and may cost what they cost; the build may not."""
    import ast
    import os

    for entry in ("data/build.py", "data/ingest.py", "data/profile_catalog.py"):
        tree = ast.parse(open(os.path.join(ROOT, entry)).read())
        for n in ast.walk(tree):
            names = ([a.name for a in n.names] if isinstance(n, ast.Import)
                     else [n.module] if isinstance(n, ast.ImportFrom) and n.module else [])
            for name in names:
                assert not name.startswith(HEAVY), f"{entry} imports {name}"
