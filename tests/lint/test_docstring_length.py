"""No docstring in ``src/virgil`` may have more than 60 lines of prose or 100 lines in all.

The tighter caps (30 prose lines, 2 for a private name, one parameter per
numpydoc entry) are enforced for new and grown docstrings by
``scripts/code_shape.py``, with the base branch's copy deciding.

Prose is everything except the numpydoc ``Parameters``, ``Returns`` and
``Raises`` sections, which document the signature and grow with it. Derivations belong in ``docs/`` and design history in ``design/``. See
"Docstring style" in AGENTS.md.
"""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path

MAX_LINES = 60
MAX_PARAMS_PER_HEADER = 4
ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
_spec = importlib.util.spec_from_file_location(
    "code_shape", ROOT / "scripts" / "code_shape.py"
)
_shape = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_shape)
prose_lines = _shape.prose_lines
_param_headers = _shape.param_headers
MAX_TOTAL_LINES = _shape.MAX_TOTAL_LINES

# Existing docstrings with > 4 parameters on one numpydoc header line.
# No new entries may be added: shrink this set, never grow it.
LEGACY_CRAMMED = {
    "virgil.aliases:fit_orbit_aliases",
    "virgil.arcs:unwrap_cycles",
    "virgil.ensemble:gp_members",
    "virgil.epochs:broad_loglike",
    "virgil.epochs:epoch_positions",
    "virgil.epochs:start_from_positions",
    "virgil.fitting:gauss_newton_diag",
    "virgil.fitting:gauss_newton_mass",
    "virgil.grid_fit:laplace_flux_uncertainty_grid",
    "virgil.grid_fit:linear_flux_grid",
    "virgil.limits:injection_limits",
    "virgil.orbits:KeplerOrbit.from_position_angle",
    "virgil.plotting:plot_field_draws",
}


def _module_name(path: Path) -> str:
    parts = list(path.relative_to(SRC).with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _docstrings() -> dict[str, str]:
    """Every module, class and function docstring in ``src/virgil``."""
    docs = {}

    def visit(node, module, qualname):
        for child in ast.iter_child_nodes(node):
            if isinstance(
                child,
                (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef),
            ):
                name = [*qualname, child.name]
                doc = ast.get_docstring(child, clean=False)
                if doc:
                    docs[f"{module}:{'.'.join(name)}"] = doc
                visit(child, module, name)
            else:
                visit(child, module, qualname)

    for path in sorted(SRC.glob("virgil/**/*.py")):
        module = _module_name(path)
        tree = ast.parse(path.read_text(encoding="utf-8"))
        doc = ast.get_docstring(tree, clean=False)
        if doc:
            docs[f"{module}:<module>"] = doc
        visit(tree, module, [])
    return docs


def docstring_lengths() -> dict[str, int]:
    """Prose line count of every module, class and function docstring."""
    return {key: prose_lines(doc) for key, doc in _docstrings().items()}


def test_no_docstring_is_over_the_limit():
    over = sorted(
        f"{key} ({n} lines)"
        for key, n in docstring_lengths().items()
        if n > MAX_LINES
    )
    assert not over, (
        f"docstrings over {MAX_LINES} prose lines: {over}. Shorten them (derivations "
        "go in docs/, history in design/)."
    )


def _over_total(doc):
    return len(doc.splitlines()) > MAX_TOTAL_LINES


def test_no_docstring_is_over_the_total_limit():
    over = sorted(
        f"{key} ({len(doc.splitlines())} lines)"
        for key, doc in _docstrings().items()
        if _over_total(doc)
    )
    assert not over, f"docstrings over {MAX_TOTAL_LINES} lines in all: {over}"


def test_total_limit_counts_every_section():
    assert _over_total(_doc(prose=0, params=60))
    assert not _over_total(_doc(prose=0, params=2))
    # a long prose section alone does not trip the total check below 100 lines
    assert not _over_total(_doc(prose=50, params=0))


def test_no_crammed_parameter_headers():
    crammed = sorted(
        f"{key}: {', '.join(names)}"
        for key, doc in _docstrings().items()
        if key not in LEGACY_CRAMMED
        for names in _param_headers(doc)
        if len(names) > MAX_PARAMS_PER_HEADER
    )
    assert not crammed, (
        f"numpydoc parameter headers with > {MAX_PARAMS_PER_HEADER} names: "
        f"{crammed}. Document unrelated parameters on separate lines."
    )


def test_param_headers_parses_typed_and_untyped_lines():
    doc = (
        "Summary.\n\nParameters\n----------\n"
        "a, b : float\n    Typed pair.\n"
        "c, d, e, f, g\n    Untyped crammed line.\n"
    )
    assert _param_headers(doc) == [["a", "b"], ["c", "d", "e", "f", "g"]]


def _doc(prose: int, params: int) -> str:
    body = "\n".join(f"Prose line {i}." for i in range(prose))
    entries = "\n".join(f"p{i} : float\n    Entry." for i in range(params))
    return (
        f"Summary.\n\n{body}\n\nParameters\n----------\n{entries}\n\n"
        "Returns\n-------\nfloat\n    Value.\n\nRaises\n------\n"
        "ValueError\n    Bad input.\n"
    )


def test_long_parameters_with_short_prose_pass():
    doc = _doc(prose=5, params=60)
    assert len(doc.splitlines()) > MAX_LINES
    assert prose_lines(doc) <= MAX_LINES


def test_long_prose_fails():
    assert prose_lines(_doc(prose=MAX_LINES, params=2)) > MAX_LINES


def test_notes_count_as_prose():
    doc = "Summary.\n\nNotes\n-----\n" + "x\n" * 70
    assert prose_lines(doc) > MAX_LINES


def test_prose_resumes_after_uncapped_sections():
    doc = _doc(prose=0, params=3) + "\nNotes\n-----\n" + "x\n" * 70
    assert prose_lines(doc) > MAX_LINES


def _section(name: str, n: int) -> list[str]:
    return [name, "-" * len(name), *["entry"] * n]


def test_returns_and_raises_are_excluded_and_boundary_is_exact():
    prose = ["Summary."] + ["p"] * (MAX_LINES - 1)
    tail = _section("Returns", 40) + _section("Raises", 40)
    doc = "\n".join(prose + tail)
    assert prose_lines(doc) == MAX_LINES
    assert prose_lines("\n".join(prose + ["one more"] + tail)) > MAX_LINES


def test_attributes_and_examples_still_count_toward_the_60_line_cap():
    for name in ("Attributes", "Examples"):
        doc = f"Summary.\n\n{name}\n{'-' * len(name)}\n" + "x\n" * 70
        assert prose_lines(doc) > MAX_LINES, name


def test_the_60_line_count_includes_blank_lines():
    doc = "Summary.\n" + "\n" * 3 + "Text."
    assert prose_lines(doc) == 5
    assert prose_lines(doc, blanks=False) == 2


def test_other_parameters_count_toward_the_60_line_cap():
    doc = "Summary.\n\nOther Parameters\n----------------\n" + "x\n" * 70
    assert prose_lines(doc) > MAX_LINES


def test_param_headers_see_every_header_form():
    doc = (
        "Summary.\n\nParameters\n----------\n"
        "`a`, `b` : float\n    One.\nc / d : float\n    Two.\n"
        "e and f\n    Three.\ng h : float\n    Four.\n"
    )
    assert _param_headers(doc) == [
        ["a", "b"],
        ["c", "d"],
        ["e", "f"],
        ["g", "h"],
    ]


def test_param_headers_drop_conjunction_words():
    doc = "Summary.\n\nParameters\n----------\na and b : float\n    One.\nc or d : float\n    Two.\n"
    assert _param_headers(doc) == [["a", "b"], ["c", "d"]]
