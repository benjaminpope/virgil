"""Compare code-shape metrics of two source trees.

Usage: ``python scripts/code_shape_metrics.py OLD_DIR NEW_DIR [OLD_LABEL NEW_LABEL]``
(each directory holds ``.py`` files, e.g. ``src/virgil``). Prints, per tree:
private defs whose name occurs at most once besides the def (a raw regex
count over the text, comments and docstrings included, pooled by bare name;
not the gate's rule, which is ``code_shape.py --since``), docstrings in the 25-40 line band, over 60 lines, and mean docstring
length. Also three report-only signals (never a failure): private defs with eight
or more parameters, ``# fmt: skip`` outside module-level constant tables, and
the logical lines held by functions over 120 (the grandfathered monoliths).
Reads only.
"""

import ast
import collections
import pathlib
import io
import re
import sys
import tokenize


def _logical(lines, node):
    """Logical lines of a function body (as ``code_shape.py`` counts them)."""
    body = node.body
    if (
        body
        and isinstance(body[0], ast.Expr)
        and isinstance(getattr(body[0], "value", None), ast.Constant)
        and isinstance(body[0].value.value, str)
    ):
        body = body[1:]
    if not body:
        return 0
    seg = "\n".join(lines[body[0].lineno - 1 : node.end_lineno]) + "\n"
    try:
        return sum(
            t.type == tokenize.NEWLINE
            for t in tokenize.generate_tokens(io.StringIO(seg).readline)
        )
    except (tokenize.TokenError, IndentationError):
        return sum(bool(x.strip()) for x in seg.splitlines())


def _outermost_defs(tree):
    """``id`` of every def not nested inside another def (a nested def's lines are already in its outer def)."""
    out = set()

    def walk(node, inside):
        for c in ast.iter_child_nodes(node):
            is_def = isinstance(c, (ast.FunctionDef, ast.AsyncFunctionDef))
            if is_def and not inside:
                out.add(id(c))
            walk(c, inside or is_def)

    walk(tree, False)
    return out


def _fmt_skips(text, tree):
    """``# fmt: skip`` lines outside the span of a module-level assignment."""
    table = {
        i
        for n in tree.body
        if isinstance(n, (ast.Assign, ast.AnnAssign))
        for i in range(n.lineno, n.end_lineno + 1)
    }
    return sum(
        "# fmt: skip" in ln and i not in table
        for i, ln in enumerate(text.splitlines(), 1)
    )


def stats(root):
    """Metrics of the ``.py`` files under ``root``."""
    docs, private, uses = [], [], collections.Counter()
    wide = skips = monolith = 0
    for f in sorted(pathlib.Path(root).rglob("*.py")):
        text = f.read_text()
        tree = ast.parse(text)
        skips += _fmt_skips(text, tree)
        lines = text.splitlines()
        outer = _outermost_defs(tree)
        uses.update(re.findall(r"\b_\w+", text))
        for n in ast.walk(tree):
            if isinstance(
                n,
                (
                    ast.FunctionDef,
                    ast.AsyncFunctionDef,
                    ast.ClassDef,
                    ast.Module,
                ),
            ):
                d = ast.get_docstring(n, clean=False)
                if d is not None:
                    docs.append(d.count("\n") + 1)
            if (
                isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                and n.name.startswith("_")
                and not n.name.startswith("__")
            ):
                private.append(n.name)
                a = n.args
                names = [x.arg for x in a.posonlyargs + a.args + a.kwonlyargs]
                names = [x for x in names if x not in ("self", "cls")]
                wide += len(names) + bool(a.vararg) + bool(a.kwarg) >= 8
            if id(n) in outer:
                k = _logical(lines, n)
                monolith += k * (k > 120)
    return dict(
        raw_single_ref=sum(uses[n] <= 2 for n in private),
        private_defs=len(private),
        docstrings_25_40=sum(25 <= k <= 40 for k in docs),
        docstrings_over_60=sum(k > 60 for k in docs),
        mean_docstring_lines=round(sum(docs) / max(1, len(docs)), 2),
        private_defs_8_params=wide,
        fmt_skip_outside_tables=skips,
        monolith_logical_lines=monolith,
    )


LABELS = dict(
    raw_single_ref="private defs referenced once (raw text count, not the gate)",
    docstrings_25_40="docstrings of 25-40 lines",
    docstrings_over_60="docstrings over 60 lines",
    private_defs_8_params="private defs with 8+ parameters (report only)",
    fmt_skip_outside_tables="`# fmt: skip` outside constant tables (report only)",
    monolith_logical_lines="logical lines in functions over 120 (report only)",
)


def main(argv):
    old, new = argv[0], argv[1]
    labels = argv[2:4] if len(argv) >= 4 else ("before", "after")
    a, b = stats(old), stats(new)
    print(f"| metric | {labels[0]} | {labels[1]} |\n|---|---:|---:|")
    for k in a:
        print(f"| {LABELS.get(k, k.replace('_', ' '))} | {a[k]} | {b[k]} |")


if __name__ == "__main__":
    main(sys.argv[1:])
