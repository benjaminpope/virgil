"""Measure the shape of ``src/virgil``: private helpers, wrappers, duplicates.

Usage: ``python scripts/code_shape.py [--json out.json] [--extra DIR ...]
[--max-stmts 3]``; ``--audit-stamps src/virgil`` lists every ``# deliberate:``
stamp as vacuous or kept (report only).

With no gate flag it reads only. It prints a per-module table and the candidate
lists of ``design/code_shape_audit.md``: (a) inline candidates, (b) duplicates,
(d) private functions with no use.

The CI gate (rule 8 in AGENTS.md) is ``--since REF`` (what the tree adds
relative to ``REF``) or ``--all`` (everything, as if ``REF`` were empty). It
exits 1 if it finds:

- a new private def (module-level, nested or method) called exactly once in the
  package whose body has at most ``MAX_SINGLE_USE_STMTS`` statements. Longer
  ones pass. No comment and no test reference exempts it. Exempt by structure:
  a ``jit``/``custom_jvp``/``custom_vjp``/``register`` def, a def
  used as a value (a ``lax.scan`` body, a callback, a registry value) and a
  polymorphic method (it overrides, or is overridden by, a method of a base
  class or subclass in the package, or its body calls ``super().<own name>``).
  Classes that merely share a method name do not count. Dunders are never
  private defs. A def moved verbatim between two existing modules is not new:
  its name left exactly one base module and entered exactly one head module,
  the base already flagged it (called once, short) and its AST is unchanged
  (comments, formatting and docstring aside);
- a new function over ``MAX_FUNC_LINES`` logical lines, or one already over it
  that grows by more than ``MAX_GROWTH`` logical lines;
- a new vacuous ``# deliberate:`` stamp, wherever it sits (a def, a constant or
  an argument): an empty reason, or one that starts with a ``_VACUOUS_STEMS``
  stem or matches ``_VACUOUS_PATTERNS``. Existing ones are grandfathered per
  ``(file, reason)``; ``--audit-stamps`` lists them all.

- a new or grown docstring whose prose (summary, description and Notes; not
  Parameters, Other Parameters, Returns, Raises, Attributes or Examples) is over
  ``MAX_PROSE_PUBLIC``
  non-blank lines, or ``MAX_PROSE_PRIVATE`` for a private name; a numpydoc entry that
  names several parameters unless they are a group in ``DECLARED_GROUPS``; any
  docstring over 100 lines in total.

Logical lines are Python's own: blank lines, comment-only lines and the
docstring do not count, and a call or literal spread over several lines counts
once.

Calls are counted per module: the module's own uses, plus ``from x import
_name`` and ``mod._name`` in other modules. The base's copy of this script
decides in CI, so a PR cannot weaken it.
"""

import argparse
import ast
import collections
import copy
import difflib
import hashlib
import io
import json
import pathlib
import re
import subprocess
import tokenize

ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "virgil"
_REGISTERING = re.compile(r"\.(def\w*|register)$")


def _strip_doc(body):
    if (
        body
        and isinstance(body[0], ast.Expr)
        and isinstance(getattr(body[0], "value", None), ast.Constant)
        and isinstance(body[0].value.value, str)
    ):
        return body[1:]
    return body


def _count(stmts):
    return sum(isinstance(n, ast.stmt) for s in stmts for n in ast.walk(s))


def _private(name):
    return name.startswith("_") and not name.startswith("__")


class _Norm(ast.NodeTransformer):
    """Rename arguments and locals by first use so the hash ignores names."""

    def __init__(self, names):
        self.map = {n: f"v{i}" for i, n in enumerate(names)}

    def visit_Name(self, node):
        return ast.copy_location(
            ast.Name(self.map.get(node.id, node.id), node.ctx), node
        )

    def visit_arg(self, node):
        return ast.arg(self.map.get(node.arg, node.arg), None)


def _norm_hash(fn):
    fn = copy.deepcopy(fn)  # the transformer rewrites in place
    names = []
    for n in ast.walk(fn):
        if isinstance(n, ast.arg) and n.arg not in names:
            names.append(n.arg)
        elif (
            isinstance(n, ast.Name)
            and isinstance(n.ctx, ast.Store)
            and n.id not in names
        ):
            names.append(n.id)
    fn.body = _strip_doc(fn.body)
    fn.decorator_list = []
    fn.args.defaults = []
    fn.name = "f"
    fn = _Norm(names).visit(fn)
    return hashlib.md5(ast.dump(fn).encode()).hexdigest()[:10]


def _is_wrapper(fn):
    body = _strip_doc(fn.body)
    return (
        len(body) == 1
        and isinstance(body[0], ast.Return)
        and isinstance(body[0].value, ast.Call)
    )


def collect():
    """Private functions (with call-site counts) and sizes of ``src/virgil``."""
    defs, modules = [], {}
    own = collections.Counter()  # (module, name): Name loads in that module
    imported = collections.Counter()  # name: ``from x import name`` anywhere
    attrs = collections.defaultdict(
        collections.Counter
    )  # module: attribute names
    for path in sorted(SRC.rglob("*.py")):
        rel = str(path.relative_to(SRC))
        text = path.read_text()
        tree = ast.parse(text)
        modules[rel] = dict(
            lines=len(text.splitlines()),
            pub=0,
            priv=0,
            methods_pub=0,
            methods_priv=0,
        )
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                own[rel, node.id] += 1
            elif isinstance(node, ast.Attribute):
                attrs[rel][node.attr] += 1
            elif isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    imported[alias.name] += 1
        for node in tree.body:
            if not isinstance(
                node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
            ):
                continue
            private = _private(node.name)
            modules[rel]["priv" if private else "pub"] += 1
            if isinstance(node, ast.ClassDef):
                for m in node.body:
                    if isinstance(m, ast.FunctionDef):
                        key = (
                            "methods_priv"
                            if _private(m.name)
                            else "methods_pub"
                        )
                        modules[rel][key] += 1
            elif private:
                body = _strip_doc(node.body)
                defs.append(
                    dict(
                        module=rel,
                        name=node.name,
                        line=node.lineno,
                        end=node.end_lineno,
                        stmts=_count(body),
                        wrapper=_is_wrapper(node),
                        decorators=[
                            ast.unparse(d) for d in node.decorator_list
                        ],
                        hash=_norm_hash(node),
                        body=ast.unparse(ast.Module(body, [])),
                    )
                )
    for d in defs:
        d["sites"] = (
            own[d["module"], d["name"]]
            + imported[d["name"]]
            + sum(c[d["name"]] for m, c in attrs.items() if m != d["module"])
            + sum(bool(_REGISTERING.search(x)) for x in d["decorators"])
        )
    return defs, modules


def grep_extra(names, dirs):
    """Count whole-word occurrences of each name in non-src files."""
    pats = {n: re.compile(rf"\b{re.escape(n)}\b") for n in names}
    counts = collections.Counter()
    for d in dirs:
        for p in pathlib.Path(d).expanduser().rglob("*"):
            if (
                p.suffix not in {".py", ".ipynb", ".md", ".toml", ".sh"}
                or not p.is_file()
            ):
                continue
            try:
                t = p.read_text()
            except (UnicodeDecodeError, OSError):
                continue
            for n, pat in pats.items():
                counts[n] += len(pat.findall(t))
    return counts


def _shingles(body):
    lines = [
        re.sub(r"[A-Za-z_]\w*", "v", s.strip()) for s in body.splitlines()
    ]
    return set(zip(lines, lines[1:]))


MAX_FUNC_LINES = 120
MAX_GROWTH = 10
MAX_SINGLE_USE_STMTS = 5
# Decorators that make a def a structural part of the design. ``staticmethod``,
# ``classmethod``, ``property`` and ``wraps`` do not: any helper could carry them.
_EXEMPT_DECORATOR = re.compile(
    r"jit|custom_(jvp|vjp)|\.def(jvp|vjp)(\(.*\))?$|\.register(\(.*\))?$"
)


# A ``# deliberate:`` reason must be specific to the constant or argument it
# marks. These start-of-reason stems (normalized: case, hyphens, underscores,
# articles) name the vacuous kinds: restating the decorator or the call
# pattern, or pointing at a test. ``--audit-stamps`` reports them.
_VACUOUS_STEMS = (
    "jit boundary",
    "jit/vmap boundary",
    "float64 boundary",
    "float64 wrapper",
    "cache boundary",
    "named step",
    "named check",
    "named stage",
    "one named step",
    "stage function",
    "stage callable",
    "stage callback",
    "dispatch table callable",
    "dispatch table function",
    "registry callback",
    "registry callable",
    "argparse callback",
    "callback",
    "optx callback",
    "speed",
    "performance",
    "readability",
    "clarity",
    "for clarity",
    "test",
    "unit tested",
    "only its direct test",
    "stubbed by tests",
    "patched by",
    "monkeypatched",
    "imported by",
    "used by",
    "also called by",
    "called by tests",
)
# ``named <word> step``; ``N lines`` alone or with only a test reason.
_VACUOUS_PATTERNS = (
    re.compile(r"named \w+ step"),
    re.compile(
        r"\d+ lines?( and (tests?|patched)\b.*|, (tests?|called by tests|tested)\b.*)?$"
    ),
)


def _reason(line):
    """The text after ``# deliberate:`` on ``line`` (``None`` if absent)."""
    if "# deliberate:" not in line:
        return None
    return line.split("# deliberate:", 1)[1].strip()


def _normal(text):
    """Lower-case ``text`` with hyphens, underscores and runs of space as single spaces, minus a leading article."""
    t = re.sub(r"[\s_-]+", " ", text.lower().lstrip("\"'`([ "))
    return re.sub(r"^(a|an|the) ", "", t)


def _vacuous(reason):
    """A reason that starts with a ``_VACUOUS_STEMS`` stem (or ``named <word> step``) after normalizing."""
    t = _normal(reason)
    return t.startswith(tuple(map(_normal, _VACUOUS_STEMS))) or any(
        r.match(t) for r in _VACUOUS_PATTERNS
    )


def _stamp_lines(lines, node):
    """Indices of the lines that may carry a def's stamp: the one above (or above its first decorator) and
    every line from the ``def`` line to the one ending the signature, so a stamp on a closing ``):`` counts."""
    top = min([node.lineno] + [d.lineno for d in node.decorator_list])
    depth, end = 0, node.lineno
    src = "\n".join(lines[node.lineno - 1 :]) + "\n"
    for t in tokenize.generate_tokens(io.StringIO(src).readline):
        if t.type == tokenize.OP and t.string in "([{":
            depth += 1
        elif t.type == tokenize.OP and t.string in ")]}":
            depth -= 1
        elif t.type == tokenize.OP and t.string == ":" and depth == 0:
            end = node.lineno + t.start[0] - 1
            break
    idx = [top - 2, *range(node.lineno - 1, end)]
    return [i for i in idx if 0 <= i < len(lines)]


def _all_defs(tree):
    """``(qualname, node)`` of every def: module-level, nested, method."""
    out = []

    def walk(node, prefix):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                q = prefix + child.name
                out.append((q, child))
                walk(child, q + ".")
            elif isinstance(child, ast.ClassDef):
                walk(child, prefix + child.name + ".")
            else:
                walk(child, prefix)

    walk(tree, "")
    return out


def _private_defs(tree):
    """``(qualname, node)`` of every private def: module-level, nested, method."""
    return [(q, n) for q, n in _all_defs(tree) if _private(n.name)]


def _logical_lines(lines, node):
    """Logical lines in a function body: no docstring, blank or comment-only lines; a bracketed call counts once."""
    body = _strip_doc(node.body)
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


def _module_uses(tree):
    """Uses in one module: calls and value references, by plain name or attribute.

    Attributes on ``self``/``cls`` stay in the module (``own``); others may
    refer to another module's function (``ext``).
    """
    u = {k: collections.Counter() for k in ("name", "ext", "own")}
    uv = {k: collections.Counter() for k in ("name", "ext", "own")}
    called = set()

    def add(table, n):
        if isinstance(n, ast.Name):
            table["name"][n.id] += 1
        elif isinstance(n, ast.Attribute):
            own = isinstance(n.value, ast.Name) and n.value.id in {
                "self",
                "cls",
            }
            table["own" if own else "ext"][n.attr] += 1

    for n in ast.walk(tree):
        if isinstance(n, ast.Call):
            called.add(id(n.func))
            add(u, n.func)
    for n in ast.walk(tree):
        if id(n) not in called:
            add(uv, n)
    imported = {
        al.name
        for n in ast.walk(tree)
        if isinstance(n, ast.ImportFrom)
        for al in n.names
    }
    return u, uv, imported


def _reach(table, name, own, imported):
    """Uses of ``name`` in a module: all of them if it defines ``name``, else
    only those that can reach it (an import, or an attribute of a module)."""
    if own:
        return sum(table[k][name] for k in table)
    return table["ext"][name] + (table["name"][name] if imported else 0)


def _polymorphic(head):
    """``{(path, lineno)}`` of methods that override, or are overridden by, a method of a related class.

    A method is polymorphic when a base class or a subclass in the package
    (related by inheritance, bases matched by simple name, transitively) defines
    a method of the same name: a call site may dispatch to any of them, so none
    can be inlined. Unrelated classes that happen to share a name do not count.
    A method whose body calls ``super().<its own name>`` is also an override,
    whether or not its base lives in the package (numpyro's, for example).
    """
    classes = [
        (path, c)
        for path, text in head.items()
        for c in ast.walk(ast.parse(text))
        if isinstance(c, ast.ClassDef)
    ]
    by_name = collections.defaultdict(list)
    for _, c in classes:
        by_name[c.name].append(c)

    def methods(c):
        return [
            m
            for m in c.body
            if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))
        ]

    parents = {
        id(c): [
            base
            for b in c.bases
            for base in by_name.get(
                b.id if isinstance(b, ast.Name) else getattr(b, "attr", None),
                [],
            )
        ]
        for _, c in classes
    }
    children = collections.defaultdict(list)
    for _, c in classes:
        for base in parents[id(c)]:
            children[id(base)].append(c)

    def reach(c, edges):
        seen, todo = set(), list(edges[id(c)])
        while todo:
            x = todo.pop()
            if id(x) not in seen:
                seen.add(id(x))
                todo += edges[id(x)]
        return [x for _, x in classes if id(x) in seen and x is not c]

    def calls_super(m):
        return any(
            isinstance(x, ast.Call)
            and isinstance(x.func, ast.Attribute)
            and x.func.attr == m.name
            and isinstance(x.func.value, ast.Call)
            and isinstance(x.func.value.func, ast.Name)
            and x.func.value.func.id == "super"
            for x in ast.walk(m)
        )

    found = set()
    for path, c in classes:
        related = {
            m.name
            for r in reach(c, parents) + reach(c, children)
            for m in methods(r)
        }
        found |= {
            (path, m.lineno)
            for m in methods(c)
            if m.name in related or calls_super(m)
        }
    return found


def _single_use_defs(srcs):
    """``[(path, qualname, node)]`` of the private defs the single-use gate flags in ``srcs`` (``{path: source}``), new or not.

    Called exactly once (see ``_reach``), at most ``MAX_SINGLE_USE_STMTS``
    statements, not exempt by structure.
    """
    trees = {p: ast.parse(t) for p, t in srcs.items()}
    uses = {p: _module_uses(t) for p, t in trees.items()}
    polymorphic = _polymorphic(srcs)
    found = []
    for path, tree in trees.items():
        for q, node in _private_defs(tree):
            name = node.name
            if (path, node.lineno) in polymorphic:
                continue
            if any(
                _EXEMPT_DECORATOR.search(ast.unparse(d))
                for d in node.decorator_list
            ):
                continue
            counts = [
                (
                    _reach(u, name, m == path, name in imp),
                    _reach(uv, name, m == path, name in imp),
                )
                for m, (u, uv, imp) in uses.items()
            ]
            if sum(c for c, _ in counts) != 1 or sum(v for _, v in counts):
                continue
            if _count(_strip_doc(node.body)) > MAX_SINGLE_USE_STMTS:
                continue
            found.append((path, q, node))
    return found


def _body_key(node):
    """The def as an AST dump without its docstring: blind to formatting and comments."""
    node = copy.deepcopy(node)
    node.body = _strip_doc(node.body)
    return ast.dump(node)


def _private_qualnames(src):
    """``Counter`` of the private qualnames defined in ``src``."""
    return collections.Counter(q for q, _ in _private_defs(ast.parse(src)))


def _is_move(path, q, node, before, after, base_cands):
    """Whether private def ``q`` in head module ``path`` moved verbatim from one base module.

    ``before`` and ``after`` map each base and head path to its
    ``_private_qualnames``. ``q`` must have left exactly one base module and entered exactly one head
    module (defined once in each), have been flagged by the gate in the base
    and have the same body in AST terms (docstring aside).
    """
    gone = [
        p
        for p, c in before.items()
        if c[q] and not after.get(p, collections.Counter())[q]
    ]
    came = [
        p
        for p, c in after.items()
        if c[q] and not before.get(p, collections.Counter())[q]
    ]
    if came != [path] or len(gone) != 1:
        return False
    if before[gone[0]][q] != 1 or after[path][q] != 1:
        return False
    old = base_cands.get((gone[0], q))
    return old is not None and _body_key(old) == _body_key(node)


def find_single_use(head, base):
    """Private defs in ``head`` (``{path: source}``) absent from ``base``, called once, with at most ``MAX_SINGLE_USE_STMTS`` statements.

    Calls are counted in the defining module plus those that can reach it from
    other modules (an import of the name, or ``mod.name``). A def is new when
    its qualified name is not in the same module of ``base`` (nor, for a module
    absent from ``base``, in any), so moving a module is not an addition. A def
    moved verbatim between existing modules is not new either (``_is_move``).
    Returns ``["path:line qualname", ...]``; see the module docstring for the
    exemptions.
    """
    old = {
        (p, q) for p, t in base.items() for q, _ in _private_defs(ast.parse(t))
    }
    moved = {q for _, q in old}
    base_cands = {(p, q): n for p, q, n in _single_use_defs(base)}
    before = {p: _private_qualnames(t) for p, t in base.items()}
    after = {p: _private_qualnames(t) for p, t in head.items()}
    found = []
    for path, q, node in _single_use_defs(head):
        if (path, q) in old:
            continue
        if path not in base and q in moved:  # a moved module
            continue
        if q in moved and _is_move(path, q, node, before, after, base_cands):
            continue
        found.append(f"{path}:{node.lineno} {q}")
    return found


def _stamps(head):
    """``[(path, line, reason, where)]`` of every ``# deliberate:`` comment in ``head``.

    ``where`` is the qualname of the def the stamp is on (its line, a line of
    its signature, or the one above it), else ``"<constant or argument>"``.
    """
    out = []
    for path, text in head.items():
        lines = text.splitlines()
        on_def = {}
        for q, node in _all_defs(ast.parse(text)):
            for i in _stamp_lines(lines, node):
                on_def.setdefault(i + 1, q)
        for tok in tokenize.generate_tokens(io.StringIO(text).readline):
            if tok.type == tokenize.COMMENT:
                reason = _reason(tok.string)
                if reason is not None:
                    n = tok.start[0]
                    out.append(
                        (
                            path,
                            n,
                            reason,
                            on_def.get(n, "<constant or argument>"),
                        )
                    )
    return sorted(set(out))


def _is_vacuous_stamp(reason):
    """An empty reason, or one that starts with a ``_VACUOUS_STEMS`` stem."""
    return not reason or _vacuous(reason)


def find_vacuous_stamps(head, base):
    """Vacuous ``# deliberate:`` stamps (on a def, constant or argument) that ``head`` has more of than ``base``.

    Counted per ``(path, reason)``, so a new vacuous stamp fails and an old one
    stays; moving a stamp to another file counts as adding it. With an empty
    ``base`` every vacuous stamp is listed.
    """
    old = collections.Counter(
        (p, r) for p, _, r, _ in _stamps(base) if _is_vacuous_stamp(r)
    )
    out, seen = [], collections.Counter()
    for path, line, reason, where in _stamps(head):
        key = (path, reason)
        if _is_vacuous_stamp(reason):
            seen[key] += 1
            if seen[key] > old[key]:  # the later stamps are the new ones
                out.append(f"{path}:{line} {where}: # deliberate: {reason}")
    return out


def find_oversized_functions(head, base, max_lines=MAX_FUNC_LINES):
    """New functions over ``max_lines`` logical lines, and functions already over it that grew by more than ``MAX_GROWTH``.

    Each def is measured on its own: defs that share a qualified name (a
    property getter and setter, a redefinition) pair up by order in the file.
    """

    def measure(src):
        out = collections.defaultdict(list)
        for p, text in src.items():
            lines = text.splitlines()
            for q, n in _all_defs(ast.parse(text)):
                out[p, q].append((n.lineno, _logical_lines(lines, n)))
        return out

    new, old = measure(head), measure(base)
    moved = {}
    for (p, q), entries in old.items():
        if (p, q) not in new:
            moved[q] = max([moved.get(q, 0)] + [s for _, s in entries])
    found = []
    for (path, q), entries in sorted(new.items()):
        for i, (line, n) in enumerate(entries):
            if n <= max_lines:
                continue
            if (path, q) in old:
                prior = old[path, q]
                before = prior[i][1] if i < len(prior) else None
            else:
                before = moved.get(q)
            if (
                before is not None
                and before > max_lines
                and n - before <= MAX_GROWTH
            ):
                continue
            why = (
                f"{n} logical lines > {max_lines}"
                if before is None or before <= max_lines
                else f"{n} logical lines, up {n - before} from {before}; at most +{MAX_GROWTH}"
            )
            found.append(f"{path}:{line} {q} ({why})")
    return found


MAX_PROSE_PUBLIC = 30
MAX_PROSE_PRIVATE = 2
MAX_TOTAL_LINES = 100
# Sections that document the signature; the 60-line test counts everything else.
SIGNATURE_SECTIONS = {"Parameters", "Returns", "Raises"}
# The gate's prose cap also leaves out field lists and examples.
UNCAPPED_SECTIONS = SIGNATURE_SECTIONS | {
    "Other Parameters",
    "Attributes",
    "Examples",
}
PARAMETER_SECTIONS = {"Parameters", "Other Parameters"}
# Parameters that may share one numpydoc entry: a declared pair or triple that
# is read as one quantity. Any other entry names one parameter.
DECLARED_GROUPS = {
    ("u", "v"),
    ("dra", "ddec"),
    ("lo", "hi"),
    ("x", "y"),
    ("ra", "dec"),
}
# Any text line may title a section (griffe does the same) except a doctest line.
_SECTION_TITLE = re.compile(r"^(?!>>>|\.\.\. )\S.*$")
_HEADER_PART = re.compile(r"^[\w*,/\s`]+$")
_NAME = re.compile(r"\*{0,2}([A-Za-z_]\w*)")


def _indent(line):
    return len(line) - len(line.lstrip())


def _section_title(lines, i):
    """The numpydoc section title on ``lines[i]``, or ``None``.

    A title is any text line (not a doctest line) followed by a line of
    dashes, whatever their length or indent. ``prose_lines`` and
    ``param_headers`` share it.
    """
    if i + 1 >= len(lines):
        return None
    title, under = lines[i].strip(), lines[i + 1].strip()
    if _SECTION_TITLE.match(title) and set(under) == {"-"}:
        return title
    return None


def _entry_names(entry):
    """Parameter names on a numpydoc entry line, or ``[]`` if it is not one.

    Names are joined by commas, ``/``, ``&``, ``and`` or ``or``. A typed line
    whose colon follows a space (``a b : T``) may also use spaces alone.
    Anything else is prose.
    """
    entry = entry.replace("`", "")
    part, colon, _ = entry.partition(":")
    part = part.strip()
    if colon and entry.partition(":")[0].endswith(" "):
        if _HEADER_PART.match(part):
            return [n for n in _NAME.findall(part) if n not in {"and", "or"}]
    pieces = [
        x
        for x in re.split(r"\s*(?:,|/|&|\band\b|\bor\b)\s*", part)
        if x.strip()
    ]
    if all(_NAME.fullmatch(x) for x in pieces):
        return [x.lstrip("*") for x in pieces]
    return []


def prose_lines(doc, blanks=True, uncapped=SIGNATURE_SECTIONS):
    """Lines of ``doc`` outside the ``uncapped`` sections (by default Parameters, Returns and Raises); blank lines count only if ``blanks``."""
    lines = doc.splitlines()
    skipping = False
    n = 0
    for i, line in enumerate(lines):
        title = _section_title(lines, i)
        if title:
            skipping = title in uncapped
        if not skipping and (blanks or line.strip()):
            n += 1
    return n


def param_headers(doc):
    """Lists of parameter names on each numpydoc ``Parameters`` or ``Other Parameters`` entry line."""
    lines = doc.splitlines()
    in_params, indent0, headers = False, 0, []
    for i, line in enumerate(lines):
        title = _section_title(lines, i)
        if title:
            in_params = title in PARAMETER_SECTIONS
            indent0 = _indent(line)
            continue
        s = line.strip()
        if not in_params or not s or set(s) == {"-"}:
            continue
        if _indent(line) == indent0:
            names = _entry_names(s)
            if names:
                headers.append(names)
    return headers


def _crammed_pairs(doc):
    """Counter of unordered parameter pairs that share a numpydoc entry, outside the declared groups."""
    pairs = collections.Counter()
    for h in param_headers(doc):
        if len(h) > 1 and tuple(h) not in DECLARED_GROUPS:
            pairs.update(
                tuple(sorted((a, b)))
                for k, a in enumerate(h)
                for b in h[k + 1 :]
            )
    return pairs


def _docstring_stats(doc):
    """``(prose lines, total lines, crammed parameter pairs)`` of one docstring."""
    return (
        prose_lines(doc, blanks=False, uncapped=UNCAPPED_SECTIONS),
        len(doc.splitlines()),
        _crammed_pairs(doc),
    )


def _join(stats):
    """The most permissive of several docstrings' stats: max lengths, union of pairs."""
    pairs = collections.Counter()
    for s in stats:
        pairs |= s[2]
    return (max(s[0] for s in stats), max(s[1] for s in stats), pairs)


def _docstrings(src):
    """``{(path, qualname): [(line, private, doc), ...]}`` of every module, class and function docstring in ``src``."""
    out = collections.defaultdict(list)
    for path, text in src.items():
        tree = ast.parse(text)
        stem = pathlib.PurePosixPath(path).stem
        doc = ast.get_docstring(tree, clean=False)
        if doc:
            out[path, "<module>"].append((1, _private(stem), doc))

        def walk(node, prefix):
            for c in ast.iter_child_nodes(node):
                if isinstance(
                    c, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
                ):
                    q = prefix + c.name
                    d = ast.get_docstring(c, clean=False)
                    if d:
                        out[path, q].append((c.lineno, _private(c.name), d))
                    walk(c, q + ".")
                else:
                    walk(c, prefix)

        walk(tree, "")
    return out


def _moved(candidates, added, qualname, path):
    """Stats of the one base docstring ``qualname`` moved from, or ``None``.

    ``candidates`` maps the base paths that dropped ``qualname`` to its stats
    and ``added`` lists the head paths that gained it. A module docstring
    matches only paths with the same stem. A match needs exactly one dropped
    and one added path, so one original grandfathers one copy.
    """
    if qualname == "<module>":
        stem = pathlib.PurePosixPath(path).stem
        candidates = {
            p: s
            for p, s in candidates.items()
            if pathlib.PurePosixPath(p).stem == stem
        }
        added = [p for p in added if pathlib.PurePosixPath(p).stem == stem]
    if len(candidates) == 1 and len(added) == 1:
        return next(iter(candidates.values()))
    return None


def find_docstring_violations(head, base, hard=MAX_TOTAL_LINES):
    """Docstrings in ``head`` that break a cap and are new or grew over ``base``.

    - the whole docstring is over ``hard`` lines (no grandfathering);
    - its prose (summary, description, Notes; not Parameters, Returns,
      Raises, Attributes or Examples; Other Parameters likewise) is over
      ``MAX_PROSE_PUBLIC`` lines, or ``MAX_PROSE_PRIVATE`` for a private name,
      and it is new or longer than before;
    - it has an entry that puts two parameters together that no entry did
      before (a pair outside ``DECLARED_GROUPS``).

    Prose counts non-blank lines. Docstrings pair up with the base by
    ``(path, qualname)`` and order; one in a moved module is judged against
    the one base docstring of that qualname that disappeared (see ``_moved``).
    """
    new, old = _docstrings(head), _docstrings(base)
    stats = {k: [_docstring_stats(d) for _, _, d in v] for k, v in old.items()}
    dropped = collections.defaultdict(dict)  # qualname -> {path: max stats}
    for (p, q), v in stats.items():
        if (p, q) not in new:
            dropped[q][p] = _join(v)
    added = collections.defaultdict(list)  # qualname -> paths that gained it
    for p, q in new:
        if (p, q) not in stats:
            added[q].append(p)
    out = []
    for (path, q), items in sorted(new.items()):
        for i, (line, private, doc) in enumerate(items):
            prose, total, pairs = _docstring_stats(doc)
            if (path, q) in stats and i < len(stats[path, q]):
                before = stats[path, q][i]
            else:
                before = _moved(dropped.get(q, {}), added[q], q, path)
            cap = MAX_PROSE_PRIVATE if private else MAX_PROSE_PUBLIC
            why = []
            if total > hard:
                why.append(f"{total} lines > {hard}")
            if prose > cap and (before is None or prose > before[0]):
                why.append(f"{prose} prose lines > {cap}")
            new_pairs = pairs - (
                before[2] if before else collections.Counter()
            )
            if new_pairs:
                shown = ", ".join("+".join(p) for p in sorted(new_pairs))
                why.append(f"entries name several parameters: {shown}")
            if why:
                out.append(f"{path}:{line} {q} ({'; '.join(why)})")
    return out


def _read_tree(ref=None):
    """``{path: source}`` of ``src/virgil`` on disk, or at git ``ref``."""
    if ref is None:
        return {
            str(p.relative_to(SRC)): p.read_text() for p in SRC.rglob("*.py")
        }
    names = subprocess.run(
        ["git", "ls-tree", "-r", "--name-only", ref, "src/virgil"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    return {
        n[len("src/virgil/") :]: subprocess.run(
            ["git", "show", f"{ref}:{n}"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        for n in names
        if n.endswith(".py")
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json")
    ap.add_argument("--extra", nargs="*", default=[])
    ap.add_argument("--max-stmts", type=int, default=3)
    ap.add_argument("--since")
    ap.add_argument("--audit-stamps", metavar="DIR")
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    if a.audit_stamps:
        root = pathlib.Path(a.audit_stamps)
        stamps = _stamps(
            {
                str(f.relative_to(root)): f.read_text()
                for f in root.rglob("*.py")
            }
        )
        bad = [x for x in stamps if not x[2] or _vacuous(x[2])]
        print(
            f"stamps: {len(stamps)}; vacuous {len(bad)}; kept {len(stamps) - len(bad)}"
        )
        for tag, group in (
            ("vacuous", bad),
            ("kept", [x for x in stamps if x not in bad]),
        ):
            for path, line, reason, _ in group:
                print(f"{tag:8s} {a.audit_stamps}/{path}:{line} {reason}")
        return
    if a.since or a.all:
        head = _read_tree()
        base = {} if a.all else _read_tree(a.since)
        where = "at HEAD" if a.all else f"since {a.since}"
        found = find_single_use(head, base)
        oversized = find_oversized_functions(head, base)
        vacuous = find_vacuous_stamps(head, base)
        docs = find_docstring_violations(head, base)
        print(
            f"single-use private defs (at most {MAX_SINGLE_USE_STMTS} statements) {where}: {len(found)}"
        )
        for f in found:
            print(f"  {f}")
        print(
            f"functions over {MAX_FUNC_LINES} logical lines, or grown by more than {MAX_GROWTH}, {where}: {len(oversized)}"
        )
        for f in oversized:
            print(f"  {f}")
        print(
            f"vacuous # deliberate: stamps (on a def, constant or argument) {where}: {len(vacuous)}"
        )
        for f in vacuous:
            print(f"  {f}")
        print(
            f"docstrings over their caps (new or grown), or naming several undeclared parameters per entry, {where}: {len(docs)}"
        )
        for f in docs:
            print(f"  {f}")
        raise SystemExit(bool(found or oversized or vacuous or docs))
    defs, modules = collect()
    extra = grep_extra(
        {d["name"] for d in defs},
        a.extra or [ROOT / "tests", ROOT / "docs", ROOT / "examples"],
    )
    for d in defs:
        d["extra"] = extra[d["name"]]
    small = [d for d in defs if d["sites"] == 1 and d["stmts"] <= a.max_stmts]
    inline = [d for d in small if not d["decorators"] and not d["extra"]]
    print(
        f"{'module':32s} {'lines':>6s} {'pub':>4s} {'priv':>5s} {'m_pub':>5s} {'m_priv':>6s}"
    )
    for m, v in sorted(modules.items(), key=lambda kv: -kv[1]["priv"]):
        print(
            f"{m:32s} {v['lines']:6d} {v['pub']:4d} {v['priv']:5d} "
            f"{v['methods_pub']:5d} {v['methods_priv']:6d}"
        )
    print(
        f"\n(a) inline: one use, <={a.max_stmts} statements, undecorated, "
        f"unmentioned in tests/docs/examples ({len(inline)}):"
    )
    for d in inline:
        print(
            f"  {d['module']}:{d['line']} {d['name']} "
            f"stmts={d['stmts']} wrapper={d['wrapper']}"
        )
    print(
        "\n(a) keep: the same, but decorated (jit) or mentioned in tests/docs/examples:"
    )
    for d in small:
        if d not in inline:
            why = ", ".join(
                w
                for w, on in (("jit", d["decorators"]), ("tests", d["extra"]))
                if on
            )
            print(f"  {d['module']}:{d['line']} {d['name']} ({why})")
    print("\n(d) no use in src:")
    for d in defs:
        if d["sites"] == 0:
            print(
                f"  {d['module']}:{d['line']} {d['name']} extra={d['extra']}"
            )
    print("\n(b) identical normalized bodies (>=3 statements):")
    by_hash = collections.defaultdict(list)
    for d in defs:
        if d["stmts"] >= 3:
            by_hash[d["hash"]].append(d)
    for g in by_hash.values():
        if len({x["module"] for x in g}) > 1:
            print("  " + "; ".join(f"{x['module']}:{x['name']}" for x in g))
    print("\n(b) same name, several modules (body similarity):")
    names = collections.Counter(d["name"] for d in defs)
    for n, c in names.items():
        if c > 1:
            g = [d for d in defs if d["name"] == n]
            sims = [
                difflib.SequenceMatcher(None, x["body"], y["body"]).ratio()
                for i, x in enumerate(g)
                for y in g[i + 1 :]
            ]
            print(
                f"  {n}: {len(g)} defs, max sim {max(sims):.2f}, "
                f"in {', '.join(d['module'] for d in g)}"
            )
    print(
        "\n(b) near-duplicates by line-shingle overlap (>=8 statements, >=0.3):"
    )
    big = [d for d in defs if d["stmts"] >= 8]
    for d in big:
        d["sh"] = _shingles(d["body"])
    pairs = []
    for i, x in enumerate(big):
        for y in big[i + 1 :]:
            j = len(x["sh"] & y["sh"]) / max(1, len(x["sh"] | y["sh"]))
            if j >= 0.3:
                pairs.append((j, x, y))
    for j, x, y in sorted(pairs, key=lambda t: -t[0]):
        print(
            f"  {j:.2f} {x['module']}:{x['name']} ~ {y['module']}:{y['name']}"
        )
    if a.json:
        for d in defs:
            d.pop("sh", None)
        pathlib.Path(a.json).write_text(
            json.dumps(dict(defs=defs, modules=modules), indent=1)
        )


if __name__ == "__main__":
    main()
