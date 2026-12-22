"""Ask for a reason when a change moves a test limit.

Usage: ``python scripts/check_test_limits.py --since origin/main``.

The rules are "Test limits" in ``CONTRIBUTING.md``. This compares the
``tests/**/*.py`` files that differ from the merge base of ``REF`` and HEAD,
as parsed code, and prints each changed limit that lacks its comment::

    # limit: (rounding|statistical|science|measured): <reason>

It exits 0 if there is none, 1 if there is, and 2 if it cannot compare.

A limit is a number in ``rtol=``, ``atol=``, ``rel=``, ``abs=`` or the third
and fourth arguments of ``allclose``/``assert_allclose``; a number in an
``assert`` on one side of ``<``, ``<=``, ``>`` or ``>=``; or a number assigned
to a name containing ``tol``. New test functions (and other new scopes) are
not checked. It reads only, and needs only the standard library.
"""

import argparse
import ast
import collections
import copy
import dataclasses
import datetime
import difflib
import operator
import re
import subprocess
import sys

KWARGS = ("rtol", "atol", "rel", "abs")
POSITIONAL = ("allclose", "assert_allclose")
# The tolerance a call applies when the argument is absent.
DEFAULTS = {
    "assert_allclose": {"rtol": 1e-7, "atol": 0.0},
    "allclose": {"rtol": 1e-5, "atol": 1e-8},
    "isclose": {"rtol": 1e-5, "atol": 1e-8},
    "approx": {"rel": 1e-6, "abs": 1e-12},
}
# Calls whose arguments are still part of a bound.
THROUGH = ("max", "min", "maximum", "minimum", "fmax", "array", "asarray")
FOLD = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}
KINDS = ("rounding", "statistical", "science", "measured")
MARKER = re.compile(r"#\s*limit:\s*(\w+)\s*:(.*)")
MIN_WORDS = 5
MIN_RUNS = 100


@dataclasses.dataclass(frozen=True)
class Limit:
    role: str  # "bound", "tol" or the keyword
    shape: str  # the expression with its numbers blanked
    nums: tuple  # ((sense, value), ...); sense +1: larger is looser


@dataclasses.dataclass
class Unit:
    """One statement: its code without the limits, and the limits."""

    path: str
    scope: str
    line: int
    skeleton: str
    limits: tuple
    calls: tuple  # comparison functions, for their default tolerances

    @property
    def key(self):
        return self.skeleton, self.limits


def _number(node):
    """The value of a constant numeric expression, else None."""
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool):
            return None
        return node.value if isinstance(node.value, (int, float)) else None
    if isinstance(node, ast.UnaryOp):
        if isinstance(node.op, (ast.USub, ast.UAdd)):
            value = _number(node.operand)
            if value is None:
                return None
            return -value if isinstance(node.op, ast.USub) else value
    if isinstance(node, ast.BinOp) and type(node.op) in FOLD:
        left, right = _number(node.left), _number(node.right)
        if left is None or right is None:
            return None
        if isinstance(node.op, ast.Pow) and abs(right) > 1000:
            return None
        try:
            return FOLD[type(node.op)](float(left), float(right))
        except (ArithmeticError, TypeError):
            return None
    return None


def _name(func):
    if isinstance(func, ast.Attribute):
        return func.attr
    return func.id if isinstance(func, ast.Name) else ""


def _blank(node, sense, found):
    """``node`` with each limit number replaced by ``_L``, noted in ``found``."""
    value = _number(node)
    if value is not None:
        found.append((sense, float(value)))
        return ast.Name("_L")
    if isinstance(node, ast.UnaryOp):
        flip = -1 if isinstance(node.op, ast.USub) else 1
        node.operand = _blank(node.operand, sense * flip, found)
    elif isinstance(node, ast.BinOp):
        node.left = _blank(node.left, sense, found)
        if not isinstance(node.op, ast.Pow):
            flip = -1 if isinstance(node.op, (ast.Sub, ast.Div)) else 1
            node.right = _blank(node.right, sense * flip, found)
    elif isinstance(node, ast.IfExp):
        node.body = _blank(node.body, sense, found)
        node.orelse = _blank(node.orelse, sense, found)
    elif isinstance(node, (ast.Tuple, ast.List)):
        node.elts = [_blank(e, sense, found) for e in node.elts]
    elif isinstance(node, ast.Dict):
        node.values = [_blank(v, sense, found) for v in node.values]
    elif isinstance(node, ast.Call) and _name(node.func) in THROUGH:
        node.args = [_blank(a, sense, found) for a in node.args]
    return node


def _is_size(node):
    """``len(x)``, ``x.shape``, ``x.ndim``, ``x.size`` or an item of one."""
    if isinstance(node, ast.Subscript):
        node = node.value
    if isinstance(node, ast.Call):
        return _name(node.func) == "len"
    return isinstance(node, ast.Attribute) and node.attr in (
        "shape",
        "ndim",
        "size",
    )


class _Strip(ast.NodeTransformer):
    """Take the limits out of one statement's expressions."""

    def __init__(self, in_assert):
        self.in_assert = in_assert
        self.limits = []
        self.calls = []

    def visit_Subscript(self, node):
        node.value = self.visit(node.value)  # numbers in the index are not
        return node

    def visit_Call(self, node):
        self.generic_visit(node)
        name = _name(node.func)
        pairs = [(k.arg, k.value) for k in node.keywords if k.arg in KWARGS]
        node.keywords = [k for k in node.keywords if k.arg not in KWARGS]
        if name in POSITIONAL:
            pairs += list(zip(("rtol", "atol"), node.args[2:4]))
            node.args = node.args[:2] + node.args[4:]
        if name in DEFAULTS:
            self.calls.append(name)
        for role, value in pairs:
            found = []
            shape = ast.dump(_blank(value, 1, found))
            self.limits.append(Limit(role, shape, tuple(found)))
        return node

    def visit_Compare(self, node):
        self.generic_visit(node)
        if not self.in_assert:
            return node
        sides = [node.left, *node.comparators]
        senses = [{}, {}]
        for i, op in enumerate(node.ops):
            if isinstance(op, (ast.Lt, ast.LtE)):
                low, high = i, i + 1
            elif isinstance(op, (ast.Gt, ast.GtE)):
                low, high = i + 1, i
            else:
                continue
            pair = sides[i], sides[i + 1]
            if any(map(_is_size, pair)) and any(
                isinstance(_number(s), int) for s in pair
            ):
                continue
            senses[0][low] = -1
            senses[1][high] = 1
        for which in senses:
            for i, sense in which.items():
                found = []
                sides[i] = _blank(sides[i], sense, found)
                shape = ast.dump(sides[i])
                self.limits += [Limit("bound", shape, (n,)) for n in found]
        node.left, node.comparators = sides[0], sides[1:]
        return node


def _targets(stmt):
    if isinstance(stmt, ast.Assign):
        return stmt.targets
    if isinstance(stmt, (ast.AnnAssign, ast.AugAssign)):
        return [stmt.target]
    return []


def _unit(stmt, path, scope):
    """The :class:`Unit` of a statement's own expressions (not its body's)."""
    node = copy.copy(stmt)
    for field, value in ast.iter_fields(stmt):
        if field in ("body", "orelse", "finalbody", "handlers", "cases"):
            setattr(node, field, [])
        else:
            setattr(node, field, copy.deepcopy(value))
    if isinstance(node, ast.Assert):
        node.msg = None
    strip = _Strip(isinstance(node, ast.Assert))
    strip.generic_visit(node)
    if any(
        "tol" in (_name(t) or "").lower() for t in _targets(node)
    ) and getattr(node, "value", None):
        found = []
        node.value = _blank(node.value, 1, found)
        shape = ast.dump(node.value)
        strip.limits += [Limit("tol", shape, (n,)) for n in found]
    if not strip.limits and not strip.calls:
        return None
    return Unit(
        path,
        scope,
        stmt.lineno,
        ast.dump(node),
        tuple(strip.limits),
        tuple(strip.calls),
    )


def parse(path, source):
    """``(units, scopes)``: the statements with limits, and every scope name."""
    units, scopes = [], {""}

    def walk(node, scope):
        for child in ast.iter_child_nodes(node):
            inner = scope
            if isinstance(
                child,
                (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef),
            ):
                inner = f"{scope}.{child.name}" if scope else child.name
                scopes.add(inner)
            if isinstance(child, ast.stmt):
                unit = _unit(child, path, inner)
                if unit:
                    units.append(unit)
            walk(child, inner)

    walk(ast.parse(source, path), "")
    return units, scopes


def _looser(old, new):
    """Whether unit ``new`` is visibly looser than ``old``."""

    def by_role(unit):
        out = collections.defaultdict(list)
        for limit in unit.limits:
            out[limit.role].append(limit)
        return out

    was, now = by_role(old), by_role(new)
    defaults = {}
    for name in old.calls + new.calls:
        defaults.update(DEFAULTS[name])
    for role in set(was) | set(now):
        a, b = was.get(role, []), now.get(role, [])
        if role in defaults and len(a) + len(b) == 1:
            one = (a or b)[0]
            if len(one.nums) == 1 and one.shape == ast.dump(ast.Name("_L")):
                default = Limit(role, one.shape, ((1, defaults[role]),))
                a, b = a or [default], b or [default]
        for x, y in zip(a, b):
            if x.shape != y.shape or len(x.nums) != len(y.nums):
                continue
            if any(s * (v - u) > 0 for (s, u), (_, v) in zip(x.nums, y.nums)):
                return True
    return False


def _match(old, new):
    """Drop equal units from both lists, one for one."""
    spare = collections.Counter(u.key for u in old)
    left = []
    for unit in new:
        if spare[unit.key]:
            spare[unit.key] -= 1
        else:
            left.append(unit)
    kept = []
    for unit in old:
        if spare[unit.key]:
            spare[unit.key] -= 1
            kept.append(unit)
    return kept, left


def changed_limits(base, head, renames=None):
    """``[(unit, looser), ...]`` for the statements whose limits changed.

    ``base`` and ``head`` map path to source for the touched files;
    ``renames`` maps a new path to its old one.
    """
    renames = renames or {}
    old, new = collections.defaultdict(list), collections.defaultdict(list)
    scopes = {}
    for side, files, units in (("base", base, old), ("head", head, new)):
        scopes[side] = set()
        for path, source in files.items():
            found, names = parse(path, source)
            at = renames.get(path, path) if side == "head" else path
            scopes[side] |= {(at, n) for n in names}
            for unit in found:
                units[at, unit.scope].append(unit)

    # A head scope is compared with the base scope of the same name in the
    # same file, or else with the only one of that name that has gone.
    gone = collections.defaultdict(list)
    for path, name in scopes["base"] - scopes["head"]:
        gone[name].append((path, name))
    moved = {}
    for key in new:
        if key not in scopes["base"] and key[1] and len(gone[key[1]]) == 1:
            moved[key] = gone[key[1]][0]
    pairs = {k: moved.get(k, k) for k in new}

    for key, was in pairs.items():
        old[was], new[key] = _match(old[was], new[key])

    out = []
    for key, was in pairs.items():
        waiting = collections.defaultdict(list)
        for unit in old[was]:
            waiting[unit.skeleton].append(unit)
        left = []
        for unit in new[key]:
            if waiting[unit.skeleton]:
                before = waiting[unit.skeleton].pop(0)
                old[was].remove(before)
                out.append((unit, _looser(before, unit)))
            else:
                left.append(unit)
        new[key] = left

    # Assertions moved unchanged, within or between files.
    rest_old = [u for units in old.values() for u in units if u.limits]
    rest_new = [u for units in new.values() for u in units if u.limits]
    matched_old, rest_new = _match(rest_old, rest_new)
    spare = {id(u) for u in matched_old}
    fresh = {id(u) for u in rest_new}

    # Rewritten lines: a function that loses a limit and gains another.
    for key, was in pairs.items():
        if was not in scopes["base"]:
            continue
        lost = [u for u in old[was] if id(u) in spare]
        gained = [u for u in new[key] if id(u) in fresh]
        out += _rewritten(lost, gained)
    return sorted(out, key=lambda x: (x[0].path, x[0].line))


def _rewritten(lost, gained):
    """The ``gained`` units of one scope that replace a ``lost`` limit."""

    def numbers(units):
        return collections.Counter(
            n for u in units for limit in u.limits for n in limit.nums
        )

    missing = numbers(lost) - numbers(gained)
    added = numbers(gained) - numbers(lost)
    if not missing:
        return []
    out = []
    for unit in gained:
        if not any(n in added for limit in unit.limits for n in limit.nums):
            continue
        before = max(
            (u for u in lost if u.limits),
            key=lambda u: difflib.SequenceMatcher(
                None, u.skeleton, unit.skeleton, autojunk=False
            ).ratio(),
        )
        # Visibly looser only where the number sits in the same expression:
        # ``> 1e7`` becoming ``> 0.5 * n`` is a change, not a loosening.
        looser = any(
            new.shape == old.shape
            and any(
                (s, v) in added
                and (t, u) in missing
                and s == t
                and s * (v - u) > 0
                for s, v in new.nums
                for t, u in old.nums
            )
            for new in unit.limits
            for old in before.limits
        )
        out.append((unit, looser))
    return out


def _comment(lines, line):
    """The comment lines directly above 1-based ``line``."""
    block = []
    for text in reversed(lines[: line - 1]):
        if not text.strip().startswith("#"):
            break
        block.append(text.strip())
    return block[::-1]


def problem(lines, line, looser):
    """What the comment above ``line`` lacks, or None."""
    block = _comment(lines, line)
    marks = [i for i, text in enumerate(block) if MARKER.match(text)]
    if not marks:
        return "needs a '# limit: <kind>: <reason>' comment directly above"
    kind, first = MARKER.match(block[marks[-1]]).groups()
    rest = [text.lstrip("# ") for text in block[marks[-1] + 1 :]]
    reason = " ".join([first, *rest])
    if kind not in KINDS:
        return f"unknown kind '{kind}': use one of {', '.join(KINDS)}"
    if len(reason.split()) < MIN_WORDS:
        return f"the reason needs at least {MIN_WORDS} words"
    if kind == "measured":
        runs = re.search(r"\bn\s*=\s*(\d+)", reason)
        if not runs or int(runs[1]) < MIN_RUNS:
            return f"'measured' needs n=<runs>, {MIN_RUNS} or more"
    if kind == "statistical":
        if not re.search(r"\bp\s*=\s*\d*\.?\d+(e-?\d+)?", reason):
            return "'statistical' needs p=<number>"
    if looser:
        day = re.search(r"\bapproved (\d{4}-\d{2}-\d{2})\b", reason)
        try:
            datetime.date.fromisoformat(day[1] if day else "")
        except ValueError:
            return "is looser, so also needs 'approved YYYY-MM-DD'"
    return None


def check(base, head, renames=None):
    """``["path:line: what is wrong", ...]`` for the changed limits."""
    out = []
    for unit, looser in changed_limits(base, head, renames):
        what = problem(head[unit.path].splitlines(), unit.line, looser)
        if what:
            where = unit.scope or "module"
            out.append(
                f"{unit.path}:{unit.line}: changed limit in {where}: {what}"
            )
    return out


def _git(root, *args):
    return subprocess.run(
        ["git", "-C", root, *args], capture_output=True, text=True, check=True
    ).stdout


def diff_since(ref, root="."):
    """``(base, head, renames)`` of the test files changed since ``ref``."""
    root = _git(root, "rev-parse", "--show-toplevel").strip()
    since = _git(root, "merge-base", ref, "HEAD").strip()
    fields = _git(
        root, "diff", "--name-status", "-z", "-M", since, "--", "tests"
    ).split("\0")[:-1]
    base, head, renames = {}, {}, {}
    changes = []
    while fields:
        status = fields.pop(0)[0]
        old = fields.pop(0)
        new = fields.pop(0) if status in "RC" else old
        changes.append((status, old, new))
    untracked = _git(
        root, "ls-files", "-z", "--others", "--exclude-standard", "tests"
    ).split("\0")[:-1]
    changes += [("A", path, path) for path in untracked]
    for status, old, new in changes:
        if status != "A" and old.endswith(".py"):
            base[old] = _git(root, "show", f"{since}:{old}")
        if status != "D" and new.endswith(".py"):
            with open(f"{root}/{new}", encoding="utf-8") as f:
                head[new] = f.read()
        if status == "R":
            renames[new] = old
    return base, head, renames


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--since", required=True, metavar="REF")
    a = ap.parse_args(argv)
    try:
        base, head, renames = diff_since(a.since)
        found = check(base, head, renames)
    except subprocess.CalledProcessError as error:
        print(f"cannot compare with {a.since}: {error.stderr.strip()}")
        return 2
    print(
        f"changed test limits without a reason since {a.since}: {len(found)}"
    )
    for line in found:
        print(f"  {line}")
    if found:
        print('See "Test limits" in CONTRIBUTING.md.')
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
