"""The code-shape gate (scripts/code_shape.py, rule 8 in AGENTS.md).

Pure stdlib: parses fixture snippets only. Each rule has a failing and a
passing fixture, placed so that a wrong implementation of that rule fails one.
"""

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "code_shape", ROOT / "scripts" / "code_shape.py"
)
shape = importlib.util.module_from_spec(spec)
spec.loader.exec_module(shape)


def _found(src, base=""):
    return shape.find_single_use({"m.py": src}, {"m.py": base})


def _helper(n_stmts, deco="", comment=""):
    """A private helper with ``n_stmts`` statements, called once by ``f``."""
    body = "".join(f"    a{i} = {i}\n" for i in range(n_stmts - 1))
    return (
        f"{comment}{deco}def _h(x):\n{body}    return x\n\n\n"
        "def f(x):\n    return _h(x)\n"
    )


# ---- single-use rule: the statement threshold --------------------------------


def test_single_use_at_the_threshold_fails():
    assert _found(_helper(shape.MAX_SINGLE_USE_STMTS)) == ["m.py:1 _h"]


def test_single_use_above_the_threshold_passes():
    assert _found(_helper(shape.MAX_SINGLE_USE_STMTS + 1)) == []


def test_threshold_counts_nested_statements():
    def nested(n_inner):
        inner = "".join(f"        a{i} = {i}\n" for i in range(n_inner))
        return (
            f"def _h(x):\n    if x:\n{inner}    return x\n\n\n"
            "def f(x):\n    return _h(x)\n"
        )

    # the ``if`` and the ``return`` count too: 3 inner = 5 statements, 4 = 6
    assert _found(nested(3)) == ["m.py:1 _h"]
    assert _found(nested(4)) == []


def test_docstring_is_not_a_statement():
    src = _helper(shape.MAX_SINGLE_USE_STMTS).replace(
        "def _h(x):\n", 'def _h(x):\n    """Doc."""\n'
    )
    assert _found(src) == ["m.py:1 _h"]


def test_nested_and_method_helpers_fail():
    nested = (
        "def f(x):\n    def _g(y):\n        return y\n\n    return _g(x)\n"
    )
    assert _found(nested) == ["m.py:2 f._g"]
    method = "class C:\n    def _m(self):\n        return 1\n\n    def f(self):\n        return self._m()\n"
    assert _found(method) == ["m.py:2 C._m"]


def test_two_calls_pass():
    src = "def _h():\n    return 1\n\n\ndef f():\n    return _h() + _h()\n"
    assert _found(src) == []


def test_existing_helper_passes():
    src = _helper(2)
    assert _found(src, base=src) == []


# ---- no free-text exemption ---------------------------------------------------


def test_deliberate_comment_no_longer_exempts():
    for comment in (
        "# deliberate: a custom JVP helper that is needed\n",
        "# deliberate: lax.scan body\n",
    ):
        assert _found(_helper(2, comment=comment)) == ["m.py:2 _h"], comment
    same = _helper(2).replace(
        "def _h(x):", "def _h(x):  # deliberate: a real, specific reason"
    )
    assert _found(same) == ["m.py:1 _h"]


def test_test_reference_no_longer_exempts():
    # find_single_use takes no tests argument: a test cannot count as a use.
    with pytest.raises(TypeError):
        shape.find_single_use(
            {"m.py": _helper(2)}, {"m.py": ""}, "from virgil.m import _h"
        )
    assert _found(_helper(2)) == ["m.py:1 _h"]


# ---- structural exemptions ----------------------------------------------------


def test_structural_decorators_pass():
    for deco in (
        "@jax.jit\n",
        "@partial(jax.jit, static_argnums=0)\n",
        "@eqx.filter_jit\n",
        "@jax.custom_jvp\n",
        "@jax.custom_vjp\n",
        "@disp.register\n",
        "@disp.register(int)\n",
        "@functools.cache\n",
        "@functools.lru_cache(maxsize=None)\n",
    ):
        assert _found(_helper(2, deco=deco)) == [], deco


def test_incidental_decorators_do_not_exempt():
    for deco in (
        "@staticmethod\n",
        "@classmethod\n",
        "@property\n",
        "@functools.wraps(g)\n",
        "@typing.overload\n",
    ):
        assert _found(_helper(2, deco=deco)) == ["m.py:2 _h"], deco


def test_custom_derivative_rules_pass():
    src = (
        "@jax.custom_jvp\ndef _f(x):\n    return x\n\n\n"
        "@_f.defjvp\ndef _f_jvp(p, t):\n    return p, t\n\n\n"
        "def g(x):\n    return _f(x)\n"
    )
    assert _found(src) == []


def test_def_passed_as_a_value_passes():
    scan = "def f(xs):\n    def _step(c, x):\n        return c, x\n\n    return lax.scan(_step, 0, xs)\n"
    assert _found(scan) == []
    value = "def _h(x):\n    return x\n\n\ndef f(xs):\n    _h(0)\n    return map(_h, xs)\n"
    assert _found(value) == []
    registry = "def _h(x):\n    return x\n\n\n_TABLE = {'a': _h}\n\n\ndef f():\n    return _h(1)\n"
    assert _found(registry) == []


_BASE = "class A:\n    def _m(self):\n        return 0\n\n    def g(self):\n        return self._m() + self._m()\n"
_SUB = "class B(A):\n    def _m(self):\n        return 1\n\n    def h(self):\n        return self._m()\n"


def test_override_of_a_package_base_method_passes():
    # uses are pooled by name within a module, so the subclass lives in its own
    head = {"a.py": _BASE, "b.py": _SUB}
    assert shape.find_single_use(head, {"a.py": _BASE, "b.py": ""}) == []
    # the subclass of an unknown base, alone in the package, is a plain helper
    alone = {"b.py": _SUB.replace("class B(A):", "class B(Z):")}
    assert shape.find_single_use(alone, {"b.py": ""}) == ["b.py:2 B._m"]


def test_base_hook_with_an_override_passes():
    # the base method is called once (``self._m()``) but dispatches to overrides
    base = "class A:\n    def _m(self):\n        raise NotImplementedError\n\n    def g(self):\n        return self._m()\n"
    alone = {"a.py": base}
    assert shape.find_single_use(alone, {"a.py": ""}) == ["a.py:2 A._m"]
    head = {"a.py": base, "b.py": _SUB.replace("self._m()", "1")}
    assert shape.find_single_use(head, {"a.py": "", "b.py": ""}) == []


def test_same_method_name_on_unrelated_classes_passes():
    one = "class P:\n    def _m(self):\n        return 1\n"
    two = "class Q:\n    def _m(self):\n        return 2\n"
    use = "def f(o):\n    return o._m()\n"
    base = {"a.py": "", "b.py": "", "c.py": ""}
    got = shape.find_single_use({"a.py": one, "b.py": two, "c.py": use}, base)
    assert got == []
    got = shape.find_single_use({"a.py": one, "c.py": use}, base)
    assert got == ["a.py:2 P._m"]


def test_override_through_an_intermediate_class_passes():
    mid = "class Mid(A):\n    pass\n\n\n" + _SUB.replace("(A)", "(Mid)")
    head = {"a.py": _BASE, "b.py": mid}
    assert shape.find_single_use(head, {"a.py": _BASE, "b.py": ""}) == []


def test_dunders_are_not_private_defs():
    src = "class C:\n    def __init__(self):\n        self.a = 1\n\n\ndef f():\n    return C()\n"
    assert _found(src) == []


# ---- new vs moved vs existing -------------------------------------------------


def test_move_to_another_module_is_not_an_addition():
    src = _helper(2)
    assert shape.find_single_use({"new.py": src}, {"old.py": src}) == []


def test_same_name_in_another_module_does_not_hide_a_new_helper():
    new = _helper(2)
    other = "def _h():\n    return 2\n\n\ndef g():\n    return _h() + _h()\n"
    got = shape.find_single_use(
        {"a.py": new, "b.py": other}, {"a.py": "", "b.py": other}
    )
    assert got == ["a.py:1 _h"]


def test_cross_module_import_counts_as_a_second_call():
    a = _helper(2)
    b = "from a import _h\n\n\ndef g():\n    return _h()\n"
    assert shape.find_single_use({"a.py": a, "b.py": b}, {"b.py": b}) == []


# ---- size rule: logical lines -------------------------------------------------


def _fn(n, name="f"):
    """A function with exactly ``n`` logical lines."""
    body = "".join(f"    x{i} = {i}\n" for i in range(n - 1))
    return f"def {name}():\n{body}    return x0\n"


def _over(head, base=""):
    return shape.find_oversized_functions({"m.py": head}, {"m.py": base})


def test_new_function_at_the_limit_passes_and_one_over_fails():
    assert _over(_fn(shape.MAX_FUNC_LINES)) == []
    got = _over(_fn(shape.MAX_FUNC_LINES + 1))
    assert got == ["m.py:1 f (121 logical lines > 120)"]


def test_blank_comment_and_docstring_lines_do_not_count():
    doc = 'def f():\n    """Doc\n\n    more\n    """\n\n    # comment\n'
    src = _fn(shape.MAX_FUNC_LINES).replace("def f():\n", doc, 1)
    assert _over(src) == []
    over = _fn(shape.MAX_FUNC_LINES + 1).replace("def f():\n", doc, 1)
    assert len(_over(over)) == 1
    padded = _fn(shape.MAX_FUNC_LINES).replace("\n    x", "\n\n    # c\n    x")
    assert _over(padded) == []


def test_multiline_call_or_literal_counts_once():
    body = "".join(
        f"    x{i} = {i}\n" for i in range(shape.MAX_FUNC_LINES - 2)
    )
    src = (
        f"def f():\n{body}    y = g(\n        1,\n        2,\n        3,\n    )\n"
        "    z = [\n        1,\n        2,\n    ]\n    return y\n"
    )
    # 118 + y + z + return = 121 logical lines (129 physical)
    assert _over(src) == ["m.py:1 f (121 logical lines > 120)"]
    assert _over(src.replace("    return y\n", "")) == []


def test_grandfathered_function_may_grow_by_ten_only():
    old = _fn(150)
    assert _over(_fn(150 + shape.MAX_GROWTH), old) == []
    got = _over(_fn(150 + shape.MAX_GROWTH + 1), old)
    assert len(got) == 1 and "up 11 from 150" in got[0]
    assert _over(_fn(140), old) == []  # shrinking passes


def test_function_not_over_the_limit_before_may_not_cross_it():
    got = _over(_fn(shape.MAX_FUNC_LINES + 1), _fn(shape.MAX_FUNC_LINES - 3))
    assert len(got) == 1


def test_moved_oversized_function_keeps_its_old_size():
    big = _fn(150)
    moved = {"old.py": ""}, {"old.py": big, "new.py": ""}
    ok = shape.find_oversized_functions(
        {**moved[0], "new.py": _fn(155)}, moved[1]
    )
    assert ok == []
    bad = shape.find_oversized_functions(
        {**moved[0], "new.py": _fn(161)}, moved[1]
    )
    assert len(bad) == 1


def test_new_function_sharing_a_name_with_an_existing_one_is_new():
    big = _fn(150)
    got = shape.find_oversized_functions(
        {"old.py": big, "new.py": _fn(150)}, {"old.py": big}
    )
    assert got == ["new.py:1 f (150 logical lines > 120)"]


# ---- --all mode ---------------------------------------------------------------


def _run_main(monkeypatch, tree, *argv):
    monkeypatch.setattr(
        shape, "_read_tree", lambda ref=None: tree if ref is None else {}
    )
    monkeypatch.setattr(sys, "argv", ["code_shape.py", *argv])
    with pytest.raises(SystemExit) as e:
        shape.main()
    return e.value.code


def test_all_mode_fails_on_existing_violations(monkeypatch, capsys):
    tree = {"m.py": _helper(2) + "\n\n" + _fn(130, "g")}
    assert _run_main(monkeypatch, tree, "--all") == 1
    out = capsys.readouterr().out
    assert "m.py:1 _h" in out and "130 logical lines" in out


def test_all_mode_passes_a_clean_tree(monkeypatch):
    assert _run_main(monkeypatch, {"m.py": _fn(5)}, "--all") == 0


# ---- the vacuity checks that remain (constants and arguments) -----------------


def test_audited_vacuous_reasons_are_rejected():
    for reason in (
        "stage callable",
        "stage callable, patched by tests",
        "one named step per part",
        "dispatch-table callable (_SECTIONS)",
        "argparse callback",
        "float64 boundary (in_float64) around the NUTS run",
        "jit/vmap boundary, 59 lines",
        "speed",
        "readability",
        "60 lines",
        "85 lines, tested directly",
        "imported by aliases.py; unit-tested",
        "named check, keeps numpyro_model short",
        "named pipeline step",
    ):
        assert shape._vacuous(reason), reason


def test_each_vacuous_stem_is_rejected():
    for stem in shape._VACUOUS_STEMS:
        for reason in (stem, f"{stem.upper()}: unit-tested", f"the {stem}"):
            assert shape._vacuous(reason), reason


def test_specific_reasons_are_not_vacuous():
    for reason in (
        "custom_jvp rule, an implicit-function derivative",
        "lax.while_loop body, jitted with its solve",
        "Gauss-Legendre quadrature in ln f, anchored at the bound nearest the peak",
    ):
        assert not shape._vacuous(reason), reason


def test_audit_counts_vacuous_and_kept():
    src = "# deliberate: {}\ndef _h():\n    return 1\n\n\ndef f():\n    return _h()\n"
    both = src.format("test seam") + src.format("a lax.scan body")
    got = shape._stamps({"m.py": both})
    assert [bool(shape._vacuous(r)) for _, _, r, _ in got] == [True, False]


def test_stamp_on_any_line_of_a_multiline_signature_is_found():
    for where, text in (
        (
            "above",
            "# deliberate: x\ndef _h(\n    a,\n    b,\n):\n    return 1\n",
        ),
        (
            "close",
            "def _h(\n    a,\n    b,\n):  # deliberate: x\n    return 1\n",
        ),
        (
            "mid",
            "def _h(\n    a,  # deliberate: x\n    b,\n):\n    return 1\n",
        ),
    ):
        assert len(shape._stamps({"m.py": text})) == 1, where
    body = "def _h(\n    a,\n):\n    # deliberate: x\n    return 1\n"
    assert shape._stamps({"m.py": body}) == []
