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


def test_thresholds_are_the_documented_ones():
    assert (shape.MAX_SINGLE_USE_STMTS, shape.MAX_FUNC_LINES) == (5, 120)
    assert shape.MAX_GROWTH == 10


# ---- single-use rule: the statement threshold --------------------------------


def test_uncalled_private_def_is_not_flagged():
    assert _found("def _h():\n    return 1\n") == []


def test_single_use_at_the_threshold_fails():
    assert _found(_helper(5)) == ["m.py:1 _h"]


def test_single_use_above_the_threshold_passes():
    assert _found(_helper(6)) == []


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
    src = _helper(5).replace("def _h(x):\n", 'def _h(x):\n    """Doc."""\n')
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
    ):
        assert _found(_helper(2, deco=deco)) == [], deco


def test_incidental_decorators_do_not_exempt():
    for deco in (
        "@staticmethod\n",
        "@classmethod\n",
        "@property\n",
        "@functools.wraps(g)\n",
        "@typing.overload\n",
        "@functools.cache\n",
        "@in_float64\n",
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


def test_same_method_name_on_unrelated_classes_fails():
    one = "class P:\n    def _m(self):\n        return 1\n"
    two = "class Q:\n    def _m(self):\n        return 2\n"
    use = "def f(o):\n    return o._m()\n"
    base = {"a.py": "", "b.py": "", "c.py": ""}
    got = shape.find_single_use({"a.py": one, "b.py": two, "c.py": use}, base)
    assert got == ["a.py:2 P._m", "b.py:2 Q._m"]
    # a trivial single-use ``_validate`` on a new class is not excused by another class's
    got = shape.find_single_use(
        {
            "a.py": one.replace("_m", "_validate").replace("P", "New"),
            "b.py": two.replace("_m", "_validate"),
            "c.py": use.replace("_m", "_validate"),
        },
        base,
    )
    assert got == ["a.py:2 New._validate", "b.py:2 Q._validate"]


def test_methods_of_classes_related_by_inheritance_pass():
    base = "class A:\n    def _m(self):\n        raise NotImplementedError\n"
    sub = "class B(A):\n    def _m(self):\n        return 1\n"
    use = "def f(o):\n    return o._m()\n"
    z = {"a.py": "", "b.py": "", "c.py": ""}
    got = shape.find_single_use({"a.py": base, "b.py": sub, "c.py": use}, z)
    assert got == []  # the base hook and its override
    # the same names with no inheritance between the classes
    unrelated = sub.replace("class B(A):", "class B:")
    got = shape.find_single_use(
        {"a.py": base, "b.py": unrelated, "c.py": use}, z
    )
    assert got == ["a.py:2 A._m", "b.py:2 B._m"]
    # a subclass of a class two levels up is related to it
    deep = "class Mid(A):\n    pass\n\n\nclass B(Mid):\n    def _m(self):\n        return 1\n"
    got = shape.find_single_use({"a.py": base, "b.py": deep, "c.py": use}, z)
    assert got == []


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
    assert _over(_fn(120)) == []
    got = _over(_fn(121))
    assert got == ["m.py:1 f (121 logical lines > 120)"]


def test_blank_comment_and_docstring_lines_do_not_count():
    doc = 'def f():\n    """Doc\n\n    more\n    """\n\n    # comment\n'
    src = _fn(120).replace("def f():\n", doc, 1)
    assert _over(src) == []
    over = _fn(121).replace("def f():\n", doc, 1)
    assert len(_over(over)) == 1
    padded = _fn(120).replace("\n    x", "\n\n    # c\n    x")
    assert _over(padded) == []


def test_multiline_call_or_literal_counts_once():
    body = "".join(f"    x{i} = {i}\n" for i in range(118))
    src = (
        f"def f():\n{body}    y = g(\n        1,\n        2,\n        3,\n    )\n"
        "    z = [\n        1,\n        2,\n    ]\n    return y\n"
    )
    # 118 + y + z + return = 121 logical lines (129 physical)
    assert _over(src) == ["m.py:1 f (121 logical lines > 120)"]
    assert _over(src.replace("    return y\n", "")) == []


def test_grandfathered_function_may_grow_by_ten_only():
    old = _fn(150)
    assert _over(_fn(160), old) == []
    got = _over(_fn(161), old)
    assert len(got) == 1 and "up 11 from 150" in got[0]
    assert _over(_fn(140), old) == []  # shrinking passes


def test_function_not_over_the_limit_before_may_not_cross_it():
    got = _over(_fn(121), _fn(117))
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
    # a comment in the body is a stamp, but not the def's
    assert shape._stamps({"m.py": body})[0][3] == "<constant or argument>"


def test_getter_and_setter_with_one_qualname_are_both_measured():
    big = _fn(131, "v").replace("def v():", "def v(self):")
    src = (
        "class C:\n    @property\n"
        + "".join("    " + ln + "\n" for ln in big.splitlines())
        + "\n    @v.setter\n    def v(self, x):\n        self._v = x\n"
    )
    got = _over(src)
    assert len(got) == 1 and "C.v (131 logical lines > 120)" in got[0]
    # the small setter listed last must not hide the big getter, and vice versa
    swapped = (
        "class C:\n    @v.setter\n    def v(self, x):\n        self._v = x\n\n    @property\n"
        + "".join("    " + ln + "\n" for ln in big.splitlines())
    )
    assert len(_over(swapped)) == 1
    # a grandfathered getter is judged against its own old size, not the setter's
    old = src
    grown = src.replace(
        "def v(self):\n", "def v(self):\n" + "        z = 0\n" * 12, 1
    )
    got = _over(grown, base=old)
    assert len(got) == 1 and "up 12 from 131" in got[0]
    assert _over(src, base=old) == []


def test_override_calling_super_passes():
    # the super() call is the method's only use (the framework calls it)
    own = "class C(Ext):\n    def _setup(self):\n        super()._setup()\n        return 1\n"
    assert _found(own) == []
    not_super = own.replace("super()._setup()", "helper._setup()")
    assert _found(not_super) == ["m.py:2 C._setup"]


# ---- stamps of every kind: vacuous ones fail ------------------------------------

_KINDS = {
    "def": "# deliberate: {r}\ndef _h():\n    return 1\n",
    "signature": "def f(\n    a,  # deliberate: {r}\n):\n    return a\n",
    "constant": "X = 3  # deliberate: {r}\n",
    "argument": "def f(y):\n    return y\n\n\nf(1, mixed=False)  # deliberate: {r}\n",
}


def test_vacuous_stamp_of_every_kind_fails_and_a_specific_one_passes():
    for kind, tmpl in _KINDS.items():
        bad = {"m.py": tmpl.format(r="speed")}
        assert len(shape.find_vacuous_stamps(bad, {"m.py": ""})) == 1, kind
        empty = {"m.py": tmpl.format(r="")}
        assert len(shape.find_vacuous_stamps(empty, {"m.py": ""})) == 1, kind
        good = {
            "m.py": tmpl.format(r="the null must not get the broad companion")
        }
        assert shape.find_vacuous_stamps(good, {"m.py": ""}) == [], kind


def test_existing_vacuous_stamp_is_grandfathered_but_a_second_is_not():
    one = {"m.py": _KINDS["constant"].format(r="speed")}
    assert shape.find_vacuous_stamps(one, one) == []
    two = {"m.py": one["m.py"] + "Y = 4  # deliberate: speed\n"}
    assert len(shape.find_vacuous_stamps(two, one)) == 1
    moved = {"n.py": one["m.py"]}
    assert len(shape.find_vacuous_stamps(moved, one)) == 1


def test_stamp_inside_a_string_is_not_a_stamp():
    src = {"m.py": 'X = "# deliberate: speed"\n'}
    assert shape.find_vacuous_stamps(src, {}) == []


def test_all_mode_fails_on_a_vacuous_stamp(monkeypatch, capsys):
    tree = {"m.py": _KINDS["constant"].format(r="named step")}
    assert _run_main(monkeypatch, tree, "--all") == 1
    assert "vacuous" in capsys.readouterr().out


def test_annotated_signature_ends_at_its_own_colon():
    src = (
        "def _h(a: dict[str, int],\n       b: int = 1) -> dict:  # deliberate: a lax.scan body\n"
        "    return a\n"
    )
    assert len(shape._stamps({"m.py": src})) == 1
    body = "def _h(a: dict[str, int]) -> dict:\n    x = {1: 2}  # deliberate: speed\n    return a\n"
    assert shape._stamps({"m.py": body})[0][3] == "<constant or argument>"


# ---- report-only signals (scripts/code_shape_metrics.py) ----------------------

mspec = importlib.util.spec_from_file_location(
    "code_shape_metrics", ROOT / "scripts" / "code_shape_metrics.py"
)
metrics = importlib.util.module_from_spec(mspec)
mspec.loader.exec_module(metrics)


def _stats(tmp_path, src):
    (tmp_path / "m.py").write_text(src)
    return metrics.stats(tmp_path)


def test_signal_private_defs_with_eight_parameters(tmp_path):
    def sig(n, extra=""):
        return f"def _h({extra}{', '.join(f'a{i}' for i in range(n))}):\n    return 1\n"

    assert _stats(tmp_path, sig(8))["private_defs_8_params"] == 1
    assert _stats(tmp_path, sig(7))["private_defs_8_params"] == 0
    # self does not count: a method with 7 real parameters is under the line
    meth = (
        "class C:\n    def _h(self, "
        + ", ".join(f"a{i}" for i in range(7))
        + "):\n        return 1\n"
    )
    assert _stats(tmp_path, meth)["private_defs_8_params"] == 0
    assert (
        _stats(tmp_path, sig(8).replace("def _h", "def h"))[
            "private_defs_8_params"
        ]
        == 0
    )


def test_signal_fmt_skip_outside_constant_tables(tmp_path):
    table = "_T = (\n    1,  # fmt: skip\n)\n"
    assert _stats(tmp_path, table)["fmt_skip_outside_tables"] == 0
    code = "def f():\n    x = 1  # fmt: skip\n    return x\n"
    assert _stats(tmp_path, code)["fmt_skip_outside_tables"] == 1


def test_signal_monolith_lines_count_nested_defs_once(tmp_path):
    inner = (
        "    def g():\n"
        + "".join(f"        y{i} = {i}\n" for i in range(130))
        + "        return y0\n"
    )
    src = "def f():\n" + inner + "    return g\n"
    # f holds 1 (def g) + 131 + 1 = 133 logical lines; g's 131 are not added again
    assert _stats(tmp_path, src)["monolith_logical_lines"] == 133
    assert _stats(tmp_path, _fn(120))["monolith_logical_lines"] == 0


def test_metrics_logical_lines_agree_with_the_gate():
    src = 'def f(x):\n    """Doc."""\n\n    # c\n    y = g(\n        1,\n        2,\n    )\n    return y\n'
    import ast

    node = ast.parse(src).body[0]
    assert (
        metrics._logical(src.splitlines(), node)
        == shape._logical_lines(src.splitlines(), node)
        == 2
    )


# ---- docstring caps -----------------------------------------------------------


def _doc_src(name, prose=0, params=""):
    """A function ``name``; its docstring is a summary, ``prose`` more lines, then a Parameters section."""
    lines = ["Summary."]
    if prose:
        lines += [""] + [f"Line {i}." for i in range(prose)]
    if params:
        lines += ["", "Parameters", "----------"] + params.splitlines()
    body = "\n".join(("    " + x) if x else "" for x in lines)
    return f'def {name}(a, b):\n    """{body.lstrip()}"""\n    return a\n'


def _docs(head, base=""):
    return shape.find_docstring_violations({"m.py": head}, {"m.py": base})


def test_literal_docstring_caps():
    assert (shape.MAX_PROSE_PUBLIC, shape.MAX_PROSE_PRIVATE) == (30, 2)


def test_public_prose_cap_is_30_lines():
    # the summary plus the description lines; blank lines do not count
    assert _docs(_doc_src("f", prose=29)) == []
    got = _docs(_doc_src("f", prose=30))
    assert len(got) == 1 and "31 prose lines > 30" in got[0]


def test_blank_lines_and_closing_quote_line_do_not_count():
    # summary + one sentence is 2 lines whatever the layout
    layouts = [
        '"""Summary.\n\nOne sentence."""',
        '"""Summary.\n\nOne sentence.\n"""',
        '"""Summary.\nOne sentence.\n\n\n"""',
    ]
    for doc in layouts:
        assert _docs(f"def _f():\n    {doc}\n") == [], doc
    three = '"""Summary.\n\nOne.\nTwo."""'
    assert len(_docs(f"def _f():\n    {three}\n")) == 1


def test_private_prose_cap_is_2_lines():
    assert _docs(_doc_src("_f", prose=0)) == []
    assert _docs(_doc_src("_f", prose=0, params="a : int\n    A.")) == []
    assert _docs(_doc_src("_f", prose=1)) == []  # summary + one sentence
    got = _docs(_doc_src("_f", prose=2))
    assert len(got) == 1 and "3 prose lines > 2" in got[0]
    # a private module is private too
    mod = shape.find_docstring_violations(
        {"_m.py": '"""Summary.\n\nMore.\nAnd more.\n"""\n'}, {"_m.py": ""}
    )
    assert len(mod) == 1


def test_parameters_returns_raises_do_not_count_as_prose():
    params = "\n".join(f"p{i} : float\n    Entry." for i in range(40))
    assert _docs(_doc_src("f", prose=5, params=params)) == []
    assert _docs(_doc_src("_f", prose=0, params=params)) == []


def test_notes_count_as_prose():
    src = (
        'def f():\n    """Summary.\n\n    Notes\n    -----\n'
        + "    x\n" * 40
        + '    """\n'
    )
    assert len(_docs(src)) == 1


def test_whole_docstring_is_hard_capped_at_100_even_if_grandfathered():
    def many(n):
        return "\n".join(f"p{i} : float\n    Entry." for i in range(n))

    src = _doc_src("f", params=many(50))
    assert len(_docs(src)) == 1 and "lines > 100" in _docs(src)[0]
    assert len(_docs(src, base=src)) == 1  # no grandfathering
    assert _docs(_doc_src("f", params=many(40))) == []
    # the boundary: 4 + 2n lines in all is 100 for n = 48, and one more line is 101
    assert _docs(_doc_src("f", params=many(48))) == []
    got = _docs(_doc_src("f", params=many(48) + "\nlone : float"))
    assert len(got) == 1 and "101 lines > 100" in got[0]


def test_grandfathered_docstring_may_not_grow_but_may_stay():
    old = _doc_src("f", prose=40)
    assert _docs(old, base=old) == []
    assert _docs(_doc_src("f", prose=30), base=old) == []  # shrinking
    got = _docs(_doc_src("f", prose=41), base=old)
    assert len(got) == 1


def test_moved_docstring_is_judged_against_its_old_self():
    old = _doc_src("f", prose=40)
    got = shape.find_docstring_violations({"new.py": old}, {"old.py": old})
    assert got == []
    got = shape.find_docstring_violations(
        {"new.py": _doc_src("f", prose=41)}, {"old.py": old}
    )
    assert len(got) == 1


def test_a_deleted_module_docstring_does_not_excuse_a_new_module():
    long = '"""' + "\n".join(f"Line {i}." for i in range(50)) + '\n"""\n'
    # a renamed module is judged as new: no stem match
    got = shape.find_docstring_violations({"new.py": long}, {"old.py": long})
    assert len(got) == 1
    # an unrelated new module cannot borrow a deleted module's docstring
    got = shape.find_docstring_violations(
        {"keep.py": "", "fresh.py": long}, {"keep.py": "", "gone.py": long}
    )
    assert len(got) == 1
    # the same stem in another directory is the same module
    got = shape.find_docstring_violations({"b/m.py": long}, {"a/m.py": long})
    assert got == []


def test_moved_function_needs_exactly_one_dropped_original():
    old = _doc_src("_refine", prose=40)
    two_gone = {"a.py": old, "b.py": old}
    got = shape.find_docstring_violations(
        {"c.py": _doc_src("_refine", prose=30)}, two_gone
    )
    assert len(got) == 1  # ambiguous: judged as new
    got = shape.find_docstring_violations(
        {"c.py": _doc_src("_refine", prose=30)}, {"a.py": old}
    )
    assert got == []


def test_one_parameter_per_entry():
    one = "a : float\n    A.\nb : float\n    B."
    two = "a, b : float\n    Both."
    assert _docs(_doc_src("f", params=one)) == []
    got = _docs(_doc_src("f", params=two))
    assert len(got) == 1 and "several parameters" in got[0]


def test_declared_groups_may_share_an_entry():
    for names in ("u, v", "dra, ddec", "lo, hi", "x, y", "ra, dec"):
        src = _doc_src("f", params=f"{names} : float\n    Both.")
        assert _docs(src) == [], names
    # a group is the exact set, in order: a third name or another pair is not declared
    for names in ("u, v, w", "v, u", "x, ra", "dec, ra"):
        src = _doc_src("f", params=f"{names} : float\n    Both.")
        assert len(_docs(src)) == 1, names


def test_grandfathered_crammed_entry_may_not_gain_another():
    two = "a, b : float\n    Both."
    old = _doc_src("f", params=two)
    assert _docs(old, base=old) == []
    more = two + "\nc, d : float\n    Both."
    assert len(_docs(_doc_src("f", params=more), base=old)) == 1


def test_all_mode_lists_docstring_violations(monkeypatch, capsys):
    tree = {"m.py": _doc_src("f", prose=40)}
    assert _run_main(monkeypatch, tree, "--all") == 1
    assert "prose lines > 30" in capsys.readouterr().out
    assert (
        _run_main(monkeypatch, {"m.py": _doc_src("f", prose=5)}, "--all") == 0
    )


# ---- docstring caps: sections, scope, pairing, splits ----------------------------


def _sec(name, n, entry="x : float"):
    body = "\n".join(f"    {entry}\n        Field {i}." for i in range(n))
    return f"\n    {name}\n    {'-' * len(name)}\n{body}\n"


def test_attributes_are_not_capped_prose():
    src = f'class Result:\n    """Summary.\n{_sec("Attributes", 16)}    """\n'
    assert _docs(src) == []
    assert len(src.splitlines()) > 30


def test_examples_are_not_capped_prose():
    ex = "\n".join(f"    >>> f({i})" for i in range(45))
    src = f'def f():\n    """Summary.\n\n    Examples\n    --------\n{ex}\n    """\n'
    assert _docs(src) == []


def test_prose_resumes_after_attributes():
    notes = "\n".join(f"    Note {i}." for i in range(40))
    src = f'class C:\n    """Summary.\n{_sec("Attributes", 2)}\n    Notes\n    -----\n{notes}\n    """\n'
    assert len(_docs(src)) == 1


def test_method_docstrings_are_checked_with_their_qualname():
    long = "\n".join(f"        Line {i}." for i in range(35))
    src = f'class C:\n    def m(self):\n        """Summary.\n{long}\n        """\n'
    got = _docs(src)
    assert len(got) == 1 and " C.m " in got[0]


def test_class_docstrings_are_checked():
    long = "\n".join(f"    Line {i}." for i in range(35))
    got = _docs(f'class C:\n    """Summary.\n{long}\n    """\n')
    assert len(got) == 1 and " C (" in got[0]


def test_nested_def_docstrings_are_checked():
    long = "\n".join(f"        Line {i}." for i in range(35))
    src = f'def outer():\n    def inner():\n        """Summary.\n{long}\n        """\n    return inner\n'
    got = _docs(src)
    assert len(got) == 1 and "outer.inner" in got[0]


def test_private_method_gets_the_private_cap():
    src = 'class C:\n    def _m(self):\n        """Summary.\n\n        One.\n        Two.\n        """\n'
    assert len(_docs(src)) == 1


def test_dunders_are_not_private():
    src = 'class C:\n    def __init__(self):\n        """Summary.\n\n        One.\n        Two.\n        Three.\n        """\n'
    assert _docs(src) == []


def test_other_parameters_entries_are_checked():
    doc = (
        "Summary.\n\nOther Parameters\n----------------\nb, c : int\n    Both."
    )
    got = _docs(
        _doc_src("f", params="").replace(
            "Summary.", doc.replace("\n", "\n    ")
        )
    )
    assert len(got) == 1 and "several parameters" in got[0]


def test_parameter_check_stops_at_the_next_section():
    src = (
        'def f(a, b):\n    """Summary.\n\n    Parameters\n    ----------\n'
        "    a : int\n        A.\n\n    Returns\n    -------\n"
        '    a, b : float\n        Pair.\n    """\n'
    )
    assert _docs(src) == []
    # the same pair under Parameters is flagged
    assert (
        len(
            _docs(
                src.replace(
                    "Returns\n    -------", "Parameters\n    ----------"
                )
            )
        )
        == 1
    )


def test_parameter_check_ignores_indented_description_lines():
    p = "a : int\n    Use a, b: both."
    assert _docs(_doc_src("f", params=p)) == []


def test_second_same_name_docstring_pairs_with_its_own_base():
    def src(getter, setter):
        def d(n):
            return "\n".join(f"        Line {i}." for i in range(n))

        return (
            "class C:\n    @property\n    def v(self):\n"
            f'        """Summary.\n{d(getter)}\n        """\n'
            "    @v.setter\n    def v(self, x):\n"
            f'        """Summary.\n{d(setter)}\n        """\n'
        )

    old = src(40, 5)
    assert _docs(old, base=old) == []
    got = _docs(src(40, 35), base=old)
    assert len(got) == 1 and " C.v (" in got[0]


def test_a_surviving_base_docstring_is_not_a_moved_original():
    long = _doc_src("f", prose=40)
    got = shape.find_docstring_violations(
        {"a.py": long, "b.py": _doc_src("f", prose=30)}, {"a.py": long}
    )
    assert len(got) == 1 and got[0].startswith("b.py")


def test_one_dropped_docstring_split_into_two_files_grandfathers_neither():
    old = _doc_src("_r", prose=40)
    got = shape.find_docstring_violations(
        {"c.py": _doc_src("_r", prose=30), "d.py": _doc_src("_r", prose=30)},
        {"a.py": old},
    )
    assert len(got) == 2
    # a single copy is still a move
    assert (
        shape.find_docstring_violations(
            {"c.py": _doc_src("_r", prose=30)}, {"a.py": old}
        )
        == []
    )


def test_other_parameters_are_not_capped_prose():
    # 20 entries of two lines: 40 lines, over the prose cap if they counted
    src = f'def f():\n    """Summary.\n{_sec("Other Parameters", 20)}    """\n'
    assert _docs(src) == []


# ---- docstring caps: grandfathered pairs, header forms, section titles -----------


def _p(*entries):
    return _doc_src("f", params="\n".join(entries))


def test_widening_a_grandfathered_entry_fails():
    old = _p("a, b : float\n    Both.")
    assert _docs(old, base=old) == []
    got = _docs(_p("a, b, c, d : float\n    All."), base=old)
    assert len(got) == 1 and "a+c" in got[0]


def test_swapping_a_grandfathered_pair_for_a_new_one_fails():
    # one pair before, one pair after: only a pair-by-pair comparison sees it
    old = _p("a, b : float\n    Both.")
    new = _p("a : float\n    A.\nb : float\n    B.\nx, z : float\n    New.")
    got = _docs(new, base=old)
    assert len(got) == 1 and "x+z" in got[0]


def test_splitting_a_grandfathered_entry_passes():
    old = _p("a, b, c : float\n    All.")
    assert (
        _docs(_p("a, b : float\n    Two.\nc : float\n    One."), base=old)
        == []
    )
    assert (
        _docs(
            _p("a : float\n    A.\nb : float\n    B.\nc : float\n    C."),
            base=old,
        )
        == []
    )


def test_header_forms_that_dodge_a_comma_split():
    forms = [
        "`a`, `b` : float\n    Both.",
        "a / b : float\n    Both.",
        "a and b : float\n    Both.",
        "a or b : float\n    Both.",
        "a b : float\n    Both.",
        "a / b\n    Untyped.",
        "a and b\n    Untyped.",
    ]
    for entry in forms:
        got = _docs(_p(entry))
        assert len(got) == 1 and "several parameters" in got[0], entry
    for ok in (
        "`a` : float\n    One.",
        "*args : int\n    Rest.",
        "a\n    Untyped one.",
    ):
        assert _docs(_p(ok)) == [], ok


def test_prose_at_entry_indent_is_not_a_header():
    src = (
        'def f(a, b):\n    """Summary.\n\n    Parameters\n    ----------\n'
        "    a : int\n        A.\n\n"
        "    Calls with data at both positions or at neither are passed through\n"
        '    unchanged.\n    """\n'
    )
    assert _docs(src) == []


def test_section_titles_need_no_exact_underline_length():
    src = (
        'def f(a, b):\n    """Summary.\n\n    Parameters\n    ----------\n'
        "    a : int\n        A.\n\n    Returns\n    --------\n"
        '    fig, ax : tuple\n        Pair.\n    """\n'
    )
    assert _docs(src) == []
    short = src.replace("--------", "---")
    assert _docs(short) == []


def test_dashes_after_a_doctest_line_do_not_open_a_section():
    ex = "\n".join(f"    >>> f({i})" for i in range(5))
    src = (
        'def f():\n    """Summary.\n\n    Examples\n    --------\n'
        f"{ex}\n    -----\n"
        + "\n".join(f"    >>> g({i})" for i in range(40))
        + '\n    """\n'
    )
    assert _docs(src) == []


def test_total_cap_constant_is_shared():
    assert shape.MAX_TOTAL_LINES == 100


def test_untyped_backticked_and_typed_conjunction_headers():
    for entry in ("`a`, `b`\n    Untyped.", "a and b : float\n    Typed."):
        got = _docs(_p(entry))
        assert len(got) == 1 and "a+b" in got[0], entry


def test_moved_docstring_pairs_are_the_most_permissive_of_its_originals():
    def src(n):
        return _doc_src("f", params="\n".join(["a, b : float\n    Pair."] * n))

    # two same-name docstrings in one dropped file each pair a, b once
    base = {"old.py": src(1) + "\n" + src(1).replace("def f", "def f", 1)}
    head = {"new.py": src(2)}
    got = shape.find_docstring_violations(head, base)
    assert len(got) == 1 and "a+b" in got[0]


def test_any_text_line_over_dashes_opens_a_section():
    body = "\n".join(f"    Line {i}." for i in range(40))
    head = 'def f(a):\n    """Summary.\n\n    Parameters\n    ----------\n    a : int\n        A.\n\n'
    titles = [
        "    Notes\n    -----",
        "    Notes (design)\n    --------------",
        "    Notes:\n    ------",
        "    notes\n    -----",
        "    Notes 2\n    -------",
        "    Design-history\n    --------------",
        "    Notes & history\n    ---------------",
        "    Notes\n    --",
        "    Notes\n       -----",
    ]
    for title in titles:
        src = f'{head}{title}\n{body}\n    """\n'
        assert len(_docs(src)) == 1, title
    # the same unusual title counts toward the 60-line cap in the other test file
    assert (
        shape.prose_lines(
            "Summary.\n\nParameters\n----------\na : int\n\nNotes (design)\n--------------\n"
            + "x\n" * 70
        )
        > 60
    )


def test_a_doctest_line_is_not_a_title():
    ex = "    >>> f(1)\n    -----\n" + "\n".join(
        f"    >>> g({i})" for i in range(40)
    )
    src = f'def f():\n    """Summary.\n\n    Examples\n    --------\n{ex}\n    """\n'
    assert _docs(src) == []
    src = src.replace(">>> f(1)", "... f(1)")
    assert _docs(src) == []


def test_equals_underlines_are_not_titles():
    body = "\n".join(f"    Line {i}." for i in range(40))
    head = 'def f(a):\n    """Summary.\n\n    Parameters\n    ----------\n    a : int\n        A.\n\n'
    assert _docs(f'{head}    Notes\n    =====\n{body}\n    """\n') == []


def test_untyped_lists_with_a_trailing_conjunction_or_comma():
    for entry in (
        "a, b, and c\n    Untyped.",
        "a, and b\n    Untyped.",
        "a, b,\n    Untyped.",
        "a & b : float\n    Typed.",
    ):
        got = _docs(_p(entry))
        assert len(got) == 1 and "several parameters" in got[0], entry


def test_prose_with_a_colon_at_entry_indent_is_not_a_header():
    for line in (
        "Note that this holds: always.",
        "See also: other",
        "Either way: the value is kept.",
    ):
        src = (
            'def f(a):\n    """Summary.\n\n    Parameters\n    ----------\n'
            f'    a : int\n        A.\n\n    {line}\n    """\n'
        )
        assert _docs(src) == [], line
    assert len(_docs(_p("a b : float\n    Typed."))) == 1


def test_untyped_or_splits_and_names_containing_and_or_do_not():
    assert len(_docs(_p("a or b\n    Untyped."))) == 1
    assert len(_docs(_p("a & b\n    Untyped."))) == 1
    for name in ("band", "order", "candle", "tandem", "pandora"):
        assert _docs(_p(f"{name}\n    One.")) == [], name
        assert _docs(_p(f"{name} : int\n    One.")) == [], name


def test_reordering_a_grandfathered_pair_is_not_a_new_pair():
    old = _p("a, b : float\n    Both.")
    assert _docs(_p("b, a : float\n    Both."), base=old) == []


def test_a_moved_docstring_takes_the_most_permissive_original():
    def src(prose, pair):
        params = "a, b : float\n    Pair." if pair else "a : float\n    One."
        return _doc_src("f", prose=prose, params=params)

    for first, second in (
        (src(5, False), src(40, True)),
        (src(40, True), src(5, False)),
    ):
        base = {"old.py": first + "\n" + second}
        # pairs are unioned and prose is the longest: the head copy fits both
        assert (
            shape.find_docstring_violations({"new.py": src(40, True)}, base)
            == []
        )
        # ... and one line more fails
        assert shape.find_docstring_violations({"new.py": src(41, True)}, base)


def test_since_mode_fails_on_a_grown_docstring_and_reads_the_base(
    monkeypatch, capsys
):
    base = {"m.py": _doc_src("f", prose=40)}
    grown = {"m.py": _doc_src("f", prose=45)}
    same = base

    def run(head, since_tree):
        monkeypatch.setattr(
            shape,
            "_read_tree",
            lambda ref=None: head if ref is None else since_tree,
        )
        monkeypatch.setattr(
            sys, "argv", ["code_shape.py", "--since", "origin/main"]
        )
        with pytest.raises(SystemExit) as e:
            shape.main()
        return e.value.code

    assert run(grown, base) == 1
    assert "prose lines > 30" in capsys.readouterr().out
    assert run(same, base) == 0
    # a new long docstring fails when the base lacks it
    assert run(grown, {}) == 1


# ---- a def moved verbatim between existing modules ----------------------------

_H = "def _h(x):\n    return x + 1\n"
_USE_A = "\n\ndef f(x):\n    return _h(x)\n"
_ELSE = "def other():\n    return 0\n"


def _move(head_a, head_b, base_a, base_b=_ELSE):
    return shape.find_single_use(
        {"a.py": head_a, "b.py": head_b}, {"a.py": base_a, "b.py": base_b}
    )


def test_verbatim_move_between_existing_modules_passes():
    base = _H + _USE_A
    # reformatted, commented and re-documented, same AST
    moved = 'def _h(x):\n    """Doc."""\n    # note\n    return (x + 1)\n'
    head_b = _ELSE + "\n\n" + moved + "\n\ndef f(x):\n    return _h(x)\n"
    assert _move("", head_b, base) == []
    assert _move("", head_b.replace("# note\n    ", ""), base) == []


def test_copy_with_the_original_left_fails():
    base = _H + _USE_A
    assert _move(base, _ELSE + _H + _USE_A, base) == ["b.py:3 _h"]


def test_name_gained_by_two_modules_fails():
    # one original leaves a.py; b.py and c.py both gain a copy
    got = shape.find_single_use(
        {"a.py": "", "b.py": _ELSE + _H + _USE_A, "c.py": _H + _USE_A},
        {"a.py": _H + _USE_A, "b.py": _ELSE, "c.py": _ELSE},
    )
    assert sorted(got) == ["b.py:3 _h", "c.py:1 _h"]


def test_cross_module_move_passes():
    # the helper moves to b.py; its caller stays in a.py and imports it
    base = _H + _USE_A
    head_a = "from b import _h\n\n\ndef f(x):\n    return _h(x)\n"
    assert _move(head_a, _ELSE + "\n\n" + _H, base) == []


def test_def_defined_twice_in_a_module_is_not_a_move():
    # both branches match _H, so only the "defined once" checks can reject
    twice = "if X:\n    def _h(x):\n        return x + 1\nelse:\n    def _h(x):\n        return x + 1\n"
    # _single_use_defs flags both base defs (one call site); _is_move rejects
    # on before[gone][q] != 1
    got = _move("", _ELSE + "\n\n" + _H + _USE_A, twice + _USE_A)
    assert got == ["b.py:5 _h"]
    # the head defines it twice in the new module: rejected on after[path][q] != 1
    got = _move("", _ELSE + "\n\n" + twice + _USE_A, _H + _USE_A)
    assert got == ["b.py:6 _h", "b.py:9 _h"]


def test_name_lost_by_two_modules_fails():
    got = shape.find_single_use(
        {"a.py": "", "b.py": "", "c.py": _H + _USE_A},
        {"a.py": _H + _USE_A, "b.py": _H + _USE_A, "c.py": _ELSE},
    )
    assert got == ["c.py:1 _h"]


def test_moved_def_with_a_changed_body_fails():
    base = _H + _USE_A
    head_b = _ELSE + "\n\n" + _H.replace("x + 1", "x + 2") + _USE_A
    assert _move("", head_b, base) == ["b.py:5 _h"]


def test_moved_def_that_was_long_before_fails():
    # six statements in the base (not a candidate), trimmed to one in the move
    long_base = (
        "def _h(x):\n"
        + "".join(f"    a{i} = x\n" for i in range(5))
        + "    return x\n"
        + _USE_A
    )
    shorter = "def _h(x):\n    return x\n" + _USE_A
    assert _move("", _ELSE + "\n\n" + shorter, long_base) == ["b.py:5 _h"]


def test_moved_def_that_was_shared_before_fails():
    base = (
        _H + _USE_A + "\n\ndef g(x):\n    return _h(x)\n"
    )  # two calls in the base
    head_b = _ELSE + "\n\n" + _H + _USE_A
    assert _move("", head_b, base) == ["b.py:5 _h"]


def test_new_helper_reusing_a_deleted_name_fails():
    base = _H + _USE_A
    head_b = _ELSE + "\n\n" + _H.replace("x + 1", "x * 3") + _USE_A
    assert _move("", head_b, base) == ["b.py:5 _h"]
    # same body, but the deleted original was exempt (a used value): not a candidate
    base_val = _H + "\n\nREG = {'h': _h}\n"
    assert _move("", _ELSE + "\n\n" + _H + _USE_A, base_val) == ["b.py:5 _h"]


def test_moved_def_with_a_changed_signature_or_decorator_fails():
    base = _H + _USE_A
    for changed in (
        _H.replace("(x)", "(x=1)"),
        _H.replace("(x)", "(x: int)"),
        _H.replace("(x)", "(x) -> int"),
        "@deco\n" + _H,
    ):
        assert _move("", _ELSE + "\n\n" + changed + _USE_A, base) != []
    # and the unchanged def moves (the loop's only difference is the change)
    assert _move("", _ELSE + "\n\n" + _H + _USE_A, base) == []


def test_new_module_with_a_changed_body_passes_only_by_the_module_exemption():
    # not a verbatim move (body changed), so ``_is_move`` rejects it: only the
    # whole-module exemption lets a def of a known name into a new module
    moved = _H.replace("x + 1", "x + 2") + _USE_A
    assert (
        shape.find_single_use({"new.py": moved}, {"old.py": _H + _USE_A}) == []
    )
