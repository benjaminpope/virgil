"""The test-limit lint (scripts/check_test_limits.py).

Pure stdlib: compares fixture snippets, and a throwaway git repository for the
command line. The rules are "Test limits" in CONTRIBUTING.md.
"""

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "check_test_limits.py"
spec = importlib.util.spec_from_file_location("check_test_limits", SCRIPT)
lint = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = lint  # dataclasses look the module up
spec.loader.exec_module(lint)

SCIENCE = "# limit: science: the accuracy a user needs here"
DATED = SCIENCE + "; approved 2026-12-22"


def _test(*lines, name="test_a"):
    return f"def {name}():\n" + "".join(f"    {line}\n" for line in lines)


def _check(before, after):
    return lint.check({"tests/t.py": before}, {"tests/t.py": after})


# One statement before and after, and a looser and a tighter value of it.
CHANGES = {
    "keyword": (
        "assert_allclose(a, b, rtol=1e-6)",
        "assert_allclose(a, b, rtol=1e-3)",
    ),
    "approx": (
        "assert a == pytest.approx(b, abs=1e-6)",
        "assert a == pytest.approx(b, abs=1e-3)",
    ),
    "positional": (
        "assert np.allclose(a, b, 1e-6, 0)",
        "assert np.allclose(a, b, 1e-3, 0)",
    ),
    "bound": ("assert err < 1e-6", "assert err < 1e-3"),
    "bound on the left": ("assert 1e-6 > err", "assert 1e-3 > err"),
    "lower bound": ("assert gain >= 0.9", "assert gain >= 0.5"),
    "factor": (
        "assert err <= 3e-6 * abs(ref)",
        "assert err <= 3e-5 * abs(ref)",
    ),
    "inside max": ("assert e <= max(8 * u, g)", "assert e <= max(64 * u, g)"),
    "divisor": ("assert err < s / 10", "assert err < s / 2"),
    "tol name": ("tol = 4 * sd + 0.01", "tol = 4 * sd + 0.1"),
    "TOL constant": ("TOL = {'x': 1e-6}", "TOL = {'x': 1e-3}"),
}


@pytest.mark.parametrize("name", CHANGES)
def test_a_loosened_limit_needs_a_reason_and_a_date(name):
    before, after = CHANGES[name]
    [bare] = _check(_test(before), _test(after))
    assert "needs a '# limit:" in bare and ":2:" in bare
    [undated] = _check(_test(before), _test(SCIENCE, after))
    assert "approved YYYY-MM-DD" in undated
    assert _check(_test(before), _test(DATED, after)) == []


@pytest.mark.parametrize("name", CHANGES)
def test_a_tightened_limit_needs_a_reason_only(name):
    loose, tight = CHANGES[name][1], CHANGES[name][0]
    assert len(_check(_test(loose), _test(tight))) == 1
    assert _check(_test(loose), _test(SCIENCE, tight)) == []


@pytest.mark.parametrize(
    "comment",
    [
        "# limit: rounding: n eps for a sum of n positive terms",
        "# limit: statistical: four standard errors, p=6e-5 per test",
        "# limit: science: a user needs one part in a thousand",
        "# limit: measured: n=300 reorderings, largest difference 5e-4",
    ],
)
def test_each_of_the_four_kinds_passes(comment):
    before, after = _test("assert e < 1e-2"), _test(comment, "assert e < 1e-3")
    assert _check(before, after) == []


@pytest.mark.parametrize(
    "comment, message",
    [
        ("# 1e-3 so that Linux passes", "needs a '# limit:"),
        ("# limit: empirical: three times the worst seen", "unknown kind"),
        ("# limit: science: close enough", "at least 5 words"),
        ("# limit: measured: 3x the worst seen, so that Linux passes", "n="),
        ("# limit: measured: n=99 reorderings, largest difference 5", "n="),
        ("# limit: statistical: four standard errors of the mean", "p="),
        ("# limit: science: fine; approved 2026-13-40 by all", "approved"),
    ],
)
def test_an_insufficient_comment_fails(comment, message):
    before, after = _test("assert e < 1e-4"), _test(comment, "assert e < 1e-3")
    [found] = _check(before, after)
    assert message in found


def test_the_reason_may_run_over_the_next_comment_lines():
    after = _test(
        "# limit: measured: n=300 reorderings of the unknowns,",
        "# largest difference 5;",
        "# approved 2026-12-22",
        "assert k <= 6",
    )
    assert _check(_test("assert k <= 1"), after) == []


def test_the_comment_must_be_directly_above_the_statement():
    after = _test(DATED, "x = 1", "assert e < 1e-3")
    assert len(_check(_test("x = 1", "assert e < 1e-4"), after)) == 1


@pytest.mark.parametrize(
    "before, after, looser",
    [
        ("assert_allclose(a, b, rtol=1e-12)", "assert_allclose(a, b)", True),
        ("assert_allclose(a, b)", "assert_allclose(a, b, atol=1e-3)", True),
        ("assert_allclose(a, b, rtol=1e-3)", "assert_allclose(a, b)", False),
        ("assert x == approx(y, rel=1e-9)", "assert x == approx(y)", True),
    ],
)
def test_a_limit_added_to_or_removed_from_a_call(before, after, looser):
    [found] = _check(_test(before), _test(after))
    assert ("needs a" in found) and len(_check(_test(before), _test(after)))
    [undated_or_fine] = _check(_test(before), _test(SCIENCE, after)) or [""]
    assert ("approved" in undated_or_fine) == looser


@pytest.mark.parametrize(
    "before, after",
    [
        ("assert err < 1e-5", "assert error < 1e-3"),
        ("assert_allclose(a, b, rtol=1e-5)", "assert abs(a - b) < 1e-3"),
    ],
)
def test_a_limit_replaced_by_rewriting_its_line(before, after):
    assert len(_check(_test(before), _test(after))) == 1
    [undated] = _check(_test(before), _test(SCIENCE, after))
    assert "approved" in undated


@pytest.mark.parametrize(
    "before, after",
    [
        (["assert e < 1e-3"], ["assert e < 0.001"]),
        (["assert e < 2 * 1e-3"], ["assert e < 0.002"]),
        (["assert e < 1e-3, 'far'"], ["assert (", "    e < 1e-3", ")"]),
        (
            ["assert_allclose(a, b, 1e-3)"],
            ["assert_allclose(a, b, rtol=1e-3)"],
        ),
        (["assert e < 1e-3", "x = 1"], ["x = 1", "assert e < 1e-3"]),
        (["assert err < 1e-3"], ["assert error < 1e-3"]),
        (["assert len(x) > 2"], ["assert len(x) > 3"]),
        (["assert x.shape[0] >= 2"], ["assert x.shape[0] >= 3"]),
        (["assert x.ndim < 2"], ["assert x.ndim < 3"]),
        (["assert x.size > 2"], ["assert x.size > 3"]),
        (["assert x[0] < y"], ["assert x[1] < y"]),
        (["assert x == 1"], ["assert x == 2"]),
        (["fit(a, gtol=1e-8)"], ["fit(a, gtol=1e-6)"]),
        (["assert e < 1e-3"], ["assert e < 1e-3", "assert f < 1e-1"]),
        (["assert e < 1e-3", "assert f < 1e-1"], ["assert e < 1e-3"]),
    ],
)
def test_false_alarms_pass(before, after):
    assert _check(_test(*before), _test(*after)) == []


def test_a_bound_replaced_by_an_expression_needs_no_date():
    before = _test("assert n > 1e7")
    assert len(_check(before, _test("assert n > 0.5 * size"))) == 1
    assert _check(before, _test(SCIENCE, "assert n > 0.5 * size")) == []


def test_an_assertion_moved_between_functions_and_files_passes():
    helper = _test("assert e < 1e-3", name="_close")
    before = {"tests/a.py": _test("assert e < 1e-3")}
    after = {
        "tests/a.py": _test("_close(e)"),
        "tests/_shared.py": helper,
    }
    assert lint.check(before, after) == []


def test_new_test_functions_are_not_checked():
    before = _test("assert e < 1e-5")
    after = before + _test("assert e < 10", name="test_b")
    assert _check(before, after) == []
    assert lint.check({}, {"tests/new.py": after}) == []


def test_a_test_moved_to_another_file_is_still_compared():
    before = {"tests/a.py": _test("assert e < 1e-5")}
    after = {"tests/a.py": "", "tests/b.py": _test("assert e < 1e-3")}
    assert len(lint.check(before, after)) == 1
    renamed = {"tests/b.py": _test("assert e < 1e-3")}
    assert len(lint.check(before, renamed, {"tests/b.py": "tests/a.py"})) == 1


def test_a_module_constant_and_a_method_are_checked():
    before = "TOL = 1e-6\n\n\nclass TestA:\n    def test_a(self):\n"
    before += "        assert e < 1e-6\n"
    assert len(_check(before, before.replace("1e-6", "1e-3"))) == 2


# ---- the command line -------------------------------------------------------


def _git(repo, *args):
    who = ["-c", "user.name=t", "-c", "user.email=t@example.invalid"]
    subprocess.run(["git", "-C", repo, *who, *args], check=True)


def _run(repo, ref):
    return subprocess.run(
        [sys.executable, "-I", SCRIPT, "--since", ref],
        cwd=repo,
        capture_output=True,
        text=True,
    )


def test_command_line(tmp_path):
    _git(tmp_path, "init", "-q")
    (tmp_path / "tests").mkdir()
    path = tmp_path / "tests" / "test_a.py"
    path.write_text(_test("assert e < 1e-5"))
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-qm", "base")
    _git(tmp_path, "branch", "base")
    assert _run(tmp_path, "base").returncode == 0

    path.write_text(_test("assert e < 1e-3"))
    failed = _run(tmp_path, "base")
    assert failed.returncode == 1
    assert "tests/test_a.py:2:" in failed.stdout

    assert _run(tmp_path, "no-such-ref").returncode == 2
    path.write_text("def (:\n")  # a crash is not a pass
    assert _run(tmp_path, "base").returncode != 0
