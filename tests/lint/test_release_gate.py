"""The release gate: tests.yml's ``release-gate`` job and publish.yml's check.

Pure stdlib: nothing here compiles JAX. The gate must not pass vacuously.
"""

import importlib.util
import itertools
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / ".github" / "scripts"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


gate = _load("release_gate")
check = _load("check_release_gate")
ci = gate.ci

RESULTS = ("success", "failure", "cancelled", "skipped", "missing")
OK = {"ruff_ok": "true", "checks_ok": "true", "docs_ok": "true"}
FULL = ci.choose("workflow_dispatch")
NIGHTLY = ci.choose("schedule")


def _needs(results, outputs=OK):
    needs = {}
    for name, result in zip(gate.REQUIRED, results):
        if result != "missing":
            needs[name] = {"result": result, "outputs": {}}
    for name, keys in gate.OUTPUTS.items():
        if name in needs:
            needs[name]["outputs"] = {
                k: outputs[k] for k in keys if k in outputs
            }
    return needs


def _counts(matrix, n=5):
    return {j["id"]: n for j in matrix["include"]}


def _problems(
    needs=None, matrix=FULL, expected=FULL, counts=None, tier="full"
):
    needs = (
        _needs(("success",) * len(gate.REQUIRED)) if needs is None else needs
    )
    counts = _counts(expected) if counts is None else counts
    return gate.problems(needs, matrix, expected, counts, tier)


def test_a_clean_full_and_nightly_run_passes():
    assert _problems() == []
    assert _problems(matrix=NIGHTLY, expected=NIGHTLY, tier="nightly") == []


def test_passes_only_if_every_required_job_succeeded():
    """Every success/failure/cancelled/skipped/missing assignment: 5^6 cases."""
    for results in itertools.product(RESULTS, repeat=len(gate.REQUIRED)):
        found = _problems(_needs(results))
        assert (found == []) == all(r == "success" for r in results), results


@pytest.mark.parametrize("name", sorted(gate.OUTPUTS))
@pytest.mark.parametrize("value", ["", "false", None])
def test_a_reusable_workflow_that_skipped_inside_fails(name, value):
    outputs = dict(OK)
    for key in gate.OUTPUTS[name]:
        outputs.pop(key) if value is None else outputs.update({key: value})
    found = _problems(_needs(("success",) * len(gate.REQUIRED), outputs))
    assert found and all(name in line for line in found)


def test_a_job_outside_the_required_list_fails():
    needs = _needs(("success",) * len(gate.REQUIRED))
    needs["extra"] = {"result": "success", "outputs": {}}
    assert any("extra" in line for line in _problems(needs))


@pytest.mark.parametrize(
    "event, kwargs",
    [
        ("push", {}),
        ("workflow_dispatch", {"tier": "main"}),
        ("pull_request", {}),
    ],
)
def test_a_reduced_tier_fails(event, kwargs):
    reduced = ci.choose(event, **kwargs)
    found = _problems(
        matrix=reduced,
        counts=_counts(reduced),
        tier=ci.tier_of(event, **kwargs),
    )
    assert any("tier is" in line for line in found)
    assert any("matrix legs differ" in line for line in found)


def test_matrix_mutations_fail():
    legs = FULL["include"]
    for matrix in (
        {"include": legs[1:]},
        {"include": legs + [legs[0]]},
        {"include": []},
    ):
        assert any(
            "matrix legs differ" in line for line in _problems(matrix=matrix)
        )
    empty = {"include": []}
    assert any(
        "expected matrix is empty" in line
        for line in _problems(matrix=empty, expected=empty, counts={})
    )


def test_the_expected_tier_must_cover_the_support_policy():
    legs = FULL["include"]
    for label, keep in {
        "macOS": lambda j: not j["os"].startswith("macos"),
        "float64": lambda j: j["x64"] != "1",
        "dependency-floor": lambda j: not j.get("lowest"),
        "Python": lambda j: j["python-version"] == "3.12",
    }.items():
        shrunk = {"include": [j for j in legs if keep(j)]}
        found = gate.problems(
            _needs(("success",) * len(gate.REQUIRED)),
            shrunk,
            shrunk,
            _counts(shrunk),
            "full",
        )
        assert any(label in line for line in found), label


def test_a_leg_with_no_tests_fails(tmp_path):
    leg = FULL["include"][0]["id"]
    for counts in (
        {**_counts(FULL), leg: None},  # no report
        {**_counts(FULL), leg: 0},
    ):
        assert any(f"leg {leg}" in line for line in _problems(counts=counts))
    path = tmp_path / "junit.xml"
    assert gate.executed_tests(path) is None
    path.write_text(
        '<testsuites><testsuite tests="3" skipped="3"/></testsuites>'
    )
    assert gate.executed_tests(path) == 0
    path.write_text('<testsuite tests="3" skipped="1"/>')
    assert gate.executed_tests(path) == 2


def _workflow(name):
    return (ROOT / ".github/workflows" / name).read_text()


def _job(text, name):
    """The text of job ``name`` of a workflow file (up to the next job)."""
    start = text.index(f"\n  {name}:\n")
    nxt = re.search(r"\n  [a-z0-9-]+:\n", text[start + 1 :])
    return text[start : start + 1 + nxt.start()] if nxt else text[start:]


def test_the_gate_job_needs_exactly_the_required_jobs():
    job = _job(_workflow("tests.yml"), "release-gate")
    needs = re.search(r"needs: \[(.*?)\]", job).group(1)
    assert [n.strip() for n in needs.split(",")] == list(gate.REQUIRED)
    assert re.search(r"if: always\(\) &&", job)
    assert f"name: {check.GATE_JOB}" in job
    # Lint and docs are required, and only on the tiers the gate runs on.
    tests = _workflow("tests.yml")
    gate_if = re.search(r"\n    if: (.*)", job).group(1)
    for name in ("lint", "docs"):
        assert gate_if.split("always() && ")[1][1:-1] in _job(tests, name)
    assert "uses: ./.github/workflows/lint.yml" in _job(tests, "lint")
    assert "uses: ./.github/workflows/zensical-pages.yml" in _job(
        tests, "docs"
    )


def test_nothing_the_gate_relies_on_may_fail_silently():
    tests, lint = _workflow("tests.yml"), _workflow("lint.yml")
    # A called lint must not share a cancel group with another run on the ref.
    assert "github.workflow != 'lint' && format('-{0}', github.run_id)" in lint
    docs = _workflow("zensical-pages.yml")
    assert "continue-on-error" not in tests
    for text, name in (
        (lint, "lint"),
        (lint, "checks"),
        (docs, "build-zensical"),
    ):
        job = _job(text, name)
        assert not re.search(r"^    continue-on-error", job, re.M), name
        assert "|| true" not in job, name
        assert 'echo ok=true >> "$GITHUB_OUTPUT"' in job, name
    suite = (
        _job(tests, "build").split("- name: Test Suite")[1].split("- name:")[0]
    )
    assert "|| true" not in suite


def test_publish_checks_only_the_gate_job():
    publish = _workflow("publish.yml")
    assert "check_release_gate.py" in publish
    assert re.search(r"\bbuild:\n    needs: gate\b", publish)
    assert check.GATE_JOB == "release-gate"
    green = {"name": "release-gate", "conclusion": "success"}
    assert (
        check.gate_conclusion([green, {"name": "x", "conclusion": "failure"}])
        == "success"
    )
    for jobs in (
        [],
        [{"name": "build", "conclusion": "success"}],
        [green, green],
    ):
        assert check.gate_conclusion(jobs) != "success"
    for conclusion in ("failure", "cancelled", "skipped"):
        assert (
            check.gate_conclusion([{**green, "conclusion": conclusion}])
            == conclusion
        )
