"""The release gate: tests.yml's ``release-gate`` job and publish.yml's check.

Pure stdlib: nothing here compiles JAX. The gate must not pass vacuously.
"""

import importlib.util
import itertools
import json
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


@pytest.mark.parametrize(
    "flags",
    [{"integration": False}, {"skip_acceptance": True}, {"fast_only": True}],
)
def test_changed_test_selection_flags_fail(flags):
    legs = [
        {**j, **flags} if i == 0 else j for i, j in enumerate(FULL["include"])
    ]
    found = _problems(matrix={"include": legs})
    assert any("differs" in line and "flags" in line for line in found)
    shrunk = {"include": [{**j, **flags} for j in FULL["include"]]}
    found = gate.problems(
        _needs(("success",) * len(gate.REQUIRED)),
        shrunk,
        shrunk,
        _counts(shrunk),
        "full",
    )
    assert any("integration and acceptance" in line for line in found)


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
        {**_counts(FULL), leg: -2},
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
    assert gate.failed_tests(path) == 0
    path.write_text('<testsuite tests="9" failures="4" errors="2"/>')
    assert gate.failed_tests(path) == 6
    assert gate.failed_tests(tmp_path / "none.xml") == 0


def test_a_leg_whose_report_records_failures_fails(tmp_path):
    """A green job with a red report (a swallowed pytest exit code) fails."""
    _junit_tree(tmp_path, FULL)
    leg = FULL["include"][0]["id"]
    (tmp_path / f"junit-{leg}" / "junit-evidence.xml").write_text(
        '<testsuite tests="9" failures="4" errors="2"/>'
    )
    green = _needs(("success",) * len(gate.REQUIRED))
    found = gate.problems(
        green,
        FULL,
        FULL,
        _counts(FULL),
        "full",
        {leg: gate.failed_tests(tmp_path / f"junit-{leg}/junit-evidence.xml")},
    )
    assert found == [f"leg {leg}: its report records 6 failures"]


def _workflow(name):
    return (ROOT / ".github/workflows" / name).read_text()


def _job(text, name):
    """The text of job ``name`` of a workflow file (up to the next job)."""
    start = text.index(f"\n  {name}:\n")
    nxt = re.search(r"\n  [A-Za-z0-9_-]+:\n", text[start + 1 :])
    job = text[start : start + 1 + nxt.start()] if nxt else text[start:]
    # Whole-line comments (the next job's heading sits above its key) are not YAML.
    return "\n".join(
        line for line in job.split("\n") if not line.lstrip().startswith("#")
    )


def test_the_gate_job_needs_exactly_the_required_jobs():
    job = _job(_workflow("tests.yml"), "release-gate")
    needs = re.search(r"needs: \[(.*?)\]", job).group(1)
    assert [n.strip() for n in needs.split(",")] == list(gate.REQUIRED)
    assert re.search(r"if: always\(\) &&", job)
    assert re.search(
        rf"^    name: {re.escape(check.GATE_JOB)}\s*(#.*)?$", job, re.M
    )
    # Lint and docs are required, and only on the tiers the gate runs on.
    tests = _workflow("tests.yml")
    gate_if = re.search(r"\n    if: (.*)", job).group(1)
    for name in ("lint", "docs", "x64-evidence"):
        assert gate_if.split("always() && ")[1][1:-1] in _job(tests, name)
    assert "uses: ./.github/workflows/lint.yml" in _job(tests, "lint")
    assert "uses: ./.github/workflows/zensical-pages.yml" in _job(
        tests, "docs"
    )


def test_nothing_the_gate_relies_on_may_fail_silently():
    tests, lint = _workflow("tests.yml"), _workflow("lint.yml")
    docs = _workflow("zensical-pages.yml")
    # A called workflow must not share a cancel group with another run.
    assert "github.workflow != 'lint' && format('-{0}', github.run_id)" in lint
    assert "format('-{0}', github.run_id)" in docs.split("concurrency:")[1]
    assert "continue-on-error" not in tests
    # lint.yml's PR-only size comment is the one step allowed to fail.
    size = re.search(
        r"\n      - name: size comment\n.*?(?=\n      - name:)", lint, re.S
    )
    assert "if: github.event_name == 'pull_request'" in size.group(0)
    lint_gated = lint.replace(size.group(0), "")
    for text, name in (
        (lint_gated, "lint"),
        (lint_gated, "checks"),
        (docs, "build-zensical"),
    ):
        job = _job(text, name)
        assert "continue-on-error" not in job, name
        assert "|| true" not in job, name
        # The last step records that the job ran, unconditionally.
        last = job.rstrip().split("\n      - ")[-1]
        assert (
            last == 'id: ok\n        run: echo ok=true >> "$GITHUB_OUTPUT"'
        ), name
    for name in ("package", "x64-evidence", "release-gate"):
        assert "|| true" not in _job(tests, name), name
    suite = (
        _job(tests, "build").split("- name: Test Suite")[1].split("- name:")[0]
    )
    assert "|| true" not in suite
    # The reusable workflows expose exactly the outputs the gate reads.
    for text, name in ((lint, "lint"), (docs, "docs")):
        declared = re.findall(r"^      (\w+): \{value", text, re.M)
        assert declared == list(gate.OUTPUTS[name]), name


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


def _junit_tree(tmp_path, matrix, tests=4):
    for leg in matrix["include"]:
        d = tmp_path / f"junit-{leg['id']}"
        d.mkdir()
        (d / "junit-evidence.xml").write_text(f'<testsuite tests="{tests}"/>')


def _env(monkeypatch, needs, matrix, event="workflow_dispatch", tier=""):
    for key, value in {
        "NEEDS": json.dumps(needs),
        "MATRIX": matrix,
        "EVENT": event,
        "NIGHTLY": "true" if event == "schedule" else "false",
        "TIER": tier,
    }.items():
        monkeypatch.setenv(key, value)


def test_main_passes_a_green_run_and_fails_a_dead_matrix_job(
    tmp_path, monkeypatch, capsys
):
    _junit_tree(tmp_path, FULL)
    green = _needs(("success",) * len(gate.REQUIRED))
    _env(monkeypatch, green, json.dumps(FULL))
    assert gate.main(str(tmp_path)) == 0
    # The matrix job failed: its output is empty, and the gate reports it.
    dead = _needs(("failure",) + ("success",) * (len(gate.REQUIRED) - 1))
    _env(monkeypatch, dead, "")
    assert gate.main(str(tmp_path)) == 1
    out = capsys.readouterr().out
    assert "job matrix: failure" in out and "matrix legs differ" in out
    # An empty JUnit tree fails every leg.
    _env(monkeypatch, green, json.dumps(FULL))
    assert gate.main(str(tmp_path / "none")) == 1


def test_check_release_gate_main_reads_runs_and_jobs(monkeypatch, capsys):
    runs = {
        "workflow_runs": [
            {"id": 1, "event": "push", "head_sha": "abc", "html_url": "u1"},
            {
                "id": 2,
                "event": "schedule",
                "head_sha": "abc",
                "html_url": "u2",
            },
        ]
    }
    jobs = {
        2: [{"name": "release-gate", "conclusion": "failure"}],
        1: [{"name": "release-gate", "conclusion": "success"}],
    }

    def fake(path):
        if "/runs?" in path:
            return [runs]
        return [
            {"jobs": jobs[int(re.search(r"runs/(\d+)/jobs", path).group(1))]}
        ]

    monkeypatch.setattr(check, "gh_api", fake)
    monkeypatch.setenv("GH_REPO", "o/r")
    monkeypatch.setenv("SHA", "abc")
    assert check.main() == 1  # the push run's green gate does not count
    assert "u2" in capsys.readouterr().out
    jobs[2] = [{"name": "release-gate", "conclusion": "success"}]
    assert check.main() == 0


def test_the_steps_the_gate_trusts_run_unconditionally():
    assert gate.REQUIRED == (
        "matrix", "build", "package", "lint", "docs", "x64-evidence",
    )  # fmt: skip
    for file, job, run in (
        ("tests.yml", "release-gate", "python3 .github/scripts/release_gate.py junit"),
        ("tests.yml", "x64-evidence", "python3 .github/scripts/join_junit.py shards junit-evidence.xml"),
        ("lint.yml", "lint", "uvx ruff@${RUFF_VERSION} check --output-format=github --force-exclude ."),
        ("lint.yml", "checks", ".venv/bin/python -m pytest tests/lint -rs"),
        ("zensical-pages.yml", "build-zensical", ".venv/bin/zensical build --clean --strict"),
        ("publish.yml", "gate", "python3 .github/scripts/check_release_gate.py"),
    ):  # fmt: skip
        steps = _job(_workflow(file), job).split("\n      - ")
        found = [
            s
            for s in steps
            if re.search(rf"^\s*run: {re.escape(run)}$", s, re.M)
        ]
        assert len(found) == 1, (job, run)
        assert not re.search(r"^\s*(if|continue-on-error):", found[0], re.M)
    suite = _job(_workflow("tests.yml"), "build").split("- name: Test Suite")[
        1
    ]
    assert re.search(
        r"-o junit_family=xunit1$", suite.split("- name:")[0], re.M
    )
    publish = _workflow("publish.yml")
    assert "SHA: ${{ github.sha }}" in publish
    for name, need in (("build", "gate"), ("publish", "build")):
        job = _job(publish, name)
        assert f"\n    needs: {need}\n" in job and "\n    if:" not in job


@pytest.mark.parametrize("conclusion", ["skipped", "cancelled", None])
def test_check_main_rejects_a_gate_that_did_not_pass(monkeypatch, conclusion):
    def fake(path):
        if "/runs?" in path:
            assert "head_sha=abc&" in path
            run = {"id": 1, "event": "workflow_dispatch", "html_url": "u"}
            return [{"workflow_runs": [{**run, "head_sha": "abc"}]}]
        return [{"jobs": [{"name": "release-gate", "conclusion": conclusion}]}]

    monkeypatch.setattr(check, "gh_api", fake)
    monkeypatch.setenv("GH_REPO", "o/r")
    monkeypatch.setenv("SHA", "abc")
    assert check.main() == 1
