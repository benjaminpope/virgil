"""The release gate: tests.yml's ``release-gate`` job and publish.yml's checks.

Pure stdlib: nothing here compiles JAX. The gate must not pass vacuously.
"""

import importlib.util
import itertools
import json
import os
import re
import subprocess
import sys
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
        "Python 3.13": lambda j: j["python-version"] != "3.13",
        "Python 3.12": lambda j: j["python-version"] != "3.12",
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


@pytest.mark.parametrize(
    "matrix, tier", [(FULL, "full"), (NIGHTLY, "nightly")]
)
def test_every_leg_is_required(matrix, tier):
    """Any one leg missing from the matrix, or skipped (no report, or no test
    run), fails the gate."""
    for i, leg in enumerate(matrix["include"]):
        rest = {"include": matrix["include"][:i] + matrix["include"][i + 1 :]}
        found = _problems(matrix=rest, expected=matrix, tier=tier)
        assert any(leg["id"] in line for line in found), leg["id"]
        for count in (None, 0):
            counts = {**_counts(matrix), leg["id"]: count}
            found = _problems(
                matrix=matrix, expected=matrix, counts=counts, tier=tier
            )
            assert found == [f"leg {leg['id']}: {count} tests ran"]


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


def _stub_main(monkeypatch, gh_api, content=()):
    """check.main() on a fake GitHub, with the release checks stubbed."""
    monkeypatch.setattr(check, "gh_api", gh_api)
    monkeypatch.setattr(check, "release_body", lambda repo, tag: "notes")
    monkeypatch.setattr(check, "release_problems", lambda *a: list(content))
    for key, value in {
        "GH_REPO": "o/r",
        "SHA": "abc",
        "GITHUB_REF_NAME": "v1",
    }.items():
        monkeypatch.setenv(key, value)


def test_main_fails_when_only_a_release_check_fails(monkeypatch, capsys):
    def fake(path):
        if "/runs?" in path:
            run = {"id": 1, "event": "schedule", "html_url": "u"}
            return [{"workflow_runs": [{**run, "head_sha": "abc"}]}]
        return [{"jobs": [{"name": "release-gate", "conclusion": "success"}]}]

    _stub_main(monkeypatch, fake, ["stale lock"])
    assert check.main() == 1
    assert "::error::stale lock" in capsys.readouterr().out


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

    _stub_main(monkeypatch, fake)
    assert check.main() == 1  # the push run's green gate does not count
    assert "u2" in capsys.readouterr().out
    jobs[2] = [{"name": "release-gate", "conclusion": "success"}]
    assert check.main() == 0
    # A pass still shows every run on the commit, green or not.
    runs["workflow_runs"][0]["conclusion"] = "failure"
    assert check.main() == 0
    out = capsys.readouterr().out
    assert "u1 (push): failure" in out
    assert "u2 (schedule): None, release-gate success" in out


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

    _stub_main(monkeypatch, fake)
    assert check.main() == 1


def test_nothing_in_publish_may_fail_silently():
    publish = _workflow("publish.yml")
    assert "continue-on-error" not in publish and "|| true" not in publish
    # What is built is the commit the gate checked.
    assert 'with: {ref: "${{ github.sha }}", persist-credentials: false}' in (
        _job(publish, "build")
    )
    # The attested commits are compared with the tag in the history.
    # It also runs virgil-validation's pin script: no token left on disk.
    assert (
        '{ref: "${{ github.sha }}", fetch-depth: 0, persist-credentials: false}'
        in _job(publish, "gate")
    )


def test_main_fails_a_green_run_with_a_red_report(tmp_path, monkeypatch):
    _junit_tree(tmp_path, FULL)
    leg = FULL["include"][0]["id"]
    report = tmp_path / f"junit-{leg}" / "junit-evidence.xml"
    report.write_text('<testsuite tests="9" failures="1"/>')
    green = _needs(("success",) * len(gate.REQUIRED))
    _env(monkeypatch, green, json.dumps(FULL))
    assert gate.main(str(tmp_path)) == 1


# The release notes and the tagged checkout (check_release_gate.py).

SHA = "0123456789abcdef0123456789abcdef01234567"
ISSUE = "tests/test_a.py::test_b[x y]"
ENTRY = {"test": ISSUE, "issue": 7}


def _notes(*drop, extra=(), tag=SHA, validation=SHA):
    lines = {
        "evidence-gate": f"evidence-gate: {validation}",
        "docs-examples": f"docs-examples: 123 {tag}",
        "known-issue": f"known-issue: {ISSUE} #7",
    }
    body = [v for k, v in lines.items() if k not in drop]
    return "\r\n".join(["## Notes", *body, *extra])


@pytest.mark.parametrize(
    "body, message",
    [
        # The message says what to write.
        (
            _notes("evidence-gate"),
            "exactly one `evidence-gate: <virgil-validation sha>`",
        ),
        (
            _notes("docs-examples"),
            "exactly one `docs-examples: <OzSTAR job id> <virgil sha>`",
        ),
        (_notes(extra=[f"evidence-gate: {SHA}"]), "2 `evidence-gate:`"),
        (_notes(extra=[f"docs-examples: 4 {SHA}"]), "2 `docs-examples:`"),
        (_notes(validation=SHA[:7]), "malformed"),
        (_notes(tag="main"), "malformed"),
        (_notes(extra=["known-issue: tests/x.py::t"]), "malformed"),
        (_notes(extra=["lock-stale:"]), "malformed"),
        (_notes(extra=["lock-stale: <reason>"]), "malformed"),
        # Not at the start of a line: not an attestation.
        (
            _notes("evidence-gate", extra=[f"- evidence-gate: {SHA}"]),
            "0 `evidence",
        ),
    ],
)
def test_a_missing_or_malformed_attestation_fails(body, message):
    _, bad = check.attestations(body)
    assert any(message in line for line in bad), bad


def test_the_known_issue_lines_must_match_the_registry():
    assert check.known_issue_problems([(ISSUE, "7")], [ENTRY]) == []
    assert check.known_issue_problems([], []) == []
    (missing,) = check.known_issue_problems([], [ENTRY])
    assert "lack" in missing
    (extra,) = check.known_issue_problems([(ISSUE, "7")], [])
    assert "not in" in extra
    assert len(check.known_issue_problems([(ISSUE, "8")], [ENTRY])) == 2


def _git(repo, *args):
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.com"]
        + ["-c", "commit.gpgsign=false", "-c", "core.hooksPath=/dev/null"]
        + list(args),
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _commit(repo, files):
    for name, text in files.items():
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        (repo / name).write_text(text)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "c")
    return _git(repo, "rev-parse", "HEAD")


def test_an_attested_commit_may_differ_only_in_the_carbon_stamp(tmp_path):
    _git(tmp_path, "init", "-q")
    code = _commit(tmp_path, {"src/a.py": "a = 1\n"})
    stamp = _commit(
        tmp_path,
        {
            "README.md": "badge",
            "docs/index.md": "badge",
            "docs/dev_carbon.md": "page",
            "docs/generated/dev_carbon.json": "{}",
            "docs/generated/dev_carbon_gha.json": "{}",
        },
    )
    assert check.commit_problem(tmp_path, stamp, stamp) is None
    assert check.commit_problem(tmp_path, code, stamp) is None
    assert check.commit_problem(tmp_path, code[:9], stamp) is None
    # Not an ancestor, unknown, or not a sha at all.
    assert "ancestor" in check.commit_problem(tmp_path, stamp, code)
    assert "ancestor" in check.commit_problem(tmp_path, SHA, stamp)
    assert "not a commit" in check.commit_problem(tmp_path, "--all", stamp)
    other = _commit(tmp_path, {"README.md.py": "x"})
    assert "README.md.py" in check.commit_problem(tmp_path, stamp, other)
    # A file moved to a stamp path is still a change to where it was. The
    # path is new, so git would otherwise report a rename, by that name only.
    _git(tmp_path, "mv", "src/a.py", "docs/generated/dev_carbon_new.json")
    moved = _commit(tmp_path, {})
    assert "src/a.py" in check.commit_problem(tmp_path, other, moved)


# A stand-in for virgil-validation's scripts/check_evidence_pin.py.
PIN_STUB = """import os, pathlib, sys
assert "GH_TOKEN" not in os.environ
assert sys.argv[1:3] == ["--release", "--expect"]
files = sys.argv[4:]
assert files
sys.exit(any('"dirty": true' in pathlib.Path(f).read_text() for f in files))
"""


def _jsonl(commit, dirty=False, runner="local", outcomes=("passed",)):
    """One evidence file: a run header and its test records."""
    virgil = {"commit": commit, "dirty": dirty}
    records = [{"record": "run", "runner": runner, "virgil": virgil}]
    records += [
        {"record": "test", "test": "t", "outcome": o} for o in outcomes
    ]
    return "".join(json.dumps(r) + "\n" for r in records)


def _evidence(commits, dirty=False):
    return {
        f"trust/evidence/{i}.jsonl": _jsonl(commit, dirty)
        for i, commit in enumerate(commits)
    }


def _fake_fetch(monkeypatch, commits, dirty=False, files=None):
    """virgil-validation with evidence naming ``commits``, or ``files``."""

    def fetch(sha, into, checker):
        checker.write_text(PIN_STUB)
        for name, text in (files or _evidence(commits, dirty)).items():
            (into / name).parent.mkdir(parents=True, exist_ok=True)
            (into / name).write_text(text)

    monkeypatch.setattr(check, "fetch_validation", fetch)


@pytest.mark.parametrize(
    "commits, dirty, message",
    [
        ([SHA], False, None),
        ([SHA], True, "failed"),
        ([], False, "no evidence run headers"),
        ([None], False, "not a commit"),
        (["f" * 40], False, "ancestor"),
    ],
)
def test_the_evidence_must_pin_the_release(
    tmp_path, monkeypatch, commits, dirty, message
):
    _git(tmp_path, "init", "-q")
    monkeypatch.setenv("GH_TOKEN", "secret")
    _fake_fetch(monkeypatch, commits, dirty)
    found = check.evidence_problems(tmp_path, "a" * 40, SHA)
    assert found == [] if message is None else message in found[0]


@pytest.mark.parametrize(
    "runs, message",
    [
        # A failed test is for the notes to explain (M11).
        ([("local", ["passed", "failed"])], None),
        ([("local", ["failed"])], "0.jsonl records no passed test"),
        ([("local", ["skipped"])], "0.jsonl records no passed test"),
        # virgil's own file cannot supply the other file's passed test.
        ([("local", []), ("virgil-ci", ["passed"])], "0.jsonl records no"),
        ([("virgil-ci", ["passed"])], "virgil's own CI"),
    ],
)
def test_the_evidence_must_be_able_to_fail(
    tmp_path, monkeypatch, capsys, runs, message
):
    _git(tmp_path, "init", "-q")
    files = {
        f"trust/evidence/{i}.jsonl": _jsonl(SHA, False, runner, outcomes)
        for i, (runner, outcomes) in enumerate(runs)
    }
    _fake_fetch(monkeypatch, [], files=files)
    found = check.evidence_problems(tmp_path, "a" * 40, SHA)
    assert found == [] if message is None else message in found[0]
    warned = "::warning::evidence failed: t" in capsys.readouterr().out
    assert warned == any("failed" in outcomes for _, outcomes in runs)


@pytest.mark.parametrize("dirty, passes", [(False, True), (True, False)])
def test_evidence_from_any_commit_is_judged_by_validation_main(
    tmp_path, monkeypatch, dirty, passes
):
    remote = tmp_path / "remote"
    remote.mkdir()
    _git(remote, "init", "-q", "-b", "main")
    _commit(remote, {check.PIN_SCRIPT: PIN_STUB})
    _git(remote, "switch", "-qc", "side")
    # The branch's own script would pass anything.
    weakened = {check.PIN_SCRIPT: "", **_evidence([SHA], dirty)}
    on_branch = _commit(remote, weakened)
    _git(remote, "switch", "-q", "main")
    monkeypatch.setattr(check, "VALIDATION_URL", remote.as_uri())
    assert (check.evidence_problems(tmp_path, on_branch, SHA) == []) == passes
    (found,) = check.evidence_problems(tmp_path, SHA, SHA)
    assert "could not check it out" in found


def _lock(**versions):
    pins = {name: "1.0" for name in check.LOCKED} | {"other": "1"} | versions
    return "".join(
        f'[[package]]\nname = "{n}"\nversion = "{v}"\n'
        for n, v in pins.items()
        if v
    )


def _fake_uv(tmp_path, monkeypatch, script):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    guard = '[ "$*" = "lock --upgrade" ] || exit 9\n'
    (bin_dir / "uv").write_text("#!/bin/sh\n" + guard + script)
    (bin_dir / "uv").chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")


@pytest.mark.parametrize(
    "relocked, stale, message",
    [
        ({}, None, None),
        ({"other": "2"}, None, None),
        ({"jax": "1.1"}, None, "jax 1.0 -> 1.1"),
        ({"ml-dtypes": "2"}, None, "ml-dtypes 1.0 -> 2"),
        ({"scipy": None}, None, "scipy 1.0 -> removed"),
        ({"numpy": "2"}, "upstream broke", None),
    ],
)
def test_the_lock_must_be_current(
    tmp_path, monkeypatch, relocked, stale, message
):
    (tmp_path / "pyproject.toml").write_text("")
    (tmp_path / "uv.lock").write_text(_lock())
    (tmp_path / "new.lock").write_text(_lock(**relocked))
    _fake_uv(tmp_path, monkeypatch, f"cp '{tmp_path}/new.lock' uv.lock\n")
    found = check.lock_problems(tmp_path, stale)
    assert found == [] if message is None else message in found[0]
    assert (tmp_path / "uv.lock").read_text() == _lock()  # a copy


@pytest.mark.parametrize("stale", [None, "upstream broke"])
def test_a_failed_relock_fails(tmp_path, monkeypatch, stale):
    (tmp_path / "pyproject.toml").write_text("")
    (tmp_path / "uv.lock").write_text(_lock())
    _fake_uv(tmp_path, monkeypatch, "echo no solution >&2\nexit 1\n")
    (found,) = check.lock_problems(tmp_path, stale)
    assert "could not re-lock" in found and "no solution" in found


def test_a_lock_without_the_watched_packages_fails(tmp_path):
    (tmp_path / "uv.lock").write_text(_lock(jaxlib=None))
    assert check.lock_problems(tmp_path) == ["uv.lock pins no jaxlib"]


def _release(tmp_path, monkeypatch):
    """A tagged checkout that passes every check; (root, sha)."""
    root = tmp_path / "virgil"
    root.mkdir()
    _git(root, "init", "-q")
    registry = (
        f'[[issue]]\ntest = "{ISSUE}"\nissue = 7\nconfigs = ["*"]\n'
        "expires = 2999-01-01\n"
    )
    sha = _commit(
        root,
        {
            "changelog.d/README.md": "",
            "tests/known_issues.toml": registry,
            "pyproject.toml": "",
            "uv.lock": _lock(),
        },
    )
    _fake_uv(tmp_path, monkeypatch, "exit 0\n")
    _fake_fetch(monkeypatch, [sha])
    return root, sha


def test_a_complete_release_passes(tmp_path, monkeypatch, capsys):
    root, sha = _release(tmp_path, monkeypatch)
    assert check.release_problems(root, sha, _notes(tag=sha)) == []
    assert f"known issue applied: {ISSUE} #7" in capsys.readouterr().out


def _leave_a_fragment(root, monkeypatch, tmp_path):
    (root / "changelog.d" / "1.fixed.md").write_text("x")


def _move_the_lock(root, monkeypatch, tmp_path):
    (tmp_path / "new.lock").write_text(_lock(jax="2"))
    _fake_uv(tmp_path, monkeypatch, f"cp '{tmp_path}/new.lock' uv.lock\n")


def _empty_the_evidence(root, monkeypatch, tmp_path):
    _fake_fetch(monkeypatch, [])


@pytest.mark.parametrize(
    "notes, breakage, message",
    [
        ({"drop": "evidence-gate"}, None, "`evidence-gate:`"),
        ({"drop": "known-issue"}, None, "known-issue:"),
        ({"tag": "f" * 40}, None, "docs-examples: "),
        ({}, _empty_the_evidence, "no evidence run headers"),
        ({}, _leave_a_fragment, "1.fixed.md"),
        ({}, _move_the_lock, "stale"),
    ],
)
def test_each_release_check_is_wired_in(
    tmp_path, monkeypatch, notes, breakage, message
):
    root, sha = _release(tmp_path, monkeypatch)
    drop = [notes["drop"]] if "drop" in notes else []
    body = _notes(*drop, tag=notes.get("tag", sha))
    if breakage:
        breakage(root, monkeypatch, tmp_path)
    found = check.release_problems(root, sha, body)
    assert len(found) == 1 and message in found[0], found


def test_a_lock_stale_line_reaches_the_lock_check(tmp_path, monkeypatch):
    root, sha = _release(tmp_path, monkeypatch)
    _move_the_lock(root, monkeypatch, tmp_path)
    body = _notes(tag=sha, extra=["lock-stale: reason"])
    assert check.release_problems(root, sha, body) == []


def test_an_expired_known_issue_or_another_checkout_fails(
    tmp_path, monkeypatch
):
    root, sha = _release(tmp_path, monkeypatch)
    registry = root / "tests" / "known_issues.toml"
    registry.write_text(registry.read_text().replace("2999", "2020"))
    (found,) = check.release_problems(root, sha, _notes(tag=sha))
    assert "expired" in found
    registry.write_text(registry.read_text().replace("2020", "2999"))
    _commit(root, {"README.md": "badge"})
    (found,) = check.release_problems(root, sha, _notes(tag=sha))
    assert "the checkout is at" in found


def test_the_script_exits_1_on_a_problem(tmp_path, monkeypatch):
    _fake_uv(tmp_path, monkeypatch, "exit 0\n")
    gh = tmp_path / "bin" / "gh"
    gh.write_text(
        '#!/bin/sh\n[ "$1" = api ] && echo "[]" && exit 0\n'
        '[ "$3" = v9 ] && echo \'{"body": "lock-stale:"}\'\n'
    )
    gh.chmod(0o755)
    run = subprocess.run(
        [sys.executable, str(SCRIPTS / "check_release_gate.py")],
        env={
            **os.environ,
            "GH_REPO": "o/r",
            "SHA": SHA,
            "GITHUB_REF_NAME": "v9",
        },
        capture_output=True,
        text=True,
    )
    assert run.returncode == 1 and "malformed line" in run.stdout, run.stderr
