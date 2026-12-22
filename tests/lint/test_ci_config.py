"""The CI matrix chooser (.github/scripts/ci_matrix.py) and the test lists.

Pure stdlib: nothing here compiles JAX.
"""

import importlib.util
import json
import re
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "ci_matrix", ROOT / ".github" / "scripts" / "ci_matrix.py"
)
ci = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ci)


def _jobs(*args, **kwargs):
    return ci.choose(*args, **kwargs)["include"]


def _ids(jobs):
    return {j["id"] for j in jobs}


FLOORS = {
    f"ubuntu-26.04-py3.12-x640-lowest-shard{k}of{ci.FLOOR_SHARDS}"
    for k in range(1, ci.FLOOR_SHARDS + 1)
}
MACOS = {
    f"macos-26-py3.12-x640-shard{k}of{ci.MACOS_SHARDS}"
    for k in range(1, ci.MACOS_SHARDS + 1)
}
PY313 = {f"ubuntu-26.04-py3.13-x640-shard{k}of2" for k in "12"}
GATE = {f"ubuntu-26.04-py3.12-x640-shard{k}of4" for k in "1234"} | {
    f"ubuntu-26.04-py3.12-x641-shard{k}of3" for k in "123"
}


# The full tiers run the `acceptance` tests too, in more shards.
FULL_GATE = {
    f"ubuntu-26.04-py3.12-x640-shard{k}of{ci.FULL_F32_SHARDS}"
    for k in range(1, ci.FULL_F32_SHARDS + 1)
} | {
    f"ubuntu-26.04-py3.12-x641-shard{k}of{ci.FULL_X64_SHARDS}"
    for k in range(1, ci.FULL_X64_SHARDS + 1)
}
NIGHTLY_EXTRA = {
    f"ubuntu-26.04-py3.13-x640-shard{k}of{ci.NIGHTLY_PY313_SHARDS}"
    for k in range(1, ci.NIGHTLY_PY313_SHARDS + 1)
} | {
    f"ubuntu-26.04-py3.12-x640-lowest-shard{k}of{ci.NIGHTLY_LOWEST_SHARDS}"
    for k in range(1, ci.NIGHTLY_LOWEST_SHARDS + 1)
}


def _is_macos(job):
    return job["os"] == "macos-26"


def test_pull_request_runs_only_the_gate():
    jobs = _jobs("pull_request")
    assert _ids(jobs) == GATE
    assert not any(j["integration"] or j["orbit_integration"] for j in jobs)


def test_pull_request_touching_orbit_modules_adds_their_integration_tests():
    assert "test_pipeline_robust_disk.py" in ci.ORBIT_INTEGRATION_FILES.split()
    jobs = _jobs("pull_request", orbit_integration=True)
    assert _ids(jobs) == GATE
    assert all(
        not j["integration"]
        and "test_aliases.py" in j["orbit_integration"]
        and "test_pipeline_robust_disk.py" in j["orbit_integration"]
        for j in jobs
    )


def test_pull_request_touching_test_file_adds_only_its_integration_tests():
    jobs = _jobs("pull_request", extra_integration=["test_sampling.py"])
    assert _ids(jobs) == GATE
    assert all(
        not j["integration"] and j["orbit_integration"] == "test_sampling.py"
        for j in jobs
    )
    # Combining orbit_integration with extra_integration preserves order without duplicates.
    combined = _jobs(
        "pull_request",
        orbit_integration=True,
        extra_integration=["test_pipeline_disk.py", "test_sampling.py"],
    )
    expected = f"{ci.ORBIT_INTEGRATION_FILES} test_sampling.py"
    assert all(j["orbit_integration"] == expected for j in combined)


def test_pyproject_pull_request_adds_the_floors_only():
    jobs = _jobs("pull_request", pyproject=True)
    assert _ids(jobs) == GATE | FLOORS
    assert not any(j["integration"] for j in jobs)


def test_main_push_is_the_gate_with_integration_tests():
    jobs = _jobs("push")
    assert _ids(jobs) == GATE
    assert all(j["integration"] and not j["orbit_integration"] for j in jobs)
    # Cold float32 shards with every integration test outran the 45-minute limit.
    assert all(j["skip_acceptance"] for j in jobs)


def test_full_ci_label_adds_macos_py313_and_the_floors():
    jobs = _jobs("pull_request", full_label=True)
    assert _ids(jobs) == FULL_GATE | PY313 | FLOORS | MACOS
    assert all(j["integration"] for j in jobs if j["id"] in FULL_GATE)
    assert not any(j.get("skip_acceptance") for j in jobs)
    # The extra jobs run integration tests nightly only.
    assert not any(j["integration"] for j in jobs if j["id"] not in FULL_GATE)


def test_dispatch_is_full_and_nightly_is_full_with_integration_everywhere():
    assert _ids(_jobs("workflow_dispatch")) == _ids(
        _jobs("pull_request", full_label=True)
    )
    nightly = _jobs("schedule")
    # The nightly shards py3.13 and the floors more finely: they run the
    # integration and `acceptance` tests there.
    assert _ids(nightly) == FULL_GATE | NIGHTLY_EXTRA | MACOS
    assert _ids(_jobs("workflow_dispatch")) == _ids(
        _jobs("pull_request", full_label=True)
    )
    assert not any("canary" in i for i in _ids(nightly))
    assert all(j["integration"] for j in nightly if not _is_macos(j))
    assert all(
        j["full_durations"]
        for j in nightly
        if "shard" in j and not _is_macos(j)
    )


def test_dispatch_with_main_tier_is_the_main_tier():
    """The lock-upgrade dispatch: the gate with integration tests, no full jobs."""
    jobs = _jobs("workflow_dispatch", tier="main")
    assert _ids(jobs) == GATE == _ids(_jobs("push"))
    assert jobs == _jobs("push")
    # An empty or unknown tier stays full.
    for tier in ("", "full"):
        assert _ids(_jobs("workflow_dispatch", tier=tier)) == _ids(
            _jobs("workflow_dispatch")
        )
    # The tier input does not change other events.
    assert _ids(_jobs("pull_request", tier="main")) == GATE


def test_macos_job_is_float32_and_fast_only():
    macs = [j for j in _jobs("workflow_dispatch") if _is_macos(j)]
    assert len(macs) == ci.MACOS_SHARDS
    # One worker per shard: two workers still lost one to a memory kill.
    assert all(
        j["x64"] == "0" and j["fast_only"] and j["workers"] == "1"
        for j in macs
    )


def test_lock_upgrade_dispatches_the_main_tier():
    lock = (ROOT / ".github/workflows/lock-upgrade.yml").read_text()
    assert 'gh workflow run tests.yml --ref "$BRANCH" -f tier=main' in lock
    tests = (ROOT / ".github/workflows/tests.yml").read_text()
    assert "TIER: ${{ inputs.tier }}" in tests
    assert "matrix.canary" not in tests


@pytest.mark.parametrize(
    "event", ["pull_request", "push", "schedule", "workflow_dispatch"]
)
def test_ids_are_unique(event):
    jobs = _jobs(event, full_label=True)
    assert len(_ids(jobs)) == len(jobs)


def test_changed_flags():
    assert ci.changed_flags(["README.md"]) == (False, False)
    assert ci.changed_flags(["pyproject.toml", "docs/a.md"]) == (True, False)
    for path in (
        "src/virgil/aliases.py",
        "src/virgil/orbit_search.py",
        "src/virgil/orbits.py",
        "tests/test_epochs.py",
        "src/virgil/arcs.py",
        "src/virgil/tempering.py",
        "src/virgil/pipeline/orbit.py",
        "src/virgil/pipeline/_checks.py",
        "src/virgil/pipeline/_checks_orbit.py",
        "src/virgil/pipeline/_core.py",
        "tests/test_arcs.py",
        "tests/test_tempering.py",
        "tests/test_tempering_calibration.py",
        "tests/test_pipeline_orbit_gap.py",
        "tests/test_orbit_positions.py",
        "src/virgil/pipeline/disk.py",
        "tests/test_pipeline_disk.py",
        "tests/test_pipeline_robust_disk.py",
        "src/virgil/pipeline/image.py",
        "tests/test_pipeline_image.py",
    ):
        assert ci.changed_flags([path]) == (False, True), path
    # Subpackages, and tests that merely mention an orbit, do not count.
    assert ci.changed_flags(["src/virgil/pipeline/orbits.py"]) == (
        False,
        False,
    )
    assert ci.changed_flags(["tests/test_pipeline_binary.py"]) == (
        False,
        False,
    )


def test_changed_test_files():
    files = [
        "README.md",
        "tests/lint/test_ci_config.py",
        "tests/_shared.py",
        "tests/test_durations.json",
        "tests/test_sampling.py",
        "tests/test_pipeline_binary.py",
        "tests/test_sampling.py",
    ]
    assert ci.changed_test_files(files) == [
        "test_pipeline_binary.py",
        "test_sampling.py",
    ]


def test_changed_source_globs():
    assert ci.changed_source_globs(["README.md", "tests/test_x.py"]) == []
    assert ci.changed_source_globs(["src/virgil/__init__.py"]) == []
    assert ci.changed_source_globs(["src/virgil/_orbit_coordinates.py"]) == [
        "test_orbit_coordinates*.py"
    ]
    assert ci.changed_source_globs(["src/virgil/fitting.py"]) == [
        "test_fit*.py",
        "test_fitting*.py",
    ]
    assert ci.changed_source_globs(["src/virgil/pipeline/_common.py"]) == [
        "test_pipeline_*.py"
    ]
    assert ci.changed_source_globs(["src/virgil/_sampling.py"]) == [
        "test_orbit_posterior_mass.py",
        "test_pipeline_*.py",
        "test_sampling*.py",
    ]
    assert ci.changed_source_globs(["tests/_orbit_toy.py"]) == [
        "test_pipeline_orbit*.py"
    ]
    assert "test_night_*.py" in ci.changed_source_globs(
        ["src/virgil/night_summaries.py"]
    )


def _test_marks():
    """{file name: [decorator and module mark text of each test]}, by AST scan."""
    import ast

    def marks(node):
        text = ""
        for dec in getattr(node, "decorator_list", []):
            text += ast.unparse(dec) + " "
        return text

    out = {}
    for path in sorted((ROOT / "tests").glob("test_*.py")):
        tree = ast.parse(path.read_text())
        module_marks = " ".join(
            ast.unparse(n.value)
            for n in tree.body
            if isinstance(n, ast.Assign)
            and any(getattr(t, "id", "") == "pytestmark" for t in n.targets)
        )
        tests = []
        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                cls = marks(node)
                tests += [
                    cls + marks(f)
                    for f in node.body
                    if isinstance(f, ast.FunctionDef)
                ]
            elif isinstance(node, ast.FunctionDef):
                tests.append(marks(node))
        out[path.name] = [module_marks + " " + t for t in tests]
    return out


def _integration_test_files():
    """{file name: has an integration test that is not `acceptance`}."""
    return {
        name: any(
            "mark.integration" in m and "mark.acceptance" not in m
            for m in marks
        )
        for name, marks in _test_marks().items()
    }


def test_acceptance_tests_are_also_integration():
    """Every tier selects `acceptance` tests by their `integration` mark.

    The fast-tier `-m "not integration"` and the per-test budget see only that
    mark, so an `acceptance` test without it would run in every pull request.
    """
    bare = [
        name
        for name, marks in _test_marks().items()
        for m in marks
        if "mark.acceptance" in m and "mark.integration" not in m
    ]
    assert not bare, f"acceptance without integration in {sorted(set(bare))}"


def test_integration_file_globs_match_runnable_integration_tests():
    """Each ORBIT_INTEGRATION_FILES glob selects an integration test the PR gate would run.

    A glob that matches only `acceptance` tests (which VIRGIL_INTEGRATION_FILES
    drops) or no file at all gates nothing.
    """
    import fnmatch

    integration = {
        name for name, ok in _integration_test_files().items() if ok
    }
    for glob in ci.ORBIT_INTEGRATION_FILES.split():
        assert any(fnmatch.fnmatch(n, glob) for n in integration), glob


def test_integration_tests_follow_their_module():
    """A change to src/virgil/<m>.py reaches the integration tests named for <m>."""
    import fnmatch

    integration = {
        name for name, ok in _integration_test_files().items() if ok
    }
    for path in (ROOT / "src" / "virgil").glob("*.py"):
        if path.stem == "__init__":
            continue
        globs = ci.changed_source_globs([f"src/virgil/{path.name}"])
        named = f"test_{path.stem.lstrip('_')}"
        for name in integration:
            if name == f"{named}.py" or name.startswith(named + "_"):
                assert any(fnmatch.fnmatch(name, g) for g in globs), (
                    path.name,
                    name,
                )


def test_dtype_independent_list_is_safe():
    """Files skipped on the float64 jobs exist and carry no evidence."""
    from tests.conftest import DTYPE_INDEPENDENT

    assert len(set(DTYPE_INDEPENDENT)) == len(DTYPE_INDEPENDENT)
    for name in DTYPE_INDEPENDENT:
        path = ROOT / "tests" / name
        assert path.is_file(), f"{name} is listed but does not exist"
        # The float64 run is the evidence virgil-validation reads.
        assert not re.search(r"validates\(", path.read_text()), name
    # The numerical files the float64 jobs exist for stay in.
    for name in ("test_aliases.py", "test_fitting.py", "test_likelihood.py"):
        assert name not in DTYPE_INDEPENDENT


def test_main_reads_the_environment(monkeypatch, capsys):
    monkeypatch.setenv("EVENT", "workflow_dispatch")
    monkeypatch.setenv("NIGHTLY", "true")
    ci.main()
    out = capsys.readouterr().out
    assert out.startswith("matrix=")
    assert "macos-26" in out
    monkeypatch.setenv("NIGHTLY", "false")
    monkeypatch.setenv("TIER", "main")
    ci.main()
    assert "macos-26" not in capsys.readouterr().out
    monkeypatch.setenv("EVENT", "pull_request")
    monkeypatch.setenv("PR", "123")
    monkeypatch.setattr(
        ci.subprocess,
        "run",
        lambda *a, **kw: type(
            "R",
            (),
            {"stdout": "src/virgil/fitting.py\ntests/test_sampling.py\n"},
        )(),
    )
    ci.main()
    pr_out = capsys.readouterr().out
    assert (
        '"orbit_integration": "test_sampling.py test_fit*.py test_fitting*.py"'
        in pr_out
    )


def _script(name):
    spec = importlib.util.spec_from_file_location(
        name, ROOT / ".github" / "scripts" / f"{name}.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_publish_waits_for_the_gate_and_floors_install_orbits():
    publish = (ROOT / ".github/workflows/publish.yml").read_text()
    assert "check_release_gate.py" in publish
    assert re.search(r"\bbuild:\n    needs: gate\b", publish)
    tests = (ROOT / ".github/workflows/tests.yml").read_text()
    assert '--resolution lowest-direct -e ".[test,orbits]"' in tests


def test_label_job_can_label_pull_requests():
    """GITHUB_TOKEN labels a PR only with pull-requests: write (a 403 else)."""
    review = (ROOT / ".github/workflows/claude-review.yml").read_text()
    job = review[review.index("\n  label:\n") :]
    perms = job[job.index("permissions:") :].split("steps:")[0]
    assert "pull-requests: write" in perms
    assert "issues: write" in perms


def test_comment_triggered_review_never_runs_on_fork_prs():
    """Comment events run with secrets, so the token step needs a head-repo check."""
    review = (ROOT / ".github/workflows/claude-review.yml").read_text()
    job = review[review.index("\n  review:\n") : review.index("\n  label:\n")]
    assert "Pull requests\n# from forks get no secrets" not in review
    check = job.index("name: same-repository pull request")
    assert "pulls/${PR}" in job[check:]
    step = job.index("      - name: review\n")
    assert check < step
    assert (
        "if: steps.head.outputs.same == 'true'" in job[step:].split("uses:")[0]
    )


def test_per_test_budget_is_on_in_the_gate_tier_only():
    gate = _jobs("pull_request")
    assert gate and all(j["budget"] for j in gate)
    # A gate PR that adds changed-file integration tests keeps the budget.
    for kw in (
        {"orbit_integration": True},
        {"extra_integration": ("test_x.py",)},
        {"pyproject": True},
    ):
        jobs = [j for j in _jobs("pull_request", **kw) if not j.get("lowest")]
        assert jobs and all(j["budget"] for j in jobs)
    for jobs in (
        _jobs("push"),
        _jobs("workflow_dispatch", tier="main"),
        _jobs("pull_request", full_label=True),
        _jobs("workflow_dispatch"),
        _jobs("schedule"),
    ):
        assert not any(j.get("budget") for j in jobs)


def test_test_budget_stays_active_when_shard_packing_changes():
    """Adding or renaming a test file must not disable VIRGIL_TEST_BUDGET."""
    tests = (ROOT / ".github/workflows/tests.yml").read_text()
    line = next(x for x in tests.splitlines() if "VIRGIL_TEST_BUDGET:" in x)
    assert "steps.key.outputs.prefix" not in line
    assert (
        "format('jax-{0}-jax{1}-', matrix.id, steps.key.outputs.jax)" in line
    )


def test_integration_orbit_tests_are_never_dropped_on_nightly_or_main():
    """``orbit_integration`` and ``extra_integration`` add integration tests to a PR gate run;
    main, dispatch, full-ci and the nightly already run every integration test, so
    none of those sets ``orbit_integration``."""
    for event in ("push", "schedule", "workflow_dispatch"):
        jobs = _jobs(
            event,
            orbit_integration=True,
            extra_integration=["test_sampling.py"],
        )
        assert not any(j.get("orbit_integration") for j in jobs), event
    full_pr = _jobs(
        "pull_request",
        full_label=True,
        orbit_integration=True,
        extra_integration=["test_sampling.py"],
    )
    assert not any(j.get("orbit_integration") for j in full_pr)


def test_nightly_floors_run_one_worker():
    """Two workers' peaks filled the runner on the nightly floors."""
    floors = [j for j in _jobs("schedule") if j.get("lowest")]
    assert len(floors) == ci.NIGHTLY_LOWEST_SHARDS
    assert all(j["workers"] == "1" for j in floors)
    fast = _jobs("pull_request", pyproject=True)
    assert not any("workers" in j for j in fast)


def _worst_shard_minutes(job, monkeypatch):
    """Estimated wall minutes of the slowest shard of a sharded job: the
    packing of tests/conftest.py itself, whose summed per-test time (from the
    Linux reports) halves on two xdist workers (measured: 50 min wall for 90
    summed). The nightly floors run one worker, so their sum does not halve.
    macOS also runs one, on cores about twice as fast (nightly 50959229821:
    32 min wall at most), so it halves too."""
    from tests import conftest

    monkeypatch.setenv(
        "VIRGIL_FULL_DURATIONS", "1" if job["full_durations"] else ""
    )
    durations = json.loads(
        (
            ROOT
            / "tests"
            / (
                "test_durations_full.json"
                if job["full_durations"]
                else "test_durations.json"
            )
        ).read_text()
    )
    files = [
        f"tests/{p.name}" for p in sorted((ROOT / "tests").glob("test_*.py"))
    ]
    if job["x64"] == "1":
        files = [
            f for f in files if Path(f).name not in conftest.DTYPE_INDEPENDENT
        ]
    n = int(job["shard"].split("/")[1])
    pack = conftest._shard_files(files, n)
    loads = [0.0] * n
    for f in files:
        loads[pack[f]] += durations[f]
    sequential = job.get("workers") == "1" and not _is_macos(job)
    return max(loads) / (60 if sequential else 120)


def test_nightly_shards_fit_well_inside_the_job_cap(monkeypatch):
    """Estimated wall time of every nightly shard <= 60% of its 90 minutes
    (tests/test_durations_full.json is summed test time from the nightly
    JUnit reports; refresh it with scripts/update_test_durations.py when the
    suite grows)."""
    for job in _jobs("schedule"):
        if "shard" in job:
            worst = _worst_shard_minutes(job, monkeypatch)
            assert worst <= 0.6 * 90, (job["id"], round(worst), "min")


def test_pull_request_floor_shards_fit_the_30_minute_limit(monkeypatch):
    """The fast-tier floors (2 workers) outran the pull-request job limit in 2
    shards (virgil#840: shard 2/2 reached 93% of 30 min at an estimated 61
    min, about 0.5 real min per estimated min). Keep every shard's estimate
    under 47 min, which is about 25 real minutes."""
    jobs = [
        j for j in _jobs("pull_request", pyproject=True) if j.get("lowest")
    ]
    assert jobs and not any(j["full_durations"] for j in jobs)
    for job in jobs:
        worst = _worst_shard_minutes(job, monkeypatch)
        assert worst <= 47, (job["id"], round(worst), "estimated min")


def test_full_durations_change_the_packing(monkeypatch):
    from tests import conftest

    files = [
        f"tests/{p.name}" for p in sorted((ROOT / "tests").glob("test_*.py"))
    ]
    monkeypatch.setenv("VIRGIL_FULL_DURATIONS", "")
    fast = conftest._shard_files(files, 6)
    monkeypatch.setenv("VIRGIL_FULL_DURATIONS", "1")
    assert conftest._shard_files(files, 6) != fast


def test_nightly_report_names_cancelled_jobs_and_counts_them_red(monkeypatch):
    """A job cancelled at its time cap has no failing test: the verdict is
    failure (anything but success) and the issue names the job."""
    tests = (ROOT / ".github/workflows/tests.yml").read_text()
    verdict = next(
        x for x in tests.splitlines() if "RESULT: ${{ needs.build" in x
    )
    assert "needs.build.result == 'success'" in verdict
    assert "&& 'success' || 'failure'" in verdict
    report = _script("nightly_report")
    jobs = [
        {"name": "a", "conclusion": "success"},
        {"name": "b", "conclusion": "cancelled"},
        {"name": "c", "conclusion": "skipped"},
        {"name": "d", "conclusion": ""},
    ]
    monkeypatch.setattr(report, "gh", lambda *a: json.dumps({"jobs": jobs}))
    monkeypatch.setenv("GITHUB_RUN_ID", "1")
    assert report.unsuccessful_jobs() == [("b", "cancelled")]


def test_hung_tests_are_ended_by_the_thread_timeout():
    """The signal method cannot interrupt native code (a macOS nightly job
    hung 35 minutes in the last tests): the thread method dumps the stacks."""
    tests = (ROOT / ".github/workflows/tests.yml").read_text()
    assert "--timeout-method=thread" in tests


def test_full_durations_reach_the_packer_only_in_the_full_tiers():
    """matrix key -> workflow env (cache-key step and pytest step) -> conftest
    must agree, or the nightly silently packs by the fast-tier timings."""
    tests = (ROOT / ".github/workflows/tests.yml").read_text()
    assert tests.count("VIRGIL_FULL_DURATIONS: ${{ matrix.full_durations") == 1
    assert 'export VIRGIL_FULL_DURATIONS="${{ matrix.full_durations' in tests
    for event in ("pull_request", "push"):
        assert not any(j.get("full_durations") for j in _jobs(event)), event
    # The fast-tier macOS shards pack by the fast timings in every tier.
    assert all(
        j["full_durations"]
        for j in _jobs("schedule")
        if "shard" in j and not _is_macos(j)
    )
    # Pull-request and main variants, and the main-tier dispatch, keep the
    # fast-tier packing; a full dispatch packs the full-tier jobs by the
    # full timings but not the fast-tier py3.13 and floors.
    for jobs in (
        _jobs("pull_request", pyproject=True),
        _jobs("workflow_dispatch", tier="main"),
    ):
        assert not any(j.get("full_durations") for j in jobs)
    dispatch = _jobs("workflow_dispatch")
    assert all(j["full_durations"] for j in dispatch if j["id"] in FULL_GATE)
    assert not any(
        j.get("full_durations") for j in dispatch if j["id"] not in FULL_GATE
    )
    assert all(
        j["full_durations"]
        for j in _jobs("pull_request", full_label=True)
        if j["id"] in FULL_GATE
    )


def test_full_ci_shards_fit_inside_the_45_minute_cap(monkeypatch):
    """The full-ci label and the release-gate dispatch run the same shards
    under the 45-minute job cap: estimated worst shard <= 70% of it (the
    estimate undercounts by about 10%, measured on the nightly)."""
    for event in ("workflow_dispatch",):
        for job in _jobs(event):
            if "shard" in job and job["full_durations"]:
                worst = _worst_shard_minutes(job, monkeypatch)
                assert worst <= 0.7 * 45, (job["id"], round(worst), "min")


def test_readme_integration_badge_is_scoped_to_main_push():
    """The tests.yml badge must reflect push runs on main, not schedule runs."""
    for rel in ("README.md", "docs/index.md"):
        text = (ROOT / rel).read_text(encoding="utf-8")
        assert (
            "actions/workflows/tests.yml/badge.svg?branch=main&event=push"
            in text
        ), rel


def _code(text):
    """The workflow text without comment lines."""
    return "\n".join(
        ln for ln in text.splitlines() if not ln.lstrip().startswith("#")
    )


def test_no_job_installs_a_jaxlib_that_deadlocks():
    """jaxlib 0.10.x can deadlock in the LAPACK FFI thread pool (#786). Neither
    uv.lock nor the floors install it, so no job narrows the pool."""
    check = _script("check_versions")
    for source in ("lock", "lowest"):
        for version in check.allowed(source)["jaxlib"]:
            assert not version.startswith("0.10."), source
    tests = (ROOT / ".github/workflows/tests.yml").read_text()
    assert "PJRT_NPROC" not in tests


def test_python_range_matches_the_package_metadata():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    assert project["requires-python"] == f">={ci.OLDEST_PYTHON}"
    versions = [
        c.rsplit(" ", 1)[1]
        for c in project["classifiers"]
        if re.fullmatch(r"Programming Language :: Python :: 3\.\d+", c)
    ]
    assert versions == [ci.OLDEST_PYTHON, ci.NEWEST_PYTHON]


# Any use of a moving runner label, however the YAML writes it. The lookahead
# leaves out the artifact name virgil-evidence-ubuntu-latest-py3.12-x641.
MOVING_RUNNER = re.compile(r"\b(?:ubuntu|macos|windows)-latest(?![-\w])")


@pytest.mark.parametrize(
    "line",
    [
        "runs-on: ubuntu-latest  # lint",
        "runs-on: [ubuntu-latest]",
        "os: [ubuntu-latest, macos-latest]",
        "  - windows-latest",
        "- {os: macos-latest, python-version: '3.12'}\r\n",
    ],
)
def test_moving_runner_labels_are_found(line):
    assert MOVING_RUNNER.search(line)


def test_runner_images_are_pinned():
    """claude-review.yml is left out: a pull request that edits it fails its
    own review check."""
    for path in sorted((ROOT / ".github/workflows").glob("*.yml")):
        if path.name != "claude-review.yml":
            assert not MOVING_RUNNER.search(path.read_text()), path.name
    for event in ("pull_request", "push", "schedule", "workflow_dispatch"):
        assert not any(j["os"].endswith("-latest") for j in _jobs(event))


@pytest.mark.parametrize(
    "workflow, command",
    [
        (
            "tests.yml",
            ".venv/bin/python .github/scripts/check_versions.py --python "
            "${{ matrix.python-version }} --jax "
            "${{ matrix.lowest && 'lowest' || 'lock' }}",
        ),
        (
            "tests.yml",
            "/tmp/wheel-env/bin/python .github/scripts/check_versions.py "
            "--python 3.12",
        ),
        ("lint.yml", "check_versions.py --python 3.12 --jax lock"),
        ("zensical-pages.yml", "check_versions.py --python 3.12"),
        ("copilot-setup-steps.yml", "check_versions.py --python 3.12"),
    ],
)
def test_jobs_check_their_versions(workflow, command):
    assert command in _code(
        (ROOT / ".github/workflows" / workflow).read_text()
    )


def test_check_versions_reports_every_mismatch():
    check = _script("check_versions")
    asked = {"jax": {"0.9.0"}, "jaxlib": {"0.9.0"}}
    good = {"jax": "0.9.0", "jaxlib": "0.9.0"}
    assert check.problems("3.12.4", good, "3.12", asked) == []
    assert check.problems("3.12.4", good, "3.12") == []
    bad = {"jax": "0.9.1", "jaxlib": "0.10.2"}
    found = check.problems("3.13.0", bad, "3.12", asked)
    assert [line.split()[0] for line in found] == ["Python", "jax", "jaxlib"]
    jax_floor = re.search(
        r'"jax>=([\d.]+)"', (ROOT / "pyproject.toml").read_text()
    )[1]
    assert check.allowed("lowest") == {
        "jax": {jax_floor},
        "jaxlib": {jax_floor},
    }


def test_main_report_counts_a_timed_out_shard_as_failure():
    """A shard that hits its time limit is `cancelled` in ``needs``; the
    main-report job must open the red-main issue for it, not skip (773#8.3)."""
    tests = _code((ROOT / ".github/workflows/tests.yml").read_text())
    assert (
        "RESULT: ${{ (contains(needs.*.result, 'failure') || "
        "contains(needs.*.result, 'cancelled')) && 'failure'"
    ) in tests


def test_xdist_floor_avoids_the_loadgroup_hang_after_a_worker_dies():
    """pytest-xdist 3.5-3.8 hang forever under ``--dist loadgroup`` once a
    per-test timeout kills a worker (the nightly sat idle to its 90 min
    cap). 3.9.0 ends the run and names the test. The lock must pin >= 3.9.0
    too, since the floors job installs the lowest allowed version."""
    pyproject = (ROOT / "pyproject.toml").read_text()
    m = re.search(r'"pytest-xdist>=(\d+)\.(\d+)(?:\.(\d+))?"', pyproject)
    assert m, "pytest-xdist needs a lower bound"
    floor = tuple(int(g or 0) for g in m.groups())
    assert floor >= (3, 9, 0)
    lock = (ROOT / "uv.lock").read_text()
    v = re.search(
        r'name = "pytest-xdist"\nversion = "(\d+)\.(\d+)\.(\d+)"', lock
    )
    assert v and tuple(map(int, v.groups())) >= (3, 9, 0)


def test_every_xdist_call_allows_one_linux_restart_and_shows_the_crash_line():
    """With the default restarts (4 x workers), a test that overruns every
    time would run to the job cap; one restart caps it at two attempts. A
    second kill drops the rest of the shard, so ``-v`` (cancelling the
    ``-q`` in addopts) keeps xdist's "maximum crashed workers reached" line
    in the log."""
    text = (ROOT / ".github/workflows/tests.yml").read_text()
    live = "\n".join(
        line for line in text.splitlines() if not line.lstrip().startswith("#")
    )
    calls = [
        c
        for c in live.replace("\\\n", " ").splitlines()
        if "-m pytest" in c and " -n " in c
    ]
    assert calls, "no xdist call found"
    for call in calls:
        assert (
            "--max-worker-restart ${{ runner.os == 'macOS' && '0' || '1' }}"
            in call
        )
        assert " -v " in call
        assert "#" not in call, "a shell comment would drop the flags"


def test_retired_markers_are_gone():
    """`slow` and `full_only` became `integration` and `acceptance`.

    Unregistered marks are not rejected (no `--strict-markers`), so a stray
    `slow` would be selected by every tier's `-m "not integration"`
    expression and a stray `full_only` would run in the main tier.
    """
    pattern = re.compile(r"mark\.(slow|full_only)\b")
    stale = [
        str(path.relative_to(ROOT))
        for path in sorted((ROOT / "tests").glob("*.py"))
        if pattern.search(path.read_text())
    ]
    assert not stale, f"retired markers in {stale}"


def test_the_suite_selects_tests_by_the_matrix_flags_only():
    tests = (ROOT / ".github" / "workflows" / "tests.yml").read_text()
    suite = tests.split("- name: Test Suite")[1].split("- name:")[0]
    command = suite[suite.index(".venv/bin/python -m pytest") :]
    selectors = re.findall(r"^\s*(\$\{\{.*-m .*\}\}) \\$", command, re.M)
    assert selectors == [
        "${{ (matrix.fast_only || !matrix.integration && "
        "!matrix.orbit_integration) && '-m \"not integration\"' || '' }}",
        "${{ matrix.skip_acceptance && '-m \"not acceptance\"' || '' }}",
    ]
    # Nothing else picks or drops tests; the first -m is `python -m pytest`.
    # Not preceded by a word or a hyphen: the selectors are quoted.
    options = re.findall(
        r"(?<![\w-])(-[mk]|--ignore(?:-glob)?|--deselect|--co[\w-]*)", command
    )
    assert options == ["-m", "--ignore", "-m", "-m"]
    assert "--ignore=tests/lint " in command
