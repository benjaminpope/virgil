"""The CI matrix chooser (.github/scripts/ci_matrix.py) and the test lists.

Pure stdlib: nothing here compiles JAX.
"""

import importlib.util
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


def _shards(prefix, n):
    return {f"{prefix}-shard{k}of{n}" for k in range(1, n + 1)}


LINUX_312 = "ubuntu-26.04-py3.12-x64"
FLOORS = _shards(f"{LINUX_312}0-lowest", ci.FLOOR_SHARDS)
MACOS = _shards("macos-26-py3.12-x640", ci.MACOS_SHARDS)
PY313 = _shards("ubuntu-26.04-py3.13-x640", 2)
GATE = _shards(f"{LINUX_312}0", 4) | _shards(f"{LINUX_312}1", 3)
# The full and weekly tiers run the `acceptance` tests too, in more shards.
FULL_GATE = _shards(f"{LINUX_312}0", ci.FULL_F32_SHARDS) | _shards(
    f"{LINUX_312}1", ci.FULL_X64_SHARDS
)
WEEKLY_EXTRA = _shards(
    "ubuntu-26.04-py3.13-x640", ci.WEEKLY_PY313_SHARDS
) | _shards(f"{LINUX_312}0-lowest", ci.WEEKLY_LOWEST_SHARDS)


def _is_macos(job):
    return job["os"] == "macos-26"


def test_pull_request_runs_only_the_gate():
    jobs = _jobs("pull_request")
    assert _ids(jobs) == GATE
    assert not any(j["integration"] for j in jobs)


def test_pyproject_pull_request_adds_the_floors_only():
    jobs = _jobs("pull_request", pyproject=True)
    assert _ids(jobs) == GATE | FLOORS
    assert not any(j["integration"] for j in jobs)


def test_main_push_and_the_lock_upgrade_run_the_fast_tests_only():
    jobs = _jobs("push")
    assert _ids(jobs) == GATE
    assert not any(j["integration"] for j in jobs)
    assert jobs == _jobs("workflow_dispatch", tier="main")
    # An empty or unknown tier stays full.
    for tier in ("", "full"):
        assert _ids(_jobs("workflow_dispatch", tier=tier)) == _ids(
            _jobs("workflow_dispatch")
        )
    # The tier input does not change other events.
    assert _ids(_jobs("pull_request", tier="main")) == GATE


def test_nightly_is_the_gate_with_the_ordinary_integration_tests():
    jobs = _jobs("schedule")
    assert _ids(jobs) == GATE
    assert all(j["integration"] and j["skip_acceptance"] for j in jobs)
    assert not any(j["census"] for j in jobs)
    assert all(j["timeout"] == 300 for j in jobs)
    for event in ("pull_request", "push"):
        assert all(j["timeout"] == 120 for j in _jobs(event))


def test_weekly_is_the_full_set_with_acceptance_tests_once():
    jobs = _jobs("schedule", weekly=True)
    assert _ids(jobs) == FULL_GATE | WEEKLY_EXTRA | MACOS
    assert all(j["integration"] for j in jobs if not _is_macos(j))
    assert all(j["census"] for j in jobs)
    with_acceptance = {
        j["id"]
        for j in jobs
        if not j.get("skip_acceptance") and not j.get("fast_only")
    }
    assert with_acceptance == _shards(f"{LINUX_312}0", ci.FULL_F32_SHARDS)
    floors = [j for j in jobs if j.get("lowest")]
    assert all(j["workers"] == "1" for j in floors)


def test_full_ci_label_and_dispatch_run_everything():
    jobs = _jobs("pull_request", full_label=True)
    assert _ids(jobs) == FULL_GATE | PY313 | FLOORS | MACOS
    assert _ids(_jobs("workflow_dispatch")) == _ids(jobs)
    assert all(j["integration"] for j in jobs if j["id"] in FULL_GATE)
    assert not any(j.get("skip_acceptance") for j in jobs)
    assert all(j["census"] for j in jobs)
    # The extra jobs run integration tests weekly only.
    assert not any(j["integration"] for j in jobs if j["id"] not in FULL_GATE)


def test_macos_job_is_float32_and_fast_only():
    macs = [j for j in _jobs("workflow_dispatch") if _is_macos(j)]
    assert len(macs) == ci.MACOS_SHARDS
    # One worker per shard: two workers still lost one to a memory kill.
    assert all(
        j["x64"] == "0" and j["fast_only"] and j["workers"] == "1"
        for j in macs
    )


@pytest.mark.parametrize(
    "event", ["pull_request", "push", "schedule", "workflow_dispatch"]
)
def test_ids_are_unique(event):
    jobs = _jobs(event, full_label=True, weekly=True)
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
    ):
        assert ci.changed_flags([path]) == (False, True), path
    # Subpackages, and other pipelines, do not count.
    for path in (
        "src/virgil/pipeline/orbits.py",
        "src/virgil/pipeline/disk.py",
        "tests/test_pipeline_binary.py",
    ):
        assert ci.changed_flags([path]) == (False, False), path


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
    assert "macos-26" not in out
    monkeypatch.setenv("EVENT", "schedule")
    monkeypatch.setenv("NIGHTLY", "true")
    monkeypatch.setenv("WEEKLY", "true")
    ci.main()
    assert "macos-26" in capsys.readouterr().out
    monkeypatch.setenv("EVENT", "workflow_dispatch")
    monkeypatch.setenv("WEEKLY", "false")
    monkeypatch.setenv("NIGHTLY", "false")
    monkeypatch.setenv("TIER", "main")
    ci.main()
    assert "macos-26" not in capsys.readouterr().out
    monkeypatch.setenv("TIER", "")
    monkeypatch.setenv("EVENT", "pull_request")
    monkeypatch.setenv("PR", "123")
    monkeypatch.setattr(
        ci.subprocess,
        "run",
        lambda *a, **kw: type(
            "R",
            (),
            {"stdout": "pyproject.toml\nsrc/virgil/orbits.py\n"},
        )(),
    )
    ci.main()
    pr_out = capsys.readouterr().out
    assert '"lowest": true' in pr_out
    assert '"census": true' in pr_out


def _script(name):
    spec = importlib.util.spec_from_file_location(
        name, ROOT / ".github" / "scripts" / f"{name}.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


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


def test_census_tests_follow_the_census_flag_on_a_pull_request():
    assert not any(j["census"] for j in _jobs("pull_request"))
    assert all(j["census"] for j in _jobs("pull_request", census=True))
    assert not any(j["census"] for j in _jobs("push", census=True))


def test_the_census_paths_exist():
    # a renamed file would silently stop turning the census tests on
    assert all((ROOT / p).is_file() for p in ci.CENSUS_PATHS)


def test_python_range_matches_the_package_metadata():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    assert project["requires-python"] == f">={ci.OLDEST_PYTHON}"
    versions = [
        c.rsplit(" ", 1)[1]
        for c in project["classifiers"]
        if re.fullmatch(r"Programming Language :: Python :: 3\.\d+", c)
    ]
    assert versions == [ci.OLDEST_PYTHON, ci.NEWEST_PYTHON]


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
