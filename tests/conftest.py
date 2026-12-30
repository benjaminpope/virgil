"""Evidence for virgil-validation.

Tests can declare what they validate, and against which root of trust, with

    @pytest.mark.validates("virgil.models.UniformDisk", roots=["mathematics"])

(same marker and roots as https://github.com/benjaminpope/virgil-validation,
docs/design.md). Each claim is attached to the test as a JUnit property
``validates``, so `pytest --junitxml=... -o junit_family=xunit1` carries it;
CI uploads that file from main and virgil-validation reads it as evidence.
Tests without the marker are unaffected.
"""

import builtins
import datetime
import fnmatch
import gc
import json
import os
import re
import tomllib
from pathlib import Path

import jax
import pytest

HERE = Path(__file__).parent

ROOTS = (
    "mathematics",
    "standards",
    "dlux",
    "pmoired",
    "candid",
    "fouriever",
    "statistics",
    "self-consistency",
)
KINDS = ("check", "control", "finding", "upstream", "reference", "guard")
TIERS = ("A", "B", "C")


def pytest_configure(config):
    if os.environ.get("VIRGIL_TEST_PROFILE"):
        # CI (tests.yml): per-test compile seconds and peak memory.
        from tests._compiles import TestProfiler

        config.pluginmanager.register(TestProfiler(), "virgil-test-profile")
    config.addinivalue_line(
        "markers",
        "validates(obj, *more, roots, kind='check', tier='A'): virgil objects "
        "this test validates and the roots of trust it checks them against "
        "(see virgil-validation's docs/design.md)",
    )
    # The tiers that run each mark are tabled in .github/scripts/ci_matrix.py.
    config.addinivalue_line(
        "markers",
        "integration: heaviest, compile-dominated tests; run nightly, weekly, "
        "with the full-ci label and on dispatch, not on pull requests or "
        "pushes to main",
    )
    config.addinivalue_line(
        "markers",
        "acceptance: studies and other integration tests over about a minute, "
        "run weekly, with the full-ci label and on dispatch. Implies "
        "`integration`",
    )


def pytest_addoption(parser):
    parser.addoption(
        "--shard",
        metavar="K/N",
        help="run only shard K of N (1-based): whole test files, packed by "
        "their timings in tests/test_durations.json",
    )


# Test files whose results cannot depend on JAX's float width: file formats,
# plotting, pipeline orchestration and the shims, and
# the orbit stack and sampler tests, which run inside their own enable_x64 or
# take dtype as an explicit argument. The
# float64 CI jobs (VIRGIL_SKIP_DTYPE_INDEPENDENT=1) skip them, since the
# float32 jobs already run them. Every other file, including each one that
# carries a `validates` marker (the evidence virgil-validation reads from the
# float64 run), stays in both. tests/lint/test_ci_lists.py checks the list.
DTYPE_INDEPENDENT = (
    "test_argument_order.py",
    "test_deprecate.py",
    "test_docs_synthetic_recovery.py",
    "test_epoch_coarse.py",
    "test_epochs.py",
    "test_night_flags.py",
    "test_oifits.py",
    "test_orbit_coordinates.py",
    "test_orbit_positions.py",
    "test_orbit_search.py",
    "test_pipeline_binary.py",
    "test_pipeline_checks.py",
    "test_pipeline_disk.py",
    "test_pipeline_image.py",
    "test_pipeline_io.py",
    "test_pipeline_orbit.py",
    "test_pipeline_orbit_cases.py",
    "test_pipeline_orbit_gap.py",
    "test_pipeline_orbit_resolved.py",
    "test_pipeline_robust_binary.py",
    "test_pipeline_robust_core.py",
    "test_pipeline_robust_disk.py",
    "test_pipeline_robust_star.py",
    "test_pipeline_star.py",
    "test_pipeline_start_at_bound.py",
    "test_plotting_detection.py",
    "test_stability.py",
    "test_svi.py",
    "test_tempering.py",
    "test_tempering_calibration.py",
)


# Test files whose every test runs under an autouse `jax.enable_x64(True)`
# fixture, so the float32 job of a pull request or a push would only repeat the
# float64 job (only arrays built at import differ). That job alone skips them
# (VIRGIL_SKIP_FORCED_X64); scheduled and full runs run them in both.
# tests/lint/test_ci_lists.py checks the list.
FORCES_FLOAT64 = (
    "test_dof_discrepancy.py",
    "test_gauss_newton.py",
    "test_group_outlier.py",
    "test_kkt_report.py",
    "test_lbfgsb.py",
    "test_marginal.py",
    "test_newton_cg.py",
    "test_radio_conditioning.py",
    "test_radio_gains.py",
    "test_radio_staged.py",
)


# The orbit census's script tests: CI sets VIRGIL_SKIP_CENSUS except when the
# census scripts or orbit code change, and in the weekly and full tiers
# (.github/scripts/ci_matrix.py). The two CENSUS_KEPT tests check the package,
# so this rule leaves them alone; the scale-equivariance one is `acceptance`.
CENSUS_FILES = ("test_orbit_census_compare.py", "test_orbit_population.py")
CENSUS_KEPT = (
    "test_rescaling_the_quoted_errors_is_a_reparameterization_of_the_scale",
    "test_the_cell_fit_is_equivariant_to_the_scale_of_the_quoted_errors",
)


def _known_issues():
    """Entries of tests/known_issues.toml that apply to this CI configuration.

    ``VIRGIL_CI_CONFIG`` (the matrix id, set by tests.yml) is matched against
    each entry's ``configs`` globs; unset, only ``"*"`` matches.
    """
    entries = tomllib.loads((HERE / "known_issues.toml").read_text())
    config = os.environ.get("VIRGIL_CI_CONFIG", "")
    today = datetime.date.today()
    return {
        e["test"]: e
        for e in entries.get("issue", [])
        # An expired entry stops protecting at once (lint fails too).
        if e["expires"] >= today
        and any(
            g == "*" or (config and fnmatch.fnmatchcase(config, g))
            for g in e["configs"]
        )
    }


_LOOSE_XFAILS = []


def pytest_itemcollected(item):
    """Note each item carrying an inline non-strict xfail (before any deselection).

    The registry's marks are added later, in ``pytest_collection_modifyitems``,
    so every one seen here is inline.
    """
    # `-m "not integration"` must deselect these too.
    if item.get_closest_marker("acceptance"):
        item.add_marker(pytest.mark.integration)
    default = item.config.getini("xfail_strict")
    if any(
        not m.kwargs.get("strict", default) for m in item.iter_markers("xfail")
    ):
        _LOOSE_XFAILS.append(item.nodeid)


def _reject_loose_xfails():
    """Fail the session on an inline non-strict xfail (AGENTS.md, rule 3)."""
    if _LOOSE_XFAILS:
        raise pytest.UsageError(
            "non-strict xfail outside tests/known_issues.toml on "
            + ", ".join(sorted(set(_LOOSE_XFAILS)))
            + ": register a known failure there (issue, Ben's sign-off, "
            "expiry); a deterministic pin must be xfail(strict=True)"
        )


def _apply_known_issues(items):
    """Mark each registered test as a non-strict xfail (known_issues.toml)."""
    known = _known_issues()
    for item in items:
        # pytest-xdist's loadgroup appends "@group" to the node id.
        entry = known.get(re.sub(r"@[^\]]*$", "", item.nodeid))
        if entry is None:
            continue
        kwargs = {"strict": False}
        if "raises" in entry:
            kwargs["raises"] = getattr(builtins, entry["raises"])
        item.add_marker(
            pytest.mark.xfail(
                reason=f"known issue #{entry['issue']}: {entry['reason']}",
                **kwargs,
            )
        )


# trylast: after -m has deselected, so --shard packs only what will run.
@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config, items):
    for variable, files in (
        ("VIRGIL_SKIP_DTYPE_INDEPENDENT", DTYPE_INDEPENDENT),
        ("VIRGIL_SKIP_FORCED_X64", FORCES_FLOAT64),
    ):
        if os.environ.get(variable) == "1":
            drop = [i for i in items if i.path.name in files]
            items[:] = [i for i in items if i not in drop]
            config.hook.pytest_deselected(items=drop)
    for item in items:
        for mark in item.iter_markers("validates"):
            roots = list(mark.kwargs.get("roots", ()))
            kind = mark.kwargs.get("kind", "check")
            bad = [
                r
                for r in roots
                if r not in ROOTS and not r.startswith("golden:")
            ]
            tier = mark.kwargs.get("tier", "A")
            if (
                not mark.args
                or not roots
                or bad
                or kind not in KINDS
                or tier not in TIERS
            ):
                raise pytest.UsageError(
                    f"{item.nodeid}: malformed validates marker"
                )
            claim = {
                "objects": list(mark.args),
                "roots": roots,
                "kind": kind,
                "tier": tier,
            }
            item.user_properties.append(("validates", json.dumps(claim)))
    _reject_loose_xfails()
    _apply_known_issues(items)
    _keep_shard(config, items)
    # After sharding, so that the flag does not move files between shards.
    if os.environ.get("VIRGIL_SKIP_CENSUS") == "1":
        drop = [
            i
            for i in items
            if i.path.name in CENSUS_FILES
            and i.originalname not in CENSUS_KEPT
        ]
        items[:] = [i for i in items if i not in drop]
        config.hook.pytest_deselected(items=drop)


@pytest.fixture(autouse=True, scope="module")
def _clear_jax_caches():
    """Drop JAX's in-memory compilation caches after each test module.

    JAX keeps every compiled executable alive for the life of the process,
    so a pytest-xdist worker's memory grows with every test it has run. On
    CI's 16 GB, 4-core runners four workers reached 4 GB each and the
    runner swapped itself to death (stalls reported as pytest timeouts in
    whatever JAX call was running, then a runner shutdown). Programs a later
    module needs again are recompiled, or read from the persistent cache CI
    keeps. Under xdist's default ``--dist load`` a worker can receive one
    module's tests in several batches, so this can run more than once per
    module on a worker; that only costs recompiles.
    """
    yield
    jax.clear_caches()
    gc.collect()


def _shard_files(files, n):
    """Pack test files into n shards by their recorded timings.

    Whole files, so a module-scoped fixture (and an xdist_group) runs in one
    job only. Longest first onto the least-loaded shard; a file with no
    recorded timing counts as the mean. Every shard collects the same files,
    so each computes the same packing.
    """
    # The full and weekly tiers run the `acceptance` tests too, which the
    # other tiers do not: they pack by their own timings, as do the gate and
    # main tiers, which run no `integration` test either.
    if os.environ.get("VIRGIL_FULL_DURATIONS") == "1":
        name = "test_durations_full.json"
    elif os.environ.get("VIRGIL_GATE_DURATIONS") == "1":
        name = "test_durations_gate.json"
    else:
        name = "test_durations.json"
    known = json.loads((HERE / name).read_text())
    mean = sum(known.values()) / len(known)
    loads = [0.0] * n
    shard = {}
    for path in sorted(files, key=lambda f: (-known.get(f, mean), f)):
        k = loads.index(min(loads))
        shard[path] = k
        loads[k] += known.get(path, mean)
    return shard


def _keep_shard(config, items):
    """Keep only this job's shard (``--shard K/N``)."""
    spec = config.getoption("--shard")
    if not spec:
        return
    k, n = (int(x) for x in spec.split("/"))
    if not 1 <= k <= n:
        raise pytest.UsageError(f"--shard {spec}: need 1 <= K <= N")
    shard = _shard_files({item.nodeid.split("::")[0] for item in items}, n)
    keep, drop = [], []
    for item in items:
        (keep if shard[item.nodeid.split("::")[0]] == k - 1 else drop).append(
            item
        )
    config.hook.pytest_deselected(items=drop)
    items[:] = keep


@pytest.fixture
def junk_files(tmp_path):
    """Files that are not valid OIFITS data: text, empty, and table-less FITS."""
    from astropy.io import fits

    (tmp_path / "text.fits").write_text("this is not a FITS file\n")
    (tmp_path / "empty.fits").write_bytes(b"")
    fits.PrimaryHDU().writeto(tmp_path / "no_tables.fits")
    return tmp_path


@pytest.fixture
def harmonix_x64():
    """Run a harmonix test in float64, then give the process its flag back.

    ``import harmonix`` sets ``jax_enable_x64`` globally (and leaving a
    ``jax.enable_x64`` block does not undo that), so without this every later
    test in the same worker runs in float64.
    """
    before = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    yield
    jax.config.update("jax_enable_x64", before)


# A module-level ``pytest.importorskip`` (h5py, nbclient, jaxoplanet) skips a
# whole file when the job's environment lacks the package. In CI that would
# pass the orbit and pipeline stacks vacuously, so fail the session instead.
_IMPORT_SKIPS = []


def pytest_collectreport(report):
    if report.skipped and os.environ.get("CI"):
        text = str(report.longrepr)
        if "could not import" in text:
            _IMPORT_SKIPS.append(f"{report.nodeid}: {text}")


def pytest_sessionfinish(session, exitstatus):
    if _IMPORT_SKIPS:
        print("\nCI: test modules skipped on a missing import:")
        print("\n".join(_IMPORT_SKIPS))
        session.exitstatus = 1


class FakeTqdm:
    """Stands in for ``tqdm.auto.tqdm``; ``events`` orders closes and warnings."""

    made, events = [], []

    def __init__(self, total=None, desc=None, leave=True, **_):
        self.total, self.desc, self.n = total, desc, 0
        self.postfixes, self.closed = [], False
        FakeTqdm.made.append(self)

    def update(self, k=1):
        self.n += k

    def set_postfix(self, postfix, refresh=True):
        self.postfixes.append(dict(postfix))

    def close(self):
        self.closed = True
        FakeTqdm.events.append("close")


@pytest.fixture
def fake_tqdm(monkeypatch):
    """A progress bar that is a ``FakeTqdm``, as in a terminal."""
    import virgil._progress

    FakeTqdm.made, FakeTqdm.events = [], []
    monkeypatch.setattr(virgil._progress, "tqdm", FakeTqdm)
    monkeypatch.setattr(virgil._progress.sys.stderr, "isatty", lambda: True)
    return FakeTqdm
