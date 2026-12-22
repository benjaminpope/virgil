"""Choose the job matrix of tests.yml.

    EVENT=pull_request FULL_CI=true PR=123 python3 .github/scripts/ci_matrix.py

(``NIGHTLY=true`` makes any event the nightly tier: a hand-dispatched
nightly. ``WEEKLY=true`` on a schedule is the Sunday run. ``TIER=main``
makes a dispatch the main tier, which lock-upgrade.yml uses; an empty
``TIER`` leaves a dispatch full.)

prints ``matrix=<json>`` for ``$GITHUB_OUTPUT``. Tiers:

| tier    | trigger                   | jobs                                  |
|---------|---------------------------|---------------------------------------|
| gate    | pull request              | py3.12 float32 (4 shards) and float64 |
|         |                           | (3), no integration tests; a PR adds  |
|         |                           | the non-`acceptance` integration      |
|         |                           | tests of the test and source files it |
|         |                           | touches (orbit and pipeline modules:  |
|         |                           | theirs); pyproject.toml adds floors   |
| main    | push to main              | the gate's jobs, no integration tests |
|         | dispatch with `tier=main` | the same (the daily lock-upgrade PR)  |
| nightly | Monday to Saturday        | the gate's jobs, with the integration |
|         |                           | tests except `acceptance`             |
| weekly  | Sunday                    | full, `acceptance` tests in the       |
|         |                           | py3.12 float32 jobs only; py3.13 and  |
|         |                           | the floors run integration tests      |
| full    | `full-ci` label, dispatch | py3.12 float32 (9) and float64 (6)    |
|         |                           | with every test, macOS (fast), py3.13 |
|         |                           | and the floors (fast)                 |

The orbit census's script tests (tests/conftest.py) run in the weekly and full
tiers, and on a pull request that touches the census scripts or orbit code.
The float64 jobs skip the dtype-independent test files. Standard library and
the ``gh`` CLI only.
"""

import json
import os
import re
import subprocess

# The orbit modules, the pipeline core/disk/image modules and their tests: a
# pull request touching one runs the integration tests of these test files too
# (tests/conftest.py, VIRGIL_INTEGRATION_FILES).
ORBIT_PATHS = re.compile(
    r"^(src/virgil/(aliases|arcs|epochs|orbit[a-z_]*|likelihood|tempering|_marginal|_precision|pipeline/(_checks[a-z_]*|_core|disk|image|orbit))"
    r"|tests/test_(aliases|arcs|epochs|epoch_coarse|orbit[a-z_]*|tempering|tempering_calibration|pipeline_(disk|robust_disk|image|orbit[a-z_]*)))\.py$"
)
ORBIT_INTEGRATION_FILES = (
    "test_aliases.py test_epochs.py test_epoch_coarse.py test_orbit*.py test_tempering.py "
    "test_pipeline_disk.py test_pipeline_robust_disk.py test_pipeline_image.py test_pipeline_orbit*.py "
    "test_night_flags.py test_marginal*.py"
)
# What, with ORBIT_PATHS, turns the census tests on in a PR: the scripts and
# the orbit code they and `orbit_cells` import from outside those paths.
CENSUS_PATHS = (
    "scripts/orbit_population.py",
    "scripts/orbit_census_compare.py",
    "src/virgil/_orbit_coordinates.py",
    "src/virgil/mode_search.py",
    "src/virgil/night_summaries.py",
)
TEST_FILE_RE = re.compile(r"^tests/(test_[a-z0-9_]+\.py)$")
SRC_FILE_RE = re.compile(r"^src/virgil/(pipeline/)?([a-z0-9_]+)\.py$")
# Test files whose name does not follow their module's (`test_<module>*.py`).
SRC_TEST_GLOBS = {
    "fitting": ["test_fit*.py"],
    "inference": ["test_sampling.py", "test_evidence.py"],
    "night_summaries": ["test_night_*.py"],
    "_sampling": ["test_pipeline_*.py", "test_orbit_posterior_mass.py"],
}
# Shared helpers: a change reaches every test file that imports them.
SHARED_TEST_HELPERS = ("tests/_orbit_pipeline.py", "tests/_orbit_toy.py")

# Gate, main and nightly tiers (the same job ids, so they share JAX caches).
GATE_F32_SHARDS = 4
GATE_X64_SHARDS = 3
FULL_F32_SHARDS = 9
FULL_X64_SHARDS = 6
WEEKLY_PY313_SHARDS = 6
# The weekly floors run one xdist worker: with two, their workers' peaks
# (about 8 GB each) filled the 16 GB runner. One worker needs more shards.
WEEKLY_LOWEST_SHARDS = 11
# The fast-tier floors (a pull request that changes pyproject.toml, `full-ci`,
# a dispatch): 3 shards of about 40 estimated minutes each
# (tests/test_durations.json, 2 workers) instead of 2 of 61, which outran the
# 30-minute pull-request limit (virgil#840: shard 2/2 at the cap twice).
FLOOR_SHARDS = 3
MACOS_SHARDS = 4

# Seconds per test (pytest --timeout; a test's own `timeout` mark wins). Tests
# over about a minute are `acceptance`, so only the weekly and full tiers
# meet them.
TIMEOUTS = {
    "gate": 120,
    "main": 120,
    "nightly": 300,
    "weekly": 1800,
    "full": 1800,
}

# Runner images are pinned: a moving `-latest` label changes the platform
# under a release without a commit.
UBUNTU = "ubuntu-26.04"
MACOS = "macos-26"
# requires-python's floor (pyproject.toml), and the newest Python tested.
OLDEST_PYTHON = "3.12"
NEWEST_PYTHON = "3.13"

LINUX = {"os": UBUNTU, "python-version": OLDEST_PYTHON, "x64": "0"}


def changed_flags(files):
    """(pyproject changed, orbit module or test changed) for a file list."""
    return (
        "pyproject.toml" in files,
        any(ORBIT_PATHS.match(f) for f in files),
    )


def changed_test_files(files):
    """Sorted top-level ``test_*.py`` basenames touched by ``files``."""
    return sorted({m.group(1) for f in files if (m := TEST_FILE_RE.match(f))})


def changed_source_globs(files):
    """Test-file globs for the ``src/virgil`` modules touched by ``files``.

    A module ``<m>`` reaches ``test_<m>*.py`` (leading underscore dropped), a
    ``pipeline/`` module reaches ``test_pipeline_*.py``, and
    ``SRC_TEST_GLOBS`` names the files whose name differs from their
    module's; the shared orbit-pipeline test helpers reach
    ``test_pipeline_orbit*.py``. A glob matching nothing is harmless.
    """
    globs = []
    for f in files:
        if f in SHARED_TEST_HELPERS:
            globs.append("test_pipeline_orbit*.py")
        elif m := SRC_FILE_RE.match(f):
            pipeline, stem = m.groups()
            if pipeline:
                globs.append("test_pipeline_*.py")
            elif stem != "__init__":
                globs.append(f"test_{stem.lstrip('_')}*.py")
                globs += SRC_TEST_GLOBS.get(stem, [])
    return sorted(set(globs))


def tier_of(event, full_label=False, tier="", weekly=False):
    """``nightly``, ``weekly``, ``main``, ``full`` or ``gate``: the tier built."""
    if event == "schedule":
        return "weekly" if weekly else "nightly"
    if event == "push" or (event == "workflow_dispatch" and tier == "main"):
        return "main"
    if full_label or event == "workflow_dispatch":
        return "full"
    return "gate"


def choose(
    event,
    full_label=False,
    pyproject=False,
    orbit_integration=False,
    tier="",
    extra_integration=(),
    weekly=False,
    census=False,
):
    """The job matrix for a workflow event, as ``{"include": [...]}``."""
    name = tier_of(event, full_label, tier, weekly)
    weekly = name == "weekly"
    full = name in ("weekly", "full")
    integration = full or name == "nightly"
    orbit_files = " ".join(
        dict.fromkeys(
            (
                *(
                    ORBIT_INTEGRATION_FILES.split()
                    if orbit_integration
                    else ()
                ),
                *extra_integration,
            )
        )
        if name == "gate"
        else ()
    )

    n_shards = (
        {"0": FULL_F32_SHARDS, "1": FULL_X64_SHARDS}
        if full
        else {"0": GATE_F32_SHARDS, "1": GATE_X64_SHARDS}
    )

    include = []
    for x64 in ("0", "1"):
        # The nightly leaves `acceptance` to the Sunday run, which runs it
        # once, in float32.
        skip = name == "nightly" or (weekly and x64 == "1")
        include += [
            {
                **LINUX,
                "x64": x64,
                "shard": f"{k}/{n_shards[x64]}",
                "full_durations": full and not skip,
                "integration": integration,
                "orbit_integration": orbit_files,
                "skip_acceptance": skip,
            }
            for k in range(1, n_shards[x64] + 1)
        ]
    # py3.13 and the floors run the integration tests in the weekly run.
    py313_shards = WEEKLY_PY313_SHARDS if weekly else 2
    lowest_shards = WEEKLY_LOWEST_SHARDS if weekly else FLOOR_SHARDS
    if full:
        # A float32 platform check: macOS, oldest Python, fast tier. It does not
        # test x64 (the Linux jobs do).
        # Four shards of one worker each: unsharded, the 7 GB runner lost
        # workers when per-test memory spikes coincided, and two workers
        # still lost one; the unsharded run was minutes from the 45-minute
        # limit.
        include += [
            {
                "os": MACOS,
                "python-version": OLDEST_PYTHON,
                "x64": "0",
                "integration": weekly,
                # Unsharded, its 3 cores took over 3 hours for the whole
                # suite: the 90-minute limit fits the fast tier.
                "fast_only": True,
                "shard": f"{k}/{MACOS_SHARDS}",
                "workers": "1",
                # Packed by the fast-tier timings: it runs no integration tests.
                "full_durations": False,
            }
            for k in range(1, MACOS_SHARDS + 1)
        ]
        # Two shards: unsharded, py3.13 outgrew the 30-minute pull-request
        # limit (tests.yml), which stays as the hang detector. The floors
        # (below) are slower and take FLOOR_SHARDS.
        include += [
            {
                **LINUX,
                "python-version": NEWEST_PYTHON,
                "integration": weekly,
                "skip_acceptance": weekly,
                "shard": f"{k}/{py313_shards}",
                "full_durations": False,
            }
            for k in range(1, py313_shards + 1)
        ]
    if full or pyproject:
        # Every direct dependency at the oldest version pyproject.toml
        # allows.
        include += [
            {
                **LINUX,
                "lowest": True,
                "integration": weekly,
                "skip_acceptance": weekly,
                "shard": f"{k}/{lowest_shards}",
                "full_durations": False,
                **({"workers": "1"} if weekly else {}),
            }
            for k in range(1, lowest_shards + 1)
        ]

    for job in include:
        shard = job.get("shard", "").replace("/", "of")
        variant = "-lowest" if job.get("lowest") else ""
        job["id"] = (
            f"{job['os']}-py{job['python-version']}-x64{job['x64']}"
            f"{variant}{'-shard' + shard if shard else ''}"
        )
        job["timeout"] = TIMEOUTS[name]
        job["census"] = full or (name == "gate" and census)
    return {"include": include}


def main():
    event = os.environ["EVENT"]
    nightly = os.environ.get("NIGHTLY") == "true"
    weekly = os.environ.get("WEEKLY") == "true"
    pyproject = orbit_integration = census = False
    extra_integration = ()
    if event == "pull_request":
        files = subprocess.run(
            ["gh", "pr", "diff", os.environ["PR"], "--name-only"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.split()
        pyproject, orbit_integration = changed_flags(files)
        census = orbit_integration or any(f in CENSUS_PATHS for f in files)
        extra_integration = changed_test_files(files) + changed_source_globs(
            files
        )
    matrix = choose(
        "schedule" if nightly else event,
        os.environ.get("FULL_CI") == "true",
        pyproject,
        orbit_integration,
        os.environ.get("TIER", ""),
        extra_integration=extra_integration,
        weekly=weekly,
        census=census,
    )
    print("matrix=" + json.dumps(matrix))


if __name__ == "__main__":
    main()
