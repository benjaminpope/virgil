"""Choose the job matrix of tests.yml.

    EVENT=pull_request FULL_CI=true PR=123 python3 .github/scripts/ci_matrix.py

(``NIGHTLY=true`` makes any event the nightly tier: a hand-dispatched
nightly. ``TIER=main`` makes a dispatch the main tier, which
lock-upgrade.yml uses; an empty ``TIER`` leaves a dispatch full.)

prints ``matrix=<json>`` for ``$GITHUB_OUTPUT``. Tiers:

| tier    | trigger                   | jobs                                           |
|---------|---------------------------|------------------------------------------------|
| gate    | pull request              | py3.12 float32 (4 shards) and float64 (3),     |
|         |                           | no integration tests; a PR touching            |
|         |                           | tests/test_*.py adds that file's               |
|         |                           | non-`acceptance` integration tests; touching a |
|         |                           | src/virgil module adds those of its            |
|         |                           | test_<module>*.py files; touching the          |
|         |                           | orbit modules or pipeline core/disk            |
|         |                           | adds their integration tests; changing         |
|         |                           | pyproject.toml adds the floors                 |
| main    | push to main              | the gate, with the integration tests except    |
|         |                           | the `acceptance` ones                          |
|         | dispatch with `tier=main` | the same (the daily lock-upgrade PR)           |
| full    | `full-ci` label, dispatch | main + the `acceptance` tests in 9             |
|         |                           | float32 and 6 float64 shards, macOS            |
|         |                           | py3.12 (fast tier, 4 shards of 1               |
|         |                           | worker), py3.13 (2 shards) and the             |
|         |                           | floors on py3.12 (3), both fast tier           |
| nightly | daily schedule            | full, all with integration tests except macOS  |
|         |                           | (fast tier); py3.13 in 6 shards and the floors |
|         |                           | in 11 shards of 1 worker (36 jobs in all)      |

The per-test time budget (``VIRGIL_TEST_BUDGET``, tests/conftest.py) is on in
the gate tier only (including a gate PR's few changed-file integration tests); the
tiers that run the whole integration set alongside have it off.

The float64 gate jobs skip the dtype-independent test files, so they add
about 0.57x the float32 suite, not 2x. The lock-upgrade PR tests the newest
dependencies before they merge, so the nightly has no separate canary.

The full tiers pack their shards by ``tests/test_durations_full.json`` (with
the ``acceptance`` tests), the others by ``tests/test_durations.json``. The
shard counts differ between the gate and the full tiers, so a shard's job name
(``1/3``, ``1/6``) does too; the gate's names are the same on every pull
request. Standard library and the ``gh`` CLI only.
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

# Gate and main tiers (the same job ids, so a pull request restores the JAX
# caches main saved). Three float32 shards took main to 40 of its 45 minutes.
GATE_F32_SHARDS = 4
GATE_X64_SHARDS = 3
FULL_F32_SHARDS = 9
FULL_X64_SHARDS = 6
NIGHTLY_PY313_SHARDS = 6
# The nightly floors run one xdist worker: with two, their workers' peaks
# (about 8 GB each) filled the 16 GB runner. One worker needs more shards.
NIGHTLY_LOWEST_SHARDS = 11
# The fast-tier floors (a pull request that changes pyproject.toml, `full-ci`,
# a dispatch): 3 shards of about 40 estimated minutes each
# (tests/test_durations.json, 2 workers) instead of 2 of 61, which outran the
# 30-minute pull-request limit (virgil#840: shard 2/2 at the cap twice).
FLOOR_SHARDS = 3
MACOS_SHARDS = 4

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


def tier_of(event, full_label=False, tier=""):
    """``nightly``, ``main``, ``full`` or ``gate``: the tier ``choose`` builds."""
    if event == "schedule":
        return "nightly"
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
):
    """The job matrix for a workflow event, as ``{"include": [...]}``."""
    name = tier_of(event, full_label, tier)
    nightly = name == "nightly"
    main_tier = name == "main"
    full = name in ("nightly", "full")
    integration = full or main_tier
    integration_files = (
        list(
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
        )
        if not integration
        else []
    )
    orbit_files = " ".join(integration_files)

    # The full tiers also run the `acceptance` tests, which roughly triple the
    # float32 suite (tests/test_durations_full.json: about 220 estimated
    # minutes on one runner before sharding): more shards keep each job near
    # half of the nightly's 90-minute cap. The largest file,
    # test_orbit_population.py, is about 25 minutes.
    n_shards = (
        {"0": FULL_F32_SHARDS, "1": FULL_X64_SHARDS}
        if full
        else {"0": GATE_F32_SHARDS, "1": GATE_X64_SHARDS}
    )

    # Whole files per shard, packed by tests/test_durations.json (the full
    # tiers: test_durations_full.json). The
    # per-test budget (tests/conftest.py) is enforced on the gate's Linux
    # py3.12 jobs only, whose timings it was set from: in the tiers that run
    # the whole integration set alongside (main, full, nightly) a test takes 1.6-1.9x
    # longer, so the budget is off there. A gate PR that touches a test or
    # source file also runs that file's integration tests, with the budget on
    # (an integration-marked test is exempt from it; only the fast ones are timed). x64 exercises the float64 paths
    # on the numerical test files only.
    include = [
        {
            **LINUX,
            "x64": x64,
            "shard": f"{k}/{n_shards[x64]}",
            "full_durations": full,
            "integration": integration,
            "orbit_integration": orbit_files,
            "budget": not integration,
            # A cold float32 main run with every integration test outran the
            # 45-minute limit; the `acceptance` ones wait for the full tiers.
            "skip_acceptance": integration and not full,
        }
        for x64 in ("0", "1")
        for k in range(1, n_shards[x64] + 1)
    ]
    # py3.13 and the floors run the integration and `acceptance` tests in the nightly.
    py313_shards = NIGHTLY_PY313_SHARDS if nightly else 2
    lowest_shards = NIGHTLY_LOWEST_SHARDS if nightly else FLOOR_SHARDS
    if full:
        # A float32 platform check: macOS, oldest Python, fast tier. It does not
        # test x64 (the Linux gate jobs do).
        # Four shards of one worker each: unsharded, the 7 GB runner lost
        # workers when per-test memory spikes coincided, and two workers
        # still lost one; the unsharded run was minutes from the 45-minute
        # limit.
        include += [
            {
                "os": MACOS,
                "python-version": OLDEST_PYTHON,
                "x64": "0",
                "integration": nightly,
                # Unsharded, its 3 cores took over 3 hours for the whole
                # suite: the nightly's 90-minute limit fits the fast tier.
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
                "integration": nightly,
                "shard": f"{k}/{py313_shards}",
                "full_durations": nightly,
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
                "integration": nightly,
                "shard": f"{k}/{lowest_shards}",
                "full_durations": nightly,
                **({"workers": "1"} if nightly else {}),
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
    return {"include": include}


def main():
    event = os.environ["EVENT"]
    nightly = os.environ.get("NIGHTLY") == "true"
    pyproject = orbit_integration = False
    extra_integration = ()
    if event == "pull_request":
        files = subprocess.run(
            ["gh", "pr", "diff", os.environ["PR"], "--name-only"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.split()
        pyproject, orbit_integration = changed_flags(files)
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
    )
    print("matrix=" + json.dumps(matrix))


if __name__ == "__main__":
    main()
