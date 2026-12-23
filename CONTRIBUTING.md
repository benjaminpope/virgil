# Contributing Guide

virgil is an open-source package and welcomes contributions via pull requests.

---

## Getting Started

Firstly, you will need to fork the repository to your own GitHub account. This will allow you to make changes to the code and then submit a pull request to the main repository. To do this, click the fork button in the top right of the repository page. This will create a copy of the repository in your own account that you can make changes to and then request to merge with the main repository.

Next, you will need to clone the repository to your local machine. To do this, open a terminal and navigate to the directory you would like to clone the repository to. Then run the following command:

```bash
git clone --filter=blob:none https://github.com/your-username-here/virgil.git
cd virgil
uv python install 3.12
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev,notebooks]"
```

`--filter=blob:none` makes a partial clone: it downloads every commit, so `git log`,
`git blame` and pushing work as usual, but fetches old versions of files only when you
look at them. The history holds large data files that are no longer used, so this cuts
the download from about 280 MB to about 15 MB.

CI tests against the newest JAX, so if you reuse an existing `.venv`, upgrade it first
with `uv pip install --python .venv/bin/python --upgrade -e ".[dev,notebooks]"`. Upgrading
`jax` on its own can leave optax, equinox etc. too old for it.

The extras are `plots` (pandas and ChainConsumer, for the corner-plot helpers in
`virgil.plotting`), `legacy` (astroquery, for `virgil.legacy`), `orbits` (jaxoplanet,
for `virgil.orbits`, `epochs` and `aliases`), `integrations` (the `orbits` extra again,
for `HarmonixModel`), `pipeline` (h5py and the notebook tools, for `virgil.pipeline`),
`test`, `docs`, `notebooks` (everything the tutorials use) and `dev` (`test`, `docs`
and `orbits` plus the tools). harmonix itself is not an extra; to run its tests, install it
from PyPI as CI does:
`uv pip install --python .venv/bin/python "harmonix>=0.1.0"`.

Ruff is pinned to an exact version in `pyproject.toml` (`required-version`) so that local
runs and CI format identically; installing the `dev` extra gives you the right one. If you
have another ruff on your `PATH`, call the one in `.venv` explicitly.

Then you will need to install the pre-commit hooks. These run Ruff (lint and formatting) on the files you commit; they do not run the unit tests. To do this, run the following command:

```bash
pre-commit install
```

This will ensure that any changes you make will adhere to the code style and formatting guidelines of the rest of the package! Optionally, enable the pre-push hook as well, which refuses to push code that fails the Ruff checks:

```bash
git config core.hooksPath .githooks
```

You can also run linting and formatting manually at any time:

```bash
ruff check . --fix
ruff format src tests examples scripts
```

(Notebooks are linted but not reformatted, matching CI.)

For lower-noise local runs (especially when notebooks are involved), use:

```bash
bash scripts/lint_local.sh
```

This command writes full diagnostics to `.lint-logs/` and keeps terminal output compact.
Useful flags:

```bash
bash scripts/lint_local.sh --fix
bash scripts/lint_local.sh --changed
bash scripts/lint_local.sh --no-notebooks
```

---

## Making Changes

Next you can start to make any changes you desire!

**Unit Tests**

It is important that any changes you make are tested to ensure that they work as intended and do not break any existing functionality. If you are creating _new_ functionality you will need to create some new unit tests, otherwise you should be able to modify the existing tests.

Locally, run the lint checks plus the tests relevant to your change, for example:

```bash
.venv/bin/python -m pytest tests/test_file.py
```

Do not run the full suite locally: the JAX tests are heavy, and GitHub Actions runs the rest. Call the venv interpreter directly rather than `uv run`, which resyncs the venv to the lock.

Note that passing locally does not guarantee cross-platform compatibility. GitHub Actions
(`.github/workflows/tests.yml`, with the tiers tabulated in `.github/scripts/ci_matrix.py`)
runs the suite in tiers. Every pull request runs the tests not marked `integration` on Linux with
Python 3.12, in float32 (split across four jobs) and in float64 (three jobs, about 0.57 times the float32 suite because they skip the
files listed in `DTYPE_INDEPENDENT` in `tests/conftest.py`, whose results cannot depend on
the float width), with the versions in `uv.lock`; a pull request that edits `pyproject.toml`
also runs once with every dependency at the oldest version it allows. Pushes to main run
the same jobs as a pull request. A nightly run
(Monday to Saturday) runs those jobs with every `integration` test not marked `acceptance`, with a
limit of 300 s a test (120 s on pull requests and `main`). A weekly run (Sunday) runs everything:
the `acceptance` tests (studies and other tests over about a minute, on Python 3.12 in float32 only),
macOS with Python 3.12, Python 3.13 and the dependency floors. Pull requests labelled `full-ci` and
manual dispatches (the release gate) add macOS, Python 3.13 and the floors and run every
`integration` test on Python 3.12, `acceptance` included. A pull request that changes
`pyproject.toml` adds the floors alone, in three shards. The two census scripts' tests run on a pull
request that changes the script or the orbit code, and weekly. The lock-upgrade pull request runs
the main tier, so a break only on py3.13 or macOS shows in the next weekly run, and a red lock PR
opens no issue: watch it. A failing nightly opens one issue labelled `nightly-failure`, a failing
weekly run one labelled `weekly-failure`, and a failing push to main one labelled `red-main`; each
lists the failing tests, and the next green run closes it. Each pull request also
builds the wheel and sdist, checks them with `twine check --strict`, and imports the wheel in
a clean environment. Runner images are pinned, and each job that installs the package prints the
Python and JAX versions it got and fails if they are not the ones it asked for
(`.github/scripts/check_versions.py`).

**Slow tests are not run before merging.** Pull requests and `main` run no `integration` test, so
a change that breaks one shows up after it has merged, in the nightly run. Before you push a change
to `src/virgil/<module>.py` or to a test file, run that file's slow tests:

```bash
.venv/bin/python -m pytest tests/test_<module>.py -m "integration and not acceptance"
```

A module's tests can be spread over several files (`tests/test_<module>*.py`; a change under
`pipeline/`, or to the orbit code, reaches the `test_pipeline_*.py` or `test_orbit*.py` files).
The `full-ci` label runs every slow test on a pull request. Most `tests/test_pipeline_*.py` files
need the `pipeline` extra (`dev` includes it): without h5py they are skipped whole.

`pytest-timeout` ends any test that runs past the limit of its tier. Mark a test that compiles or
runs for a long time `integration`, and one over about a minute `acceptance` as well. The jobs pack
whole test files by the timings in `tests/test_durations.json` (a file with no timing counts as the
mean); refresh them occasionally with `scripts/update_test_durations.py`.

The lint workflow only checks: fix what it reports with
`bash scripts/lint_local.sh --fix` and push again.

**Test limits**

A limit is any number that decides whether a test passes: `rtol`, `atol`, `rel`, `abs`, or a bound in an `assert`. Every new or changed limit needs one of these reasons. Use the first that applies.

1. `rounding`: a bound worked out from the arithmetic, such as `n eps` for a sum of `n` positive terms, times the condition number where that matters.
2. `statistical`: a known standard error, with the chance `p` that correct code fails. Count every comparison in the test. Aim for `p` below 1e-4.
3. `science`: the accuracy a user needs, if rounding and random error are well below it.
4. `measured`: the spread over at least 100 runs of correct code, changing only what should not matter (row order, a 1e-12 shift of the start). The limit is at most twice the largest difference seen, and the test must still fail on the error it guards against.

Put the reason in a comment directly above the assertion:

```python
# Good: the kind, the sample and the result
# limit: measured: n=300 reorderings of the unknowns, largest difference 5; approved 2026-12-22
assert abs(k - k_ref) <= 6

# Bad: no sample, and the reason is the failure itself
# limit: measured: 3x the worst seen, so that Linux passes
assert err <= 3e-5
```

**When a test fails at its limit,** find the cause before changing anything. Never widen a limit to make a failure go away. First ask whether the code is wrong, then whether the test measures the wrong thing (for example, where an optimizer stalled instead of the optimum). A limit may be loosened only if its derivation was wrong or a measured spread shows it was too tight. The pull request gives the old and new limits, the cause, the new derivation or sample, and an error the test still catches. Ben Pope decides every loosening, and the comment records the date. A tighter limit needs only a reason and the usual review.

**Platforms and JAX versions.** Results must not depend on the JAX version or the platform beyond rounding and random error. One limit serves them all. If a new version breaks a test, find out why: never pin JAX back, and never skip the test or give it a looser limit there.

**Random tests** use a fixed seed, chosen before seeing the result. Never change a seed or retry to turn a failure into a pass. Add draws only if a diagnosis shows the sample was too small, and the larger sample passes with a clear margin for at least 8 seeds; the limits stay the same, and the pull request gives the numbers. A limit that uses the test's own error estimate must also cap that estimate, or a worse result passes more easily.

**Saved virgil output** shows that a refactor changed nothing, not that the answer is right. Start the docstring with `Refactor pin, not evidence of correctness:`, then give the full commit hash that made the numbers and the independent test of the same quantity, or `none`. Do not give it a `validates` marker.

**Keep it small**

Prefer deleting to adding, build only what a test system or user needs now, and keep docstrings short (a summary, parameters, returns and at most one example), putting derivations and design history in the docs or `design/` notes instead. A source cited in the code or docs needs an entry in `references/provenance.toml` (`scripts/sync_references_page.py` regenerates `docs/references.md`). The full rules, including the docstring style, are in [AGENTS.md](AGENTS.md).

**Code layout**

Separate the phases of a function with blank lines; write comments that say why, not what; build a result object with keyword arguments when it has more than four fields or any boolean field; and do not add `# fmt: skip` outside module-level constant tables (see "Code layout" in [AGENTS.md](AGENTS.md)).

**Documentation**

Any changes you make should also be appropriately documented! For small API changes this shouldn't require any changes, however if you are adding new functionality you will need to add some documentation. This can be done by modifying the appropriates files in the `docs` directory.

Tutorial pages are notebook-synced: for every notebook listed in `MAPPINGS` in `scripts/sync_tutorial_docs.py`, edit the notebook first, then regenerate the corresponding docs markdown with:

```bash
.venv/bin/python scripts/sync_tutorial_docs.py
```

Notebook style conventions for tutorials:

- Keep explanatory markdown between major code blocks (zodiax sandbox style).
- Keep imports in the top import cell; avoid repeated imports in later cells.
- Prefer shared plotting helpers from `src/virgil/plotting.py` over long notebook-local plotting scripts.
- When a plotting helper is missing, add/extend it in `src/virgil/plotting.py` first, then call it from the notebook.
- Keep notebook plotting cells short and declarative (prepare inputs, call helper, show figure).

Typical helper usage patterns:

- Grid and map visuals: `plot_grid_map(values, grid, kind=...)` (kinds `loglike`, `flux`, `sigma`, `snr`, `limit`) and `plot_contrast_curve`
- Data: `plot_oidata_overview`, `plot_model`
- Posterior diagnostics: `plot_chainconsumer_diagnostics`
- Correlation summaries: `plot_data_model_correlation`

The documentation is built with Zensical. To build it locally and make sure everything is working correctly, run:

```bash
.venv/bin/python -m zensical build --clean
```

To preview it on a local server, run:

```bash
.venv/bin/python -m zensical serve
```

---

## Contributing the Changes

After these steps have been completed, you can commit your changes and push them to your forked repository. These changes should have its formatting and linting checked by the pre-commit hooks. If there are any issues, you will need to fix them before you can commit your changes. Do not edit `CHANGELOG.md`: describe a user-visible change in a fragment file in `changelog.d/` (see its README), so parallel pull requests never conflict. Once you have pushed your changes to your forked repository, you can submit a pull request to the main repository. This will allow the maintainers to review your changes and merge them into the main repository!

---

## Releasing

Releases go to PyPI as `virgil-astro` (the import name is `virgil`) through `.github/workflows/publish.yml`, which uses PyPI trusted publishing. No tokens are involved.

**One-time setup** (maintainer):
1. On pypi.org, under *Your account → Publishing*, add a pending trusted publisher with these settings:
   - PyPI project name `virgil-astro`;
   - owner `benjaminpope`;
   - repository `virgil`;
   - workflow `publish.yml`;
   - environment `pypi`.
2. On GitHub, under *Settings → Environments*, create the environment `pypi`. Adding yourself as a required reviewer makes every upload wait for your approval.

**Each release.** Open an issue from the [release template](.github/ISSUE_TEMPLATE/release.md): it is the only list of what blocks the tag. This is how to do its steps.

1. **Versions** ([M3]). `version` in `pyproject.toml` and `CITATION.cff` agree, `date-released` in `CITATION.cff` is the date of the new CHANGELOG section, `uv lock` is run, and the release PR (head branch `release*`, the only kind that edits `CHANGELOG.md`) collects the fragments with `towncrier build --yes --version X.Y.Z`, which writes the dated `## X.Y.Z (YYYY-MM-DD)` section and deletes the fragments. Review the stability-tier list (`docs/stability.md` and the CHANGELOG's Stability section): promotion to stable is a decision for the maintainer.
2. **Carbon page** ([M8]; maintainer, locally: it reads private transcripts and `ssh nt`, so CI cannot). In the release PR, before merging it, with `ssh nt` working and claude-code-carbon-dashboard installed, run:
   ```bash
   python3 scripts/dev_carbon.py --release
   ```
   and commit the changed `docs/dev_carbon.md`, `docs/generated/dev_carbon*.json`, `docs/index.md` and README badge. `--release` refuses `--offline` or `--sources` and fails if any source cannot be fetched; it stamps `dev_carbon.json` with the `pyproject.toml` version. `publish.yml` refuses to publish unless the stamp matches the tag and was made at most 7 days before the tagged commit. If a source is down for good (an NT outage), put a line `carbon-gate: skip <reason>` in the release notes (or PR description); the gate then passes with a warning and the page keeps naming the version it was last refreshed for.
3. **The full tier** ([M9]). The tagged commit is the final release-branch head on which every gate ran; the release PR is merged afterwards. Dispatch the full tier on the release branch at that head and wait for it to pass (a push run lacks macOS, py3.13 and the floors, and a newer push may have cancelled it). Any later commit to the branch voids the result:
   ```bash
   gh workflow run tests.yml --ref <release branch>
   ```
   That run's `release-gate` job passes only if every job it needs (the matrix, lint, the docs build, the wheel and the x64 evidence) ran and succeeded, the matrix is the full tier and every leg ran tests; `publish.yml` refuses to build unless it passed on exactly the tagged commit, so a skipped job can never let a release through. A red `main` opens an issue labelled `red-main`; close it first.
   Check the last nightly and weekly runs with `gh run list --workflow tests.yml --event schedule --branch main --limit 8`. A red one is a finding to fix, or to record under the release notes' known issues; it is not waited out.
4. **Evidence gate** ([M5], [M11], [M12]; [virgil-validation](https://github.com/benjaminpope/virgil-validation), its method page "Release gate"). Tier A is `pytest -m "not slow"` there, with virgil installed from the release commit. Regenerate the evidence (`trust/evidence/*.jsonl`), pin it to that single commit, check it with `scripts/check_evidence_pin.py --release --expect <sha>` there, and push it (a branch will do).
5. **GPU and long runs** ([M6]; maintainer, on OzSTAR): the docs-examples run on a GPU passes (ozstar_scripts job `docs_examples_prof`). The Gl 229 Ba–Bb period-alias search was a release gate through 0.4.1 and was dropped as a release gate on 2026-10-23, so the Gl 229 result is now unverified at later releases: the alias-search regressions are guarded by the CI tests listed in the "Binary orbits: solved problems" table (linked from AGENTS.md), and a maintainer may still run the cold search (ozstar_scripts job `orbit_aliases`, `virgil.aliases.fit_orbit_aliases` with `--no-init`; the N = 34 band, P ≈ 12.134 d, should rank first) when the search code changes.
6. Check the build locally:
   ```bash
   uv build && uvx twine check --strict dist/*
   ```
7. On GitHub, draft a release with a new tag `v<version>` (e.g. `v0.2.0`) on that commit, write the notes, and publish it. `publish.yml` checks, and lists every failure of: the `release-gate` job of item 3, the lines below, that `changelog.d/` holds only its README, that `uv lock --upgrade` would not move jax, jaxlib, numpy, scipy or ml-dtypes, the carbon stamp of item 2 and the tag against the version. Then it builds and checks the distributions, and uploads them.

**Lines in the release notes.** Each starts its own line; commits are written in full (`git rev-parse`). The notes are read when the job runs, so after fixing a line, re-run the workflow.

```text
evidence-gate: <virgil-validation commit>
docs-examples: <OzSTAR job id> <virgil commit>
known-issue: <test node id> #<issue>
lock-stale: <reason>
carbon-gate: skip <reason>
```

- `evidence-gate` and `docs-examples`: exactly one of each. The virgil commit of the docs run, and the one the evidence names, is the tagged commit, or an ancestor that differs from it only in the carbon-stamp files (`docs/dev_carbon.md`, `docs/generated/dev_carbon*.json`, `docs/index.md`, `README.md`). Each evidence file needs a passed test, and one run must not be virgil's own CI; failed tests are printed, for the notes to name and explain ([M11]).
- `known-issue`: one line for each entry of `tests/known_issues.toml` at the tagged commit, and no others. An expired entry fails.
- `lock-stale` and `carbon-gate: skip`: only to accept a lock or a carbon page that is out of date, with the reason.
