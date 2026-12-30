# Code

Read this before writing or reviewing library code. The rules in
[AGENTS.md](../../AGENTS.md) apply.

## Setup

```bash
uv python install 3.12
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"
pre-commit install
```

CI tests against the newest JAX, installed from `uv.lock`, which is upgraded
daily by its own pull request. A stale local JAX can hide failures: bring a
`.venv` up to date with
`uv pip install --python .venv/bin/python --upgrade -e ".[dev]"` (upgrading
`jax` alone can leave optax or equinox too old). Call the venv's interpreter
directly, since `uv run` resyncs the venv to the lock. Cloud agents get this
environment from `.github/workflows/copilot-setup-steps.yml`.

## Style

- Ruff is pinned: `[tool.ruff] required-version`, the `.pre-commit-config.yaml`
  revision and `RUFF_VERSION` in the workflows must match. Line length 79,
  double quotes.
- Separate the phases of a function (validate, build, compute, package) with
  blank lines. A comment says why, not what.
- Build a result object with keyword arguments when it has more than four
  fields or any boolean field.
- No new `# fmt: skip` outside module-level constant tables.
- Name array-axis letters once, in the function or class that owns the arrays.

## Trust the user

Add an argument check only if, without it, (a) a number comes out silently
wrong, (b) an argument is silently ignored or truncated, or (c) a dispatch on an
option silently falls through to a default. Otherwise document the assumption in
one docstring sentence. Keep traced code physical with `is_physical()` and the
prior support; eager checks go through `concrete()`. Test that bad input raises
only for the checks kept under (a)–(c). A pull request that deletes a guard says
what failure remains.

## Keep the code small

- Delete before you add: name what a feature supersedes and remove it in the
  same pull request, or open a removal issue.
- Build what a test system, validation case or user needs now. Keep exploratory
  engines in virgil-validation or a notebook.
- Reuse before writing a numerical helper: look in `_linear`, `_grid`,
  `_geometry`, `_utils`, `_gauss_newton`, `_flat`, `_precision`, `_sampling` and
  `pipeline/_common`.
- A pipeline subclasses `pipeline/_core`, reuses `_common` and stays near 500
  lines.
- Above 1,000 added lines in `src/`, say in the pull request what the size buys.
- Do not add a runtime dependency without asking.

## Docstrings

A one-line summary, at most about five lines of description, numpydoc
`Parameters`, `Returns` and `Raises`, and at most one short example. Aim for 40
lines or fewer. Give only the formula a user needs; put derivations in a docs
page and history in `design/`. No issue numbers or science targets. Private
helpers get one or two lines. A surprising choice gets a `# deliberate:` comment
at the line that makes it.

Arguments shared by many functions are documented once, in
[`docs/common_arguments.md`](../../docs/common_arguments.md); other shared
conventions in [`docs/conventions.md`](../../docs/conventions.md).

A docstring rewrite is checked by giving a fresh agent only the signature and
new docstring and asking it for a correct call; anything it has to guess goes
back in.

## Sources and new methods

Until 1.0 virgil implements published practice. Search the literature (ADS,
arXiv) before calling anything new. A docstring cites a source in one line:
`Source: Kammerer et al. (2020), [references](../references.md#kammerer2020).`
Add or extend the entry in `references/provenance.toml` in the same pull request
(`how = "ported"` when code was adapted). Each entry is cited, has a `used_in`
list of importable `virgil.<module>:<symbol>` names, or has
`role = "bibliography"`; `alt_years` needs an `alt_years_note`. The lint test
also checks citations in `docs/`, `notebooks/`, `scripts/`, `README.md` and
`CONTRIBUTING.md`. Then run
`scripts/sync_references_page.py`. Never invent an identifier: leave the entry
`verified = false` until it has been checked.

A method that goes beyond published practice also gets an entry in a register
(for radio imaging,
[radio_imaging_innovations.md](../radio_imaging_innovations.md)): the claim and
a short derivation, references, the unit tests and virgil-validation check, and
a status (*established*, *derived* or *novel / experimental*). Novel or
experimental methods are opt-in, never defaults, until validated.

## Public features

A new public feature starts **provisional**: list it in the module's
`__provisional__` tuple, put `virgil._stability.ADMONITION` in its docstring,
and add it to [`docs/stability.md`](../../docs/stability.md) and the changelog's
Stability section. Ben Pope decides promotion to stable.

## Boundaries

- Calibration and error models specific to GRAVITY, PIONIER or MATISSE live in
  [virgil-vlti](https://github.com/benjaminpope/virgil-vlti). virgil keeps the
  generic machinery and never imports it.
- Bessel functions come from
  [jaxbessel](https://github.com/benjaminpope/jaxbessel); fix them there.
- New model code goes in `virgil.models`. Module imports flow one way:
  see [package layout](../package_layout.md), and update its row when a module's
  contents change.
