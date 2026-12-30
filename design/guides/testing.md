# Testing and pull requests

Read this before writing tests or notebooks, or opening a pull request. The
integrity rules in [AGENTS.md](../../AGENTS.md) apply.

## Commands

| Task | Command |
| --- | --- |
| Tests of one file | `.venv/bin/python -m pytest tests/test_models_core.py` |
| One test | `.venv/bin/python -m pytest tests/test_models_core.py::test_name` |
| Slow tests of a file | add `-m "integration and not acceptance"` |
| Lint and fix | `bash scripts/lint_local.sh --fix` (`--changed` for changed files) |
| Build docs | `.venv/bin/python -m zensical build --clean` |
| Sync tutorial pages | `.venv/bin/python scripts/sync_tutorial_docs.py` |
| Regenerate references | `.venv/bin/python scripts/sync_references_page.py` |

Do not run the whole suite on a laptop: JAX tests are heavy, and CI runs the
rest. Pull requests run no `integration` test, so run those of the files you
touched.

## Before committing

Lint, run the relevant tests, and, if you changed docstrings or `docs/`, build
the docs. CI checks lint and formatting but does not fix them.

## Writing tests

- Test against analytical solutions, quadrature, finite differences or
  [virgil-validation](https://github.com/benjaminpope/virgil-validation). Do not
  compute the expected value with the implementation's own formula or private
  helpers.
- Test data must be physical: no negated closure phases with V² kept, no
  collapsed timestamps.
- Test maths and physics. Do not assert what a parameter transform guarantees.
- Every limit needs a stated reason: see "Test limits" in
  [CONTRIBUTING.md](../../CONTRIBUTING.md#making-changes).
- A known failure goes in `tests/known_issues.toml` and nowhere else
  (integrity rule 3).
- Shared fixtures go in `tests/conftest.py`, helpers in `tests/_shared.py` and
  data in `tests/_test_data.py`. Parametrize near-identical tests.

## Independent validation

virgil's tests were largely written by agents and mostly compare virgil with
itself. virgil-validation simulates data with its own code and must not import
or copy virgil. When you change a model's conventions, its Fourier transform or
the OIFITS reader, run it against your branch. For a missing check, open an
issue there naming the function, the independent result and the precision.

## Notebooks and docs

The notebooks in `MAPPINGS` in `scripts/sync_tutorial_docs.py` generate the
matching `docs/*.md` pages. Edit the notebook, execute it with the repository's
kernel, then sync:

```bash
.venv/bin/jupyter-nbconvert --to notebook --execute --inplace NOTEBOOK.ipynb \
  --ExecutePreprocessor.kernel_name=virgil
```

A missing kernel is made with
`.venv/bin/python -m ipykernel install --sys-prefix --name virgil --display-name "virgil (.venv)"`.

**Outputs computed on a cluster.** While a pull request waits for them, give it
the `awaiting-ozstar` label and a line `Awaiting OzSTAR: <job ids>`. When you
commit them, remove the label and stamp each executed notebook, after any other
edit:
`python3 scripts/check_notebook_outputs.py --stamp NOTEBOOK`. The stamp is a
hash of the code cells, so changed code without a new run is reported.

## Do not edit

`site/`, `docs/generated/`, `data/*.npy`, `docs/references.md` (edit
`references/provenance.toml`), `docs/index.md` (edit `README.md`), the synced
tutorial pages, `docs/dev_carbon.md` and its README badge (only Ben Pope runs
`scripts/dev_carbon.py`), and the git-ignored `notebooks/archive/`, which is not
to be read either.

## Pull requests

- Small and focused, with one independent review. The reviewer checks: does
  this make a test or gate pass by special-casing, tuning or loosening?
- A user-visible change adds `changelog.d/<PR>.<type>.md`; only a release edits
  `CHANGELOG.md`.
- Do not commit unrelated notebook output.
- Before the first push of an old branch, merge (never rebase) `origin/main`.
  The pre-push hook runs the branch's own lint script, so a failure of the
  environment is fixed by merging, not by `--no-verify`.
