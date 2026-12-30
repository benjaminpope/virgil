# Releasing

Read this when preparing a release. Ben Pope makes releases.

A tag is published only if the released commit passed:

- the full test suite, including the platforms and versions that pull requests
  skip;
- the validation evidence:
  [virgil-validation](https://github.com/benjaminpope/virgil-validation) run
  against that commit and recorded there;
- the documentation examples on a GPU.

Every entry of `tests/known_issues.toml` is named in the release notes. Agree
what blocks the release in one issue opened from the
[release template](../../.github/ISSUE_TEMPLATE/release.md); nothing else gates
it. The steps are under "Releasing" in
[CONTRIBUTING.md](../../CONTRIBUTING.md#releasing).

Agents never run `scripts/dev_carbon.py`, which reads private data.
