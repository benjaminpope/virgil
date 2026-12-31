# Migration: drpangloss → virgil

**VIRGIL**: Versatile Interferometric Reconstruction and Gradient-based Inference Library.

| | Old | New |
|---|---|---|
| GitHub repo | `benjaminpope/drpangloss` | `benjaminpope/virgil` |
| Import package | `import drpangloss` | `import virgil` |
| Source directory | `src/drpangloss/` | `src/virgil/` |
| PyPI distribution | `drpangloss` | `virgil-astro` (`virgil` is taken on PyPI) |
| Install | `pip install drpangloss` | `pip install virgil-astro` |
| Extras | `drpangloss[nufft]` | none: the NUFFT backend was removed (issue #75) |
| Docs site | `benjaminpope.github.io/drpangloss` | `benjaminpope.github.io/virgil` |

The rename landed on 3 October 2026 (PR #126; tags `virgil-rename-base` and
`virgil-rename`), so all work uses `virgil`. The migration steps and the script
they ran have since been removed; `git show virgil-rename:MIGRATION_VIRGIL.md`
shows them as they were.

- Code: `import virgil`, `from virgil.models import ...`.
- Packaging: the distribution is `virgil-astro` (`pip install virgil-astro`,
  `importlib.metadata.version("virgil-astro")`). Never write `pip install virgil`:
  that installs an unrelated package.
- Never create a repository, branch or tag named `drpangloss`.
