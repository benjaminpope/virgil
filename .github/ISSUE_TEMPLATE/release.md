---
name: Release
about: The list of what blocks a release tag
title: "Release vX.Y.Z"
---

**Release vX.Y.Z.** This issue is the only list of what blocks the tag. (CI) marks items `publish.yml` refuses to pass if false.

Scope (pasted from the release plan; 0.4.3 shown):
- [ ] [S1] Main green, and the last nightly before the cut green or every failure a `known_issues.toml` entry.
- [ ] [S2] CI and release gates rebuilt: C1–C5, C8 (written rules) and C9b merged. C6, C7, C9a, C10 and C11 moved to 0.4.4 (Ben, 2026-12-22).
- [ ] [S3] Python 3.11 dropped: `requires-python >= 3.12`.
- [ ] [S4] Radio CLEAN seeding fixed (R1).
- [ ] [S5] Held 0.4.2 PRs each merged or closed with a reason (Z4, Z5).
- [ ] [S6] D-O, D-N, D-I approved.
- [ ] [S7] Noise model merged (N1–N6; N6 recorded).
- [ ] [S8] Imaging convergence merged (CS-E1, CS-E2, I3–I6); held-out imaging test H1–H4 passed, or the certified stopping rule returned to opt-in.
- [ ] [S9] `pipeline/` under 9,000 code lines at the cut.
- [ ] [S10] LatentField merged (#808 via LF-1).

Mechanics (every release):
- [ ] [M1] `release-X.Y.Z` cut from main on a stated date; after it, only regressions since the last release, wrong results, crashes and security fixes.
- [ ] [M2] An independent Opus release review at the cut; each finding fixed on the branch or given a next-release issue. A Carbon audit is optional.
- [ ] [M3] Versions agree in `pyproject.toml`, `CITATION.cff` and `CHANGELOG.md`; no fragments left. (CI)
- [ ] [M4] Every `known_issues.toml` entry has a `known-issue:` line in the notes. (CI)
- [ ] [M5] virgil-validation evidence pinned to the final head; `evidence-gate:` line. (CI)
- [ ] [M11] virgil-validation tier A passes at the release commit; any failure is named and explained in the release notes.
- [ ] [M12] No finding ruled a virgil bug is open in virgil-validation's ledger without Ben's recorded decision (fixed, or accepted with a reason in the release notes).
- [ ] [M6] OzSTAR docs cold run passed on the final head; `docs-examples:` line. (CI checks the SHA)
- [ ] [M7] Lock current for jax, jaxlib, numpy, scipy, ml-dtypes, or a `lock-stale:` line. (CI)
- [ ] [M8] Carbon page refreshed for this version, at most 7 days before the tagged commit, or a `carbon-gate: skip` line. (CI)
- [ ] [M9] `release-gate` green on that head. (CI)
- [ ] [M10] Tag that head, publish, check PyPI, merge the branch forward into main.

The lint jobs that run only on pull requests (helper gate, carbon stamp, changelog) are outside the `release-gate` job.

Signed: Ben, <date>. These items, and nothing written elsewhere, gate the tag.
