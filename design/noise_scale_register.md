# Noise scales: method register

Entries for `imaging.error_scale` and `detection.rescale_errors` (`virgil._noise_scale`), as
AGENTS.md asks of each method beyond published practice.

## 1. White scale beside marginalized nuisances

- **Claim.** One white scale `s_g` per group of data can be estimated while gains, closure-phase
  offsets, finite prior widths and nuisance modes keep their stated widths.
- **Derivation.** For a linearized model the data are Gaussian with covariance
  `Σ_g s_g² W_g + B Λ Bᵀ`. The nuisances are marginalized with `Λ` fixed, the flat parameters by
  restricted likelihood, and latents are set at their MAP. Stationarity in each `s_g` is Harville's
  equation, `χ²_g / s_g² = N_g − γ_g`, with `γ_g` the group's share of the fitted freedom.
- **References** (rows in `references/provenance.toml`). Harville (1977), Patterson & Thompson
  (1971), Luger et al. (2017), Rasmussen & Williams (2006).
- **Tests.** `tests/test_noise_scale.py`, `tests/test_evidence.py`.
- **virgil-validation check.** To do (N6 of the 0.4.3 noise design).
- **Status.** Established components, derived combination; marked experimental in the docs until
  N6 passes. It runs without an opt-in, for data that used to raise, as Ben approved with the
  0.4.3 noise design (2026-12-17).

## 2. Flat parameters counted on closing (u, v)

- **Claim.** A common shift of all sources changes neither V² nor closure phases, so it must not
  count as something fitted.
- **Derivation.** A shift `δ` multiplies `V(u_ij)` by `exp(−2πi u_ij·δ/λ)`. `|V|²` is unchanged,
  and the phase of a triple product changes by `−2πi (u_12 + u_23 − u_13)·δ/λ`, which is zero for
  baselines that close. Each instantaneous triple product is therefore invariant, and so is their
  average. Averaged or rounded (u, v) need not close, so a model evaluated on them appears to see
  the shift; that is an artefact of the coordinates and not information in the data, at any size of
  the miss. The rank of the flat columns is therefore taken from a Jacobian on the nearest (u, v)
  that close (least-norm correction, LSQR). Residuals and every other column use the stored
  coordinates.
- **References.** virgil's own step.
- **Tests.** `tests/test_flat_rank.py`.
- **virgil-validation check.** To do: the corrected count against an independent one.
- **Status.** Derived.
- **Gaps.** DISCO and kernel-phase operators have no triangles to close. On the simulated AMI
  record (`ami_grid_record` stored in float32, Jacobian in float64, 2026-12-24) the unseen shift of a 1.3 mas disk had relative
  singular values of 1.5e-4 to 3.7e-4 over grid pitches 0.2 to 1.2 m and 3.8 to 4.8 µm, under the
  warning limit of 1e-3. A 0.3 mas disk reached 4e-3 and is counted without a warning, as is a
  lone source with a free position. The limit is empirical, and no other operator has been tried.
  Stored in float64 the simulated operator is exactly blind (relative singular
  values of 1e-11 to 4e-10) and the shift is rightly not counted. Removing the
  shift from the operator would close this gap.
