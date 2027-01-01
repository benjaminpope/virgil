# `virgil.orbit_cells`

!!! warning "Experimental"
    `OrbitPipeline` does not use this module. Read the [limits](#limits) first.

The period domain, the cells, the mode search and the position-level evidence
of the alias-resolved orbit fit: every cell of the period prior is searched
for the modes of the night-summary likelihood (minimal sets of nights, variable
projection, C-steps), and its evidence is a defensive importance-sampling
estimate from those modes and the images of the target's symmetries; the
posterior draws are an HMC resample-move.

## Limits

- Positions only: each night must give a clean position. It does not fit visibilities.
- It can decline to answer. If `failed` is set the probabilities are NaN, which means *no answer*, not "no orbit". Another random key may succeed; do not choose keys by their result.
- `p_pos` is reliable for cells that matter. The evidence of a cell with negligible probability is not, and can change with the scale of the quoted errors.
- Discarding a cell assumes the search found that cell's highest peak.
- For a pair of nearly equal fluxes the brighter/fainter label may be undetermined, and true peaks at a flux ratio of 1 can be lost.
- With calibration gains or closure-phase offsets the error scale is fixed at 1.
- Use float64, above all for two close frames.
- The priors are declared, not fitted: semimajor axis 1 to 30 mas, eccentricity up to 0.9, extra position scatter 0.001 to 3 mas. Change them if your target lies outside.
- The Laplace evidence of a mode is not an absolute evidence.

::: virgil.orbit_cells
    options:
      members:
        - period_domain
        - choose_anchors
        - make_cells
        - outlier_prior
        - outlier_log_density
        - search_plan
        - search_cell
        - position_leg
        - decode_particles
        - jitter_draws
        - jitter_quantile
        - fit_chi2
        - reference_jitter
        - position_cells
        - PeriodDomain
        - Cell
        - OutlierPrior
        - CellFit
        - CellsResult
