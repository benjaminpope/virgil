# Bispectrum likelihood

The design, its evidence and the alternatives that failed are in
[virgil-validation](https://github.com/benjaminpope/virgil-validation),
`design/bispectrum_likelihood.md` at
`badf1e77fedb6c880ba0a3a7634b6bded1f76560` (form "plane"). The code is
`src/virgil/bispectrum.py`; the user guide is "The bispectrum" in
`docs/spectro_observables.md`.

- Residual: `T3AMP exp(i T3PHI) − s B`, real and imaginary parts of all
  triangles of a frame and channel together.
- Covariance: built from a reference model when the data are prepared,
  constant during a fit, one Cholesky factor per frame and channel. The fit is
  least squares with a constant normalization.
- `s`: one amplitude scale per exposure, marginalized analytically under
  `N(1, 0.5²)`, which makes the covariance of the marginal depend on the model.
- The reference is a point source first, then the first fit (refit once).
- No signal-to-noise cut.

Not covered by the design's study: errors estimated from the same frames as
the data. They bias a fit weighted by them (0.4 to 0.7 quoted errors in a
4-telescope, 80 frame × channel simulation with 50 frames per error bar).
