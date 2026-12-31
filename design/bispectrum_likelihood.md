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
- Errors: `T3AMPERR²` and `(|T3AMP| T3PHIERR)²`, each divided by the size of
  additive noise at the reference and fitted by one factor per exposure,
  channel and triangle of telescopes (proportional fitting, so flagged
  triangles do not bias it). They are smoothed once, when the data are
  prepared.
- `s`: one amplitude scale per exposure, marginalized analytically under
  `N(1, 0.5²)`, without the marginal's determinant at unit error scale (which
  favours faint models), so the log-likelihood lacks a term per exposure that
  is nearly the same for all models. Channels are matched between exposures
  whose wavelength grids differ a little (`_channels`).
- The reference is a point source first, then the first fit (refit once).
- No signal-to-noise cut.

The smoothing and the dropped determinant came after the accepted design: see
"Errors estimated from the same frames" in the same note on virgil-validation's
branch `claude/bispectrum-validation-ea21ad` (`2a1d422a`). Only complete grids
were studied there; the proportional fitting for flagged triangles is the
build's own choice.
