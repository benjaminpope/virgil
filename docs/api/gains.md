# `virgil.gains`

Calibration gains correlated across the channels of a frame, as low-rank
blocks of the visibility covariance that the likelihood marginalizes
analytically. Add them with
[`OIData.with_gains`][virgil.oidata.OIData.with_gains], and fit their widths
with the noise terms `vis_gain_telescope`, `vis_gain_baseline`,
`vis_gain_chromatic` and `vis_gain_modes` (e.g.
`fit(..., noise={"vis_gain_telescope": dist.LogUniform(1e-4, 0.1)})`). The
bound here is above the [safe widths](#safe-widths) on purpose, so that a fit
can show gains too wide for this approximation: distrust a fitted width above
0.05. Widths
are scale parameters, so their default (Jeffreys) prior is log-uniform on
stated bounds; a `Uniform(0, ...)` would favour large widths.

## Safe widths

A width is the 1σ on log |V|, half the fractional width on V². The
likelihood multiplies V² by exp(2g) but marginalizes g to first order. That
biases fits even when the width is right, and a width stated too large
biases them too. Simulations of the hard case, V² alone with known errors (4
telescopes, 24 frames, one channel, S/N 20 to 50, 1000 fits of a disk
diameter or a binary's flux ratio), gave these biases, in quoted errors, and
coverages of the 68% interval. A positive bias is a fainter companion or a
larger disk.

| Gains | True width | Stated width | Bias | Coverage |
|---|---|---|---|---|
| telescope | 0.05 | 0.05 | −0.1 | 64–68% |
| telescope | 0.1 | 0.1 | −0.3 to 0.0 | 37–63% |
| telescope | 0.2 | 0.2 | errors at least 9 times too small | 8–11% |
| baseline | 0.05 | 0.05 | −0.5 to −0.4 | 60–63% |
| baseline | 0.1 (disk only) | 0.1 | −1.0 | 46% |
| baseline | 0.2 | 0.2 | −2.2 | 18–21% |
| telescope | 0.05 | 0.2 | +0.4 | 61–63% |
| baseline | 0.05 | 0.2 | +2.8 to +3.3 | 0% |

So telescope gains up to 0.05 are safe here, baseline gains of 0.05 cost
about half a quoted error, and widths of 0.1 or more should not be trusted.
State the width you have measured, not a generous one. Closure phases beside
V², many channels, |V| data, `chromatic` and `modes` gains and fitted widths
were not tested.

## Closure-phase offsets

Closure-phase offsets common to a frame's channels work the same way, on the
whitened closure phases: add them with
[`OIData.with_closure_offsets`][virgil.oidata.OIData.with_closure_offsets] and
fit their widths with `phi_offset_baseline`, `phi_offset_triangle` and
`phi_offset_modes`. They are off by default.

::: virgil.gains
    options:
      members:
        - GainModes
        - gain_modes
        - GAIN_GROUPS
        - ClosureOffsets
        - closure_offsets
        - OFFSET_GROUPS
