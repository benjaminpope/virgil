# Comparison with other packages

Which features each package supports natively, checked on 12 October 2026 (Pyralysis: 11 December 2026) against the code and documentation of virgil (commit `0771bcc`), PMOIRED (commit `b5a762e`, version 26.10.5), CANDID (commit `c255e90`, version 1.1.0), eht-imaging (commit `7acf089`, version 1.3.2), MPoL (commit `8850b48`, version 0.3.1), fouriever (commit `0aaffe0`, version 0.4.15) and Pyralysis (commit `f1029d4`, version 4.0.0). It is a snapshot, and the packages have different aims: virgil overlaps a lot with some and little with others. If you spot an error, please open an issue.

| Feature | virgil | [PMOIRED](https://github.com/amerand/PMOIRED) | [CANDID](https://github.com/amerand/CANDID) | [eht-imaging](https://github.com/achael/eht-imaging) | [MPoL](https://github.com/MPoL-dev/MPoL) | [fouriever](https://github.com/kammerje/fouriever) | [Pyralysis](https://gitlab.com/clirai/pyralysis) |
|:--|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| **Data** | | | | | | | |
| OIFITS input | :material-check-circle:{ .yes } | :material-check-circle:{ .yes } | :material-check-circle:{ .yes } | :material-close-circle:{ .no } | :material-close-circle:{ .no } | :material-check-circle:{ .yes } | :material-close-circle:{ .no } |
| JWST AMI / kernel phase | :material-check-circle:{ .yes } | :material-close-circle:{ .no } | :material-close-circle:{ .no } | :material-close-circle:{ .no } | :material-close-circle:{ .no } | :material-check-circle:{ .yes } | :material-close-circle:{ .no } |
| VLTI spectro-interferometry (GRAVITY, PIONIER, MATISSE) | :material-check-circle:{ .yes } | :material-check-circle:{ .yes } | :material-help-circle:{ .maybe } | :material-close-circle:{ .no } | :material-close-circle:{ .no } | :material-help-circle:{ .maybe } | :material-close-circle:{ .no } |
| Radio visibilities (ALMA, VLBI) | :material-help-circle:{ .maybe } | :material-close-circle:{ .no } | :material-close-circle:{ .no } | :material-check-circle:{ .yes } | :material-check-circle:{ .yes } | :material-close-circle:{ .no } | :material-check-circle:{ .yes } |
| Correlated closure-phase covariance | :material-check-circle:{ .yes } | :material-help-circle:{ .maybe } | :material-close-circle:{ .no } | :material-check-circle:{ .yes } | :material-close-circle:{ .no } | :material-check-circle:{ .yes } | :material-close-circle:{ .no } |
| **Companions** | | | | | | | |
| Binary grid search | :material-check-circle:{ .yes } | :material-check-circle:{ .yes } | :material-check-circle:{ .yes } | :material-close-circle:{ .no } | :material-close-circle:{ .no } | :material-check-circle:{ .yes } | :material-close-circle:{ .no } |
| Contrast / detection limits | :material-check-circle:{ .yes } | :material-check-circle:{ .yes } | :material-check-circle:{ .yes } | :material-close-circle:{ .no } | :material-close-circle:{ .no } | :material-check-circle:{ .yes } | :material-close-circle:{ .no } |
| Bayesian upper limits | :material-check-circle:{ .yes } | :material-close-circle:{ .no } | :material-close-circle:{ .no } | :material-close-circle:{ .no } | :material-close-circle:{ .no } | :material-close-circle:{ .no } | :material-close-circle:{ .no } |
| Orbit fitting | :material-check-circle:{ .yes } | :material-help-circle:{ .maybe } | :material-close-circle:{ .no } | :material-close-circle:{ .no } | :material-close-circle:{ .no } | :material-close-circle:{ .no } | :material-close-circle:{ .no } |
| **Sources** | | | | | | | |
| Geometric models (uniform disk, Gaussian, ring, disk) | :material-check-circle:{ .yes } | :material-help-circle:{ .maybe } | :material-help-circle:{ .maybe } | :material-check-circle:{ .yes } | :material-help-circle:{ .maybe } | :material-help-circle:{ .maybe } | :material-help-circle:{ .maybe } |
| Limb darkening | :material-check-circle:{ .yes } | :material-help-circle:{ .maybe } | :material-help-circle:{ .maybe } | :material-close-circle:{ .no } | :material-close-circle:{ .no } | :material-close-circle:{ .no } | :material-close-circle:{ .no } |
| Gravity-darkened or spotted stars | :material-check-circle:{ .yes } | :material-help-circle:{ .maybe } | :material-close-circle:{ .no } | :material-close-circle:{ .no } | :material-close-circle:{ .no } | :material-close-circle:{ .no } | :material-close-circle:{ .no } |
| Chromatic SPARCO-style scenes | :material-check-circle:{ .yes } | :material-help-circle:{ .maybe } | :material-close-circle:{ .no } | :material-close-circle:{ .no } | :material-close-circle:{ .no } | :material-close-circle:{ .no } | :material-close-circle:{ .no } |
| Composing models | :material-check-circle:{ .yes } | :material-help-circle:{ .maybe } | :material-help-circle:{ .maybe } | :material-check-circle:{ .yes } | :material-help-circle:{ .maybe } | :material-help-circle:{ .maybe } | :material-help-circle:{ .maybe } |
| **Imaging** | | | | | | | |
| RML / MaxEnt | :material-check-circle:{ .yes } | :material-close-circle:{ .no } | :material-close-circle:{ .no } | :material-check-circle:{ .yes } | :material-check-circle:{ .yes } | :material-close-circle:{ .no } | :material-check-circle:{ .yes } |
| Gaussian-process image priors | :material-check-circle:{ .yes } | :material-close-circle:{ .no } | :material-close-circle:{ .no } | :material-close-circle:{ .no } | :material-help-circle:{ .maybe } | :material-close-circle:{ .no } | :material-close-circle:{ .no } |
| CLEAN | :material-check-circle:{ .yes } (radio: experimental in 0.4.2) | :material-close-circle:{ .no } | :material-close-circle:{ .no } | :material-check-circle:{ .yes } | :material-close-circle:{ .no } | :material-close-circle:{ .no } | :material-close-circle:{ .no } |
| Posterior sampling of images | :material-check-circle:{ .yes } | :material-close-circle:{ .no } | :material-close-circle:{ .no } | :material-close-circle:{ .no } | :material-help-circle:{ .maybe } | :material-close-circle:{ .no } | :material-close-circle:{ .no } |
| **Inference and engine** | | | | | | | |
| MCMC / nested sampling | :material-check-circle:{ .yes } | :material-close-circle:{ .no } | :material-close-circle:{ .no } | :material-check-circle:{ .yes } | :material-help-circle:{ .maybe } | :material-check-circle:{ .yes } | :material-close-circle:{ .no } |
| HMC / NUTS | :material-check-circle:{ .yes } | :material-close-circle:{ .no } | :material-close-circle:{ .no } | :material-close-circle:{ .no } | :material-help-circle:{ .maybe } | :material-close-circle:{ .no } | :material-close-circle:{ .no } |
| Variational inference | :material-check-circle:{ .yes } | :material-close-circle:{ .no } | :material-close-circle:{ .no } | :material-close-circle:{ .no } | :material-help-circle:{ .maybe } | :material-close-circle:{ .no } | :material-close-circle:{ .no } |
| Automatic differentiation | :material-check-circle:{ .yes } | :material-close-circle:{ .no } | :material-close-circle:{ .no } | :material-close-circle:{ .no } | :material-check-circle:{ .yes } | :material-close-circle:{ .no } | :material-close-circle:{ .no } |
| GPU | :material-check-circle:{ .yes } | :material-close-circle:{ .no } | :material-close-circle:{ .no } | :material-close-circle:{ .no } | :material-check-circle:{ .yes } | :material-close-circle:{ .no } | :material-check-circle:{ .yes } |
| Hierarchical multi-filter fits | :material-check-circle:{ .yes } | :material-help-circle:{ .maybe } | :material-close-circle:{ .no } | :material-help-circle:{ .maybe } | :material-close-circle:{ .no } | :material-help-circle:{ .maybe } | :material-close-circle:{ .no } |

:material-check-circle:{ .yes } supported natively  :material-help-circle:{ .maybe } partial, experimental, or through an add-on or another package  :material-close-circle:{ .no } not supported

## Notes

**virgil**

- Radio visibilities: complex visibilities are fitted; measurement sets are read with `ComplexVisData.read_ms` and there is no UVFITS reader.
- Experimental: virgil's radio CLEAN (`radio_clean`) is experimental in 0.4.2 because the IM Lup gate failed (see [Stability](stability.md#experimental-in-042)); the imaging `clean` is provisional.
- Provisional: the CLEAN, orbit-fitting and variational-inference rows describe features marked provisional in virgil, without independent validation of every path (see [Stability](stability.md)). The table is a snapshot at the commit named above, not at the release.

**PMOIRED**

- Closure-phase covariance: a correlation parameter and bootstrapping, not a full covariance matrix.
- Orbit fitting: Keplerian elements can drive component positions; no orbit priors or dedicated fitter.
- Limb darkening: only in the rotating-star model, not the uniform disk.
- Gravity-darkened stars: von Zeipel model is included; spots are not.
- Chromatic scenes: components have independent spectra, so a SPARCO-like scene can be built.
- Hierarchical fits: one model fitted across datasets, without population-level structure.

**CANDID**

- VLTI: PIONIER is the demonstration case, GRAVITY is mentioned, one instrument setup per file.
- Geometric models: uniform or limb-darkened primary, point or uniform companion, one Gaussian.
- Limb darkening: a single-parameter law in the slower code path.
- Composing models: fixed primary plus companion plus resolved flux, no general interface.

**eht-imaging**

- Hierarchical fits: multifrequency imaging fits frequencies jointly with spectral index terms.

**MPoL**

- Geometric models: pixel images are the core; disk models appear only in a tutorial.
- Composing models: PyTorch layers compose, not interferometric source components.
- Gaussian-process priors: a preliminary power-spectral-density loss.
- Image posterior sampling, HMC / NUTS, variational inference: only through Pyro in a tutorial.

**fouriever**

- VLTI: PIONIER and GRAVITY branches exist; MATISSE does not.
- Geometric models: uniform disk plus unresolved companion only.
- Composing models: a fixed composite, plus subtracting or injecting a companion.
- Hierarchical fits: several datasets can be opened; joint fitting was not verified.

**Pyralysis**

- Radio visibilities: Measurement Sets are read and written through dask-ms; no OIFITS or UVFITS.
- Geometric models: point, Gaussian and disk sources are forward (simulation) models; no fitter for their parameters was found.
- Composing models: `CompositeSource` sums sources in simulation.
- RML / MaxEnt: entropy, L1, TV, TSV, Huber and Tikhonov regularizers with L-BFGS(-B), FISTA and SDMM; amplitude, phase, bispectrum and closure chi-squared terms (Chael et al. 2018 weights), with no closure covariance.
- CLEAN: none.
- Automatic differentiation: gradients are hand-written, not traced.
- GPU: CuPy on one selected device, with Dask chunking.
- Radio-specific features the table lacks: w-term planes, NUFFT gridding, Faraday rotation and polarization, visibility weighting.
- Licence: GPL-3.0-only.
