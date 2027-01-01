# Stability

virgil has two tiers, plus a few experimental pieces.

- **Stable**: a change needs a deprecation cycle. A release keeps accepting the old form and warns before the new one replaces it.
- **Provisional**: new features still settling. The name, signature, defaults and output may change in any 0.4.x release without a deprecation.

Everything public not listed below is stable. Provisional pages and API entries carry this notice:

!!! warning "Provisional"
    May change in any 0.4.x release without a deprecation cycle.

Nothing warns at runtime. The tier lives in the documentation and in each module's `__provisional__` tuple; the tuples are authoritative for names, and argument-level rows are listed on this page. New public features start provisional and are promoted at a release.

## Provisional in 0.4

| Area | Provisional names |
| --- | --- |
| Orbit fitting | the modules [`virgil.epochs`](api/epochs.md), [`virgil.aliases`](api/aliases.md), [`virgil.arcs`](api/arcs.md), [`virgil.night_summaries`](api/night_summaries.md), [`virgil.orbit_cells`](api/orbit_cells.md), [`virgil.mode_search`](api/mode_search.md), [`virgil.orbit_search`](api/orbit_search.md) and [`virgil.tempering`](api/tempering.md) (the whole of each) |
| `MultipoleDisk` family ([`virgil.models`](api/models/classes/multipole_disk.md)) | `MultipoleDisk`, `ThinRing`, `GaussianRing`, `RadialPowerLaw`, `ExpTail`, `Gap`, `RadialSum`, `RadialLinear`, `RadialPower`, `RadialGP`, `RadialGPFunction`, `MultipoleKernel`, `Harmonics`, `VonMises`, `Cone`, `PowerLawHeight`, `multipole_disk_cvis`, `gp_priors` |
| Pinwheel spiral, crescent and blur ([`virgil.models`](api/models/classes/composition.md)) | `ArchimedeanSpiral`, `Crescent`, `Blurred` |
| Linear pixel images ([`virgil.models`](api/models/classes/image.md)) | `LinearImage`, including its `regularize_unit_sum` argument |
| Polar and latent fields ([`virgil.fields`](api/fields.md)) | `MultipoleField`, `multipole_field_priors`, `LatentField` |
| Gaia epoch astrometry ([`virgil.orbits`](api/orbits.md)) | `GaiaEpochAstrometry` |
| Ensembles' Gaussian-process members ([`virgil.ensemble`](api/ensemble.md)) | `evidence_grid`, `gp_members`, `GPFit`, `EvidenceGrid` (and `EnsembleSpec.gp_order`, `gp_refine`).  |
| Tempered SMC | the module [`virgil.smc`](api/smc.md) (`tempered_smc`, `bridge_smc`, `SMCResult`) |
| Variational inference | the module [`virgil.svi`](api/svi.md) (`variational`, `VariationalResult`) |
| Pipelines | the whole of [`virgil.pipeline`](pipeline.md): `BinaryPipeline`, `StarPipeline`, `OrbitPipeline`, `Result`, `load` and the rest. Promoted to stable after a release of use |
| Sparse imaging ([`virgil.imaging`](api/imaging.md)) | `clean`, `CleanResult`, `DofDiscrepancy` (and `LCurve.dof_discrepancy`), `evidence_weights` (experimental: it failed a controlled check against NUTS) |
| Fourier-transform choice | the `ft` argument of `Image`, `FlaredDisk*` and `image_visibilities`, `set_ft_defaults`, its automatic thresholds and its tolerances |
| Rendered disks and images on uv lattices | the `rotation_deg` argument of `FlaredDisk*` and its `"grid"` default; the opt-in `rotation_deg="grid"` of `Image`, `LinearImage`, `starting_image`, `clean`, `dirty_image` and `residual_image` (their defaults stay North up); the lattice tolerance for DISCO dictionaries |
| Diagnostic plots ([`virgil.plotting`](api/plotting.md)) | `plot_field_draws` |
| Preconditioned fits ([`virgil.fitting`](api/fitting.md)) | `gauss_newton_diag` and the `precondition` argument of `fit` |
| Convergence certificates ([`virgil.imaging`](api/imaging.md)) | `kkt_report` (moved from `virgil.fitting` in 0.4.3; the old `virgil.fitting` import was removed in 0.5), its `level=2`, and `newton_polish` |
| Certified stop rule ([`virgil.fitting`](api/fitting.md)) | `fit(certify=)`, the `info["certificate"]` keys (`certified`, `z_max`, `guard`, `z_tol`, `dead_fraction`, `decrement_lower`, `path`, `approximate`, `negative_pixels`, `rounds`, `lifts`), the `"stalled"` and `"limit"` values of `info["stop"]` for image fits, and `starting_image(start="flat")` |
| Optimizer options ([`virgil.fitting`](api/fitting.md)) | `fit(method="lbfgsb")` (scipy L-BFGS-B, float64, box bounds; the extra `info` keys `nit`, `message`, `pg_norm`, `restarts`, `restart_reasons`, `undefined`) and `fit(post_step=)` (Adam only) |
| Observable nuisance modes | the `modes` argument of `DifferentialPhase` and `FluxSpectrum`, the row-scoped correlated-flux marginalization of `GainModes`, and closure-phase modes that span several frames (the `modes` argument of `OIData.with_continuum`, `with_flux_scale` and `with_closure_offsets`); see [spectroscopic observables](spectro_observables.md) |
| Noise groups | `OIData.noise_groups` |
| Bispectrum likelihood ([`virgil.bispectrum`](api/bispectrum.md)) | `BispectrumBlock` and `OIData.with_bispectrum` (experimental; see [the bispectrum](spectro_observables.md#the-bispectrum)) |
| Night-outlier mixture ([`virgil.likelihood`](api/likelihood.md)) | `group_outlier_mixture`, `group_outlier_probabilities` |
| Radio interferometry | the module [`virgil.radio`](api/radio.md) (`ComplexVisData`, `CalibrationNuisance`, `fit_staged_nuisances`, `primary_beam`, `dartboard_folds`; site names, default priors and the measurement-set convention) |
| Radio Toeplitz χ² | the module [`virgil.radio_toeplitz`](api/radio_toeplitz.md) (`ToeplitzVisData`), `ComplexVisData.toeplitz`, and the scalar-term protocol of `fit` (`chi2_and_log_norm`, `curvature_params`, `curvature_loss`) |
| Newton-CG for entropy images | the module [`virgil.newton_cg`](api/newton_cg.md) (`newton_cg`, `NewtonCGResult`, `newton_certificate`, `cg_solve_scaled`, `decrement_bounds`, `ForcingTerm`) |
| Radio CLEAN | the module [`virgil.radio_clean`](api/radio_clean.md) (`clean`, `RadioCleanResult`, `fit_beam`, `restore`) and the `uvtaper` argument of `ComplexVisData.dirty_image` and `dirty_beam` |
| Image blurring | `Image(blur_fwhm_mas=...)`, `Image.smoothed()` and the `smoothed` option of the regularizers |
| OIFITS tables ([`virgil.oifits`](api/oifits.md)) | `oidata_tables` |
| Grid search ([`virgil.grid_fit`](api/grid_fit.md)) | `optimized_grid` |
| Compilation cache | `virgil.enable_compilation_cache` |
| Image-recovery scores | the module [`virgil.metrics`](api/metrics.md) |
| Cross-validation | the module [`virgil.crossval`](api/crossval.md) (`cv_task`, `cross_validate`, `aggregate`, `aggregate_files`, `fold_masks`, `save_record`, `load_records`) |
| Packed NUTS | the module [`virgil.flat_nuts`](api/flat_nuts.md) (`flat_nuts`, `flat_nuts_sampler`, `packed_posterior`) |
| Instrument noise specs ([conventions](conventions.md#instrument-noise-specs)) | the module [`virgil.noise_spec`](api/noise_spec.md) (`load_noise_spec`, `validate_noise_spec`, `apply_noise_spec`, `instrument_match`) |

The user-guide pages about these features carry the same notice: [orbits](orbit_fitting.md), [orbit methods](orbit_methods.md), [`MultipoleDisk` rings](multipole_disk_rings.md), [CLEAN](imaging_clean.md), [ensembles](imaging_ensemble.md), [variational inference](variational_inference.md) and [pipelines](pipeline.md), [radio interferometry](radio_interferometry.md) (with its Toeplitz χ²), [radio CLEAN](radio_clean.md) and [cross-validation](cross_validation.md).

The module `__provisional__` tuples (`("*",)` means the whole module) are authoritative for names, checked by `tests/test_stability.py`; the argument-level rows above are documented only here.

## Experimental in 0.5.0

[`virgil.orbit_cells`](api/orbit_cells.md), the alias-resolved orbit fit from nightly positions, is **experimental**: it ships beside the current engine, which `OrbitPipeline` still uses. Read [its limits](api/orbit_cells.md#limits) before relying on a result.

## Experimental in 0.4.3

Within the provisional radio imaging, four pieces are **experimental**: the pre-registered regularizer-weight rule failed its convergence criterion on the IM Lup visibilities (fits at w/s² ≤ 316 stopped at `kkt_w` of 1.8e-4 to 7.8e-4 against the required 1e-4, so no weight was chosen), and the gate carries to 0.4.4 with its criteria unchanged. Check their results against an independent imager.

- `radio_clean` (`clean`, `RadioCleanResult`, `fit_beam`, `restore`);
- `ComplexVisData` and `ComplexVisData.read_ms`;
- `fit_staged_nuisances` (an unconverged stage 3 now makes `StagedFit.failed` true);
- the radio path that sets the regularization weight λ by the degrees-of-freedom discrepancy (`DofDiscrepancy`, `LCurve.dof_discrepancy`).

## Experimental outside radio imaging

Three more pieces are **experimental**:

- the bispectrum likelihood ([`with_bispectrum`](spectro_observables.md#the-bispectrum)), which is **not validated**: it failed a validation in simulation and has not been tested on real data (see [the limits of its error bars](spectro_observables.md#limits-of-the-triple-amplitude-error-bars));
- `error_scale` and `detection.rescale_errors` on data with calibration gains, closure-phase offsets or extra observables: do not rely on their scales there without an independent check;
- the `cg_device` argument of [`newton_cg`][virgil.newton_cg.newton_cg] (an image solve in float32 on an Apple GPU), whose GPU path CI cannot test.

