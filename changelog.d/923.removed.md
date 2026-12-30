**Update old calls: put the model before the data and use the current names; the old spellings now raise an error instead of warning.**

| Old | New |
|---|---|
| `detection_statistics`, `likelihood_grid`, `optimized_flux_grid`, `linear_flux_grid`, `laplace_flux_uncertainty_grid`, `absil_limits`, `injection_limits` as `(data, model, grid)` | `(model, data, grid)`; `likelihood_grid(model, data=..., grid=...)` |
| `gaussian_null(template, null_scene)` | `gaussian_null(null_scene, template)` |
| `rescale_errors(data, null_scene)`, `bootstrap_null(data, null_scene)` | `(null_scene, data)` |
| `injection_recovery(template, null_scene, model, grid, key)` | `injection_recovery(model, null_scene, template, grid, key)` |
| `laplace_cov(values, params, data, model)`, `observed_information(values, params, data, model)` | `(values, params, model, data)` |
| `score_orbits(epochs, model)` | `score_orbits(model, epochs)` |
| `OrbitPipeline(epochs, "run")` | `OrbitPipeline(epochs, output="run")` |
| keywords `data_obj`, `observations` | `data` |
| keywords `model_object`, `model_fn` | `model` |
| keyword `samples_dict` | `grid` |
| `cvis_uniform_disk(ud=...)` | `diam=...` |
| `write_oifits(tables=...)` | `data=...` |
| `OrbitData.term(marginalise_offsets=...)` | `marginalize_offsets=...` |
| `smooth_fwhm_mas`, `taper_fwhm_mas` | `blur_fwhm_mas` |
| `OIData.observable_kind` | `OIData.vis_encoding` |
| `inference.fisher` (also `virgil.fisher`) | `inference.observed_information` |
| `inference.gaussian_fisher` | `inference.expected_fisher` |
| `inference.laplace_covariance` | `inference.objective_laplace_covariance` |
| `inference.laplace_parameter_uncertainty` | `laplace_flux_uncertainty_grid`, or `laplace_cov` for one point |
| `grid_fit.optimized_likelihood_grid(...)` | `optimized_grid(...)[1]` |
| `models.cvis_radial_dirac_delta_modulated` | `ModulatedGaussianRim` with `fwhm=0` |
| `ensemble.hyper_weights`, `ensemble.hyper_samples` | `imaging.evidence_weights` |
| `EnsembleSpec(max_chi2_red=...)` | `EnsembleSpec(chi2_ratio=...)` |
| `aliases` argument `outlier_eps`; `OrbitPipeline` settings `outlier_eps`, `drop_outlier_night` | delete them (they were ignored) |
| `virgil.legacy` (extra `legacy`) | `virgil.oifits.write_oifits`, `OIData` |
