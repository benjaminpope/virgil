**The last old spellings are gone: put the model before the data, use the current names, and give an orbit a `t_ref` near MJD data.**

| Old | New |
|---|---|
| `loglike(values, params, data, model)` | `loglike(values, params, model, data)` |
| keywords `data_obj`, `observations` / `model_object`, `model_fn` | `data` / `model` |
| keywords `samples_dict`, `regularisers`, `regulariser` | `grid`, `regularizers`, `regularizer` |
| `starting_image(data, False, 3.0, ...)` | pass `star`, `oversample`, `largest_mas`, `start`, `hole_mas` by keyword |
| `likelihood.joint_loglike(params, model, data)` | `sum(model_loglike(model(params, i), d) for i, d in enumerate(data))` |
| `likelihood.joint_prediction(params, model, data)` | `np.concatenate([d.model(model(params, i)) for i, d in enumerate(data)])` |
| `likelihood.joint_data(data)`, `joint_errors(data)` | `np.concatenate([d.flatten_data()[0] for d in data])` (`[1]` for errors) |
| `from virgil.fitting import kkt_report, KKT_TOL, KKT_W_TOL, BAND_TOL, NUISANCE_TOL` | `from virgil.imaging import ...` |
| `kkt_report(..., start=...)` | delete `start=` (it was ignored) |
| `EvidenceGrid.priors`, `.regularizers`, `.path` | removed; `image_priors(grid.best.result.model)` gives the image priors |
| `t_ref=0` with MJD times (warned) | raises `ValueError`; set `t_ref` near the data |
