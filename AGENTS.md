# AGENTS.md

virgil analyses optical and radio interferometry data with models written in
JAX. It fits, searches, finds orbits and reconstructs images.

> The import package is `virgil`; the PyPI distribution is `virgil-astro` (`pip install virgil-astro`; `pip install virgil` installs an unrelated package).

## One route per task

| Task | Use | Do not |
| --- | --- | --- |
| Load data | `OIData("file.oifits")`; `amigo.load_oi_data` (AMIGO products); `radio.ComplexVisData.read_ms` (radio) | Parse FITS; use `virgil.legacy` |
| Build a model | `System(star=PointSource(), ...)` from `virgil.models`; `BinaryModelCartesian` or `BinaryModelAngular` for a binary | Call `cvis_*` functions; give a new model a ratio `flux` |
| Likelihood | `likelihood.model_loglike(model, data)` | Sum χ² from `OIData.residuals` (for display only) |
| Fit | `fitting.fit(model, priors, data)` | Write your own optimizer loop |
| Sample | `likelihood.numpyro_model` with NumPyro NUTS; `flat_nuts.flat_nuts_sampler` for small term models such as orbit fits | Silence divergences or a high R-hat |
| Error bars | Posterior samples, or `inference.laplace_cov` (likelihood curvature, no priors) | Invert a Hessian by hand |
| Search for a companion | `pipeline.BinaryPipeline`; by hand `grid_fit.likelihood_grid`, `detection.detection_statistics` | Quote a grid peak without its look-elsewhere correction (`detection.injection_recovery`) |
| Detection limits | `limits.ruffio_upperlimit`, `limits.absil_limits` or `limits.injection_limits` ([which](docs/detection_limits.md)) | Invent a threshold |
| Reconstruct an image | `models.Image` with `imaging.image_priors` and a regularizer in `fit`; or `pipeline.ImagingPipeline` | Tune the regularizer to get a wanted picture |
| CLEAN (two methods) | `imaging.clean` for `OIData` (V², closure phases); `radio_clean.clean` for `ComplexVisData` (experimental) | Swap one for the other |
| Error bars on the data | Fit them with the model: `noise=` in `fit` or `numpyro_model`. Apply a known factor: `OIData.with_error_scale`. Apply known terms to an error array: `likelihood.inflated_errors`. Estimate a factor: `imaging.error_scale` (image fit) or `detection.rescale_errors` (before a detection test); both experimental with calibration gains | Rescale until χ² looks right |
| Orbit from several nights | `pipeline.OrbitPipeline` | Build on `orbit_cells` (provisional) |
| Run a standard analysis | `BinaryPipeline`, `StarPipeline`, `DiskPipeline`, `ImagingPipeline`, `OrbitPipeline` in `virgil.pipeline`; `pipeline.load` reopens a run | |

Some features are provisional ([stability](docs/stability.md)).

## Integrity rules

Never adjust code or a check just to pass; find the cause.

1. **Never tune to a named target.** No heuristic, threshold, fallback or
   grouping rule to pass a gate. First ask whether the data
   determine the answer; drop a rule that breaks another case.
2. **Every constant and `# deliberate:` comment has a general reason.**
   "Makes X pass" is never one.
3. **Never loosen or hollow out a test.** Do not widen a tolerance, delete a
   failing case or add `xfail` without Ben Pope's sign-off in the pull request.
   Never take the expected value from virgil's own formula or output; saved
   output is only a labelled refactor pin
   ([test limits](CONTRIBUTING.md#making-changes)). A known failure
   (intermittent, or one seed or case) goes only in `tests/known_issues.toml`,
   with an issue, sign-off date and expiry. Deterministic ones stay inline
   `xfail(strict=True)`.
4. **Never silence a sampler or optimizer failure**, such as turning a
   `"fail"` check into `"warn"`.
5. **A change must not alter what judges it.** Changes to gate limits,
   `tests/lint/` or CI go in their own pull request.
6. **Commit criteria before the run** they judge, and leave held-out data unread.
7. **Report raw χ² per datum on the quoted errors.** χ² near 1 after
   rescaling shows nothing.
8. **A change to an orbit engine needs the paired comparison** on simulated
   systems ([orbits guide](design/guides/orbits.md)).
9. **Every method has a traced source**, in `references/provenance.toml` and the
   docstring. Novel or experimental methods are never defaults until validated.

Every pull request answers: does this make a test or gate pass by
special-casing, tuning or loosening?

## Conventions that fail silently

- **Sky:** East is left and North is up. `dra` is positive East, `ddec` positive
  North, image row 0 is North and column 0 is East. Position angle runs from
  North through East.
- **Units:** offsets in mas; angles in degrees; `u`, `v` and wavelength in
  metres; times in MJD, but JAX arrays hold `dt`, days since `t_ref`, never
  raw MJD. Phases are radians inside virgil, degrees in OIFITS.
- **Flux** is relative to the primary (0.01 means 100 times fainter).
  *Contrast* is primary over companion.
- **Fourier sign:** V ∝ ∫ I exp[−2πi(u·dra + v·ddec)/λ], offsets in radians.
  A baseline runs from the first station to the second, `u` East, `v` North.
- **Closure phase:** φ_ab + φ_bc − φ_ac.
- **Orbits:** `omega` is the secondary's (radial-velocity papers usually give
  the primary's, 180° away); `Omega` is the node where the secondary recedes.
- **Precision:** library code must work in float32 (`fit` uses float64 locally).
  Never enable `jax_enable_x64` globally. Matrix products over pixels need
  `precision=jax.lax.Precision.HIGHEST`.
- **Imports:** `jax.numpy` is `np`, NumPy is `onp`.

Test new coordinate or rendering code with a known offset.

## How to work here

- Test the files you touched, not the whole suite:
  `.venv/bin/python -m pytest tests/test_x.py`. Lint with
  `bash scripts/lint_local.sh --fix`. Use `.venv/bin/python`, not `uv run`.
- Keep pull requests small, with one independent review. Delete what you
  supersede and reuse helpers.
- Add a `changelog.d/` fragment for user-visible changes; never edit
  `CHANGELOG.md`.
- Write Oxford English (-ize) and short docstrings. Public docs never link to
  `design/`.
- Do not edit generated files or open `notebooks/archive/`.
- Never use `--no-verify`, rewrite pushed history or commit secrets.

## Topic guides

| Guide | Read it when |
| --- | --- |
| [Code](design/guides/code.md) | writing library code or docstrings |
| [Conventions](design/guides/conventions.md) | touching coordinates, plots or precision |
| [Models](design/guides/models.md) | changing a source model or grid tool |
| [Testing](design/guides/testing.md) | writing tests, notebooks or a pull request |
| [Imaging](design/guides/imaging.md) | working on images, CLEAN or error scales |
| [Orbits](design/guides/orbits.md) | orbit work or symptoms |
| [Radio](design/guides/radio.md) | working on complex visibilities |
| [Package layout](design/package_layout.md) | adding a module or cross-module import |
| [CPU or GPU](design/guides/devices.md) | running anything on a GPU |
| [Releasing](design/guides/releasing.md) | preparing a release |

