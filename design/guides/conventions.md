# Conventions

Read this before touching coordinates, rendering, plotting, signs or precision.
The rules in [AGENTS.md](../../AGENTS.md) apply. Keep this file in step with the code.

The user-facing version of the conventions (coordinates, Fourier sign, observables, fluxes, times) is `docs/conventions.md`; keep it in step with this one.

## Images and position angles

**This convention must never be violated.** It has been the direct cause of real
bugs (see below), and any new coordinate, rendering, or plotting code must be
verified against it with a direct orientation test — not just a
finiteness/normalization check.

- Rendered images and `(dra, ddec)` grids are 2D arrays using standard array
  indexing: the first index (row) runs top-to-bottom, the second index (column)
  runs left-to-right. That part is generic.
- The **physical sky coordinates** assigned to those array positions follow
  astronomical convention, not a generic image convention: **East points left,
  North points up**.
  - `x` (a right-ascension-like offset, e.g. `dra`) **increases to the left**
    (East is positive `x`).
  - `y` (a declination-like offset, e.g. `ddec`) **increases upward** (North
    is positive `y`).
  - Consequently: as the **row index increases, `y` decreases** (row 0 =
    North, the top row). As the **column index increases, `x` decreases**
    (column 0 = East, the leftmost column).
- The coordinate origin `(x, y) = (0, 0)` sits at the **geometric center of
  the pixel grid** — the center of the center pixel(s), not a pixel edge.
- **Position angles** (binary separations, an ellipse's projected major axis,
  azimuthal modulation phases) are measured **counter-clockwise from the top**,
  i.e. **North-to-East**: PA=0° points North, PA=90° points East.

The canonical, tested reference implementation is `image_coordinates` in
`src/virgil/_geometry.py` (image-plane pixel coordinates) and the elliptical
rotation/stretch helpers in the same module (`undo_`/`apply_elliptical_transf_coord`
and `..._spat_freq`). Every geometric `SourceModel`'s `model()`/`render()` must
be dimensionally consistent with these, and should have a direct regression
test analogous to `test_gaussian_disk_render_uses_interferometric_image_orientation`,
`test_uniform_disk_render_uses_interferometric_image_orientation`, or
`test_modulated_gaussian_rim_render_follows_north_to_east_pa_convention` in
`tests/test_models_sources.py` — i.e. one that asserts flux/argmax lands at the
*correct* pixel for a known offset or PA, not just that the output is finite.

**Plotting rule:** any `imshow`-based display of a sky-coordinate image or grid
must end up with the x-axis increasing toward the left (East) and the y-axis
increasing toward the top (North) *regardless of how the underlying
array/extent/origin was constructed*. Do not assume a particular `dra`/`ddec`
axis ordering (ascending vs. descending) — different parts of this codebase
build these axes both ways. Use `_enforce_sky_orientation` in
`src/virgil/plotting.py`, which corrects an `Axes`' final displayed limits
regardless of the plotted array's construction, rather than hand-tuning
`origin`/`extent` per call site.

Why the rule exists: one audit found it broken in three independent places (a mirrored
binary position angle and two displays that put East on the right), none caught by a test,
because no test asserted orientation.

Every model's `render()` must also be consistent with its `model()`: the
Fourier transform of the rendered image must reproduce the visibilities
(`test_render_fourier_transform_matches_model_visibilities`). Add new models
to that test.

## Fourier sign and times

- V ∝ ∫ I exp[−2πi(u·dra + v·ddec)/λ], with `u`, `v` and the wavelength λ in
  metres and offsets in radians (`offset_phase` in `_geometry`).
- At MJD 60000 float32 steps are 5.6 minutes, so no JAX array holds an absolute
  MJD. `OIData` and the orbits keep a static float64 `t_ref` and float32 `dt`,
  days since `t_ref`. Write time-dependent models in terms of `dt`.

## Flux and contrast

`flux` is relative to the primary (companion over primary, 0.01 for a companion
100 times fainter). Reports and plots use **contrast** (primary over companion,
100) and **Δmag** (`2.5 log10(contrast)`, 5 mag). Convert with
`virgil.limits.flux_to_contrast` and `flux_to_delta_mag`, and plot with
`units="flux" | "contrast" | "delta_mag"`. Never name a model parameter
`contrast`.

## Precision

- virgil does not enable float64. Library code must work in float32 (use
  `np.finfo(x.dtype)`, not `onp.finfo(float)`), and forward models must pass in
  both. `fit` runs in float64 by default inside a local
  `jax.enable_x64(True)` context.
- Tests run in float32 unless they opt in with `with jax.enable_x64(True):`.
  Never set `jax_enable_x64` at import time in a test module.
- Fourier transforms and matrix products over pixels use
  `precision=jax.lax.Precision.HIGHEST`: on A100 and H100 GPUs the default is
  TF32, with errors near 1e-3.

## Residuals

Every likelihood, grid, limit and fit uses one residual vector,
`likelihood.whitened_residuals`. Do not recompute χ² from `OIData.residuals`,
which is for display. With four or more telescopes closure phases are
correlated, so `OIData.n_residuals` exceeds `n_independent`; see
[`docs/conventions.md`](../../docs/conventions.md).

## Regular uv lattices

`OIData.model` calls `model_on_grid` when the data carry a `uv_grid`. An override
must return exactly what `model` would, only faster. The exception is a rendered
`FlaredDisk*` with its default `rotation_deg="grid"`, whose pixels follow the
lattice's frame.
