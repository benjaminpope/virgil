# Imaging, part 7: ensembles of reconstructions

!!! warning "Provisional"
    May change in any 0.4.x release without a deprecation cycle.

Every reconstruction in parts 2–6 rests on choices the data do not make: the regularizer, its weight, the pixel size, the field and the starting image. Part 2 chose them with L-curves and the discrepancy principle, but a different careful choice would give a somewhat different image. Which features survive any reasonable choice, and which belong to one choice alone?

Drevon et al. (2026, [arXiv:2609.15365](https://arxiv.org/abs/2609.15365)) won the 2024 interferometric imaging contest by not choosing. Their PYRA runs thousands of reconstructions with these settings drawn at random, and their MYTHRA keeps the ones that fit the data and averages them, adding members only while the average still fits. The mean depends less on any one choice than a single reconstruction does, and the spread of the members shows where the image depends on the choices. [`virgil.ensemble`](api/ensemble.md) follows the paper's selection rule (keep the members that fit, add them while the average still fits) with virgil's own fits. It is written from the paper's description, not from their code, and its defaults (weight ranges, member counts) were set on the SPIE contest data sets, so treat them as a starting point for other data.

!!! note "This page is not executed"
    Unlike parts 1–6, the code here is not run when the documentation is built, because a useful ensemble is tens to hundreds of fits. Run it on a GPU, or on a cluster one group per task (below).

## What is drawn

An [`EnsembleSpec`](api/ensemble.md#virgil.ensemble.EnsembleSpec) says what to draw. Each **group** of reconstructions draws:

- a regularizer family: total variation, total squared variation or maximum entropy; the starlet L1 norm (`StarletL1`; see the [sparse-imaging example](https://github.com/benjaminpope/virgil/blob/main/notebooks/mwe/mwe_sparse_imaging.ipynb)) is available with `families=("starlet",)` but is not drawn by default, as its fits often do not certify and `corner()` then leaves them out;
- a pixel size, the Nyquist scale over 2, 3 or 4;
- a field, 0.75, 1 or 1.5 times the data's field, [`image_field(data)`](api/imaging.md#virgil.imaging.image_field): six FWHMs of the source (from the short baselines), at least four resolution elements across, and never beyond the interferometric field of view `field_of_view(data)`. A field beyond what the data measure only gives unconstrained flux room to collect in islands; `field_mas` replaces the data's field, for example with a task's, and on a uv lattice (as for AMI) a field above 1 would alias, so there the factors are capped at 1. A field too large for `max_npix` pixels takes coarser pixels, down to the Nyquist scale, beyond which it is cropped;
- a starting image: the Gaussian envelope of `starting_image`, or a flat one (or, for data with phases, the dirty image);
- several weights, log-uniform over a range per data point, one in each equal bin of `log w` so that every sweep spans the range. A weight is a scale, so log-uniform is the invariant (Jeffreys) choice. The default ranges hold the L-curve corners of the 60 datasets of virgil-validation's contest bench, with a decade to spare below them for the window.

The group is then one L-curve ([`l_curve`](api/imaging.md#virgil.imaging.l_curve)) over its weights, warm-started from the strongest. That gives PYRA's random weight for the cost of one fit sequence rather than independent fits.

**Why groups?** An [`Image`](api/models/classes/image.md)'s pixel size and shape are static, so each new geometry compiles the fit afresh, which takes longer than the fit. The weights are traced, so the fits of a group share one compilation, and so do groups that share a family and a geometry. With a short list of pixel sizes and fields, hundreds of fits compile a handful of times; `draw_groups` sorts the groups by geometry so that those sharing one run together.

## Selection and the mean

[`combine`](api/ensemble.md#virgil.ensemble.combine) follows MYTHRA:

1. **The L-curve window.** In each group, keep the weights from `window_dex` (1 by default) below the L-curve's corner up to the corner: the weights just before the turnover, where more freedom has stopped improving the fit but the image is not yet over-smoothed. Stronger weights, past the corner, lose fit quickly for smoothness.
2. **χ².** Drop a member whose fit diverged (a χ² that is not finite; its `reason` is `"diverged"`). Drop a member if, on any dataset, its raw χ² per data point is more than `chi2_ratio` (2) times the best member's. Then drop outliers in total χ², more than `mad_cut` (5) robust standard deviations above the median.
3. **A common grid.** Resample the survivors to the finest pixels and the largest field among them, conserving flux ([`metrics.resample`](api/metrics.md#virgil.metrics.resample)). Without a star, recentre each on the best member ([`metrics.align`](api/metrics.md#virgil.metrics.align)); with one, the star fixes the position.
4. **The iterative mean.** In order of χ², add members to a running mean one at a time, keeping each only if, on every dataset, the mean's χ² stays within `mean_rtol` of the best member's: by default the χ²/N noise √(2/N), so the mean fits as well as the best member up to the noise. It is judged against the best member, not the running mean, so the tolerance cannot compound. The mean is judged as the mixture of the members' images on their own grids, which is exact. The common grid of step 3 is for display only, since resampling smooths the images and on precise data can raise their χ² several-fold. `mean_rtol=0` never lets the mean's χ² rise; on data the best member already fits to the noise, that strict rule often keeps the best member alone, and the spread is then zero (`combine` warns when fewer than `min_kept` members are kept). Give the squared visibilities and closure phases as separate datasets, and each is judged on its own, as in the paper.

With a star, the members are averaged as whole normalized skies: the star's share of the flux is their mean, and the image's pixels the mean of their fluxes.

## Gaussian-process members {#gaussian-process-members}

A group of family `"gp"` has no weights. [`evidence_grid`](api/ensemble.md#virgil.ensemble.evidence_grid) fits a MAP image whose log-brightness is a [`GaussianField`](api/fields.md) of amplitude σ and correlation length ℓ about the group's starting image at each point of a grid, and scores it by [`log_evidence`](api/imaging.md#virgil.imaging.log_evidence). The grid starts at `gp_sigmas` by `gp_lengths` (lengths in beam minor axes) and grows by factors of 2, within `gp_sigma_limits` and `gp_length_limits`, while its best point is on an edge, at most `gp_growths` times; fits are warm-started from the previous one. If an elliptical Gaussian fits the data with an axis ratio r below `gp_axis_ratio`, a second, anisotropic grid correlates the field along its position angle, over ℓ/√r along and ℓ√r across. The group's members are the fits within `gp_window_nats` of the best log evidence, a truncated posterior over the hyperparameters, so `combine` averages over the amplitude and length that the data leave open. To weight the fits by evidence instead of keeping a window, [`hyper_weights`](api/ensemble.md#virgil.ensemble.hyper_weights) gives each fit its share of the evidence over the grid (a provisional, INLA-style quadrature that failed a controlled check against NUTS: experimental, not for uncertainties; see [part 5](imaging_sampling.md#what-about-and-l)), and [`hyper_samples`](api/ensemble.md#virgil.ensemble.hyper_samples) draws σ, ℓ and images from that mixture. `gp_refine` subdivides the grid around its best point, and `hyper_weights` warns when one weight exceeds a half or an edge row or column carries more than 5% of the mass, since the weights are then set by the grid; passing that check does not prove convergence. `gp_order` sets the field's spectral order (a real number ≥ 1, default 2). The evidence assumes correct error bars: check them with [`error_scale`](api/imaging.md#virgil.imaging.error_scale).

## A small example

A star with two blobs of dust, observed with the AMI coverage of part 1.

```python
import jax
import matplotlib.pyplot as plt

from virgil.coverage import ami_grid_record
from virgil.ensemble import EnsembleSpec, ensemble
from virgil.imaging import beam
from virgil.metrics import score
from virgil.models import Image, PointSource, System
from virgil.oidata import OIData
from virgil.plotting import plot_model
from virgil.scenes import gaussian_blob

npix, scale = 24, 19.0
blobs = gaussian_blob(npix, scale, 25.0, dra=60.0) + 0.6 * gaussian_blob(
    npix, scale, 35.0, dra=-40.0, ddec=50.0
)
truth = System(
    star=PointSource(), env=Image.from_brightness(blobs, scale, flux=0.5)
)
template = OIData(ami_grid_record(wavelength_m=4.8e-6, rotation_deg=-6.9))
data = template.with_model(truth, key=jax.random.PRNGKey(7))

spec = EnsembleSpec()
result = ensemble(data, 8, jax.random.PRNGKey(1), spec=spec)
print(result.summary())
```

`summary()` lists each group (its family, geometry, start, L-curve corner and how many members were kept), why the others were dropped, and the raw χ² per data point of the best member and of the mean on each dataset. These use the quoted errors, not rescaled ones: a value well above one means the data are not fitted, not that the errors need inflating. The iterative mean keeps every dataset's χ² within `mean_rtol` of the best member's, and `result.trace` records it after each member joins.

```python
fov = npix * scale
resolution = beam(data)
fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
plot_model(truth.env, fov_mas=fov, npix=npix, ax=axes[0], title="truth")
plot_model(result.mean, fov_mas=fov, npix=npix, ax=axes[1], title="ensemble mean", beam=resolution)
spread = Image.from_brightness(result.std, result.mean.pixel_scale_mas)
plot_model(spread, fov_mas=fov, npix=npix, ax=axes[2], title="ensemble standard deviation")
plt.tight_layout()

print(score(result.mean, truth.env, max_shift_mas=resolution.major_mas))
```

[`metrics.score`](api/metrics.md#virgil.metrics.score) compares the mean with the truth: it resamples it onto the truth's grid and reports the normalized cross-correlation, the 2024 contest's L1 score and the older contests' metrics.

## Ensemble spread is not a posterior

The standard deviation map shows how much the image changes between reasonable reconstruction choices. It is large where the regularizers disagree and nearly zero where every choice agrees. It does not include the noise in the data: reconstructions of noiseless data still have a spread, and those of very noisy data can have little if every regularizer smooths the noise the same way.

The posterior standard deviation of [part 5](imaging_sampling.md) answers a different question: given one prior, how uncertain is the image because of the noise? The two are complementary. A feature that is significant in the posterior but absent from many ensemble members depends on the prior; a feature present in every member but with a broad posterior is robust to the method but not well measured.

## On a cluster

`ensemble` runs its groups one after another. For a large ensemble, run one group per task of a job array and combine them at the end. The draws depend only on the key, so every task can draw them all and pick its own:

```python
import pickle
import sys

from virgil.ensemble import draw_groups, reference_starts, run_group

task = int(sys.argv[1])
draws = draw_groups(data, 200, jax.random.PRNGKey(1), spec)
starts = reference_starts(data, True, spec.starts)
group = run_group(data, draws[task], starts=starts)
with open(f"group_{task:03d}.pkl", "wb") as f:
    pickle.dump(group, f)
```

and then, in one more job,

```python
from virgil.ensemble import combine

groups = [pickle.load(open(f"group_{i:03d}.pkl", "rb")) for i in range(200)]
result = combine(data, groups, spec=spec)
```

Group tasks that share a geometry each compile it once. JAX's persistent compilation cache can share those compilations between tasks.

## Summary

- **`ensemble`** draws regularizer families, weights, pixel sizes, fields and starts, fits each group as an L-curve, and selects and averages the members (PYRA and MYTHRA, Drevon et al. 2026).
- **Selection** keeps each group's L-curve window, drops members that fit any dataset badly and χ² outliers, and adds members to the mean only while no dataset's χ² rises.
- **The result** is a mean image, a per-pixel standard deviation across the kept members, and the raw χ² per data point of the mean on each dataset.
- **Compilation** is per geometry and family, not per fit; on a cluster, use `draw_groups`, `run_group` and `combine`.
