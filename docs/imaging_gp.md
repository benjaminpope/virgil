<!-- AUTO-GENERATED FROM notebooks/imaging_gp.ipynb by scripts/sync_tutorial_docs.py. -->
# Imaging, part 3: a Gaussian-process prior

Part 2 reconstructed the ring with maximum entropy, a penalty whose weight had to be swept and chosen. This part uses a **Gaussian-process (GP) prior** instead. The log-brightness of the image is modelled as a smooth random field about a template image, with two physical hyperparameters:
- **σ**, how far the log-brightness may wander from the template;
- **ℓ**, the correlation length: how far apart two pixels must be before they vary independently.

This has three advantages:
1. **The MAP is a least-squares fit.** virgil writes the field in whitened form, so the prior on its coefficients is a standard normal and becomes ordinary residuals. `fit` then uses Levenberg–Marquardt, which converges in a few dozen steps.
2. **The hyperparameters come from the data.** The **Bayesian evidence**, the probability of the data with the image integrated over, ranks pairs of σ and ℓ. There is no L-curve to read.
3. **The error bars can be checked.** The same machinery re-estimates whether they are too large or too small.

```python
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as onp
import numpyro.distributions as dist

repo_root = Path.cwd()
if not (repo_root / "src").exists():
    repo_root = repo_root.parent
if str(repo_root / "src") not in sys.path:
    sys.path.insert(0, str(repo_root / "src"))

from virgil.coverage import ami_grid_record
from virgil.fields import GaussianField
from virgil.fitting import fit
from virgil.imaging import MaxEntropy, beam, error_scale, image_priors, l_curve, log_evidence, starting_image
from virgil.models import Image, PointSource, System
from virgil.oidata import OIData
from virgil.plotting import plot_model, plot_residual_map
from virgil.scenes import ring

# The same scene and data as parts 1 and 2.
template = OIData(ami_grid_record(wavelength_m=4.8e-6, rotation_deg=-6.9))
npix, pixel_scale = 64, 20.0
fov = npix * pixel_scale
truth_image = ring(npix, pixel_scale, radius_mas=240.0, width_mas=36.0, inc_deg=50.0, pa_deg=30.0, asymmetry=0.6, asymmetry_pa_deg=90.0)
truth = System(star=PointSource(), dust=Image.from_brightness(truth_image, pixel_scale, flux=0.05))
data = template.with_model(truth, key=jax.random.PRNGKey(1))
resolution = beam(data)

# starting_image supplies the grid, the hole under the star, the flux, and a
# Gaussian template for the field to vary about. rotation_deg="grid" turns the
# pixels to the data's uv lattice (-6.9 degrees) for the exact fast matrix transform;
# plot_model and the metrics still render them North up.
start = starting_image(data, largest_mas=fov, hole_mas=0.5 * resolution.minor_mas, rotation_deg="grid")
n, h = start.env.log_brightness.shape[0], start.env.pixel_scale_mas
gaussian_template = onp.asarray(start.env.brightness)
print(f"{n}² pixels of {h:.1f} mas; beam {resolution.major_mas:.0f} × {resolution.minor_mas:.0f} mas")
```

```text
62² pixels of 20.9 mas; beam 154 × 131 mas
```

## What the prior looks like

`GaussianField(latent, sigma, length_mas, mean=template)` writes the log-brightness as

$$\eta = \log\left(\frac{\mu}{\max\mu} + \epsilon\right) + \mathrm{IDCT}\left[\sqrt{S}\odot z\right].$$

- **μ** is the template: here `starting_image`'s Gaussian.
- **IDCT** is the inverse cosine transform, which diagonalizes the Laplacian with reflecting edges.
- **S** is a Matérn-like spectrum, S ∝ (1/ℓ² + k²)⁻², scaled so that the field's variance is σ².
- **z** are the latents, with standard-normal priors.

Setting z = 0 gives the template, and z drawn from the prior gives an image from the prior. Below are prior draws with the same latents at three correlation lengths: short ℓ gives speckle, long ℓ gives broad clumps. Exponentiating the field makes the bright parts dominate.

```python
latent = jax.random.normal(jax.random.PRNGKey(0), (n, n))
fig, axes = plt.subplots(1, 4, figsize=(16, 4))
plot_model(Image(GaussianField(onp.zeros((n, n)), mean=gaussian_template), h, rotation_deg=start.env.rotation_deg), fov_mas=fov, npix=npix, ax=axes[0], title="template (z = 0)")
for ax, length in zip(axes[1:], (40.0, 100.0, 250.0)):
    draw = Image(GaussianField(latent, sigma=1.0, length_mas=length, mean=gaussian_template), h, rotation_deg=start.env.rotation_deg)
    plot_model(draw, fov_mas=fov, npix=npix, ax=ax, title=f"a draw, σ = 1, ℓ = {length:.0f} mas")
plt.tight_layout()
plt.show()
```

![imaging_gp output 4.1](generated/imaging_gp_cell004_out01.png)

The same prior as a diagnostic. The top row shows three draws and the bottom a hundred cuts through them, one in bold. In the isotropic prior (σ = 2, ℓ = 3 mas) a row and a column wiggle alike. Give ℓ a pair, `(ℓ_row, ℓ_col)`, and the field is stretched along the vertical axis. The cuts along the two axes, the kernel's principal axes, now have visibly different correlation lengths.

```python
from virgil.plotting import plot_field_draws

for length, name in ((3.0, "isotropic, length 3 mas"), (jnp.array([8.0, 1.5]), "anisotropic, length (8, 1.5) mas")):
    prior = GaussianField(jnp.zeros((64, 64)), sigma=2.0, length_mas=length)
    plot_field_draws(prior, 0.5, jax.random.PRNGKey(0), n=300, title=f"GP prior, σ = 2, {name}")
    plt.show()
```

![imaging_gp output 6.1](generated/imaging_gp_cell006_out01.png)

![imaging_gp output 6.2](generated/imaging_gp_cell006_out02.png)

## One MAP fit

The GP image replaces the pixel image of part 2. `image_priors` now gives the field's latents standard-normal priors and needs no regularizer, because the prior is the regularizer. Every term of the loss is then a least-squares residual, so `fit` uses Levenberg–Marquardt (LM). The image's flux is fitted too.

Here is one fit, at σ = 2 and ℓ = half the beam's minor axis.

```python
def gp_scene(sigma, length):
    field = GaussianField(onp.zeros((n, n)), sigma, length, mean=gaussian_template)
    return System(star=PointSource(), env=Image(field, h, support=start.env.support, flux=start.env.flux, rotation_deg=start.env.rotation_deg))


flux_prior = {"env.flux": dist.LogUniform(1e-3, 2.0)}
scene = gp_scene(2.0, 0.5 * resolution.minor_mas)
one = fit(scene, image_priors(scene) | flux_prior, data)
print(f"{one.info['method']}: converged {one.info['converged']} in {one.info['steps']} steps; chi2 per point {one.info['chi2_red']:.3f}; flux {float(one.values['env.flux']):.4f} (truth 0.05)")
```

```text
lm: converged True in 43 steps; chi2 per point 1.033; flux 0.0503 (truth 0.05)
```

## Choosing σ and ℓ from the evidence

`log_evidence(model, data)` is the Laplace approximation to the evidence at a MAP fit:

$$\log Z \approx -\tfrac{1}{2}\chi^2 - \tfrac{1}{2}|z|^2 - \tfrac{1}{2}\log\det\left(I + J^\top J\right).$$

- The first term rewards fitting the data.
- The second penalizes latents that wander from the prior.
- The third is the Occam factor, which penalizes a prior so loose that the data must pin down many parameters. Here J is the Jacobian of the whitened residuals with respect to the latents.

Passing `priors=` with the fit result makes `log_evidence` marginalize the flux in the Laplace approximation, through its log prior density and its block of $J^\top J$; without it the flux stays at its MAP, which gives a profile likelihood in the flux. `virgil.ensemble.evidence_grid` does the same.

The pair with the largest evidence wins. ℓ is gridded in units of the beam, so the same grid suits any data, and each fit starts from the previous one. The grid is wide enough that the maximum lies inside it; if it falls on an edge, extend the grid in that direction. Expect a ridge rather than a sharp peak: a larger σ trades against a longer ℓ, because both let the field carry more structure.

```python
lengths = [f * resolution.minor_mas for f in (0.25, 0.5, 1.0, 2.0)]
sigmas = [1.0, 2.0, 4.0, 8.0]
log_z, gp, previous = onp.zeros((4, 4)), {}, None
for i, length in enumerate(lengths):
    for j, sigma in enumerate(sigmas):
        scene = gp_scene(sigma, length)
        gp[i, j] = previous = fit(scene, image_priors(scene) | flux_prior, data, init=None if previous is None else previous.values)
        log_z[i, j] = log_evidence(gp[i, j], data, priors=image_priors(scene) | flux_prior)
best = onp.unravel_index(onp.argmax(log_z), log_z.shape)

fig, ax = plt.subplots(figsize=(5.5, 4))
im = ax.imshow(log_z - log_z.max(), origin="lower", cmap="viridis", aspect="auto")
ax.set(xticks=range(4), xticklabels=sigmas, yticks=range(4), yticklabels=[f"{l:.0f}" for l in lengths], xlabel="σ", ylabel="ℓ (mas)", title="log evidence − max")
middle = 0.5 * (log_z - log_z.max()).min()
for (a, b), value in onp.ndenumerate(log_z - log_z.max()):
    ax.text(b, a, f"{value:.0f}", ha="center", va="center", color="k" if value > middle else "w")
ax.plot(best[1], best[0], "wx", ms=12, mew=2)
plt.colorbar(im, ax=ax)
plt.show()
print(f"best: σ = {sigmas[best[1]]}, ℓ = {lengths[best[0]]:.0f} mas; all fits converged: {all(r.info['converged'] for r in gp.values())}")
```

![imaging_gp output 10.1](generated/imaging_gp_cell010_out01.png)

```text
best: σ = 4.0, ℓ = 131 mas; all fits converged: True
```

The best grid point ignores the rest of the grid. To average over it instead, `evidence_weights(log_z, lengths, sigmas)` turns the log evidences into weights, integrating over log ℓ and log σ with the trapezoid rule (a log-uniform prior on each), which is the prior-times-evidence weighting of integrated nested Laplace approximations (Rue, Martino & Chopin 2009). The weighted intervals below read off how well the data pin each hyperparameter, but this 4 × 4 grid is too coarse for them to be trusted: the largest weight is 0.66, and refining the grid twice around its best point, by the rule of `EnsembleSpec.gp_refine` (see [part 7](imaging_ensemble.md); not run here), moves the median ℓ from 117 to 82 mas (83 after one round). The lower end of its interval is then 34 mas, next to the grid's smallest ℓ of 33 mas (and at it after one round). Treat the printed intervals as set by the grid. The ensemble's quoted intervals and weights also shift with hardware and precision: the median ℓ of this same block has come out at 117 mas (as printed below), 107 mas (a cluster GPU), 130 mas (a Mac CPU in float32) and 87 mas (a Mac CPU in float64). The smoothness `order` can be scanned and weighted too, but it is not a scale, so give it its own flag: `evidence_weights(log_z, lengths, sigmas, orders, log=(True, True, False))`, with each fit built with `GaussianField(..., order=order)`. These weights are experimental and failed a controlled check against joint NUTS on this scene ([`gp_hyper_weights_vs_nuts`](https://github.com/benjaminpope/virgil-validation/tree/main/results/gp_hyper_weights_vs_nuts) in virgil-validation). On a dense 41 × 41 grid they missed all six registered quantiles (the 16, 50 and 84% points of log σ and log ℓ): the median σ is 4.1 against NUTS's 7.5, and the median ℓ 17 against 211 mas. They put 59% of their weight on the lowest-ℓ row, 16 mas, below the 21 mas pixel, where NUTS has none; NUTS chains started there leave it during warm-up. Do not use them for uncertainties; NUTS ([part 5](imaging_sampling.md#what-about-and-l)) is the reference.

```python
from virgil.imaging import evidence_weights

weights = evidence_weights(log_z, lengths, sigmas)


def interval(weights, values, axis):
    """5, 50 and 95% points of the marginal over one axis, interpolated in log value."""
    marginal = weights.sum(axis=1 - axis)
    cdf = onp.cumsum(marginal) - 0.5 * marginal
    return [float(onp.exp(onp.interp(q, cdf, onp.log(values)))) for q in (0.05, 0.5, 0.95)]


for name, values, axis in (("σ", sigmas, 1), ("ℓ (mas)", lengths, 0)):
    low, mid, high = interval(weights, values, axis)
    print(f"{name}: {low:.3g} to {high:.3g} (median {mid:.3g})")
print(f"largest weight {weights.max():.2f}, at the best point: {onp.unravel_index(weights.argmax(), weights.shape) == best}")
```

```text
σ: 2.15 to 8 (median 4.28)
ℓ (mas): 37.9 to 262 (median 117)
largest weight 0.66, at the best point: True
```

## Are the error bars right?

The evidence, like the discrepancy principle, trusts the error bars. `error_scale(model, data)` checks them by treating the noise level as one more hyperparameter. Maximizing the evidence over it gives MacKay's re-estimate:

$$s^2 = \frac{\chi^2}{N - \gamma}, \qquad \gamma = \sum_i \frac{\lambda_i / s^2}{1 + \lambda_i / s^2}.$$

Here λᵢ are the eigenvalues of JᵀJ with the quoted errors, so λᵢ/s² are those with the rescaled ones, and γ is the effective number of parameters the data measure. Each one absorbs a datum's worth of scatter, so honest error bars give χ² ≈ N − γ rather than N, and s ≈ 1. Since γ depends on s, `error_scale` solves the equation for s.

These simulated data have honest errors. For contrast, the same truth is also simulated with only half as much noise as the error bars claim, like overestimated errors on real data. Rescaling those data by s (`OIData.with_error_scale`) and refitting brings the estimate back to about one. The derivation above is MacKay (1992); see [`error_scale`][virgil.imaging.error_scale] for the call. An `s` much greater than 1 means the model is failing, not that the noise is underestimated: unmodelled structure is absorbed into `s`, so fix the model before rescaling.

The fit holds the latents at their MAP, so one call is a step, not the answer: rescale, refit and call again until s settles at 1, the maximum of the Laplace evidence. A call that does not converge also returns 1, with a warning, and so does a group with under one effective degree of freedom, whose scale the data do not determine; look for those warnings before stopping. Calibration gains, closure-phase offsets and the nuisances of extra blocks (a finite `prior_width` or nuisance modes) add covariance that s does not multiply: `error_scale` marginalizes them at their stated widths and scales the rest. This weighting is experimental until it has been validated. It linearizes the gains about the fitted model (gain columns are linear in log-gain, so good for small widths) and takes closure offsets in the small-phase approximation (below about 0.3 rad).

V² and closure phases do not change when every source moves together, so with all positions free that shift is not a fitted parameter, and `error_scale` and [`rescale_errors`][virgil.detection.rescale_errors] do not count it. Stored (u, v) do not sum to exactly zero around a triangle, so to tell this apart they are moved to the nearest values that do, for this count only. A DISCO or kernel-phase operator leaves no triangles to close, so the shift may then be counted although the data barely see it: with these data, fix one component's position. Both functions warn that the scale may be miscounted when some combination of the free parameters is barely measured, but they miss some such cases.

```python
best_scene = gp_scene(sigmas[best[1]], lengths[best[0]])
best_fit = gp[best]
print(f"honest errors: s = {error_scale(best_fit, data, priors=image_priors(best_scene) | flux_prior):.2f}")

overstated = template.with_model(truth, key=jax.random.PRNGKey(1), noise_scale=0.5)
first = fit(best_scene, image_priors(best_scene) | flux_prior, overstated)
s = error_scale(first, overstated, priors=image_priors(best_scene) | flux_prior)
rescaled = overstated.with_error_scale(s)
second = fit(best_scene, image_priors(best_scene) | flux_prior, rescaled)
print(f"errors overstated twofold: chi2 per point {first.info['chi2_red']:.2f}, s = {s:.2f}; after rescaling, s = {error_scale(second, rescaled, priors=image_priors(best_scene) | flux_prior):.2f}")
```

```text
honest errors: s = 1.04
```

```text
errors overstated twofold: chi2 per point 0.26, s = 0.53; after rescaling, s = 0.98
```

## The GP image against maximum entropy

Here are the GP image at the evidence's σ and ℓ and the maximum-entropy image of part 2 at its discrepancy weight, each with the beam shaded, and below them their signed differences from the truth. They are MAP images, so the differences are not z-scores. On this well-sampled AMI scene the two are about equally good. The GP prior's advantages are speed and the principled choice of its hyperparameters; on sparser long-baseline data it also gives higher fidelity (see `notebooks/mwe/mwe_gaussian_field.ipynb`).

```python
def ncc(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float(jnp.sum(a * b) / jnp.sqrt(jnp.sum(a * a) * jnp.sum(b * b)))


mem_start = starting_image(data, largest_mas=fov, hole_mas=0.5 * resolution.minor_mas, rotation_deg="grid")
curve = l_curve(mem_start, image_priors(mem_start) | flux_prior, data, MaxEntropy(1.0, path="env"), jnp.logspace(3.5, 1.0, 6), max_steps=200_000)
mem = curve.results[int(jnp.argmin(jnp.abs(jnp.log(curve.weights) - jnp.log(curve.discrepancy()))))]

fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
plot_model(truth.dust, fov_mas=fov, npix=npix, ax=axes[0, 0], title="truth")
axes[1, 0].axis("off")
for column, (name, r) in enumerate([(f"GP: σ = {sigmas[best[1]]}, ℓ = {lengths[best[0]]:.0f} mas", best_fit), ("maximum entropy (part 2)", mem)], start=1):
    image = r.model.env.render(npix, fov)
    plot_model(r.model.env, fov_mas=fov, npix=npix, ax=axes[0, column], title=f"{name}: NCC {ncc(image, truth_image):.2f}", beam=resolution)
    plot_residual_map(image - truth_image, fov_mas=fov, ax=axes[1, column], title=name.split(":")[0] + " − truth")
plt.tight_layout()
plt.show()
```

![imaging_gp output 16.1](generated/imaging_gp_cell016_out01.png)

## Summary

A Gaussian-process prior makes image reconstruction a well-posed Bayesian problem:
- **A field object.** `GaussianField` makes the log-brightness a smooth random field about a template. With `image_priors`' standard-normal latents, the MAP is a fast Levenberg–Marquardt fit.
- **Hyperparameters from the data.** `log_evidence` ranks σ and ℓ, and gridding ℓ in units of the beam keeps the grid sensible for any data.
- **A check on the error bars.** `error_scale` estimates how wrong they are, and `OIData.with_error_scale` corrects them before the hyperparameters are chosen.

The same parameterization suits sampling the posterior with numpyro's NUTS (`likelihood.numpyro_model`), which gives uncertainty maps and z-score residuals. Part 4 puts a GP image next to other analytic components, a ring around a binary star.
