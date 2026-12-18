<!-- AUTO-GENERATED FROM notebooks/imaging_sampling.ipynb by scripts/sync_tutorial_docs.py. -->
# Imaging, part 5: sampling the posterior

Parts 2–4 found one image, the maximum a posteriori (MAP), which doesn't say how sure we should be of any feature in it: is that knot real, or is the gap in the ring significant? Answering that needs the **posterior**, the distribution of images consistent with the data and the prior. This part draws images from it with numpyro's No-U-Turn Sampler (NUTS) and maps their **mean** and **standard deviation**, pixel by pixel.

The Gaussian-process prior of part 3 makes this practical. Its latents have standard-normal priors, so the posterior is smooth, and Gaussian only close to the MAP. Sampling an image of thousands of pixels is still slow if done naively, because the data pin down some directions in image space far more tightly than others. The remedy is to give NUTS the shape of the posterior in advance, through `gauss_newton_mass`, and that is the main idea of this part.

Sampling needs float64, so the first cell switches it on.

```python
import sys
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import matplotlib.pyplot as plt
import numpy as onp
import numpyro.distributions as dist
from numpyro.diagnostics import effective_sample_size
from numpyro.infer import MCMC, NUTS, init_to_value

repo_root = Path.cwd()
if not (repo_root / "src").exists():
    repo_root = repo_root.parent
if str(repo_root / "src") not in sys.path:
    sys.path.insert(0, str(repo_root / "src"))

from virgil.coverage import ami_grid_record
from virgil.fields import GaussianField
from virgil.fitting import fit, gauss_newton_mass
from virgil.imaging import beam, image_priors, starting_image
from virgil.likelihood import numpyro_model
from virgil.models import Image, PointSource, System
from virgil.oidata import OIData
from virgil.plotting import plot_model, plot_residual_map
from virgil.scenes import ring

# The same scene and data as parts 1-3.
template = OIData(ami_grid_record(wavelength_m=4.8e-6, rotation_deg=-6.9))
npix, pixel_scale = 64, 20.0
fov = npix * pixel_scale
truth_image = ring(npix, pixel_scale, radius_mas=240.0, width_mas=36.0, inc_deg=50.0, pa_deg=30.0, asymmetry=0.6, asymmetry_pa_deg=90.0)
truth = System(star=PointSource(), dust=Image.from_brightness(truth_image, pixel_scale, flux=0.05))
data = template.with_model(truth, key=jax.random.PRNGKey(1))
resolution = beam(data)
# rotation_deg="grid" turns the pixels to the data's uv lattice (-6.9 degrees) for the exact
# fast matrix transform; plot_model and the metrics still render them North up.
start = starting_image(data, largest_mas=fov, hole_mas=0.5 * resolution.minor_mas, rotation_deg="grid")
n, h = start.env.log_brightness.shape[0], start.env.pixel_scale_mas
print(f"{n}² = {n * n} pixels, {int(data.flatten_data()[0].size)} data")
```

```text
62² = 3844 pixels, 588 data
```

## The MAP, at the evidence's σ and ℓ

Part 3's evidence chose σ = 4 and ℓ equal to the beam's minor axis. We hold them fixed at those values, which is empirical Bayes. The free parameters are the field's latents and the image's flux, as in part 3, and `fit` finds the MAP with Levenberg–Marquardt. The sampler starts there.

```python
sigma, length = 4.0, resolution.minor_mas
field = GaussianField(onp.zeros((n, n)), sigma, length, mean=onp.asarray(start.env.brightness))
scene = System(star=PointSource(), env=Image(field, h, support=start.env.support, flux=start.env.flux, rotation_deg=start.env.rotation_deg))
priors = image_priors(scene) | {"env.flux": dist.LogUniform(1e-3, 2.0)}
result = fit(scene, priors, data)
print(f"MAP: converged {result.info['converged']} in {result.info['steps']} steps; chi2 per point {result.info['chi2_red']:.2f}; flux {float(result.values['env.flux']):.4f} (truth 0.05); σ = {sigma}, ℓ = {length:.0f} mas")
```

```text
MAP: converged True in 45 steps; chi2 per point 0.95; flux 0.0507 (truth 0.05); σ = 4.0, ℓ = 131 mas
```

## Why plain NUTS is slow, and the mass matrix that fixes it

NUTS simulates a particle sliding on the surface of the negative log posterior. Its step size must suit the posterior's narrowest direction: a combination of latents fixed tightly by the data, or the image's flux, which is measured to about 1%. Its trajectory must also cross the widest direction: latents the data barely touch, which keep their unit prior width. With 588 precise data, the ratio of the two widths is in the hundreds, and NUTS runs to its limit of 1023 steps per draw. On this scene that took 4 minutes on an A100 GPU, and about 20 on a laptop.

The **mass matrix** fixes this by rescaling the space before the particle moves. If its inverse equals the posterior covariance, every direction has unit width, and short trajectories suffice. Near the MAP the posterior is close to a Gaussian whose precision is the Gauss–Newton matrix JᵀJ, where J is the Jacobian of the whitened residuals (the data's and the priors') with respect to the sampled coordinates. `gauss_newton_mass` computes (JᵀJ)⁻¹ at the MAP and returns NUTS's arguments. It switches off NUTS's own estimate of the mass matrix during warmup, because a covariance estimated from a few hundred draws in thousands of dimensions is far worse.

This is why σ and ℓ are fixed here: JᵀJ depends on them, so a matrix computed at one σ and ℓ fits badly when they move.

```python
mcmc = MCMC(
    NUTS(numpyro_model(result.model, priors, data, flat_coordinates=True), init_strategy=init_to_value(values=result.values), **gauss_newton_mass(scene, priors, data, result.values, flat_coordinates=True)),
    num_warmup=300,
    num_samples=300,
    progress_bar=False,
)
mcmc.run(jax.random.PRNGKey(0), extra_fields=("num_steps", "diverging"))
samples = mcmc.get_samples()
steps = onp.asarray(mcmc.get_extra_fields()["num_steps"])
print(f"300 warmup + 300 draws; median {onp.median(steps):.0f} leapfrog steps per draw (at most 1023); {int(mcmc.get_extra_fields()['diverging'].sum())} divergences")
```

```text
300 warmup + 300 draws; median 63 leapfrog steps per draw (at most 1023); 0 divergences
```

## Are the draws trustworthy?

Successive NUTS draws are correlated, so 300 draws are worth fewer independent ones. The **effective sample size** (ESS) measures how many; a few hundred is ample for a mean and a standard deviation. Here it is computed for the flux and for every latent. NUTS draws can be anticorrelated, so the ESS can exceed the number of draws.

```python
flux = onp.asarray(samples["env.flux"])
latent = onp.asarray(samples["env.log_brightness.latent"]).reshape(len(flux), -1)
ess = effective_sample_size(latent[None])
low, mid, high = onp.percentile(flux, [5, 50, 95])
print(f"flux {mid:.4f} (90%: {low:.4f}–{high:.4f}; truth 0.05), ESS {float(effective_sample_size(flux[None])):.0f}; latent ESS: 5th percentile {onp.percentile(ess, 5):.0f}, median {onp.median(ess):.0f} of 300")
```

```text
flux 0.0507 (90%: 0.0503–0.0512; truth 0.05), ESS 247; latent ESS: 5th percentile 240, median 346 of 300
```

## The posterior mean and standard deviation

Each draw is a complete image: a brightness distribution and its flux. Rendering them all gives the posterior mean, a better summary than the MAP because it averages over the images the data allow, and the standard deviation of each pixel.

The third panel is new compared with parts 2–4. With a standard deviation, the difference between the mean and the truth can be shown as a **z-score**, the difference in units of the uncertainty. If the uncertainties are honest, it should look like noise of order one with no structure. Pixels where the posterior has almost no flux, outside the ring and under the star, have almost no spread and are left blank.

The standard-deviation map looks like the mean because the field is in log-brightness. Its uncertainty is fractional, so the absolute spread follows the brightness, and the bright knots on the ring are the most uncertain in absolute terms. The z-scores are mostly within ±1 and show no structure following the ring, which is what honest uncertainties look like. A few pixels at the faint south-western edge reach about −2.5, where the mean is slightly fainter than the truth.

```python
# render() gives a unit-sum image, so scale each draw by its sampled flux.
images = onp.stack([float(f) * onp.asarray(result.model.set("env.log_brightness.latent", z).env.render(npix, fov)) for z, f in zip(samples["env.log_brightness.latent"], samples["env.flux"])])
mean, std = images.mean(0), images.std(0)
fig, axes = plt.subplots(1, 3, figsize=(16, 4.4))
plot_model(Image.from_brightness(mean, pixel_scale, flux=float(mean.sum())), fov_mas=fov, npix=npix, ax=axes[0], title="posterior mean", beam=resolution)
plot_model(Image.from_brightness(std, pixel_scale, flux=float(std.sum())), fov_mas=fov, npix=npix, ax=axes[1], title="posterior standard deviation", beam=resolution)
plot_residual_map(mean - 0.05 * truth_image, fov_mas=fov, sigma=onp.where(std > 0.05 * std.max(), std, onp.nan), ax=axes[2], title="(mean − truth) / standard deviation")
plt.tight_layout()
plt.show()
```

![imaging_sampling output 10.1](generated/imaging_sampling_cell010_out01.png)

The same draws as a diagnostic, in the layout of part 3's prior figure. The top row shows two posterior draws and the per-pixel S/N, the posterior mean over the standard deviation; the beam is drawn in the corner. Below, a hundred cuts through the draws along the ring's major and minor axes are shown in log₁₀ brightness relative to the true peak, with the truth dashed. The cuts follow the truth where the data constrain it and fan out in the faint wings.

The S/N is a **per-pixel brightness** S/N, not a detection significance. The ring is plainly detected, but each pixel's log-brightness is uncertain by order one, so per-pixel S/N stays at most about two even on the ring. Smoothing by the beam would raise it only a little.

```python
from virgil.plotting import plot_field_draws

plot_field_draws(images=images, pixel_scale_mas=pixel_scale, truth=truth_image, snr=True, beam=resolution, axes_pa=((30, "major axis"), (120, "minor axis")), title="NUTS posterior draws of the ring")
plt.show()
```

![imaging_sampling output 12.1](generated/imaging_sampling_cell012_out01.png)

## What about σ and ℓ?

Holding σ and ℓ at the evidence's choice ignores their own uncertainty. Part 3's evidence grid shows how much that matters: if neighbouring σ and ℓ have nearly the same evidence, images drawn at either would do as well. You can sample them too. Give them priors (they are scales, so log-uniform on stated bounds) and run plain NUTS without `gauss_newton_mass`, whose matrix would be wrong as they move. On this scene that took about 4 minutes on an A100 GPU, and gave σ = 3–10 and ℓ = 80–340 mas (90% intervals), consistent with the evidence's choice. Run it on a GPU.

**The evidence grid's weights failed a controlled check.** [`evidence_weights`][virgil.imaging.evidence_weights], [`hyper_weights`][virgil.ensemble.hyper_weights] and [`hyper_samples`][virgil.ensemble.hyper_samples] (provisional, INLA-style) were compared with joint NUTS on σ and ℓ for this scene in a pre-registered check ([`gp_hyper_weights_vs_nuts`](https://github.com/benjaminpope/virgil-validation/tree/main/results/gp_hyper_weights_vs_nuts) in virgil-validation). They failed on all six registered quantiles (the 16, 50 and 84% points of log σ and log ℓ, tolerance 0.15): on a dense 41 × 41 grid the median σ is 4.1 against NUTS's 7.5, and the median ℓ 17 against 211 mas. They put 59% of their weight on the lowest-ℓ row, 16 mas, below the 21 mas pixel, where NUTS has none. NUTS chains started there leave it during warm-up and join the main chains, so a missed mode is not supported. Do not use the weights for uncertainties, and take NUTS as the reference.

**Laplace draws are rough here.** At σ = 4.1 and ℓ = 131 mas, the median raw χ² per datum of [`laplace_samples`][virgil.imaging.laplace_samples] draws is 5.7 (5–95%: 1.45 to 555), against 0.955 at the MAP, and the pixel standard deviations from `hyper_samples` are a median 8.6 times NUTS's. `laplace_samples` now returns each draw's χ² and warns when the draws misfit more than the Gaussian predicts. Take pixel uncertainties from NUTS.

The check supports, but does not establish, that the Laplace evidence is biased high at sub-pixel ℓ: the Laplace gradient of log Z in ln ℓ there is about −20 against NUTS's +1.9 ± 3.4. It does not explain why the Gaussian also fails at the NUTS median. Cutting both arms, after the result was seen (post hoc), to ℓ ≥ 131 mas still leaves the weights 0.12 to 0.24 nat low, and to ℓ ≥ 42 mas (two pixels) 0.43 to 0.77 nat low.

## Ensembles are not posteriors

[Part 7](imaging_ensemble.md) averages many regularized reconstructions with different regularizers, weights, pixels and fields, and also gives a per-pixel standard deviation. That spread measures how much the image depends on those choices, not the noise in the data: it can be large for noiseless data and small for noisy data that every regularizer smooths alike. The posterior standard deviation here is the reverse: the uncertainty from the noise, for one prior. A feature that is significant here but missing from many ensemble members depends on the prior.

## Summary
- **NUTS on a Gaussian-field image** samples the field's standard-normal latents with `numpyro_model`, starting at the MAP from `fit`.
- **Large images need a mass matrix.** `gauss_newton_mass` turns the MAP's Gauss–Newton curvature into a dense mass matrix. On this 62² image it cut the cost from 1023 to tens of leapfrog steps per draw. Use it with σ and ℓ fixed, and keep every sampled parameter, flux included, in `priors`.
- **The posterior mean and standard deviation** summarize the image and its uncertainty pixel by pixel, and make residuals into z-scores.
