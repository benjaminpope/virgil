<!-- AUTO-GENERATED FROM notebooks/gp_and_ift.ipynb by scripts/sync_tutorial_docs.py. -->
# Gaussian-process priors and information field theory

virgil's Gaussian-process (GP) image prior, [`GaussianField`][virgil.fields.GaussianField], takes its main ideas from information field theory (IFT), developed by Torsten Enßlin's group and implemented in their package NIFTy. IFT casts Bayesian inference on fields in the language of statistical field theory (Hamiltonian, propagator, source, free energy), which connects it to physics methods such as perturbation theory and extends naturally to non-Gaussian, nonlinear problems. For Gaussian priors, though, many of its objects are those of Gaussian-process regression under other names (e.g. Rasmussen & Williams 2006), and a reader fluent in one vocabulary can struggle to recognize the same ideas in the other. This page translates between them, for readers who know GPs and want to follow the IFT papers, and for those who met IFT first. It covers:

1. what virgil does, in GP terminology;
2. a dictionary from IFT terms to GP terminology, with the corresponding virgil code;
3. where virgil differs from NIFTy;
4. what to read next.

For a worked example, see [Imaging, part 3](imaging_gp.md).

**In brief.** virgil puts a Gaussian-process prior on the logarithm of the image's brightness. Its covariance is a Matérn-like kernel with an amplitude σ and a correlation length ℓ in milliarcseconds, applied cheaply in the image's cosine (DCT) basis, where it is diagonal. The fitted parameters are standard-normal latents that this covariance maps to the image, and σ and ℓ are chosen by maximizing the Bayesian evidence. In IFT's words: a "signal field" with a "power spectrum", in "standardized coordinates", with hyperparameters from the "partition function".

## What virgil does

### The image

An [`Image`][virgil.models.Image] has a log-brightness $\eta_i$ in each pixel $i$. The pixel fluxes are

$$b_i = F \, \frac{e^{\eta_i}}{\sum_j e^{\eta_j}},$$

the softmax of η over the pixels in the image's support, where F is the total flux (the `flux` parameter). So every pixel is positive whatever η is, and adding the same constant to every $\eta_i$ leaves the image unchanged.

### The prior

`GaussianField` makes η a Gaussian process about a template image μ:

$$\eta \sim \mathcal{N}\left(\log\left(\frac{\mu}{\max\mu} + \epsilon\right),\ \Sigma\right).$$

The template μ is any positive image you supply (`mean`), such as a Gaussian of roughly the right size; ε (`mean_floor`, default $10^{-3}$) keeps the logarithm finite where it is zero. With no template the prior mean is zero, a flat image.

The covariance Σ is **approximately stationary**: away from the edges, the covariance of two pixels' log-brightness depends only on their separation. Near the edges it departs from this, because the edges reflect (see below). Its two hyperparameters are both defined in the image:

- **σ** (`sigma`) is the typical departure of η from the template, in log-brightness: σ² is the variance of η averaged over pixels. A departure of 1 changes a pixel's relative brightness by a factor of e ≈ 2.7.
- **ℓ** (`length_mas`) is the correlation length in milliarcseconds. Pixels much closer than ℓ brighten and fade together; pixels much farther apart vary independently.

The kernel is close to Matérn (the next section explains the difference). ℓ is the Matérn length scale 1/κ, not the separation at which the correlation falls to 1/e: for the default `order=2`, the continuum correlation is about 0.6 at ℓ, 0.3 at 2ℓ and 0.1 at 3ℓ. A prior with ℓ below the interferometer's resolution allows structure the data cannot constrain; the evidence (below) decides.

Here is what that means for images. Each figure shows three draws from the prior, with σ = 1 and no template, and below them cuts through a hundred draws of η along the central column and row (draw 1 in bold).

??? note "Imports and setup"

    ```python
    import sys
    from pathlib import Path

    import jax
    import jax.numpy as jnp
    import matplotlib.pyplot as plt

    repo_root = Path.cwd()
    if not (repo_root / "src").exists():
        repo_root = repo_root.parent
    if str(repo_root / "src") not in sys.path:
        sys.path.insert(0, str(repo_root / "src"))

    from virgil.fields import GaussianField
    from virgil.plotting import plot_field_draws

    # Prior draws on a 64 x 64 grid of 0.5 mas pixels, all from the same latents z.
    h, key = 0.5, jax.random.PRNGKey(0)


    def prior(length_mas, order=2):
        return GaussianField(
            jnp.zeros((64, 64)), sigma=1.0, length_mas=length_mas, order=order
        )
    ```

```python
for length in (1.0, 6.0):
    plot_field_draws(prior(length), h, key, title=rf"σ = 1, $\ell$ = {length:g} mas")
    plt.show()
```

![gp_and_ift output 3.1](generated/gp_and_ift_cell003_out01.png)

![gp_and_ift output 3.2](generated/gp_and_ift_cell003_out02.png)

The two figures share their latents z, so the bright patches sit in the same places. At ℓ = 1 mas the image is mottled pixel to pixel; at ℓ = 6 mas it is a few broad patches and the cuts wander slowly. The brightest patches often lie at the edges, where the reflecting boundary (below) raises the variance.

ℓ can also be a pair, `(ℓ_row, ℓ_col)`: correlated over ℓ_row down each column and over ℓ_col along each row.

```python
plot_field_draws(
    prior(jnp.array([8.0, 1.5])), h, key,
    title=r"σ = 1, ($\ell_\mathrm{row}$, $\ell_\mathrm{col}$) = (8, 1.5) mas",
)
plt.show()
```

![gp_and_ift output 5.1](generated/gp_and_ift_cell005_out01.png)

The draws are streaks running north–south, and the cut along the vertical axis is smoother than the cut along the horizontal.

### Computing with it

An n × m image has nm pixels, so Σ is an nm × nm matrix, expensive to store and more so to invert. A stationary covariance is diagonal in a Fourier basis, and virgil's nearly stationary one is exactly diagonal in a cosine basis. Its diagonal there is the **power spectrum**, the Fourier transform of the kernel.

virgil uses the cosine transform (DCT-II) rather than the FFT. This is virgil's own choice: the DCT-II is the eigenbasis of the second difference with reflecting edges (Strang 1999, SIAM Review 41, 135), and the Matérn-like spectrum is the SPDE/GMRF form of Lindgren, Rue & Lindström (2011), see below. The IFT papers and NIFTy use the FFT, and NIFTy.re's tutorials use the Hartley transform, which maps real functions to real functions and is built from the same periodic DFT; none of them uses a DCT or the reflecting-Laplacian eigenvalues below. Selig et al. (2013) say only that the harmonic basis is the eigenbasis of the Laplace operator, which for flat space is the Fourier basis. The FFT treats the image as periodic, so the left edge sits next to the right edge and is strongly correlated with it. The DCT is the Fourier series of the image reflected at its edges, so opposite edges are only as correlated as their distance allows. The price is that this is the covariance of a Laplacian with reflecting (Neumann) boundaries, translation-invariant only far from the edges: near an edge a pixel is correlated with its own mirror image, so its variance is larger than the interior's: about twice along an edge and more at a corner, falling off over about ℓ. Leave a margin of a few ℓ between the source and the edge of the field. With C the orthonormal DCT matrix, the covariance is

$$\Sigma = C^\top \mathrm{diag}(S)\, C, \qquad S_{jk} \propto \left(\frac{1}{\ell^2} + \lambda_{jk}\right)^{-\mathrm{order}}.$$

Here (j, k) labels a cosine mode and $\lambda_{jk}$ is its eigenvalue of the grid's Laplacian (the discrete second derivative). For an n × m grid of pixels h mas across,

$$\lambda_{jk} = \left(\frac{2}{h}\right)^2 \left[\sin^2\frac{\pi j}{2n} + \sin^2\frac{\pi k}{2m}\right].$$

For modes much coarser than a pixel, $\lambda_{jk} \approx q^2$ with q the mode's angular wavenumber (radians per mas), and S is the continuum Matérn spectrum, $(1/\ell^2 + q^2)^{-\mathrm{order}}$. At the finest scales the sines make it differ slightly, which is why the kernel is "Matérn-like". The lattice-Laplacian form and the order-2 default are virgil's; the IFT papers give a $(1/\ell^2 + q^2)^{-1}$ spectrum, order 1 (Enßlin, Frommert & Kitaura 2009), a $q^{-2}$ one (Enßlin 2019), and NIFTy.re offers a Matérn kernel (Edenhofer et al. 2024; Guardiani et al. 2022).

[`field_spectrum`][virgil.fields.field_spectrum] makes two adjustments to S:

- **Normalization.** S is rescaled so that the pixel-averaged variance of η is σ². Because the DCT is orthonormal, the per-pixel variances sum to the sum of the $S_{jk}$.
- **The constant mode.** $S_{00}$, the variance of the mode that raises every pixel equally, is zero, because the softmax ignores it. virgil fixes this mode and sets the overall level with `flux`; Arras et al. (2019, 2021) infer it, with the log-normal or inverse-gamma hyperprior on its amplitude $A_0 = \sqrt{S_{00}}$, and Arras et al. (2022) fix the spatial zero mode and put a log-normal prior on a global flux prefactor, because it carries the overall flux.

So S is not a second prior acting "in frequency space". It is the same image-space kernel, written in the basis where its covariance is diagonal. σ sets the height of S and ℓ its knee: S is flat for q ≲ 1/ℓ and falls as $q^{-2\,\mathrm{order}}$ above it, suppressing structure finer than about ℓ.

This Fourier space belongs to the image, not to the interferometer's (u, v) plane, and the prior does not depend on which baselines were observed.

### Whitening

virgil does not fit the log-brightnesses η but **latent variables** z, one per cosine mode, each with an independent standard-normal prior. The field scales each mode by its prior standard deviation $\sqrt{S_{jk}}$ and transforms back to pixels:

$$\eta = \log\left(\frac{\mu}{\max\mu} + \epsilon\right) + C^\top\left(\sqrt{S} \odot z\right),$$

where ⊙ is elementwise multiplication. If z ~ N(0, I), η has exactly the prior above. Statisticians call this the **non-centred parameterization**; machine learning calls it **whitening**. It buys three things:

- **The MAP fit is least squares.** The prior's negative log density, $\tfrac{1}{2}\lVert z\rVert^2$, is a sum of squares like the data's $\tfrac{1}{2}\chi^2$, so [`fit`][virgil.fitting.fit] can solve the whole problem with Levenberg–Marquardt (LM) in a few dozen steps.
- **The hyperparameters leave the prior on the fitted parameters alone.** σ and ℓ appear only in the map from z to η, so sampling them together with z is practical. In the "centred" form the prior on η depends on σ and ℓ, and that coupling creates the funnels that defeat samplers.
- **Directions the data do not constrain are already well scaled.** There the posterior of z is its prior, N(0, 1), of unit width, which suits samplers such as NUTS (`likelihood.numpyro_model`).

### Choosing σ and ℓ

The **evidence**, or marginal likelihood, is the probability of the data given σ and ℓ, with the image integrated out:

$$Z(\sigma, \ell) = p(\mathrm{data} \mid \sigma, \ell) = \int p(\mathrm{data} \mid z)\, p(z)\, dz.$$

A prior too tight to fit the data scores badly, and so does one so loose that it spreads its probability over many images the data rule out. [`log_evidence`][virgil.imaging.log_evidence] evaluates it in the Laplace approximation, a Gaussian at the MAP:

$$\log Z \approx -\tfrac{1}{2}\chi^2 - \tfrac{1}{2}\lVert z\rVert^2 - \tfrac{1}{2}\log\det\left(I + J^\top J\right),$$

up to a constant shared by every σ and ℓ. At the MAP:

- χ² is the sum of the squared whitened residuals, (model − data)/error;
- $\lVert z\rVert^2$ is the prior penalty;
- J is the Jacobian of the whitened residuals with respect to z, so $J^\top J$ measures how strongly the data constrain each direction. The log-determinant is the Occam factor, penalizing a prior that leaves many directions for the data to fix.

The approximation is exact for a linear model with Gaussian noise. Maximizing Z over σ and ℓ is type-II maximum likelihood, empirical Bayes, or MacKay's evidence framework. [`error_scale`][virgil.imaging.error_scale] applies the same framework to the noise level, to check whether the error bars are too large or too small; with `by_observable=True` it gives one scale per kind of observable (V², closure phases, fluxes), for blocks mis-calibrated by different factors. You can instead give σ and ℓ priors and sample them with z.

**Identifiability.** For a Matérn field of fixed smoothness ν, dense data constrain the combination σ²/ℓ^(2ν) far better than σ and ℓ separately. Under fixed-domain (infill) asymptotics, Matérn measures with the same ν are equivalent when σ²ℓ^(−2ν) agrees, so σ and ℓ have no consistent estimators of their own while σ²ℓ^(−2ν) does (Zhang 2004, JASA 99, 250, for d ≤ 3). This is the ridge that [Imaging, part 3](imaging_gp.md) sees in the evidence: a larger σ trades against a longer ℓ. Zhang's result is for the continuum field; virgil's σ is the pixel-averaged normalization described above, so its ridge is only approximately this combination. For the default `order=2`, ν = 1 and the ridge is about σ²/ℓ². Spatial statistics handles the weak identifiability of the pair with **penalized-complexity priors** on the range and marginal standard deviation of a Matérn field, which shrink towards an infinite range and zero variance (Fuglstad, Simpson, Lindgren & Rue 2019, JASA 114, 445). They are an alternative to log-uniform hyperpriors; virgil's stated default, log-uniform priors on scales, is unchanged, and PC priors are not implemented.

**Marginalizing the hyperparameters.** Weighting the grid points by their prior times their Laplace evidence, to average over σ and ℓ instead of picking one, is the scheme of integrated nested Laplace approximations (INLA; Rue, Martino & Chopin 2009). virgil has an experimental version, which failed a controlled check against joint NUTS on the scene of [part 3](imaging_gp.md) ([`gp_hyper_weights_vs_nuts`](https://github.com/benjaminpope/virgil-validation/tree/main/results/gp_hyper_weights_vs_nuts) in virgil-validation): it missed all six registered quantiles of log σ and log ℓ (its median ℓ is 17 mas, NUTS's 211), and put most of its weight below the pixel scale, where the Laplace evidence is not validated. Do not use the weights for uncertainties; [part 5](imaging_sampling.md#what-about-and-l) says what the check supports and what it leaves unexplained. [`evidence_weights`][virgil.imaging.evidence_weights] turns a grid of log evidences into weights, integrating by the trapezoid rule over log σ and log ℓ under log-uniform priors (and over `order`, if it is scanned, in the coordinate itself, with `log=False`). In `virgil.ensemble`, [`hyper_weights`][virgil.ensemble.hyper_weights] applies them to the fits of an [`evidence_grid`][virgil.ensemble.evidence_grid], and [`hyper_samples`][virgil.ensemble.hyper_samples] draws σ, ℓ and images from the weighted mixture, using each fit's Laplace approximation. It differs from INLA in using a regular grid that `gp_refine` subdivides around the best point, rather than one laid out along the eigenvectors of the Hessian, and in dropping no points by a cut-off. The Laplace evidence is the Gauss–Newton one, an approximation to the marginal likelihood, not the marginal likelihood itself. The tutorial takes the best grid point, and [`gp_members`][virgil.ensemble.gp_members] keeps every fit within `gp_window_nats` (2 by default) of the best log evidence, for [`combine`][virgil.ensemble.combine] to average without weights.

**How good is MAP plus Laplace?** In the same check, draws from the MAP's Gauss–Newton Gaussian did not fit the data (median raw χ² per datum 5.7 against 0.955 at the MAP, at σ = 4.1 and ℓ = 131 mas), so MAP plus Gauss–Newton Laplace is a weak approximation to the posterior of an exponentiated field at large σ; `laplace_samples` warns when its draws misfit. Information field theory uses variational inference around the posterior mean for this: MGVI (Knollmüller & Enßlin 2019, [arXiv:1901.11033](https://arxiv.org/abs/1901.11033)) and geoVI (Frank, Leike & Enßlin 2021, [arXiv:2105.10470](https://arxiv.org/abs/2105.10470)). virgil implements neither (see the translation table below), and geoVI has not been tried on this scene, so whether it would help is unknown.

**Several field images.** A compact and an extended component can each be a GP image in one `System`, so their brightnesses add (a bright knot on a faint, smooth envelope), with both fields' hyperparameters chosen by the evidence:

```python
import jax
import jax.numpy as np
import numpy as onp
import numpyro.distributions as dist

from virgil import OIData, fit
from virgil.fields import GaussianField
from virgil.imaging import image_priors, log_evidence
from virgil.models import Image, PointSource, System

# Synthetic data: 80 random baselines (m) at 2.2 µm, which resolve a few mas,
# of a star beside a Gaussian knot of 2 mas width, with 1% errors on V².
rng = onp.random.default_rng(0)
u, v = rng.uniform(-90.0, 90.0, (2, 80))
template = OIData(dict(u=u, v=v, wavel=2.2e-6, vis=onp.ones(80), d_vis=onp.full(80, 0.01)))
x = (onp.arange(32) - 15.5) * 0.4
knot = onp.exp(-0.5 * (x[:, None] ** 2 + x[None, :] ** 2) / 2.0**2)
truth = System(star=PointSource(), knot=Image.from_brightness(knot, 0.4, flux=0.1))
data = template.with_model(truth, key=jax.random.PRNGKey(0))
flux_priors = {
    "compact.flux": dist.LogUniform(1e-3, 2.0),
    "extended.flux": dist.LogUniform(1e-3, 2.0),
}

scene = System(
    star=PointSource(),
    compact=Image(GaussianField(np.zeros((32, 32)), 1.0, 0.7), 0.4, flux=0.1),
    extended=Image(GaussianField(np.zeros((32, 32)), 1.0, 6.0), 1.6, flux=0.5),
)
result = fit(scene, image_priors(scene) | flux_priors, data)
log_evidence(result, data, path=None, priors=image_priors(scene) | flux_priors)
```

`image_priors` gives each field Image its own standard-normal latents, and `log_evidence`, `error_scale` and `laplace_samples` take `path=None` for every field Image in the model, or a tuple of paths such as `("compact", "extended")`. J is then the Jacobian with respect to all the latents, so the Occam factor includes the correlations between the images (they can trade flux). The default `path="env"` is unchanged. `laplace_samples` returns `"latents"` as a dict keyed by image path when it draws more than one. Fluxes and the star stay at their MAP values in the evidence unless you pass `priors=`, as the example does with the priors it fitted with: each flux then enters through its log prior density at the MAP and its block of `JᵀJ`, not as a unit-Gaussian latent, so the evidence marginalizes both fluxes, which can trade against each other. Without `priors=` they are held at their MAP and the evidence is a profile likelihood in them, so a one-image and a two-image model differ by an uncounted term: bear that in mind when comparing them. The data constrain only the total brightness, so the priors decide how it is split between the images.

### Relation to TSV and Gaussian Markov random fields

Some imaging codes (e.g. Tiede et al. 2026, HIBI) use Gaussian Markov random field (GMRF) priors, usually described as "neighbouring pixels are correlated", which can make them sound different from a kernel with a correlation length. They are not. A GMRF is specified by its **precision matrix** Q = Σ⁻¹, which is sparse: each pixel is coupled only to its neighbours. Its inverse Σ is dense, with every pair of pixels correlated by an amount that decays over a correlation length. "Only neighbours are coupled" describes Q, not Σ.

virgil's prior is such a GMRF. Write κ = 1/ℓ, and let L be the grid's Laplacian matrix, defined by

$$\eta^\top L\, \eta = \frac{1}{h^2}\sum_{\text{neighbouring pairs } (i, j)} (\eta_i - \eta_j)^2,$$

summed over horizontally and vertically adjacent pixels in the image: the **total squared variation** (TSV) of η. Then:

- **With `order=1`,** Q is proportional to κ²I + L. With the template's prior mean $\bar\eta = \log(\mu/\max\mu + \epsilon)$, the negative log prior $\tfrac{1}{2}(\eta - \bar\eta)^\top Q\, (\eta - \bar\eta)$ is a weighted sum of an L2 penalty, $\kappa^2 \sum_i (\eta_i - \bar\eta_i)^2$, and the TSV of the departure η − η̄ (η̄ = 0 with no template). The DCT diagonalizes L exactly, with eigenvalues $\lambda_{jk}$, because both treat the edges as reflecting, so the equivalence is exact apart from the removed constant mode and the σ normalization.
- **With `order=2`** (the default), Q is proportional to (κ²I + L)², which couples each pixel to its neighbours' neighbours and is still sparse. A fractional `order` has no sparse Q, but its spectrum is the same power law, and virgil works with the spectrum.

This is the link between Matérn kernels and GMRFs found by Lindgren, Rue & Lindström (2011): a Matérn field solves the stochastic partial differential equation (SPDE)

$$(\kappa^2 - \nabla^2)^{\mathrm{order}/2}\, \eta = \text{white noise},$$

and discretizing it on a grid gives a sparse GMRF. The smoothness parameter is ν = order − d/2 with d = 2, so ν = order − 1 for any real `order` ≥ 1, and the default `order=2` gives ν = 1. `order=1` gives ν = 0, an edge case: in the continuum such a field has infinite variance at every point, growing logarithmically as the pixels shrink. virgil's σ normalization hides this, at the price that the correlation at a fixed separation then depends on the pixel size as well as on ℓ.

Raising `order` makes the field smoother at the same ℓ: its spectrum falls faster above the knot, so less fine structure survives. `order` is any real number ≥ 1, not only an integer, so the slope −2·order of the spectrum can be tuned continuously. It is a leaf of the field like σ and ℓ: it can be scanned on the evidence grid (`EnsembleSpec.gp_order` sets it for the ensemble) or given a prior and sampled. Integer orders give the same spectra as before.

```python
for order in (2, 3):
    plot_field_draws(prior(3.0, order), h, key, title=rf"σ = 1, $\ell$ = 3 mas, order = {order}")
    plt.show()
```

![gp_and_ift output 8.1](generated/gp_and_ift_cell008_out01.png)

![gp_and_ift output 8.2](generated/gp_and_ift_cell008_out02.png)

With `order=2` (ν = 1) the cuts are continuous but jagged on the pixel scale; with `order=3` (ν = 2) they are smooth curves, and the same patches become rounder and broader.

## A dictionary of IFT terms

The IFT papers write s for the signal (the unknown field), d for the data, R for the response (the forward model) and N for the noise covariance; for a linear model, d = Rs + n with prior s ~ N(0, S) and noise n ~ N(0, N). Two symbols clash with this page:

- IFT's **S** is the prior covariance matrix, which this page calls **Σ**; here S is the diagonal of Σ in the DCT basis.
- IFT's **D** is the posterior covariance; this page uses C for the DCT.

IFT's † is the adjoint, for real matrices the transpose ᵀ.

The "GP terminology" column follows Rasmussen & Williams (2006) where it covers the concept, and the wider literature otherwise (for example for variational inference). In the "In virgil" column, `env` is the name of an `Image` component in a `System` and `field` its `GaussianField`, so `env.log_brightness` is `field`.

| IFT / NIFTy term | GP terminology | In virgil |
|---|---|---|
| signal field, s | the unknown function; the latent function of a GP | the log-brightness η: the array `env.eta`, which calls `field.evaluate(pixel_scale_mas)` |
| response, R | forward model, measurement operator | `OIData.model(scene)`, which computes the observables of a `SourceModel` |
| signal covariance, S | prior covariance matrix, kernel matrix | Σ. Never formed as a matrix; it is set by `field.sigma`, `field.length_mas` and `field.order` |
| power spectrum, $P_s(k)$ | spectral density of a stationary kernel | $S_{jk}$: the array returned by `field_spectrum(shape, pixel_scale_mas, sigma, length_mas, order)` |
| harmonic space; harmonic partner | Fourier space; Fourier basis | the DCT-II coefficients, the space in which `field.latent` lives (the image's own Fourier space, not the (u, v) plane) |
| amplitude operator, A, with S = AA† | a square root of the covariance (like a Cholesky factor) | $C^\top \mathrm{diag}(\sqrt{S})$: in `field.evaluate`, the latents are multiplied by the square root of `field_spectrum(...)` and transformed with `idctn(..., type=2, norm="ortho")` |
| standardized coordinates, excitations, ξ | whitened latents; non-centred parameterization | z: the array `field.latent`, fitted at the path `"env.log_brightness.latent"` with standard-normal priors from `image_priors(scene)` |
| zero mode; offset | the mean level, the k = 0 Fourier component | `field_spectrum` sets `spectrum[0, 0]` to zero and the softmax removes any constant, so virgil fixes this mode and sets the image's overall level with `env.flux`; the papers infer it |
| information Hamiltonian, H(d, s) = −ln p(d, s) | negative log joint density; the loss function | the loss that `fit` minimizes, reported as `FitResult.info["loss"]`: half the sum of squares of `whitened_residuals(scene, data)` and of `field.latent`, up to a constant |
| partition function, Z(d) | evidence, marginal likelihood p(d) | `log_evidence(scene, data)` returns its logarithm, in the Laplace approximation |
| classical solution; minimum of H | MAP (maximum a posteriori) estimate | `fit(scene, priors, data)`, which returns the MAP as `FitResult.model` and `FitResult.values` |
| information source, j = R†N⁻¹d | back-projected, noise-weighted data; for a linear response, a dirty image | not formed. The closest analogue is `dirty_image(data, npix, pixel_scale_mas)`, which weights the data uniformly rather than by their errors |
| information propagator, D = (S⁻¹ + R†N⁻¹R)⁻¹ | posterior covariance | not returned for the latents. Its Laplace approximation, $(I + J^\top J)^{-1}$, is what `log_evidence` and `error_scale` use, through the determinant and eigenvalues of $J^\top J$. A flow guide (`"bnaf"` or `"iaf"`) fitted by `virgil.svi.variational` ([Variational inference](variational_inference.md)) draws from the posterior without the Gaussian assumption |
| Wiener filter, m = Dj | GP posterior mean; kriging | `FitResult.model`, the MAP. The MAP equals the posterior mean only for a linear model with Gaussian noise, and virgil's model is nonlinear |
| (Gibbs) free energy | variational free energy, the negative evidence lower bound (ELBO) | the negative of `info["elbo"]` from `virgil.svi.variational` (see [Variational inference](variational_inference.md)); `log_evidence` gives the Laplace estimate of −ln Z instead |
| Fisher metric, M = J†N⁻¹J + 1 | Gauss–Newton curvature of the loss: the data's part plus the prior's (the identity, in whitened coordinates) | $J^\top J + I$, where J is the Jacobian of `whitened_residuals` with respect to `field.latent`. It is the matrix in each step of `fit(..., method="lm")`; because `whitened_residuals` already divides by the errors, N⁻¹ does not appear |
| MGVI (metric Gaussian variational inference) | variational inference with a Gaussian approximation whose covariance is the inverse Fisher metric | not implemented (Knollmüller & Enßlin 2019). `laplace_samples` uses the same covariance form, $(I + J^\top J)^{-1}$, but builds the Gaussian once, about the MAP, with no mean update or iteration (without `priors`; with them its covariance is the marginal of `diag(I, 0) + JᵀJ`). virgil uses `fit` with the Laplace approximation, `virgil.svi.variational` with a Gaussian or flow guide, or NUTS through `numpyro_model` |
| geoVI (geometric variational inference) | variational inference after a nonlinear change of coordinates that makes the posterior closer to Gaussian | not implemented (Frank, Leike & Enßlin 2021); `virgil.svi.variational` is a different method (ADVI and flow guides) |
| critical filter | empirical-Bayes estimate of the power spectrum, one free power per band | no per-band equivalent: virgil's spectral shape is fixed. The grid of `fit` and `log_evidence` over `sigma` and `length_mas` ([Imaging, part 3](imaging_gp.md)) is its two-parameter analogue; see [Spectrum inference in IFT](#spectrum-inference-in-ift) |
| correlated field model | a GP whose power spectrum is itself unknown and inferred, under a hierarchical prior | not implemented; `field_spectrum` has a fixed Matérn-like shape |
| log-normal field, s = e^φ | the exponential of a GP, used for positive quantities | `env.brightness`, the softmax of `env.eta` (unit sum; multiplied by `env.flux` in the visibilities) |
| Feynman diagrams; interaction terms | a perturbative expansion of a non-Gaussian posterior about a Gaussian one | not used |

Two terms are easy to misread:

- **Field.** A function on a continuous domain such as the sky, in practice discretized on a grid. A Gaussian random field and a Gaussian process are the same object, a distribution over functions: "random field" is the name in spatial statistics and physics, "Gaussian process" in machine learning.
- **Free energy.** In statistical mechanics, −ln Z. Variational inference approximates the posterior p(s | d) by a simpler q, minimizing $\mathrm{KL}(q \,\Vert\, p(s \mid d)) - \ln Z$, the negative ELBO, also called the variational free energy. Since the KL divergence is never negative, it is at least −ln Z, with equality when q is the exact posterior.

## Where virgil differs from NIFTy

virgil takes two ideas from IFT, whitened latents (the IFT papers say "standardization") and a stationary field computed in a harmonic basis, but does not use NIFTy. The cosine basis and the lattice-Laplacian spectrum are virgil's own choices, not taken from the IFT papers (see below). It differs from NIFTy's standard image prior, the "correlated field model", in four ways. (NIFTy.re is now the subpackage `nifty.re` of the `nifty` package, repository [NIFTy-PPL/NIFTy](https://github.com/NIFTy-PPL/NIFTy).)

| | virgil | NIFTy's correlated field |
|---|---|---|
| Spectrum | a fixed Matérn-like shape with two hyperparameters, σ and ℓ; the smoothness `order` is a real number ≥ 1, fixed by default, that can be scanned or given a prior (`field_spectrum`) | inferred from the data. The non-parametric model (`add_fluctuations`) is a power law plus smooth departures from it, controlled by `fluctuations`, `loglogavgslope`, `flexibility` and `asperity`. The Matérn model (`add_fluctuations_matern`; `scale`, `cutoff`, `loglogslope`) has a continuous slope that is itself inferred |
| Basis and edges | DCT-II, with reflecting edges (`idctn(..., type=2, norm="ortho")` in `field.evaluate`) | FFT, which is periodic (NIFTy.re's tutorials use the real-valued Hartley transform, built from the same DFT). The resolve papers do not pad the 2-D sky image (Arras et al. 2021); they pad or crop non-periodic axes: the gains in time (Arras et al. 2019), the time axis (Arras et al. 2022) and the 1-D noise-correction field (Arras et al. 2021) |
| Hyperparameters | chosen by the evidence on a grid (`log_evidence`), or sampled with NUTS (`numpyro_model`) | inferred together with the field, usually by MGVI or geoVI |
| Posterior | the MAP (`fit`) with a Laplace approximation (a Gaussian centred on the MAP), a variational guide (`virgil.svi.variational`), or NUTS samples (`numpyro_model`) | samples from MGVI or geoVI |

A fixed spectral shape has fewer hyperparameters, so it is quicker to fit and easier to interpret. A learned spectrum adapts to structure on several scales at once, such as a compact core in a diffuse halo.

There is a second reason to be wary of fitting a spectrum alongside a field. A joint MAP over the field and its spectrum is biased: under Jeffreys priors on the band powers, bands that the data constrain only weakly get zero power and the filter erases them, the "perception threshold" of Enßlin & Frommert (2011). The joint MAP filter has it. The critical filter, which adds the posterior covariance D, lies exactly on the critical line that separates filters with the threshold from those without, and like the evidence maximum it sets a band to zero only when the band's data are consistent with noise. Marginalizing the field, or sampling it together with the spectrum by variational inference as NIFTy does, avoids the collapse. virgil sidesteps it by fixing the spectral shape and choosing its two hyperparameters by the evidence. `fit` accordingly warns when a Gaussian field's `sigma` or `length_mas` is given a prior and fitted by MAP: the joint MAP of the field and its hyperparameters is biased, so fix them, choose them from the evidence, or sample them. The direction of the bias depends on the coordinates. In centred coordinates (the field itself) the prior's log-determinant sits in the loss and pushes weakly constrained scales towards zero, as in the perception threshold and, for centred `hierarchical_scales`, in Neal's funnel (`fit` warns on those too). In virgil's whitened coordinates the Jacobian cancels that term, and at a fixed image a larger σ with proportionally smaller latents lowers the penalty ½‖z‖², so the joint MAP of σ drifts upwards (to the prior's upper bound, if it has one), towards a weak prior and an overfitted image. Either way the MAP hyperparameters are not estimates of anything. Only marginalizing or sampling the latents is free of this.

The linear algebra is shared. In whitened coordinates the prior's curvature is the identity, so both codes build $J^\top J + I$: each Levenberg–Marquardt step solves a system in it, `log_evidence` takes its log-determinant, and MGVI uses its inverse as the covariance of a Gaussian approximation to the posterior and samples from it.

### Spectrum inference in IFT

IFT has three levels of spectrum inference. virgil implements only the first.

1. **Parametric empirical Bayes.** A fixed kernel family with a few hyperparameters, chosen by maximizing the evidence. This is what virgil does: σ and ℓ (and, if scanned, `order`), chosen by `log_evidence` or averaged with `evidence_weights`.
2. **The critical filter.** A free power $p_k$ in each band k of wavenumber, with an inverse-gamma prior (Enßlin & Frommert 2011; Enßlin & Weig 2010 re-derive it from the Gibbs free energy). With the Jeffreys prior its update is
   $$p_k = \frac{\mathrm{tr}\left[(m\, m^\dagger + D)\, P_k\right]}{\rho_k},$$
   where m is the Wiener-filter mean and D the posterior covariance for the current powers, $P_k$ projects onto band k and $\rho_k$ is its number of modes. The powers and (m, D) are recomputed from each other until they stop changing. Oppermann, Selig, Bell & Enßlin (2013) add to the band powers a smoothness prior of fixed strength on the second derivative of log p with respect to log k.
3. **The correlated field model.** Hyperpriors on a power law and on departures from it, which are an integrated Wiener process in log-log space, so the whole spectrum is inferred together with the field, by MGVI (Arras et al. 2022, Methods) or geoVI. The hyperparameters are the ones named in the table above.

The critical filter is the expectation–maximization (EM) update for a variance component: the Wiener filter supplies m and D (the E step), and the band's expected second moment is the new power (the M step). At a fixed point $\mathrm{tr}[D P_k] = p_k(\rho_k - \gamma_k)$, with $\gamma_k$ the number of modes in band k that the data determine, so the update rearranges to $p_k = \mathrm{tr}[m\, m^\dagger P_k]/\gamma_k$. That is MacKay's re-estimation of a variance (α = γ/2E_W with α = 1/p) applied band by band; as iterations the two differ away from a fixed point. For a linear model with Gaussian noise they share their interior fixed points, the stationary points of the evidence with respect to $p_k$. This follows from the update equation by algebra; the papers do not state it.

## Further reading

The GP references come first, since they use this page's terminology and make the IFT papers easier to map onto it.

**Gaussian processes**

- Rasmussen & Williams 2006, *Gaussian Processes for Machine Learning*, MIT Press, [free online](https://gaussianprocess.org/gpml/). Chapter 2 covers GP regression (IFT's Wiener filter), §4.2 the Matérn kernels, and chapter 5 the marginal likelihood and hyperparameters.

**GMRFs and the SPDE link**

- Lindgren, Rue & Lindström 2011, JRSS B 73, 423. Matérn fields as solutions of an SPDE whose discretization is a sparse GMRF, linking the "neighbouring pixels" and "power spectrum" descriptions of one prior.
- Rue & Held 2005, *Gaussian Markov Random Fields: Theory and Applications*, Chapman & Hall/CRC. The standard textbook.

**Evidence and hyperparameters**

- MacKay 1992, Neural Computation 4, 415, "Bayesian interpolation". The evidence framework behind `log_evidence` and `error_scale`.
- Bishop 2006, *Pattern Recognition and Machine Learning*, §3.5. A textbook account.
- Zhang 2004, JASA 99, 250, [doi:10.1198/016214504000000241](https://doi.org/10.1198/016214504000000241). Under infill asymptotics only σ²ℓ^(−2ν) of a Matérn field is consistently estimable.
- Fuglstad, Simpson, Lindgren & Rue 2019, JASA 114, 445, [arXiv:1503.00256](https://arxiv.org/abs/1503.00256). Penalized-complexity priors for the range and standard deviation of a Matérn field.
- Rue, Martino & Chopin 2009, JRSS B 71, 319, [doi:10.1111/j.1467-9868.2008.00700.x](https://doi.org/10.1111/j.1467-9868.2008.00700.x). INLA: Laplace-approximated evidence over a grid of hyperparameters.

**Whitening and the non-centred parameterization**

- Papaspiliopoulos, Roberts & Sköld 2007, Statistical Science 22, 59. Centred and non-centred parameterizations of hierarchical models, and when each works better.
- Betancourt & Girolami, [arXiv:1312.0906](https://arxiv.org/abs/1312.0906), "Hamiltonian Monte Carlo for hierarchical models". Why the centred form makes funnels and how the non-centred form avoids them.

**Information field theory**

Read these with the dictionary above to hand.

- Enßlin, Frommert & Kitaura 2009, PRD 80, 105005, [arXiv:0806.3474](https://arxiv.org/abs/0806.3474). The founding paper: Hamiltonian, information source, propagator and Wiener filter.
- Enßlin 2019, Annalen der Physik 531, 1800127, [arXiv:1804.03350](https://arxiv.org/abs/1804.03350), "Information theory for fields". A review.
- Enßlin & Frommert 2011, PRD 83, 105014, [arXiv:1002.2928](https://arxiv.org/abs/1002.2928). The critical filter for signals with unknown spectra, and the perception threshold.
- Enßlin & Weig 2010, PRE 82, 051112, [arXiv:1004.2868](https://arxiv.org/abs/1004.2868). Inference with minimal Gibbs free energy, from which the critical filter also follows.
- Oppermann, Selig, Bell & Enßlin 2013, PRE 87, 032136, [arXiv:1210.6866](https://arxiv.org/abs/1210.6866). A smoothness prior on the log spectrum for the critical filter.
- Knollmüller & Enßlin 2019, [arXiv:1901.11033](https://arxiv.org/abs/1901.11033). MGVI: a Gaussian approximation whose covariance is the inverse Fisher metric, with alternating mean and covariance updates.
- Frank, Leike & Enßlin 2021, Entropy 23, 853, [arXiv:2105.10470](https://arxiv.org/abs/2105.10470). geoVI.
- Edenhofer et al. 2024, JOSS 9, 6593, [arXiv:2402.16683](https://arxiv.org/abs/2402.16683). NIFTy.re, the JAX version of NIFTy, "a library for Gaussian processes and variational inference".
- The [NIFTy documentation](https://ift.pages.mpcdf.de/nifty/user/index.html), including its guide to the correlated field model.

**Imaging applications**

- Selig et al. 2013, A&A 554, A26, [arXiv:1301.4499](https://arxiv.org/abs/1301.4499). NIFTY, the original Python library; the harmonic basis as the Laplacian eigenbasis.
- Guardiani et al. 2022, PLoS ONE 17, e0275011, [arXiv:2105.13483](https://arxiv.org/abs/2105.13483). The non-parametric and Matérn kernels that NIFTy.re cites.
- Arras et al. 2019, A&A 627, A134, [arXiv:1903.11169](https://arxiv.org/abs/1903.11169). Joint calibration and imaging with resolve; gains as Gaussian processes in time.
- Arras et al. 2021, A&A 646, A84, [arXiv:2008.11435](https://arxiv.org/abs/2008.11435). CLEAN and resolve compared on Cygnus A; the correlated field model with its `fluc`, `flex` and `asp` hyperparameters.
- Junklewitz et al. 2016, A&A 586, A76, [arXiv:1311.5282](https://arxiv.org/abs/1311.5282). RESOLVE, an IFT imaging algorithm for radio interferometry.
- Arras et al. 2022, Nature Astronomy 6, 259, [arXiv:2002.05218](https://arxiv.org/abs/2002.05218). Imaging M87* with resolve; the Methods describe the correlated field model.
- GRAVITY Collaboration 2022, A&A 657, A82, [arXiv:2112.07477](https://arxiv.org/abs/2112.07477), "Deep images of the Galactic Center with GRAVITY". IFT imaging in optical interferometry with MGVI: independent inverse-gamma pixel priors for the faint unresolved stars plus explicit point sources for Sgr A* and bright known stars, not a correlated field.
- Tiede et al. 2026, ApJ 997, 262, [arXiv:2511.17706](https://arxiv.org/abs/2511.17706). HIBI: GMRF priors for VLBI imaging, in Comrade.jl.
- Thiébaut & Young 2017, JOSA A 34, 904, [arXiv:1708.08390](https://arxiv.org/abs/1708.08390). A tutorial on image reconstruction in optical interferometry, treating quadratic regularizers as Gaussian priors.
