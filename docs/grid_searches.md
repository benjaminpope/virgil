# Grid searches: methods and choices

[`virgil.grid_fit`](api/grid_fit.md) evaluates the likelihood, or a fitted
flux, at every point of a grid of positions. This page explains what the
linearized flux map computes and how to read it; the other functions are
described in their docstrings, and [Binary search](binary_search.md) shows
them in use.

## Linearized flux map {#linear-flux-grid}

[`linear_flux_grid`][virgil.grid_fit.linear_flux_grid] is a fast first pass
for companion searches, beside the iterative
[`optimized_flux_grid`][virgil.grid_fit.optimized_flux_grid]. It is the
counterpart of the linear contrast map (`lincmap`) of
[fouriever](https://github.com/kammerje/fouriever) (Kammerer; it has no paper),
which handles closure or kernel phases only.

For a faint companion (flux $f \ll 1$) the whitened residuals $r$ are linear
in $f$ at fixed position, $r(f) = r(0) + f g$, where $g = \mathrm{d}r/\mathrm{d}f$
comes exactly from forward-mode automatic differentiation of the model, with
no finite differences or hand-derived closure-phase derivatives. The weighted
least-squares solution is

$$
\hat f = -\frac{g\cdot r(0)}{g\cdot g}, \qquad \sigma_f = (g\cdot g)^{-1/2},
$$

which is $g^T C^{-1}(d - m_0)/(g^T C^{-1} g)$ with $C$ the data covariance,
because $r$ is already whitened. Correlated closure phases are handled exactly
as in the likelihood ([`whitened_residuals`][virgil.likelihood.whitened_residuals]),
and every observable contributes. Each grid position costs one model
evaluation with its derivative, and no optimizer.

$\hat f$ is not constrained to be positive (nor is it in `optimized_flux_grid`
or `lincmap`), so noise gives negative values and an SNR of either sign.
`flux_error` is the standard deviation, whereas `lincmap` returns the
*variance* $1/(g\cdot g)$.

### Limits of the linearization, and `n_iter` {#n-iter}

With `n_iter=0` the linearization holds only for $f \ll 1$. A binary's closure
phase scales as $f$ only to first order, with corrections of order $f^2$ (and
$f$ times the $|V|$ change for amplitudes), so for a bright companion
($f \sim 0.3$) $\hat f$ is biased by tens of per cent and $\sigma_f$ is
unreliable. Each of `n_iter` Gauss–Newton steps relinearizes at the current
$\hat f$ per pixel, $\hat f \leftarrow \hat f - g\cdot r(\hat f)/(g\cdot g)$,
and $\sigma_f$ comes from the final $g$. A few steps (3 at $f \sim 0.3$) reach
the optimizer's $\hat f$ and the Laplace $\sigma_f$, at `n_iter + 2` model
evaluations per pixel. The steps are not damped, so they can diverge for
companions far brighter than the primary or strongly non-linear residuals.
A position where they do (worse than no companion by more than $\Delta\chi^2 = 1$,
or a flux error grown more than 1000-fold) is NaN in every field, so search
the maps with `nanargmax` or `nanmax`, and refine candidates with
`optimized_flux_grid`. Phase wrapping is not linear
either where the phase residuals approach 1 rad. At a position where $g$ is
nearly zero (a null of the baselines), $\sigma_f$ is large and the SNR small.

### Priors and the Bayes factor {#linear-flux-prior}

With `prior=`, the result also holds the posterior mean and sd of $f$ and the
log Bayes factor against $f = 0$ (`log_bayes_factor`; $\log B > 0$ favours a
companion at that pixel). The mean and sd are those of the linear model about the final
linearization point; `n_iter` makes them the local posterior moments about
$\hat f$. The Bayes factor is the prior-weighted mean of $L(f)/L(0)$, with
$L(f)$ a Gaussian in $f$ of mean $\hat f$ and sd $\sigma_f$ and the peak height
of the final linearized model. With `n_iter=0` that height is extrapolated from
$f = 0$ and needs $f \ll 1$; more steps give the height near $\hat f$, so the
result is reliable where the likelihood is close to Gaussian in $f$. Check a
bright or poorly fitted position against `optimized_flux_grid`. The position is
not marginalized.

**`dist.LogUniform(f_min, f_max)` (recommended).** The flux ratio is a scale
spanning decades, so its prior is the invariant measure of the scaling group,
$p(f) = 1/(f \ln(f_{\max}/f_{\min}))$. (The root-Fisher-information prior of
the linearized likelihood would be flat, since its Fisher information in $f$
is constant.) The evidence needs a proper prior, so both bounds are required
($0 < f_{\min} < f_{\max}$), and the Bayes factor depends on them, as it must
for a scale prior: for $\hat f$ well inside, widening them changes $\log B$ by
about $-\Delta \ln\ln(f_{\max}/f_{\min})$ (the Occam factor). Choose them from
the physics or the data: $f_{\max}$ the brightest companion you would
entertain, $f_{\min}$ a little below the faintest contrast the data reach (for
example the smallest `flux_error` on the grid). The integral, and the
posterior mean and sd, use a fixed 256-node Gauss–Legendre quadrature in
$\ln f$ over the part of the bounds where the likelihood is not negligible;
it is `vmap`- and `jit`-compatible.

**`dist.Normal(mean, sd)`.** A Gaussian-prior evidence, a computational
approximation (the prior has support on negative $f$). With
$P = g\cdot g + 1/\mathrm{sd}^2$ the posterior is Gaussian with mean
$(g\cdot g\,\hat f + \text{mean}/\mathrm{sd}^2)/P$ and sd $P^{-1/2}$, and

$$
\log B = -\tfrac12\log(\mathrm{sd}^2 P)
+ \frac{(g\cdot g\,\hat f + \text{mean}/\mathrm{sd}^2)^2}{2P}
- \frac{\text{mean}^2}{2\,\mathrm{sd}^2}
$$

(Luger, Foreman-Mackey & Hogg 2017, arXiv:1710.11136).
