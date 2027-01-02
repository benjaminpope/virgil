# Common arguments

[`fit`][virgil.fitting.fit], [`numpyro_model`][virgil.likelihood.numpyro_model],
[`gauss_newton_mass`][virgil.fitting.gauss_newton_mass] and the other fitting
entry points share these arguments. Each is documented once here; docstrings
cover only what is specific to a function.

## `model` {#model}

Either a template model whose leaves at the paths in `priors` are free (for
`fit`, their values are the starting point), or a function that takes the
parameter values as keyword arguments and returns a
[`SourceModel`][virgil.models.SourceModel]. Use a function for parameters that
are not leaves of the model, such as a separation and position angle, or one
inclination shared by two components (see
[`build_model`][virgil.likelihood.build_model]).

The function may return a list of models, one per dataset in `data`, sharing
parameters: a scene and a [`Rotated`][virgil.models.Rotated] copy of it for two
epochs between which it turns, say, or binaries at two epochs with one flux
ratio and a position each. Model `i` is compared with dataset `i`.
Regularizers cannot be combined with a list of models: that raises a
`ValueError`, since they would act on the first model only.

## `priors` {#priors}

A dict from parameter path (e.g. `"comp.flux"` or `"env.log_brightness"`; see
[`image_priors`][virgil.imaging.image_priors]), or function argument name, to
a numpyro distribution. In `numpyro_model` each key is also the sample-site
name. [Which priors?](conventions.md#which-priors) helps you choose.

- Priors on fluxes (keys named `flux` or ending in `.flux`) must have
  non-negative support.
- An angle (degrees) with an [`AngleVector`][virgil.angles.AngleVector] prior is
  sampled as a 2-D vector, with no wrap at 0°/360°. `numpyro_model` samples
  `"<path>_vec"` and records the angle as the deterministic site `"<path>"`;
  `fit` gives its von Mises prior, if any, a least-squares form.
- `fit` optimizes a prior that is uniform in some coordinate in that *flat
  coordinate* (see [`flat_coordinates`](#flat_coordinates)). Other priors
  (`Normal`, `Beta`, `HalfNormal`, ...) are evaluated in the model's own
  parameters, without the Jacobian of the bijection. The `values` that `fit`
  returns are always in the model's own parameters; see
  [Priors and the MAP](conventions.md#priors-and-the-map) for why.

## `data` {#data}

An `OIData` or a sequence of them, fitted jointly. It may be empty (`()`) when
`likelihoods` holds all the data. In `numpyro_model` their Gaussian log
likelihood is added with `numpyro.factor`.

## `noise` {#noise}

Priors on error terms fitted with the parameters, as `{term: prior}`. A dict
applies to every dataset (numpyro sites and `fit` values `"noise.<term>"`); a
list of dicts gives each dataset its own (`"noise[i].<term>"`).

| Term | Meaning | See |
|---|---|---|
| `vis_scale`, `phi_scale` | multiply the visibility and phase uncertainties | [`inflated_errors`][virgil.likelihood.inflated_errors] |
| `vis_error_rel`, `phi_error`, `vis_error` | added in quadrature: a fraction of the model visibility; radians; an absolute visibility error | [`inflated_errors`][virgil.likelihood.inflated_errors] |
| `vis_gain_<group>` | width of gains correlated across channels | [`OIData.with_gains`][virgil.oidata.OIData.with_gains] |
| `phi_offset_<group>` | width of closure-phase offsets | [`OIData.with_closure_offsets`][virgil.oidata.OIData.with_closure_offsets] |
| `wavel_scale`, `wavel_offset` | wavelength scale and offset | [`OIData.with_wavelength_scale`][virgil.oidata.OIData.with_wavelength_scale] |
| `north_angle` | the North angle, in degrees | [`OIData.with_north_angle`][virgil.oidata.OIData.with_north_angle] |

The priors of `wavel_scale`, `wavel_offset` and `north_angle` may take either
sign (e.g. `Normal(1, 2e-4)`).

**Priors.** Error terms are scales, so give them log-uniform priors on stated
bounds; a `Uniform(0, ...)` favours large values. Choose bounds that contain
the plausible values: `dist.LogUniform(0.1, 10.0)` for the factors
`vis_scale` and `phi_scale`, whose neutral value is 1, and
`dist.LogUniform(1e-4, 0.3)` for the added errors and widths (`vis_error_rel`,
`phi_error`, `vis_gain_<group>`, `phi_offset_<group>`). `wavel_scale` is a
scale too: log-uniform about 1, unless a calibration supplies a Gaussian.

**Tied terms.** An entry may be a function of the dict of fitted or sampled
values (keyed like `priors`) instead of a prior. This ties the term to
parameters in `priors`, as in a hierarchical model where each epoch's error
scale comes from a population with fitted hyperparameters (see
[`hierarchical_scales`][virgil.priors.hierarchical_scales]). `numpyro_model`
records it as a deterministic site and adds the term's `log_prior(values)`,
if it has one, once (site `"noise_prior"`).

**Loss.** With fitted error terms the loss is the full Gaussian negative log
likelihood, including $\sum\log\sigma$, so `fit` defaults to L-BFGS, as it
does for data with gains, whose covariance depends on the model. Don't fit
error terms together with an image: a smoother image with larger errors fits
as well. Estimate them with a parametric model first.

## `likelihoods` {#likelihoods}

Further Gaussian likelihood terms beyond the visibilities: callables of the
parameter values (a dict keyed like `priors`) that return whitened residuals.
The built-in ones, [`PositionData.term`][virgil.orbits.PositionData.term],
[`RVData.term`][virgil.orbits.RVData.term] and
[`GaiaEpochAstrometry.term`][virgil.orbits.GaiaEpochAstrometry.term], cover an
orbit's positions, radial velocities and Gaia along-scan positions and add
their full normalized Gaussian log density, like the `OIData` terms; a plain
callable adds only $-\tfrac12\sum r^2$. In `numpyro_model`, term `i` is added
with `numpyro.factor` as site `"likelihood_<i>"`; in `fit` their χ² follow the
datasets' in `info`.

## `regularizers` {#regularizers}

Penalties or log-prior terms on the model, e.g. from
[`virgil.imaging`][virgil.imaging]. `fit` takes any of them. `numpyro_model`
takes only genuine prior densities (those with `probabilistic` true, such as
a [`Centroid`][virgil.imaging.Centroid] prior), added with `numpyro.factor`;
penalties such as maximum entropy are for `fit`.

## `flat_coordinates` {#flat_coordinates}

`fit` always optimizes a prior that is uniform in some coordinate in that
*flat coordinate*: $\log x$ for `LogUniform(a, b)` on $[\log a, \log b]$,
$\cos i$ for an
[`IsotropicInclination`][virgil.priors.IsotropicInclination], $\sin(\mathrm{lat})$
for an [`IsotropicLatitude`][virgil.priors.IsotropicLatitude] (any prior with a
`flat_coordinate()` method), and the parameter itself for `Uniform`.

For `numpyro_model` and `gauss_newton_mass`, `flat_coordinates` (default
`False`) chooses the coordinates NUTS moves in. `False` uses numpyro's
bijection of each prior's support. `True` uses `fit`'s flat coordinates, for
parameters and error terms alike: a `LogUniform(a, b)` moves in the logit of
$\log x$ on $[\log a, \log b]$, where the prior's potential is exactly
logistic. Site names, values and the posterior are unchanged; only the
coordinates NUTS moves in differ.

- **Pass the same value to both functions.** With `adapt_mass_matrix=False` a
  matrix in the wrong coordinates is never corrected, and sampling is silently
  slow. `numpyro_model` records the choice as its `flat_coordinates`
  attribute, and [`chain_init_params`][virgil.likelihood.chain_init_params]
  (given `mass=`) raises on a mismatch. Unconstrained `init_params` computed in
  numpyro's coordinates do not apply with `True`.
- It does not cure hierarchical funnels, which come from the dependence
  between a group scale and its members: use the non-centred form or the mass
  matrix for those.
- It is off by default because simulation-based calibration (1000 replicates)
  showed no gain over numpyro's bijection, in effective samples per second or
  in divergences.

## `dtype` {#dtype}

Precision of a fit: `"float64"` (the default) runs in a local
`jax.enable_x64` context; `"float32"` is faster and less precise. The returned
model and values are cast back to JAX's precision outside the fit (float32,
unless x64 is enabled) so that they work with the rest of your code. See
[Precision](conventions.md#precision) (which also covers
[Apple GPUs](conventions.md#apple-gpus-experimental), float32 only). A `float32`
fit with LM or L-BFGS takes more steps than a `float64` one: see
[the float32 restarts](#fit-stopping).

## Stopping rules of `fit` {#fit-stopping}

LM and L-BFGS stop when no component of the gradient of the loss per data point exceeds `gtol`, nor 1/1000 of its largest starting value (floored at √eps of the `dtype` times that value, and at `1e-6 * gtol`). `max_step_size` limits L-BFGS to a change of at most that much in any unconstrained coordinate per step, a factor `exp(max_step_size)` for a log-brightness pixel. Adam converges if the final gradient meets the same test (`ftol_abs` is its own, optional, plateau stop). A converged fit, one stopped by `ftol_abs` included, is also checked at the prior bounds: a parameter that ends at one with the loss still falling inward (the gradient in the unconstrained coordinate is squashed there, so the test above passes) makes the fit unconverged, with `info["stop"] == "bound"` and the parameter in `info["bound_stall"]`; start it inside the bound. `time_limit` stops after the first chunk that ends past it, compilation included. `method="lbfgsb"` restarts with fresh curvature memory after a NaN trial point (any loss gain; uncapped within the step and evaluation limits) or after an early stall above the tolerance that gained more than 1e-7 of loss per data point (at most 5 times); `info["restarts"]` counts both and `info["restart_reasons"]` says why (`"non-finite"`, `"stalled"`). `method="lbfgs"` restarts only a round that used all its steps. A `float32` LM or L-BFGS fit that has no certificate verdict (below) and meets its tolerance is restarted from its end point, because the tolerance's floor, set by the starting gradient, can be met far from the optimum. The first restart gets as many steps as the first round took, and each one after a gain twice as many, up to `max_steps`. The fit is converged once a restart lowers the loss by no more than the `float32` machine precision times the loss (two such restarts running, if the first used all its steps); if it still falls after eight, `converged` is False and `info["stop"]` is `"stalled"` (`"limit"` at the step cap). The restarts do not free `float32` fits from every narrow valley (two nearly degenerate components, say): LM, and less often L-BFGS, can report `converged` several nats (about 4σ in one test) short of the optimum, so check such a fit with `float64`. **Certification is on by default.** With an image regularizer, `converged` is the verdict of the [`kkt_report`](imaging_rml.md) certificate, whatever stopped the solver; ordinary TSV, TV and MEM fits can therefore take far longer than before, or end `converged=False`, where the solver's own test used to pass. `certify=False` keeps the solver's own test (the restarts and the bound check above still apply, so it is not exactly the 0.4.2 behaviour); a fit whose certificate is `None` keeps the solver's verdict. A solver that stops on its tolerance, its step cap or a stall at an uncertified point starts again from there with fresh memory, up to the step limit, until the certificate holds or the rounds stop gaining 1e-7 of loss per data point (`info["stop"]` is then `"stalled"`, or `"limit"` at the cap); a time limit or a non-finite loss ends the rounds. A softmax pixel driven low has a vanishing gradient in log-brightness, which no restart escapes. So before each new round `fit` tries a *lift*: the certificate's projected diagonal-Newton step in pixel flux, b → clip(b − d/H, box), halved until the loss falls ([Bertsekas 1982](references.md#bertsekas1982)). The round starts from the lifted point, or from the last point where no such step lowers the loss. A lift moves the image's pixels only, not nuisance parameters or gains; a fixed flux stays fixed, since a softmax image renormalizes. A lifted round that gains nothing, or ends worse, is followed by a restart from the last point, and a plain round that gains nothing by a lifted one; the fit stalls only when neither gains. A `float32` fit can be certified with faint pixels or the total flux well away from their best values: a few hundredths of a nat above the optimum in one test scene, several nats where the penalty is weak and the flux is free. Use `float64` (the default) for final fits: `fit` gives a `UserWarning` saying so when a `float32` fit of softmax pixels reports convergence, once for a whole L-curve, ensemble or cross-validation. A fit that reaches `max_steps` uncertified is failed, with a warning that gives `z_max` and the soft-mode guard; reaching it at a certified point is converged. `info["certificate"]` holds `certified`, `z_max`, `guard`, `z_tol`, `dead_fraction`, `decrement_lower`, `path`, `approximate`, `negative_pixels`, `rounds` and `lifts` (how many rounds started from a lift); it is `None` where there is no image for the certificate to describe (no image regularizer), and has `certified: None` (with a `reason`) where it cannot describe the model (a spectral flux, a prior on the pixel coordinate, pixels fitted under another name than the model's, a function model that does more than scale or mask them, a scalar-χ² term beyond 1024 coordinates); both keep the solver's verdict. A function model's beam or taper is allowed: the certificate works on the fitted pixels. Its pixels are held at 0 or above only if it passes them through unchanged under their own name and the fit is `method="lbfgsb"`; an image with negative pixels is never certified (`negative_pixels` counts them). A round that ends worse than the last, or not finite, is dropped and the last point kept. Adam is restarted like the others: `ftol_abs` no longer ends an uncertified fit, and a decay schedule starts again each round (`certify=False` restores both). The warning for a failed certificate says what fraction of the pixels are stuck near zero. A fit to closure phases can stick where a visibility is zero, so that its phase is undefined: a baseline of a closure phase with model |V| below 10⁻³ of its dataset's largest makes the certificate fail (`certified: False`, with a `reason`), even where it could not otherwise describe the model, and no lift or restart is tried for that alone. To get out, try fitting `data.select(observables="vis")` first and then all the data from that fit's `model`, or starting from an image with half its flux in the central pixel over a broad Gaussian (`Image.from_brightness`); neither is sure to work, so check the verdict again. A correct fit of data that really sample a null (a resolved disc, a near-equal binary) is refused too, since the certificate cannot tell the two apart. Nor is a point certified where the certificate's pixel floor moves the loss beyond rounding. LM is the default when the objective has a least-squares form (Normal priors, and priors flat in their fitted coordinate); above 200 coordinates it is matrix-free (`cg_steps`).

`progress=True` shows a bar of steps out of `max_steps` with the time per step, loss and gradient norm; it changes no result. In a batch log it prints a line about every 30 s instead. The notebook widget needs `ipywidgets`; without it tqdm draws a text bar.
