# Spectro-interferometric observables

Spectro-interferometers such as VLTI/GRAVITY and MATISSE record more than
squared visibilities and closure phases: a spectrum of the target (OI_FLUX),
visibility amplitudes or correlated fluxes (OI_VIS `VISAMP`), triple
amplitudes (OI_T3 `T3AMP`) and differential phases (OI_VIS `VISPHI`). virgil
reads them on request as *extra observables*, which follow the visibilities
and phases in the data vector, so every likelihood, fit and grid uses them
through the same [`whitened_residuals`][virgil.likelihood.whitened_residuals].
The API is [`virgil.observables`](api/observables.md). The extra observables, including the bandwidth-smearing treatment, are not independently validated.

## Reading them

By default `read_oifits` and `OIData` read only V² (or |V|) and closure
phases; name the extras you want. A GRAVITY file holds fringe-tracker tables
(`GRAVITY_FT`) beside the science channel (`GRAVITY_SC`), measuring the same
baselines, so choose one with `insname=`. `OIData` accepts the record that
[`read_oifits`][virgil.oifits.read_oifits] returns as well as a path:

```python
from virgil.oidata import OIData
from virgil.oifits import read_oifits

record = read_oifits(
    "gravity.fits",
    insname="GRAVITY_SC",
    extras=("flux", "t3amp", "visphi"),
)
data = OIData(record)
# State the grey scale's prior, in the data's units (here Jy): required for
# "flux" and correlated fluxes, never taken from the data.
data = data.with_flux_scale(scale=(2.0, 2.0))
[block.kind for block in data.extras]
```

The example leaves out `"visamp"`: GRAVITY's `VIS2` and `VISAMP` come from the same frames, so reading both would count the visibility information twice.

| `extras` | Table and column | Model |
|---|---|---|
| `"flux"` | OI_FLUX `FLUXDATA` (or `FLUX`) | k Σ fᵢ(λ), k marginalized |
| `"nflux"` | the same, as a normalized spectrum | Σ fᵢ(λ) / continuum, a scale near 1 marginalized |
| `"visamp"` | OI_VIS `VISAMP`, `AMPTYP='absolute'` | \|V\| |
| `"visamp"` | OI_VIS `VISAMP`, `AMPTYP='correlated flux'` | k \|Σ fᵢ(λ) Vᵢ\|, k marginalized (kind `"corrflux"`) |
| `"t3amp"` | OI_T3 `T3AMP` | \|V_ab V_bc V_ac\| |
| `"visphi"` | OI_VIS `VISPHI`, any `PHITYP` | continuum-normalized arg V (below) |

Choose one of `"flux"` and `"nflux"`, two readings of the same table. Read
V² and |V| together only when the pipeline measured them separately.

## Choosing channels and observables

[`OIData.select`][virgil.oidata.OIData.select] restricts data to wavelength
windows and to some observables, so you never need to flag a `read_oifits`
record by hand. Wavelengths are in metres and ranges are inclusive:

```python
data.select(2.05e-6, 2.40e-6)                       # one window
data.select(ranges=[(2.05e-6, 2.10e-6), (2.20e-6, 2.40e-6)])
data.select(exclude=[(2.162e-6, 2.170e-6)])         # drop a line
data.select(2.05e-6, 2.18e-6, observables="phi")    # closure phases only
data.select(observables=("phi", "visphi"))          # no V², no spectrum
```

`observables` names what to keep: `"vis"`, `"phi"` and the `extras` kinds in
the table above; the rest are dropped at every wavelength. Closure triangles
are kept whole, since their legs share a wavelength. Calibration gains
([`with_gains`][virgil.oidata.OIData.with_gains]) propagate across `vis` and
(unless `include_extras=False`) `"corrflux"`, `"visamp"` and `"t3amp"`, and
both gains and
closure-phase offsets ([`with_closure_offsets`][virgil.oidata.OIData.with_closure_offsets])
are subsetted onto the surviving observables (or cleared when all of their
observables are dropped). When the closure phases are dropped, the differential
phases keep their closure part (below), since it is then counted only once.
Projected observables (kernel phases, DISCOs) cannot be selected.

To use different windows for different observables, make them separate
datasets of one fit. V² and closure phases are independent, so nothing is
counted twice. Here a line window is left out of the V² while the closure
phases are used everywhere:

```python
import numpyro.distributions as dist

from virgil.fitting import fit
from virgil.models import PointSource, System
from virgil.spectra import GaussianLine, PowerLaw, Sum

# A star and a fainter companion with a Brγ emission line.
model = System(
    star=PointSource(),
    blob=PointSource(
        dra=0.5,
        ddec=0.2,
        flux=Sum(
            cont=PowerLaw(0.1, 0.0, wavel0=2.166e-6),
            brg=GaussianLine(0.5, line_wavel=2.166e-6, fwhm=3e-9),
        ),
    ),
)
priors = {
    "blob.dra": dist.Uniform(-5.0, 5.0),
    "blob.ddec": dist.Uniform(-5.0, 5.0),
    "blob.flux.cont.ratio": dist.LogUniform(1e-3, 1.0),
}

line = [(2.162e-6, 2.170e-6)]
datasets = [
    data.select(exclude=line, observables="vis"),
    data.select(observables="phi"),
]
result = fit(model, priors, datasets)
best_model = result.model
```

## Spectra and the grey scale

Visibilities constrain only flux *ratios*: multiplying every component's
spectrum by a common g(λ) leaves V unchanged. A measured spectrum breaks the
degeneracy through
[`total_spectrum`][virgil.models.SourceModel.total_spectrum], the sum of the
components' fluxes. Its absolute level (calibration, fibre injection) is
unknown, so the model is k Σ fᵢ(λ) with a grey scale k.

The scale is linear, so virgil integrates it out analytically rather than
fitting it, under a Gaussian prior that **you state** in the data's units
with `with_flux_scale(scale=(mean, sd))` (Luger, Foreman-Mackey & Hogg 2017).
The prior never comes from the data: for `"flux"` and correlated fluxes the
likelihood raises until you give one. Normalized spectra (`"nflux"`) default
to `(1, 0.1)`. This is the same low-rank marginalization, and code, as the
calibration gains of `OIData.with_gains`. The likelihood keeps the
log-determinant, which depends on the model's spectral shape.

The Gaussian is a *proposal*: k is a positive scale, whose Jeffreys prior is
1/k on stated bounds, and for a well-measured spectrum the two differ by about
σ_k/k. For the Jeffreys posterior, reweight samples of k from its conditional
posterior by 1/(k N(k; mean, sd²)) within the bounds, or sample log k
directly. Make no evidence claims that depend on the Gaussian's width: the
Jeffreys prior is improper, so an evidence needs finite positive bounds
$[k_{\min}, k_{\max}]$ and the density $1/(k\ln(k_{\max}/k_{\min}))$.
Marginalizing in log k is not linear and is not done here.
After a fit, report the scale's conditional posterior:

```python
from virgil.likelihood import flux_scale_posterior

post = flux_scale_posterior(best_model, data)["flux"]
post["scale"]  # data ≈ scale × total_spectrum, per group
post["mean"], post["cov"]  # the weights, in template units
```

Change the prior and grouping with
[`with_flux_scale`][virgil.oidata.OIData.with_flux_scale]. Use `per="row"`
(one scale per spectrum) or `per="station"` (per telescope) when injection
differs between telescopes and exposures, as for uncalibrated GRAVITY
spectra. `poly_order=1` also marginalizes a slope in λ times the spectrum,
for a chromatic calibration error. Linear nuisance modes in `d log F` per 1σ
can be supplied as `modes` of shape `(n_mode, n_block)` for `"flux"` or
`"corrflux"` (passing explicit `kinds=` when both are present); on
`"corrflux"` they are coupled jointly with any [`GainModes`][virgil.gains.GainModes].

`"nflux"` divides the model spectrum by its per-row continuum fit over the
ranges set with [`with_continuum`][virgil.oidata.OIData.with_continuum].
The same helper,
[`continuum_operator`][virgil.observables.continuum_operator], normalizes
the differential phases. A small scale with a 10% prior width absorbs the
difference between the pipeline's continuum and ours.

**The degeneracy without OI_FLUX.** If you fit no spectrum, the reference
component's spectral shape is unmeasured, and every other component's
spectral index or temperature is measured *relative to it*. Give the
reference its own `PowerLaw` or `BlackBody` with a prior from a model
atmosphere; that prior sets the systematic error on every other component's
colour.

## Differential phases

A pipeline's differential phase is arg V with a continuum fit removed per
baseline and frame: a mean and a slope in wavenumber, that is, an offset and
a delay. virgil applies the same operator, N = I − L, to the **exact** model
phase arg V(λ), unwrapped along wavelength, with covariance N D Nᵀ. If our
basis contains the pipeline's, then N N_pipe = N, so re-normalizing the data
does no harm.

```python
continuum = [(2.150e-6, 2.162e-6), (2.170e-6, 2.180e-6)]
# `line` is the window defined with the fit above.
data = data.with_continuum(
    continuum=continuum,
    lines=line,
    order=1,  # offset and delay; 0 removes the mean only
)
```

Either range defaults to the complement of the other. With neither, every
channel serves as both continuum and line, which is right for data without
closure phases.

**Do not use the photocentre formula for resolved systems.** The
approximation φ ≈ −2π **u**·Δ**p**(λ)/λ holds only while the line-emitting
structure is unresolved (|Δp| ≪ λ/B). For a binary much wider than λ/B with a
line in one star, it is wrong by far more than typical errors. virgil always
uses arg V (tested in `tests/test_observables.py`).

**Projection is marginalization.** Removing an offset and delay per baseline
and frame is the flat-prior limit of marginalizing those nuisances, and the
likelihood of N d, with covariance N D Nᵀ, does not depend on which
projection with that null space is used (restricted maximum likelihood). A
finite-prior version is an option:

```python
data = data.with_continuum(continuum, lines=line, prior_width=(0.5, 2.0))
```

It marginalizes each baseline and frame's offset (and slope, per unit of
wavenumber scaled to span 1 across the channels) under Gaussian priors of
these widths in radians, keeping every channel of both windows. It works
whether or not the pipeline has already normalized the data, since that
subtraction only shifts the marginalized offset and slope, and it reuses the
low-rank whitening of the 6d gains. As the widths grow, its χ² tends to the
projection's when every channel is used (tested). The projection stays the
default because it matches what the pipeline did.

**With a line window the two do not count the same data.** The projection
(`prior_width=None`, the default: a flat prior on the offset and delay) fits
them on the continuum channels and counts only the line channels. A finite
`prior_width` counts the continuum channels too, so their scatter enters χ².
[`error_scale`][virgil.imaging.error_scale] therefore gives different `visphi`
scales for the two, and however wide the prior it does not tend to the
default's.

Either branch also accepts
tangent-space nuisance `modes` of shape `(n_mode, data.u.size)` in radians per
1σ on `with_continuum`.

### Closure phases and differential phases together

When VISPHI and T3PHI come from one frame, the closure of the differential
phases is the continuum-normalized closure phase, so fitting both would count
it twice. By default virgil uses:

* closure phases in every channel;
* in the line windows only (both windows with `prior_width`), the part of the
  differential phase with no closure: per frame, the baseline phases are
  projected onto the telescope-differenced subspace φ_ab = a_a − a_b, which is
  orthogonal to every closure, leaving N − 1 combinations per channel for N
  telescopes.

Each line channel then has (N − 1)(N − 2)/2 closure phases plus N − 1
closure-free differential-phase combinations, not one per baseline. The
projection's propagated covariance is whitened as one dense block per frame.

**What is approximated.** The cross-covariance between the projected
differential phases and the closure phases is neglected. It is exactly zero
only when a frame and channel's baseline errors are equal; otherwise the
independent-block likelihood is not exact, and the joint covariance is
preferable where available. The residuals are treated as linear (Gaussian),
which holds while differential phases stay well below π. A channel flagged on
any baseline of a frame is dropped from that frame.

## Triple amplitudes beside closure phases

`extras=("t3amp",)` fits `T3AMP` with the closure phases:

```python
data = OIData(path, extras=("t3amp",))
```

Two things are accounted for:

- **Shared baselines.** Triangles of one frame and channel that share a
  baseline are correlated as |T||T|ᵀ/3, with T the triangle-by-baseline matrix
  ([Kammerer et al. 2020](references.md#kammerer2020) give the signed form for
  closure phases). This assumes independent, equal noise on every baseline;
  where stations differ in noise, quoted errors may be too large or too small.
  In a linear calculation with one station twice as noisy as the rest, the error
  on an offset common to all triangles is within 5% of the true scatter, and
  errors on differences between triangles are off by up to about 30%.
  Four telescopes give 4 independent triple amplitudes; six give 15 from 20
  triangles. χ² per degree of freedom, error scales and the evidence count the
  independent ones. Calibration gains are marginalized with `VISAMP` and V²
  through the same correlation.
- **Noise bias.** The modulus of a noisy triple product is biased high
  ([Gudbjartsson & Patz 1995](references.md#gudbjartsson1995)), by about
  `T3AMPERR`² / (2 `T3AMP`). The data are compared with
  √(model² + `T3AMPERR`²). This assumes additive noise, equal and independent
  on the real and imaginary parts of the triple product, with `T3AMPERR` its
  size. `data.model()` still returns the noiseless |V₁V₂V₃|. The bias uses
  `T3AMPERR` as read: error scales and floors widen the error bars and leave it
  alone.
  The correction assumes `T3AMPERR` is additive noise. Where it is mostly
  calibration error, `T3AMP` is over-corrected by a fraction
  `T3AMPERR`² / (2 `T3AMP`²), about 0.1% for 5% errors.
  Simulated
  data carry the same bias, set by `T3AMPERR` whether or not noise is added and
  whatever its `noise_scale`.

virgil does not correct:

- the photon bias of the triple product
  ([Wirnitzer 1985](references.md#wirnitzer1985));
- the calibration of `T3AMP`, which must be done in reduction;
- noise shared with V² from the same frames, so the two count some photons
  twice.

Gains are linearized about the model. Images reconstructed with `T3AMP` have
not been validated.

**Neither this fit nor the [bispectrum](#the-bispectrum) has been
validated.** Read
[the limits of their error bars](#limits-of-the-triple-amplitude-error-bars)
before relying on either.

virgil has no free scale for `T3AMP` alone:
[`with_gains`](api/oidata.md) marginalizes gains on |V| per frame within a
width you state, and these move V² and `T3AMP` together. The gains are
linearized: state the width you have measured and keep it narrow (see
[safe widths](api/gains.md#safe-widths), tested with V² alone).

## The bispectrum

!!! warning "Experimental, and not validated"
    Never the default. It failed its validation in simulation and has not been
    tested on real data: see
    [the limits of its error bars](#limits-of-the-triple-amplitude-error-bars).
    Check its results against a closure-phase fit.

[`with_bispectrum`][virgil.oidata.OIData.with_bispectrum] replaces the closure
phases and `T3AMP` of a record by the complex bispectrum.

**When to use it.** Where closure phases alone are enough, use those. The
bispectrum is for fits that need `T3AMP`: near visibility nulls, where the
lowest signal-to-noise ratio of a bispectrum is below about 2 (there the phase
wraps and the amplitude is biased, while the mean of the complex bispectrum
stays Gaussian), and where `T3AMPERR` was estimated from a limited number of
frames, which [biases a fit of `T3AMP`](#limits-of-the-triple-amplitude-error-bars).
No gain in image quality has been shown.

**Fit, then refit once.** The noise is described from a *reference* model, a
point source by default. Fit, then build the covariance again with the result:

```python
data = OIData(path, extras=("t3amp",)).with_bispectrum(vis="drop")
first = fit(model, priors, data)
data = data.with_bispectrum(reference=first.model)
result = fit(first.model, priors, data)
```

A poor reference costs correct error bars rather than a bias (in simulation,
0.6 to 1.4 times the true scatter with a point source). To compare the evidence
of several models, use the same data, reference, `q` and `scale_sd` for all of
them.

**What is fitted.** For each frame and channel, the residual is
`T3AMP` exp(i `T3PHI`) − s B, the real and imaginary parts of every triangle
together, with B = V_ab V_bc V*_ac of the model. It is Gaussian with a
covariance fixed by the reference: errors along the reference bispectrum and
across it, taken from `T3AMPERR` and |`T3AMP`| × `T3PHIERR`
([Thiébaut & Young 2017](references.md#thiebaut2017), Eq. 53, who take the
axes from the measured phase), circular at a null, and correlated between
triangles that share baselines as independent baseline noise would make them,
with `q` the noise power per baseline in one short frame relative to |V|².

**virgil does not use the file's errors triangle by triangle: it smooths them
over exposures, channels and triangles.** An error estimated from the same
frames as the data tends to be smaller where the amplitude happens to be low,
so those points would get too much weight and the fit would be biased. virgil
divides each squared error by the size that additive noise would give it at
the reference, fits one factor per exposure, per channel and per triangle of
telescopes to what is left, and multiplies the size back. Noise that differs
between exposures, channels or telescopes is kept. Channels are matched between
exposures whose wavelength grids differ a little; other bands and spectral
resolutions have channel factors of their own.

[`select`][virgil.oidata.OIData.select] and splits keep the errors as smoothed
over the full data. Calling `with_bispectrum` again smooths over what is left,
which in two examples differed by 0.25 to 0.3 quoted errors.

The fixed covariance from a reference, the correlation from `q` and the
smoothing are virgil's own derivation.

The amplitude scale s, one per exposure, is marginalized analytically under
s ~ N(1, `scale_sd`²). It absorbs losses of coherence and calibration errors
shared by the triangles of an exposure. The default width 0.5 is meant to be
weakly informative: wide enough for a coherence loss of some tens of per cent,
so that the data set s, and narrow enough that s < 0 has little prior weight
(2%). Keep `scale_sd` well below 1: a wider prior gives weight to s < 0,
which reverses every bispectrum of an exposure. Simulated data draw s above 0
only. `scale_sd=None` fixes s at 1.

The marginal's determinant (at unit error scale) is left out, because it
favours faint models once per exposure. The prior on s is then in effect flat
in ln s, and held near 1 by `scale_sd`. The log-likelihood lacks a term per
exposure that is nearly the same for every model of the same data, reference,
`q` and `scale_sd`: in binaries of flux ratio 0 to 0.9 it varied by 0.04 to
0.06 in ln L per exposure. Over many exposures this adds up, so treat a small
difference in evidence between models with caution.

**Limits.**

- For averaged, calibrated bispectra only. A single frame with strong phase
  jitter is not Gaussian in the complex plane, and uncalibrated coherence loss
  that differs between triangles biases the fit.
- The smoothing of the errors needs several exposures or channels. With one
  exposure and one channel nothing is smoothed, and the bias from the errors
  remains in full. In simulations (4 telescopes, 80 frames × channels, one
  flux fitted) the bias left was up to 0.2 quoted errors with the scale free.
  With the scale fixed it was about 0.5, both with one channel and 24
  exposures and with averages of 10 frames. With one channel and 24 exposures
  and the scale free it was within 0.1.
- Channels are taken as independent. Errors that all channels share, such as
  piston, give error bars that are too small.
- Error bars can be too small: see
  [below](#limits-of-the-triple-amplitude-error-bars).
- `T3AMP` must be calibrated and corrected for the photon bias of the triple
  product ([Wirnitzer 1985](references.md#wirnitzer1985)). virgil does neither.
- V², `VISAMP` and correlated fluxes from the same frames as `T3AMP` count the
  same photons twice; `vis="drop"` removes them.
- Its evidence is not comparable with that of a closure-phase fit, since the
  data are different.

**Refused:** data without closure phases, or without a `T3AMP` for each; `T3AMP`
that is all zero (as AMICAL writes it) or lacks a positive, finite error;
visibility amplitudes without `vis="drop"`; repeated triangles; projected
phases; calibration gains and closure-phase offsets. There is no
signal-to-noise cut, since cutting on measured values selects on the noise.
The pipelines do not take bispectrum data; use [`fit`][virgil.fitting.fit].
`phi_error` and `phi_scale` do not apply; scale its errors with
`with_error_scale({"bispectrum": s})`, or fit the factor with
[`rescale_errors`][virgil.detection.rescale_errors]; either multiplies the
whole covariance by s².

## Limits of the triple-amplitude error bars

Neither way of fitting triple amplitudes is validated: not
[`with_bispectrum`](#the-bispectrum), and not
[`T3AMP` beside closure phases](#triple-amplitudes-beside-closure-phases).
Check important results against a fit of the closure phases alone. The figures
here come from simulations of four and six telescopes in
[virgil-validation](https://github.com/benjaminpope/virgil-validation), with
virgil's default settings. `T3AMP` has no default scale, so its fits were given
one per exposure of the true width, 5%. Neither method has been tested on
simulated or real aperture-masking data.

### The bispectrum

The bispectrum failed its validation. On held-out simulations, nine of ten
ordinary cases passed. The other (six telescopes, simple additive noise,
signal-to-noise ratio about 10) missed a limit set beforehand by one fit in
4000: the flux ratio of a binary scattered 6% more than quoted. The cause is
the default `q = 0.3`, when the simulated frames were much quieter.

Other cases have no held-out result. In trial runs of 500 fits, and in linear
calculations, the true scatter was larger than quoted by:

| Case | Larger than quoted by |
|---|---|
| Uniform disk past its first null | 18–54% |
| One telescope four times noisier (closure phases alone are safer here) | 3–29% |
| One channel, six telescopes, additive noise | 10–18% |
| Binary near a null, six telescopes, additive noise | up to 15% |
| Phase-calibration error of 0.1 rad | 3–17% |

- The bias was at most about 0.14 quoted errors in these runs.
- For the separation of a nearly equal binary it did much better than closure
  phases alone.
- Lowering `q` is not a general cure: at 0.1, the cases with a noisier
  telescope reach 1.4 to 2.0 times the quoted error. Set `q` only from known
  frame noise.

### `T3AMP` beside closure phases

This fit has not been validated either, and was never run on held-out
simulations. In trial runs:

- In ordinary cases the error bars were mostly 5–10% too small (at most 12%).
  The correlation of 1/3 between triangles that virgil assumes holds only when
  all baselines are equally noisy.
- Near nulls it was biased, by up to about 2 quoted errors.
- With errors estimated from the same frames as the data, as in most files, it
  was biased by up to about 1.8 quoted errors. virgil does not smooth the
  errors of `T3AMP`.

### Which did better

In the trial runs the bispectrum did better near nulls, with errors estimated
from the same frames, and with phase-calibration errors, and its error bars
were closer to the truth in ordinary cases. `T3AMP` beside closure phases did
better when one telescope was much noisier than the rest: its scatter was then
within 4% of that quoted.

## Error floors

[`with_error_floor`][virgil.oidata.OIData.with_error_floor] sets a minimum
uncertainty per observable, like PMOIRED's `min error` and `min relative
error`:

```python
import numpy as np

data = data.with_error_floor(
    absolute={"phi": np.deg2rad(0.5), "visphi": np.deg2rad(0.3)},
    relative={"vis": 0.02, "flux": 0.01},
)
```

Each σ becomes max(σ, absolute, relative × |data|), a fixed change to the
data. The fitted counterpart is the `noise=` terms (`vis_scale`,
`vis_error_rel`, `vis_error`, `phi_error`, …), which add in quadrature
relative to the *model*. Both use one rule, `_utils.inflate_errors`, exposed by
[`inflated_errors`][virgil.likelihood.inflated_errors] with `where=` and
`combine=`. Closure phases from four or more telescopes are floored before
whitening, and their periodic penalty rows keep the effective error 1/√(2π),
so the floor never enters the normalization twice. The `noise=` terms act on
V² and closure phases only; extra observables take fixed floors.

## Bias of low-S/N amplitudes

Visibility amplitudes measured at low S/N are biased high, because noise adds
in quadrature: E|V̂| ≈ √(|V|² + σ²). The bias is about σ / (2 S/N), a sixth
of σ at S/N = 3 and 5% of σ at S/N = 10. virgil does not debias VISAMP. The
bias matters when the fit averages many channels, since it does not average
down. For low-S/N data, either fit V² (unbiased once the pipeline has
subtracted the noise power), or debias the amplitudes before reading, as
eht-imaging's `debias` does: |V| → √max(|V|² − σ², 0).

## Bandwidth smearing

`OIData(path, bandwidth=True)` keeps the channel widths
(`OI_WAVELENGTH.EFF_BAND`) as `OIData.bandwidth`, and
`data.with_bandwidth(dlambda)` sets them for simulated data; by default they
are ignored. Models are then evaluated with each component's offset phasor
multiplied by the boxcar-channel envelope
`sinc(π Δλ (u dra + v ddec) / λ²)`, applied to a `System`'s components before
they are weighted and summed. An extended component is smeared as if it sat
at its centre offset. See `virgil.models.smeared_model`.

Supported models are `System`s of components (nested to any depth),
`BinaryModelCartesian` and `BinaryModelAngular` (smeared as their
`to_system()`), `Resolved` pieces (zero visibility, so nothing to smear) and
`Rotated` scenes of these. `Image` and other models raise a `TypeError`
naming them; an `OrbitalBinary` is smeared through its `at(mjd)` snapshot,
which `OIData` evaluates for each sample.

## Not yet

virgil does not yet model the spectral-resolution kernel, the primary beam
(fibre coupling), differential visibility amplitudes
(`AMPTYP='differential'`), or fitted `noise=` terms for the extra
observables. The wavelength scale (`wavel_scale`, from
`OIData.with_wavelength_scale`) does not yet rescale the OI_FLUX wavelengths.
