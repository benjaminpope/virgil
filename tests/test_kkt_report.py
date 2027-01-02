"""kkt_report: convergence certificates of image fits (not a loss plateau)."""

import warnings
from pathlib import Path
from types import SimpleNamespace

import equinox as eqx
import jax
import jax.numpy as np
import numpy as onp
import numpyro.distributions as dist
import pytest

from virgil import PowerLaw
from virgil import fitting as fitting_module
from virgil import imaging as imaging_module
from virgil.coverage import ami_grid_record, nrm_oidata
from virgil._precision import cast_tree
from virgil.fields import LatentField
from virgil.fitting import _EXACT_DIAG, FitResult, _Objective, fit
from virgil.imaging import (
    GUARD_NATS,
    KKT_TOL,
    KKT_W_TOL,
    TSV,
    Z_TOL,
    Centroid,
    Laplacian,
    LogSum,
    MaxEntropy,
    _band_limit,
    _linear_certificate,
    _smooth,
    image_priors,
    kkt_report,
    l_curve,
    newton_polish,
)
from virgil.models import (
    Image,
    LinearImage,
    PointSource,
    System,
)
from virgil.oidata import OIData

from ._compiles import count_compiles

MAS = onp.pi / 180 / 3600e3  # radians per milliarcsecond

DATA = OIData(ami_grid_record(pitch_m=1.0))

pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")


@pytest.fixture(autouse=True)
def _x64():
    with jax.enable_x64(True):
        yield


def _disc(n, flux=1.0):
    yy, xx = onp.mgrid[:n, :n] - (n - 1) / 2
    disc = (xx**2 + yy**2 < (n / 8) ** 2).astype(float)
    return flux * disc / disc.sum()


def _scene(pixels, scale, parametrization="linear"):
    env = LinearImage(
        pixels, scale, parametrization=parametrization, reference_flux=0.5
    )
    return System(star=PointSource(), env=env)


def _problem(n, scale, parametrization="linear"):
    """A start scene, its priors and noisy data from a disc."""
    flat = onp.full((n, n), 0.5 / n**2)
    flat = onp.sqrt(flat) if parametrization == "sqrt" else flat
    start = _scene(flat, scale, parametrization)
    data = DATA.with_model(
        _scene(_disc(n, 0.5), scale),
        key=jax.random.PRNGKey(1),
        noise_scale=3.0,
    )
    return start, image_priors(start), data


def _polish(
    result,
    start,
    priors,
    data,
    regularizers,
    method,
    rounds=3,
    gtol=1e-4,
    **kw,
):
    """Restart a fit: the stop tolerance is relative to the start gradient, so a
    restart from a converged point goes on to a tighter one. Since I5 ``fit`` stops
    at the first certified round, so the tests of the older statistics (``kkt_w``,
    ``kkt_rel``), which need an over-converged optimum, still polish."""
    for _ in range(rounds):
        result = fit(
            start,
            priors,
            data,
            regularizers,
            method=method,
            gtol=gtol,
            init=result.values,
            **kw,
        )
    return result


def _report(
    n,
    scale,
    regularizers,
    parametrization="linear",
    rounds=1,
    polish_gtol=1e-4,
    **options,
):
    start, priors, data = _problem(n, scale, parametrization)
    result = fit(start, priors, data, regularizers, method="lbfgsb", **options)
    result = _polish(
        result,
        start,
        priors,
        data,
        regularizers,
        "lbfgsb",
        rounds,
        polish_gtol,
    )
    return kkt_report(result, priors, data, regularizers)


TSV_ = [TSV(3.0, path="env", beam_mas=60.0)]


def test_bounded_linear_optimum_is_converged_with_active_bounds():
    # Noise-free data from a disc with zeros around it: the disc is a global
    # minimum of chi^2 (zero residual) on the box pixels >= 0, so its gradient
    # is zero up to rounding, and its zero pixels are weakly active bounds (see
    # the next test for strictly active ones). pg_rel is
    # then rounding against the flat start's gradient, far below KKT_TOL. Built
    # directly rather than fitted (#674): where L-BFGS-B stalls is
    # platform-dependent, and a stalled fit is rightly not converged.
    n, scale = 10, 24.0
    flat = onp.full((n, n), 0.5 / n**2)
    start, disc = _scene(flat, scale), _disc(n, 0.5)
    data = DATA.with_model(_scene(disc, scale), noise_scale=0.0)
    priors = image_priors(start)
    result = FitResult(start, {"env.pixels": disc}, {})
    assert (disc == 0).any()  # bounds active
    report = kkt_report(result, priors, data)
    image = report["images"]["env"]
    assert report["converged"], report
    assert image["z_max"] < Z_TOL
    assert image["dead_fraction"] == 0.0  # bound-active zeros are not dead


def test_strictly_active_bounds_are_projected_out():
    # Zero pixels whose gradient pushes outward (g > 0, multiplier > 0) are at a
    # KKT point: x - clip(x - g, 0, inf) is exactly zero there, so pg_rel and
    # kkt_w are zero and nothing is a violation. With the sign flipped every
    # zero pixel wants flux.
    n = 10
    image = _scene(onp.full((n, n), 0.5 / n**2), 24.0).get("env")
    x = _disc(n, 0.5).ravel()
    g = onp.where(x == 0.0, 1.0, 0.0)
    out, ok = _linear_certificate(x, g, image, 1.0, 3.0)
    assert ok and out["pg_rel"] == 0.0 and out["kkt_w"] == 0.0
    assert out["zero_violation"] == 0.0
    out, ok = _linear_certificate(x, -g, image, 1.0, 3.0)
    assert not ok and out["zero_violation"] == 1.0 and out["pg_rel"] == 1.0


def test_bounded_linear_fit_stopped_early_is_not_converged():
    report = _report(10, 24.0, TSV_, rounds=0, max_steps=5)
    assert not report["converged"]
    assert report["images"]["env"]["kkt_w"] > KKT_W_TOL


def test_zero_pixel_wanting_flux_is_a_violation():
    start, priors, data = _problem(10, 24.0)
    result = fit(start, priors, data, TSV_, method="lbfgsb", gtol=1e-6)
    result = _polish(result, start, priors, data, TSV_, "lbfgsb")
    pixels = onp.asarray(result.values["env.pixels"]).copy()
    pixels[_disc(10) > 0] = (
        0.0  # the lit pixels sit at a bound they want to leave
    )
    result = FitResult(start, {"env.pixels": pixels}, {})
    report = kkt_report(result, priors, data, TSV_)
    assert report["images"]["env"]["zero_violation"] > 0.0
    assert not report["converged"]


@pytest.mark.parametrize("steps, converged", [(5000, True), (5, False)])
def test_sqrt_maxentropy(steps, converged):
    reg = [MaxEntropy(5.0, path="env")]
    report = _report(
        32,
        7.5,
        reg,
        "sqrt",
        rounds=3 * converged,
        polish_gtol=1e-7,
        max_steps=steps,
    )
    image = report["images"]["env"]
    assert image["kind"] == "sqrt" and "band_limit" in image
    if converged:
        assert image["kkt_rel"] < KKT_TOL and image["want_grow"] == 0.0
        assert image["kkt_w"] < KKT_W_TOL
        assert report["converged"] is True, report
    else:
        assert not report["converged"]


def _ring(n, flux=1.0):
    yy, xx = onp.mgrid[:n, :n] - (n - 1) / 2
    r = onp.hypot(xx, yy)
    ring = ((r > n / 8) & (r < n / 4)).astype(float)
    return flux * ring / ring.sum()


def _softmax_problem(n=32, scale=7.5, shape=_disc):
    truth = Image(onp.log(shape(n) + 1e-3), scale)
    data = DATA.with_model(truth, noise_scale=0.0)
    return truth, Image(onp.zeros((n, n)), scale), data


@pytest.fixture(scope="module")
def softmax_mem():
    with jax.enable_x64(True):
        _, start, data = _softmax_problem()
        priors, reg = image_priors(start), [MaxEntropy(30.0)]
        full = fit(start, priors, data, reg, method="lbfgs", gtol=1e-6)
        full = _polish(full, start, priors, data, reg, "lbfgs", 3)
    return start, priors, data, reg, full


def test_softmax_maxentropy_converges_and_stopped_fit_does_not(softmax_mem):
    start, priors, data, reg, full = softmax_mem
    short = fit(start, priors, data, reg, method="lbfgs", max_steps=5)
    done = kkt_report(full, priors, data, reg)
    assert done["converged"], done
    assert done["images"]["."]["band_limit"] < 2.0
    assert done["images"]["."]["kkt_w"] < KKT_W_TOL
    assert not kkt_report(short, priors, data, reg)["converged"]


def test_frozen_softmax_pixels_want_to_grow():
    # Four disc pixels start at 1e-12: their eta-gradient is b times their flux
    # gradient, so the softmax cannot raise them and the fit converges on the
    # other pixels (kkt_rel ~ 1e-8, so the want_grow margin is its KKT_TOL floor).
    # Their flux gradient keeps the entropy's -alpha ln b ~ 30 x 27.6 against
    # the others', far beyond that margin, whatever the fit's path. (An
    # unregularised fit, #674, drives other pixels to b = 0 on some platforms.)
    _, _, data = _softmax_problem()
    eta = onp.zeros((32, 32))
    eta[15:17, 15:17] = onp.log(1e-12)
    start = Image(eta, 7.5)
    priors, reg = image_priors(start), [MaxEntropy(30.0)]
    kw = {"certify": False}  # fit would lift the frozen pixels out
    result = fit(start, priors, data, reg, method="lbfgs", gtol=1e-6, **kw)
    result = _polish(result, start, priors, data, reg, "lbfgs", 3, **kw)
    report = kkt_report(result, priors, data, reg)
    image = report["images"]["."]
    assert image["want_grow"] == 4 / 32**2, report
    assert not report["converged"]


def test_noise_parameters_are_nuisances():
    start, priors, data = _problem(6, 40.0, "sqrt")
    noise, reg = (
        {"vis_scale": dist.Uniform(0.0, 10.0)},
        [MaxEntropy(5.0, path="env")],
    )
    result = fit(start, priors, data, reg, noise=noise)
    report = kkt_report(result, priors, data, reg, noise=noise)
    assert any(k.startswith("noise") for k in report["nuisances"])


def _gaussian_log_image(n, width):
    yy, xx = onp.mgrid[:n, :n] - (n - 1) / 2
    return -(xx**2 + yy**2) / (2 * width**2)


def test_band_limit_is_small_for_smooth_and_large_for_rough_images():
    n, scale, cut = 32, 7.5, 1.0 / (4 * 7.5 * MAS)
    smooth = onp.exp(_gaussian_log_image(n, 5.0))
    rough = smooth * onp.exp(
        0.5 * onp.random.default_rng(0).normal(size=(n, n))
    )
    assert _band_limit(smooth, scale, cut) < 1.5
    assert _band_limit(rough, scale, cut) > 2.0 * _band_limit(
        smooth, scale, cut
    )


def _reference_band_limit(eta, dx, cut):
    """The diagnosis' f_eta / f_floor (testAB/ab.py), windows in mas FWHM."""
    n, fwhm = eta.shape[0], 2 * onp.sqrt(2 * onp.log(2))

    def conv(x, fwhm_mas):
        s, fk = fwhm_mas / fwhm / dx, onp.fft.fftfreq(2 * n)
        g = onp.exp(
            -2 * onp.pi**2 * s**2 * (fk[:, None] ** 2 + fk[None, :] ** 2)
        )
        pad = onp.fft.irfft2(
            onp.fft.rfft2(x, s=(2 * n, 2 * n)) * g[:, : n + 1],
            s=(2 * n, 2 * n),
        )
        return pad[:n, :n]

    def frac(f):
        k = onp.fft.fftfreq(2 * n, d=dx * MAS)
        q = onp.hypot(k[:, None], k[None, :])
        p = onp.abs(onp.fft.fft2(f, s=(2 * n, 2 * n))) ** 2
        return p[q > cut].sum() / p.sum()

    b = onp.exp(eta - eta.max())
    mask = conv(b, 30.0) >= 1e-3 * conv(b, 30.0).max()
    win = onp.clip(conv(mask.astype(float), 20.0), 0, 1)
    k = onp.fft.fftfreq(n, d=dx * MAS)
    q = onp.hypot(k[:, None], k[None, :])
    low = onp.fft.ifft2(onp.fft.fft2(eta) * (q <= cut)).real
    return frac(win * (eta - eta[mask].mean())) / frac(
        win * (low - low[mask].mean())
    )


def test_band_limit_matches_the_diagnosis_reference():
    n, dx = 48, 6.0
    eta = _gaussian_log_image(n, 6.0) + 0.3 * onp.random.default_rng(1).normal(
        size=(n, n)
    )
    # One resolution element is 18 mas; nudged so no frequency bin sits on the cut.
    cut = 1.0000001 / (18.0 * MAS)
    expected = _reference_band_limit(eta, dx, cut)
    assert _band_limit(onp.exp(eta), dx, cut) == pytest.approx(
        expected, rel=1e-6
    )


# The band_limit gate that rejected these optima at 10 mas pixels (#751) is out of
# the verdict. The ring fit itself still stalls on optax L-BFGS (method="lbfgs"; I3
# restarts only L-BFGS-B), so its over-converged case is not reached. With I5's
# certificate-driven rounds the fit is now reported failed (limit, one round, guard
# fired, after 20000 steps; z_max 14 on one machine and 910 on another) instead of
# converged, but the optimizer still does not reach the certificate (#751): the
# case is listed in tests/known_issues.toml until it does.


@pytest.mark.parametrize(
    "shape, scale",
    [
        (_disc, 5.0),
        (_disc, 10.0),
        (_ring, 5.0),
        # Nightly: it runs to the step limit, about two minutes on CI.
        pytest.param(_ring, 10.0, marks=pytest.mark.integration),
    ],
)
def test_converged_gate_holds_across_morphology_and_resolution(shape, scale):
    # New scenes (the ring is new): a fit stopped after 5 steps is not
    # converged, an over-converged one is. Thresholds are never adjusted.
    _, start, data = _softmax_problem(scale=scale, shape=shape)
    priors, reg = image_priors(start), [MaxEntropy(30.0)]
    short = fit(start, priors, data, reg, method="lbfgs", max_steps=5)
    full = fit(start, priors, data, reg, method="lbfgs", gtol=1e-6)
    full = _polish(full, start, priors, data, reg, "lbfgs", 3, gtol=1e-6)
    assert not kkt_report(short, priors, data, reg)["converged"]
    done = kkt_report(full, priors, data, reg)
    assert done["converged"] is True, done


def test_band_limit_refuses_non_square_images():
    img = onp.ones((8, 12))
    with pytest.raises(ValueError, match="square"):
        _band_limit(img, 7.5, 1.0 / (4 * 7.5 * MAS))
    with pytest.raises(ValueError, match="square"):
        _smooth(img, 1.0)


@pytest.mark.parametrize("method", ["lbfgs", "lm"])
def test_unboxed_fit_with_a_uniform_prior_has_no_box_in_the_certificate(
    method,
):
    # 764#1: a non-lbfgsb fit works in unconstrained coordinates, so a Uniform
    # prior's [low, high] must not clip the KKT gradient. Noiseless data from
    # the truth: the truth is the exact optimum, so the gradient there is ~0.
    truth = System(
        star=PointSource(),
        comp=PointSource(flux=1.0, dra=60.0, ddec=30.0),
    )
    data = DATA.with_model(truth)
    priors = {
        "comp.flux": dist.Uniform(0.7, 1.3),
        "comp.dra": dist.Uniform(0.0, 100.0),
        "comp.ddec": dist.Uniform(0.0, 50.0),
    }
    start = System(
        star=PointSource(),
        comp=PointSource(flux=0.99, dra=59.9, ddec=30.1),
    )
    result = fit(start, priors, data, method=method)
    assert abs(float(result.values["comp.flux"]) - 1.0) < 1e-6
    report = kkt_report(result, priors, data)
    for entry in report["nuisances"].values():
        assert entry["z"] < Z_TOL, report
    assert report["converged"], report


def test_threshold_is_patched_in_its_new_home(monkeypatch):
    # The noiseless optimum of the bounded-linear test, built directly (#674):
    # z is rounding, so converged flips only if Z_TOL is read from imaging.
    from virgil import fitting, imaging

    n, scale = 10, 24.0
    flat = onp.full((n, n), 0.5 / n**2)
    start, disc = _scene(flat, scale), _disc(n, 0.5)
    data = DATA.with_model(_scene(disc, scale), noise_scale=0.0)
    priors = image_priors(start)
    result = FitResult(start, {"env.pixels": disc}, {})

    def converged():
        return kkt_report(result, priors, data)["converged"]

    assert converged()
    # set by hand: monkeypatch's undo differs across versions for a name that
    # a module __getattr__ serves
    fitting.Z_TOL = -1.0
    try:
        assert converged()  # patching the old name has no effect
    finally:
        del fitting.Z_TOL
    monkeypatch.setattr(imaging, "Z_TOL", -1.0)
    assert not converged()


# ---------------------------------------------------------------------------
# The Level 1 certificate (design D-I, package I4)
# ---------------------------------------------------------------------------


def _optimum(n=10, scale=24.0, regularizers=()):
    """A noiseless bounded-linear scene at its exact optimum (the disc)."""
    start = _scene(onp.full((n, n), 0.5 / n**2), scale)
    disc = _disc(n, 0.5)
    data = DATA.with_model(_scene(disc, scale), noise_scale=0.0)
    result = FitResult(start, {"env.pixels": disc}, {})
    return result, image_priors(start), data, disc


def _dense_z(result, priors, data, key="env.pixels"):
    """Max |z| of a bounded linear image from dense autodiff and a dense Jacobian."""
    with jax.enable_x64(True):
        model, priors, data = cast_tree(
            (result.model, priors, data), "float64"
        )
        problem = _Objective(model, priors, data, boxed=True)
        z = problem.init(result.values)
        x = np.asarray(z[key], float).ravel()

        def at(f):
            return {**z, key: f.reshape(z[key].shape)}

        g = onp.asarray(jax.grad(lambda f: problem.loss(at(f)))(x))
        jac = jax.jacfwd(
            lambda f: problem.curvature_rows(at(f), skip_scalar=True)
        )
        h = onp.sum(onp.asarray(jac(x)) ** 2, axis=0)
        x = onp.asarray(x)
    pi = x - onp.clip(x - g / h, 0.0, onp.inf)
    return pi * onp.sqrt(h), h


def test_derived_kkt_point_passes_and_reports_the_certificate():
    result, priors, data, disc = _optimum()
    report = kkt_report(result, priors, data)
    image = report["images"]["env"]
    assert report["certified"] and report["converged"] and report["level"] == 1
    assert report["path"] == "exact" and not report["approximate"]
    assert report["z_max"] == image["z_max"] < Z_TOL
    assert image["dead_fraction"] == 0.0 and image["support_pull"] is None
    assert report["decrement_upper"] is None


def test_z_matches_a_dense_jacobian_on_the_exact_path():
    result, priors, data, disc = _optimum()
    pixels = disc.copy()
    pixels[5, 5] *= 1.5
    shifted = FitResult(result.model, {"env.pixels": pixels}, {})
    z, _ = _dense_z(shifted, priors, data)
    report = kkt_report(shifted, priors, data)
    assert report["path"] == "exact"
    # the model's constants are float32, which the dense reference keeps
    assert report["z_max"] == pytest.approx(onp.abs(z).max(), rel=1e-5)


def test_few_data_rows_take_the_exact_path_on_a_large_image():
    # 64 x 64 = 4096 pixels but fewer than _EXACT_DIAG data rows: exact in
    # min(pixels, rows) passes, with no Hutchinson probes.
    result, priors, data, disc = _optimum(64)
    pixels = disc.copy()
    pixels[32, 32] *= 1.5
    shifted = FitResult(result.model, {"env.pixels": pixels}, {})
    z, _ = _dense_z(shifted, priors, data)
    assert pixels.size > _EXACT_DIAG
    problem = _Objective(shifted.model, priors, data, boxed=True)
    rows = problem.curvature_rows(
        problem.init(shifted.values), skip_scalar=True
    )
    assert rows.size < _EXACT_DIAG
    report = kkt_report(shifted, priors, data)
    assert report["path"] == "exact" and not report["approximate"]
    assert report["z_max"] == pytest.approx(onp.abs(z).max(), rel=1e-8)


@pytest.mark.parametrize("parametrization", ["softmax", "linear", "sqrt"])
def test_z_is_invariant_to_the_image_parametrization(parametrization):
    # F31: one flux image, three parametrizations (the softmax's flux fitted, so
    # the multiplier is zero for all), at a point that is not an optimum: the
    # same z to 1e-8.
    n, scale, flux = 8, 24.0, 0.6
    rng = onp.random.default_rng(3)
    eta = onp.log(_disc(n) + 1e-3) + 0.3 * rng.normal(size=(n, n))
    f = flux * onp.exp(eta) / onp.exp(eta).sum()
    data = DATA.with_model(
        _scene(_disc(n, 0.5), scale),
        noise_scale=1.0,
        key=jax.random.PRNGKey(2),
    )

    def report(kind):
        if kind == "softmax":
            model = System(
                star=PointSource(), env=Image(eta, scale, flux=flux)
            )
            priors = {
                **image_priors(model),
                "env.flux": dist.Uniform(0.01, 5.0),
            }
            values = {"env.log_brightness": eta, "env.flux": flux}
        else:
            pixels = f if kind == "linear" else onp.sqrt(f)
            model = _scene(pixels, scale, kind)
            priors, values = image_priors(model), {"env.pixels": pixels}
        return kkt_report(FitResult(model, values, {}), priors, data)

    got, ref = report(parametrization), report("linear")
    for name in ("z_max", "z_rms"):
        assert got[name] == pytest.approx(ref[name], rel=1e-8)
    assert got["z_max"] > Z_TOL  # not an optimum


def test_a_zeroed_lit_pixel_fails_with_a_dead_fraction():
    result, priors, data, disc = _optimum()
    pixels = disc.copy()
    assert disc[5, 5] > 0  # the zeroed pixel is lit
    pixels[5, 5] = 0.0
    report = kkt_report(
        FitResult(result.model, {"env.pixels": pixels}, {}), priors, data
    )
    assert (
        not report["converged"]
        and report["images"]["env"]["dead_fraction"] > 0.0
    )


@pytest.mark.parametrize(
    "target, passes, rel", [(0.5, False, 2e-2), (0.05, True, 1e-3)]
)
def test_a_displaced_pixel_has_z_of_h_delta_over_root_h_data(
    target, passes, rel
):
    # Noise-free data and no penalty: at the optimum the residuals vanish, so
    # H_jj = H^d_jj and the displaced pixel's z is sqrt(H_jj) delta (no other
    # pixel exceeds it, by Cauchy-Schwarz).
    result, priors, data, disc = _optimum()
    j = (5, 5)
    assert disc[j] > 0
    _, h = _dense_z(result, priors, data)
    pixels = disc.copy()
    pixels[j] += target / onp.sqrt(h[5 * 10 + 5])
    report = kkt_report(
        FitResult(result.model, {"env.pixels": pixels}, {}), priors, data
    )
    assert report["converged"] is passes
    # exact to first order in the displacement (rel is the measured second-order
    # drift at z = 0.5); the displaced pixel carries
    # the largest z (Cauchy-Schwarz), so z_max is its z
    assert report["z_max"] == pytest.approx(target, rel=rel)


def test_an_upper_bound_is_respected():
    # A pixel held at its upper bound whose gradient pushes it outward is at a
    # KKT point: bounding it removes its own z from the report.
    result, priors, data, disc = _optimum()
    pixels = disc.copy()
    pixels[5, 5] *= 0.5
    free = kkt_report(
        FitResult(result.model, {"env.pixels": pixels}, {}), priors, data
    )
    hi = onp.full((10, 10), onp.inf)
    hi[5, 5] = pixels[5, 5]
    bounded = {
        **priors,
        "env.pixels": dist.Uniform(onp.zeros((10, 10)), hi).to_event(2),
    }
    held = kkt_report(
        FitResult(result.model, {"env.pixels": pixels}, {}), bounded, data
    )
    assert held["z_max"] < free["z_max"]


def test_support_pull_is_reported_not_gated():
    # Data from a disc larger than the circular support: the restricted fit is
    # certified, and the data's pull on flux outside the support is reported.
    n, scale = 12, 24.0
    support = onp.zeros((n, n), bool)
    support[4:7, 5:8] = True
    support[7, 6] = True
    start = LinearImage(
        onp.full((n, n), 0.5 / n**2),
        scale,
        support=support,
        reference_flux=0.5,
    )
    model = System(star=PointSource(), env=start)
    yy, xx = onp.mgrid[:n, :n] - (n - 1) / 2
    wide = (xx**2 + yy**2 < 2.2**2).astype(float)
    data = DATA.with_model(
        _scene(0.5 * wide / wide.sum(), scale), noise_scale=0.0
    )
    priors = image_priors(model)
    result = fit(
        model, priors, data, method="lbfgsb", gtol=1e-9, max_steps=5000
    )
    result = _polish(result, model, priors, data, (), "lbfgsb", 3, 1e-9)
    report = kkt_report(result, priors, data)
    image = report["images"]["env"]
    assert report["certified"], (
        report["guard"],
        report["decrement_lower"],
        report["kappa_est"],
    )
    assert image["support_pull"] > Z_TOL


class _Linear(eqx.Module):
    """A likelihood term linear in the pixels: whitened residuals A f - y."""

    A: jax.Array
    y: jax.Array

    def __call__(self, values):
        return self.A @ np.ravel(values["env.pixels"]) - self.y


def _linear_problem(n, rows, beam=None, weight=1e-3, seed=0):
    """Pixels fitted to ``rows`` cosine and sine rows (a DFT), its truth and TSV."""
    rng = onp.random.default_rng(seed)
    yy, xx = onp.mgrid[:n, :n] - (n - 1) / 2
    freq = rng.uniform(-0.4, 0.4, (rows, 2))
    phase = 2 * onp.pi * (freq[:, :1] * xx.ravel() + freq[:, 1:] * yy.ravel())
    a = onp.concatenate([onp.cos(phase), onp.sin(phase)]) / onp.sqrt(rows)
    if beam is not None:
        a = a * beam(xx, yy).ravel()
    truth = 50.0 + 5.0 * onp.exp(-(xx**2 + yy**2) / (n / 3) ** 2).ravel()
    start = _scene(onp.full((n, n), truth.mean()), 1.0)
    regs = [TSV(weight, path="env", beam_mas=1.0)]
    term = _Linear(np.asarray(a), np.asarray(a @ truth))
    return start, image_priors(start), term, regs, truth.reshape(n, n)


def _linear_report(n=8, rows=40, **kwargs):
    start, priors, term, regs, truth = _linear_problem(n, rows, **kwargs)
    result = FitResult(start, {"env.pixels": truth}, {})
    return kkt_report(result, priors, (), regs, likelihoods=[term])


def test_linear_data_take_the_constant_diagonal_path():
    assert _linear_report()["path"] == "linear"


def test_a_pixel_dependent_term_falls_back_to_the_exact_path():
    window = lambda x, y: 1.0 + 0.5 * onp.exp(-(x**2 + y**2) / 4.0)  # noqa: E731
    assert _linear_report(beam=window)["path"] == "exact"


def test_many_pixels_use_hutchinson_and_say_so():
    window = lambda x, y: 1.0 + 0.5 * onp.exp(-(x**2 + y**2) / 40.0)  # noqa: E731
    report = _linear_report(n=33, rows=1100, beam=window)
    assert report["path"] == "hutchinson" and report["approximate"]


def _decrement(result, priors, term, regs):
    """The exact Newton decrement of the pixel block, from dense autodiff."""
    problem = _Objective(
        result.model, priors, (), regs, likelihoods=[term], boxed=True
    )
    z = problem.init(result.values)
    x = onp.asarray(z["env.pixels"], float).ravel()

    def loss(f):
        return problem.loss(
            {**z, "env.pixels": f.reshape(z["env.pixels"].shape)}
        )

    g, h = jax.grad(loss)(x), jax.hessian(loss)(x)
    return float(0.5 * g @ onp.linalg.solve(h, g)), onp.asarray(h)


def test_guard_fires_on_a_soft_mode_displacement_below_z_tol():
    # An exact decrement of 1 nat along the softest mode of a quadratic
    # problem: z_max stays below Z_TOL, so the guard alone rejects the point,
    # and its bound is below the exact decrement.
    start, priors, term, regs, truth = _linear_problem(8, 40)
    problem = _Objective(
        start, priors, (), regs, likelihoods=[term], boxed=True
    )
    z = problem.init({"env.pixels": truth})
    loss = lambda f: problem.loss({**z, "env.pixels": f.reshape(8, 8)})  # noqa: E731
    x = onp.asarray(truth, float).ravel()
    for _ in range(3):  # Newton to the penalized optimum
        x = x - onp.linalg.solve(jax.hessian(loss)(x), jax.grad(loss)(x))
    values, vecs = onp.linalg.eigh(onp.asarray(jax.hessian(loss)(x)))
    moved = x + onp.sqrt(2.0 / values[0]) * vecs[:, 0]
    result = FitResult(start, {"env.pixels": moved.reshape(8, 8)}, {})
    dense, _ = _decrement(result, priors, term, regs)
    assert dense == pytest.approx(1.0, rel=1e-6)
    at_optimum = kkt_report(
        FitResult(start, {"env.pixels": x.reshape(8, 8)}, {}),
        priors,
        (),
        regs,
        likelihoods=[term],
    )
    assert at_optimum["guard"] == "passed" and at_optimum["certified"]
    report = kkt_report(result, priors, (), regs, likelihoods=[term])
    assert report["guard"] == "fired" and not report["certified"]
    assert report["z_max"] < Z_TOL  # the diagonal test alone would pass it
    assert report["decrement_lower"] <= dense * (1 + 1e-9)
    assert report["decrement_lower"] > GUARD_NATS


def test_guard_fires_with_a_centroid_prior():
    # A Centroid prior must not switch the soft-mode guard off: 1 nat along the
    # softest mode, with z_max below Z_TOL.
    start, priors, term, regs, truth = _linear_problem(8, 40)
    regs = [*regs, Centroid(100.0, path="env")]
    problem = _Objective(
        start, priors, (), regs, likelihoods=[term], boxed=True
    )
    z = problem.init({"env.pixels": truth})
    loss = lambda f: problem.loss({**z, "env.pixels": f.reshape(8, 8)})  # noqa: E731
    x = onp.asarray(truth, float).ravel()
    for _ in range(6):  # Newton to the penalized optimum
        x = x - onp.linalg.solve(jax.hessian(loss)(x), jax.grad(loss)(x))
    values, vecs = onp.linalg.eigh(onp.asarray(jax.hessian(loss)(x)))
    moved = x + onp.sqrt(2.0 / values[0]) * vecs[:, 0]
    result = FitResult(start, {"env.pixels": moved.reshape(8, 8)}, {})
    report = kkt_report(result, priors, (), regs, likelihoods=[term])
    assert report["z_max"] < Z_TOL
    assert report["guard"] == "fired" and not report["certified"]
    assert report["guard_convex"] is False  # free flux: b/Σb is not convex


@pytest.mark.parametrize(
    "prior, value, precision",
    [
        (dist.LogNormal(0.0, 0.5), onp.exp(0.8), 1 / 0.5**2),  # in ln x
        (dist.TruncatedNormal(2.0, 0.4, low=0.0), 0.6, (0.6 / 0.4) ** 2),
    ],
)
def test_a_gaussian_priors_precision_is_kept(prior, value, precision):
    # In ln x, the fitted coordinate: 1/σ² of a log-normal, and (x/σ)² of a
    # normal in x.
    eta = np.zeros((4, 4))
    scene = System(star=PointSource(), env=Image(eta, 20.0, flux=0.5))
    priors = {**image_priors(scene), "env.flux": prior}
    problem = _Objective(scene, priors, DATA, [], boxed=False)
    z = problem.init({"env.log_brightness": eta, "env.flux": value})
    curvature = imaging_module._prior_curvature(
        problem, "env.flux", z["env.flux"]
    )
    assert curvature == pytest.approx(precision, rel=1e-9)


def test_guard_is_skipped_for_a_non_convex_penalty():
    start, priors, term, _, truth = _linear_problem(8, 40)
    result = FitResult(start, {"env.pixels": truth}, {})
    report = kkt_report(
        result,
        priors,
        (),
        [LogSum(1e-3, path="env")],
        likelihoods=[term],
    )
    assert (
        report["guard"].startswith("skipped")
        and report["decrement_lower"] is None
    )


def test_a_displaced_nuisance_fails():
    truth = System(
        star=PointSource(), comp=PointSource(flux=1.0, dra=60.0, ddec=30.0)
    )
    data = DATA.with_model(truth)
    priors = {
        "comp.flux": dist.Uniform(0.7, 1.3),
        "comp.dra": dist.Uniform(0.0, 100.0),
        "comp.ddec": dist.Uniform(0.0, 50.0),
    }
    values = {"comp.flux": 1.0, "comp.dra": 60.0, "comp.ddec": 30.0}
    ok = kkt_report(
        FitResult(truth, values, {"method": "lbfgs"}), priors, data
    )
    assert ok["converged"]
    off = kkt_report(
        FitResult(truth, {**values, "comp.dra": 61.0}, {"method": "lbfgs"}),
        priors,
        data,
    )
    assert not off["converged"] and off["nuisances"]["comp.dra"]["z"] > Z_TOL


def test_band_limit_is_out_of_the_verdict_unless_band_tol_is_given():
    n, scale = 16, 15.0
    regs = [MaxEntropy(5.0, path="env")]
    start, priors, data = _problem(n, scale, "sqrt")
    result = fit(start, priors, data, regs, method="lbfgsb")
    result = _polish(result, start, priors, data, regs, "lbfgsb", 3, 1e-7)
    plain = kkt_report(result, priors, data, regs)
    assert "band_limit" in plain["images"]["env"]
    gated = kkt_report(result, priors, data, regs, band_tol=0.0)
    assert gated["certified"] == plain["certified"]
    assert plain["converged"] == plain["certified"] and not gated["converged"]


class _Decoder(eqx.Module):
    basis: jax.Array

    def __call__(self, latent):
        return (jax.nn.softplus(latent + 1.0) @ self.basis).reshape(8, 8)


def test_an_image_holding_a_latent_field_is_not_a_pixel_block():
    # 808 review L4: a latent image has no pixel block, so the certificate does
    # not read its coordinates as pixels (they are scored as nuisances).
    basis = onp.random.default_rng(0).uniform(0.0, 1.0, (3, 64))
    model = System(
        star=PointSource(),
        env=Image(
            LatentField(onp.zeros(3), _Decoder(np.asarray(basis))), 24.0
        ),
    )
    priors = image_priors(model)
    data = DATA.with_model(
        _scene(_disc(8, 0.5), 24.0), noise_scale=1.0, key=jax.random.PRNGKey(1)
    )
    result = fit(model, priors, data, method="lbfgs", max_steps=20)
    report = kkt_report(result, priors, data)
    assert report["images"] == {} and report["path"] == "exact"
    assert all("z" in entry for entry in report["nuisances"].values())
    assert set(report["nuisances"]) and "decrement_lower" in report


def test_a_sqrt_optimum_with_an_exactly_dark_pixel_is_certified():
    # a pixel at exactly 0 has no data curvature and no gradient: z = 0, not NaN
    n, scale = 10, 24.0
    disc = _disc(n, 0.5)
    root = onp.sqrt(disc)
    start = _scene(onp.full((n, n), onp.sqrt(0.5) / n), scale, "sqrt")
    data = DATA.with_model(_scene(root, scale, "sqrt"), noise_scale=0.0)
    report = kkt_report(
        FitResult(start, {"env.pixels": root}, {}), image_priors(start), data
    )
    assert (disc == 0).any() and onp.isfinite(report["z_max"])
    assert report["certified"], report["z_max"]


def test_a_fitted_softmax_flux_has_the_z_of_its_pixels():
    # noiseless data from the model: z is 0 at the optimum and grows with a
    # total-flux displacement (measured 0.486, 0.870, 1.56 at +2, +4, +10 %)
    n, scale, flux = 8, 24.0, 0.6
    eta = onp.log(_disc(n) + 1e-3)
    truth = System(star=PointSource(), env=Image(eta, scale, flux=flux))
    priors = {**image_priors(truth), "env.flux": dist.Uniform(0.01, 5.0)}
    data = DATA.with_model(truth, noise_scale=0.0)
    z = {}
    for shift in (1.0, 1.02, 1.04):
        model = System(
            star=PointSource(), env=Image(eta, scale, flux=flux * shift)
        )
        values = {"env.log_brightness": eta, "env.flux": flux * shift}
        report = kkt_report(FitResult(model, values, {}), priors, data)
        z[shift] = report["nuisances"]["env.flux"]["z"]
        assert z[shift] == report["images"]["env"]["z_max"]
    assert z[1.0] < Z_TOL * 1e-3  # the floor shifts it by ~3e-5
    assert z[1.02] == pytest.approx(0.486, rel=1e-2)
    assert z[1.04] == pytest.approx(0.870, rel=1e-2)


def _free_flux_problem():
    """An 8x8 softmax image with a fitted flux: the start, priors and noisy data."""
    n, scale = 8, 24.0
    truth = System(
        star=PointSource(),
        env=Image(onp.log(_disc(n) + 1e-3), scale, flux=0.6),
    )
    start = System(
        star=PointSource(), env=Image(onp.zeros((n, n)), scale, flux=0.3)
    )
    priors = {**image_priors(start), "env.flux": dist.Uniform(0.01, 5.0)}
    data = DATA.with_model(truth, noise_scale=3.0, key=jax.random.PRNGKey(1))
    return start, priors, data


@pytest.mark.parametrize(
    "regularizer",
    [MaxEntropy(100.0, path="env"), TSV(1e4, beam_mas=60.0, path="env")],
)
def test_a_free_flux_softmax_fit_with_a_strong_penalty_is_certified(
    regularizer,
):
    start, priors, data = _free_flux_problem()
    result = fit(
        start, priors, data, [regularizer], method="lbfgs", max_steps=3000,
        gtol=1e-9,
    )  # fmt: skip
    report = kkt_report(result, priors, data, [regularizer])
    assert report["certified"], (report["z_max"], report["guard"])
    assert report["kappa_est"] is not None  # CG ran past one step


def test_a_zeroed_lit_pixel_fails_alike_in_linear_and_sqrt():
    # a dead pixel at exactly 0 is seen through the data's pull in flux units,
    # not through the parametrization's (zero) gradient at 0
    n, scale = 10, 24.0
    disc = _disc(n, 0.5)
    assert disc[5, 5] > 0
    zeroed = disc.copy()
    zeroed[5, 5] = 0.0
    out = {}
    for kind, root in (("linear", lambda a: a), ("sqrt", onp.sqrt)):
        start = _scene(onp.full((n, n), 0.5 / n**2), scale, kind)
        data = DATA.with_model(
            _scene(root(disc), scale, kind), noise_scale=0.0
        )
        out[kind] = kkt_report(
            FitResult(start, {"env.pixels": root(zeroed)}, {}),
            image_priors(start),
            data,
        )
        assert not out[kind]["certified"] and out[kind]["z_max"] > 1.0
        assert out[kind]["images"]["env"]["dead_fraction"] > 0.0
    assert out["sqrt"]["z_max"] == pytest.approx(
        out["linear"]["z_max"], rel=1e-6
    )


def test_exactly_dark_pixels_under_an_entropy_penalty_stay_finite():
    # entropy curvature ~ 1/f is large, not infinite, on pixels at exactly 0:
    # the floor is relative to the brightest pixel
    n, scale = 10, 24.0
    root = onp.sqrt(_disc(n, 0.5))
    start = _scene(onp.full((n, n), onp.sqrt(0.5) / n), scale, "sqrt")
    data = DATA.with_model(_scene(root, scale, "sqrt"))
    report = kkt_report(
        FitResult(start, {"env.pixels": root}, {}),
        image_priors(start),
        data,
        [MaxEntropy(1.0, path="env")],
    )
    assert (root == 0).any() and onp.isfinite(report["z_max"])
    assert report["guard"] in ("passed", "fired")
    assert onp.isfinite(report["decrement_lower"])


def test_a_displaced_pixel_with_a_penalty_still_has_z_of_the_data_diagonal():
    # with a penalty the optimum is not residual-free; at the penalized
    # optimum a displacement delta leaves z = sqrt(H^d_jj) delta to first order
    start, priors, term, regs, truth = _linear_problem(8, 40, weight=1e-1)
    problem = _Objective(
        start, priors, (), regs, likelihoods=[term], boxed=True
    )
    z = problem.init({"env.pixels": truth})
    loss = lambda f: problem.loss({**z, "env.pixels": f.reshape(8, 8)})  # noqa: E731
    x = onp.asarray(truth, float).ravel()
    for _ in range(3):
        x = x - onp.linalg.solve(jax.hessian(loss)(x), jax.grad(loss)(x))
    hd = onp.sum(onp.asarray(term.A) ** 2, axis=0)  # data diagonal of A f - y
    j, target = 27, 0.05
    moved = x.copy()
    moved[j] += target / onp.sqrt(hd[j])
    h_full = onp.asarray(jax.hessian(loss)(x))
    z_expected = (
        onp.abs(h_full[:, j] / onp.sqrt(hd)).max() * target / onp.sqrt(hd[j])
    )
    report = kkt_report(
        FitResult(start, {"env.pixels": moved.reshape(8, 8)}, {}),
        priors,
        (),
        regs,
        likelihoods=[term],
    )
    assert report["path"] == "linear"
    assert report["z_max"] == pytest.approx(z_expected, rel=1e-6)


def test_a_skipped_guard_does_not_let_z_certify_alone(monkeypatch):
    # at the optimum z passes; a guard that could not run (non-finite Hessian
    # products) must still withhold the certificate, with its reason
    start, priors, term, regs, truth = _linear_problem(8, 40)
    problem = _Objective(
        start, priors, (), regs, likelihoods=[term], boxed=True
    )
    z = problem.init({"env.pixels": truth})
    loss = lambda f: problem.loss({**z, "env.pixels": f.reshape(8, 8)})  # noqa: E731
    x = onp.asarray(truth, float).ravel()
    for _ in range(3):
        x = x - onp.linalg.solve(jax.hessian(loss)(x), jax.grad(loss)(x))
    result = FitResult(start, {"env.pixels": x.reshape(8, 8)}, {})
    args = (result, priors, (), regs)
    assert kkt_report(*args, likelihoods=[term])["certified"]
    monkeypatch.setattr(
        imaging_module, "_guard", lambda *a, **k: (float("nan"), None, False)
    )
    report = kkt_report(*args, likelihoods=[term])
    assert report["z_max"] < Z_TOL
    assert report["guard"].startswith("skipped: non-finite")
    assert not report["certified"]


def test_an_out_of_band_ln_b_displacement_of_two_nats_is_not_certified():
    """#751, disc at 10 mas: certified at its optimum, rejected when ln b is
    displaced along the Nyquist checkerboard (out of band) to an exact decrement
    of 2 nats, the decrement taken in absolute flux at fixed total flux.

    Measured when written (x64): z_max 1.2e-11 and band_limit 6.49 at the
    optimum; at the displacement z_max 0.30, band_limit 10.5, and the guard
    fired with a lower bound of 0.59 nat against GUARD_NATS = 0.5 (it
    reaches 0.59 of the 2.0 in 50 CG steps, kappa_est 2e4). That margin is
    thin, so only the verdict, not the guard alone, is asserted; whether the
    guard takes over band_limit's role is a question for the decision, not
    this test.
    """
    with jax.enable_x64(True):
        _, start, data = _softmax_problem(scale=10.0)
        priors, reg = image_priors(start), [MaxEntropy(30.0)]
        full = fit(start, priors, data, reg, method="lbfgs", gtol=1e-6)
        full = _polish(full, start, priors, data, reg, "lbfgs", 3, gtol=1e-6)
        at_optimum = kkt_report(full, priors, data, reg)
        assert at_optimum["certified"], at_optimum
        problem = _Objective(full.model, priors, data, reg, boxed=True)
        z = problem.init(full.values)
        key = "log_brightness"
        shape = z[key].shape
        eta = onp.asarray(z[key], float).ravel()
        proj = onp.eye(eta.size) - 1.0 / eta.size

        def decrement(e):
            def loss(b):
                return problem.loss({**z, key: np.log(b).reshape(shape)})

            b = onp.exp(e)
            g, h = onp.asarray(jax.grad(loss)(b)), jax.hessian(loss)(b)
            w, vecs = onp.linalg.eigh(proj @ onp.asarray(h) @ proj)
            c = vecs[:, w > 1e-10 * w.max()].T @ (proj @ g)
            return 0.5 * float((c**2 / w[w > 1e-10 * w.max()]).sum())

        ii, jj = onp.meshgrid(*[range(shape[0])] * 2, indexing="ij")
        mode = ((-1.0) ** (ii + jj)).ravel()
        mode = mode - mode.mean()
        step = 0.3
        for _ in range(6):  # the decrement is ~ quadratic in the step
            exact = decrement(eta + step * mode)
            if abs(exact - 2.0) < 0.01:
                break
            step *= onp.sqrt(2.0 / exact)
        assert exact == pytest.approx(2.0, abs=0.01)
        moved = FitResult(
            full.model,
            {**full.values, key: (eta + step * mode).reshape(shape)},
            {},
        )
        report = kkt_report(moved, priors, data, reg)
    assert not report["certified"], report
    assert report["z_max"] > Z_TOL  # the diagonal test rejects it, too
    assert report["decrement_lower"] <= exact * (1 + 1e-9)


def _fixed_flux_scene(n=8, scale=24.0, flux=0.6, jitter=0.3, truth=None):
    """A softmax image with its flux fixed, noisy data, and the dense reference:
    the tangent curvature t_jᵀ(JᵀJ)t_j along t_j = e_j - v/F (so that the total
    flux stays F) and d = g - (v.g)/F, from the linear twin of the same fluxes."""
    rng = onp.random.default_rng(3)
    eta = onp.log(_disc(n) + 1e-3) + jitter * rng.normal(size=(n, n))
    if truth is not None:
        eta = onp.log(truth)
    model = System(star=PointSource(), env=Image(eta, scale, flux=flux))
    data = DATA.with_model(
        model if truth is not None else _scene(_disc(n, 0.5), scale),
        noise_scale=0.0 if truth is not None else 1.0,
        key=jax.random.PRNGKey(2),
    )
    f = flux * onp.exp(eta) / onp.exp(eta).sum()
    twin = _scene(f, scale)
    with jax.enable_x64(True):
        problem = _Objective(twin, image_priors(twin), data, boxed=True)
        z = problem.init({"env.pixels": f})
        at = lambda v: {**z, "env.pixels": v.reshape(n, n)}  # noqa: E731
        v = onp.asarray(z["env.pixels"], float).ravel()
        g = onp.asarray(jax.grad(lambda w: problem.loss(at(w)))(v))
        jac = onp.asarray(
            jax.jacfwd(
                lambda w: problem.curvature_rows(at(w), skip_scalar=True)
            )(v)
        )
    tangent = onp.eye(v.size) - onp.outer(v, onp.ones(v.size)) / flux
    # t_j is column j of (I - v 1ᵀ/F)
    h = onp.sum((jac @ tangent) ** 2, axis=0)
    d = g - (v @ g) / flux
    soft = FitResult(model, {"env.log_brightness": eta}, {})
    return soft, image_priors(model), data, (v, d, h, jac @ tangent)


def test_fixed_flux_softmax_z_is_the_tangent_curvature_z():
    # ruled amendment to design 1.2: with the flux fixed, H^d is the data
    # curvature along t_j = e_j - v/F, and d = g - (v.g)/F; pinned to a dense
    # Jacobian of the linear twin of the same fluxes
    soft, priors, data, (v, d, h, _) = _fixed_flux_scene()
    pi = v - onp.clip(v - d / h, 0.0, onp.inf)
    expected = onp.abs(pi * onp.sqrt(h)).max()
    report = kkt_report(soft, priors, data)
    assert report["z_max"] == pytest.approx(expected, rel=1e-5)


def test_a_dominant_pixel_at_the_optimum_is_certified():
    # one pixel holds most of the flux, so its tangent t_j = e_j - b is short
    # and its curvature small: z must stay finite there, not blow up on rounding
    n = 8
    truth = onp.full((n, n), 1e-5 / (n * n - 1))
    truth[3, 4] = 1 - 1e-5
    soft, priors, data, _ = _fixed_flux_scene(n=n, truth=truth)
    report = kkt_report(soft, priors, data)
    assert onp.isfinite(report["z_max"]) and report["z_max"] < Z_TOL, report
    assert report["certified"]


def test_half_z_squared_does_not_exceed_the_dense_constrained_decrement():
    # ½ z_j² = ½ d_j²/H_jj <= ½ dᵀ H⁺ d, the Newton decrement on the constraint
    # surface, for a displaced scene
    soft, priors, data, (v, d, h, jt) = _fixed_flux_scene(jitter=0.05)
    decrement = 0.5 * d @ onp.linalg.pinv(jt.T @ jt) @ d
    report = kkt_report(soft, priors, data)
    assert 0.5 * report["z_max"] ** 2 <= decrement * (1 + 1e-6)


@pytest.mark.parametrize("dark", [1e-20, 1e-30, 0.0])
def test_penalty_curvature_at_a_dark_sqrt_pixel_is_not_lost_to_the_floor(dark):
    # d²/df² through √(f + floor) squared again cancels two terms of size
    # φ'/(2 floor); a floor of 1e-200 left garbage or zero where φ'' was
    n, scale = 6, 24.0
    lit = _disc(n, 0.5)
    flux = onp.where(lit > 0, lit, dark)
    regs = [TSV(1.0, beam_mas=1.0, path="env")]
    data = DATA.with_model(
        _scene(onp.sqrt(lit), scale, "sqrt"), noise_scale=0.0
    )
    sqrt_start = _scene(onp.sqrt(flux), scale, "sqrt")
    problem = _Objective(
        sqrt_start, image_priors(sqrt_start), (data,), regs, boxed=True
    )
    z = problem.init({"env.pixels": onp.sqrt(flux)})
    lower, upper = imaging_module._box(problem, z, strict=False)
    offsets = {"env.pixels": 0}
    fs = imaging_module._flux_space(problem, z, (lower, upper, offsets))
    penalty = lambda w: fs.prob.penalty(fs.z_of(w))  # noqa: E731
    got = onp.asarray(jax.jacfwd(jax.grad(penalty))(fs.v))
    ref = _scene(flux, scale)
    twin = _Objective(ref, image_priors(ref), (data,), regs, boxed=True)
    zt = twin.init({"env.pixels": flux})
    want = onp.asarray(
        jax.hessian(
            lambda x: twin.penalty({**zt, "env.pixels": x.reshape(n, n)})
        )(flux.ravel())
    )
    assert onp.abs(got - want).max() < 1e-3 * onp.abs(want).max()


def _newton(result, priors, data, regularizers):
    """``result`` taken to the optimum by Newton steps: L-BFGS-B stops on
    rounding, where z_max varies a hundredfold between nearby starts."""
    problem = _Objective(
        result.model, priors, data, regularizers, None, boxed=True
    )
    x, unravel = problem.ravel(problem.init(result.values))

    def loss(v):
        return problem.loss(unravel(v))

    for _ in range(3):  # least squares: no curvature outside the support
        x -= np.linalg.lstsq(jax.hessian(loss)(x), jax.grad(loss)(x))[0]
    return FitResult(result.model, problem.constrain(unravel(x)), result.info)


def _supported_report(regularizers, parametrization):
    n, scale = 12, 24.0
    support = onp.zeros((n, n), bool)
    support[3:9, 3:9] = True
    pixels = onp.full((n, n), 0.5 / n**2)
    if parametrization == "sqrt":
        pixels = onp.sqrt(pixels)
    env = LinearImage(
        pixels,
        scale,
        parametrization=parametrization,
        support=support,
        reference_flux=0.5,
    )
    model = System(star=PointSource(), env=env)
    data = DATA.with_model(_scene(_disc(n, 0.5), scale), noise_scale=0.0)
    priors = image_priors(model)
    result = fit(
        model, priors, data, regularizers, method="lbfgsb", gtol=1e-9,
        max_steps=5000,
    )  # fmt: skip
    result = _polish(
        result, model, priors, data, regularizers, "lbfgsb", 3, 1e-9
    )
    if parametrization == "sqrt":  # linear pixels have bounds
        result = _newton(result, priors, data, regularizers)
    return kkt_report(result, priors, data, regularizers)


@pytest.mark.parametrize(
    "parametrization, regularizer, bound",
    [
        ("sqrt", MaxEntropy(1.0, path="env"), 1e-3),
        ("linear", LogSum(1e-1, path="env"), 1e-6),
    ],
)
def test_a_supported_fit_is_judged_against_its_own_objective(
    parametrization, regularizer, bound
):
    # MaxEntropy's default q and LogSum's n depend on the support: lifting it
    # for the gradient gave z_max 3e-2 and 1.4e-4 here, against 8e-5 and 5e-10
    report = _supported_report([regularizer], parametrization)
    assert report["certified"] and report["z_max"] < bound, report["z_max"]


def _NO_BOX(n):
    return onp.full(n, -onp.inf), onp.full(n, onp.inf)


def test_a_one_step_guard_has_no_condition_estimate():
    lower, kappa, fired = imaging_module._guard(
        lambda x: 2 * x, 0.1 * onp.ones(4), onp.ones(4), [], _NO_BOX(4)
    )
    assert kappa is None and lower > 0 and not fired


def test_a_large_condition_estimate_warns(monkeypatch):
    result, priors, data, _ = _optimum()
    monkeypatch.setattr(
        imaging_module, "_guard", lambda *a, **k: (0.1, 500.0, False)
    )
    with pytest.warns(UserWarning, match="kappa_est = 500"):
        report = kkt_report(result, priors, data)
    assert report["kappa_est"] == 500.0 and report["certified"]


def test_chi2_red_raw_is_chi2_over_n_independent_on_the_quoted_errors():
    start, priors, data = _problem(6, 40.0, "sqrt")
    noise = {"vis_scale": dist.Uniform(0.0, 10.0)}
    reg = [MaxEntropy(5.0, path="env")]
    result = fit(start, priors, data, reg, noise=noise)
    report = kkt_report(result, priors, data, reg, noise=noise)
    problem = _Objective(start, priors, (data,), reg, noise, boxed=True)
    built = problem.build(problem.init(result.values))
    rows = imaging_module.whitened_residuals(built, data)
    want = float(onp.sum(onp.asarray(rows) ** 2)) / data.n_independent
    assert report["chi2_red_raw"] == pytest.approx(
        want, rel=1e-5
    )  # float32 data


def test_a_genuinely_nonfinite_product_never_certifies():
    lower, kappa, fired = imaging_module._guard(
        lambda x: x * float("nan"), onp.ones(4), onp.ones(4), [], _NO_BOX(4)
    )
    assert onp.isnan(lower) and kappa is None and not fired


def test_a_model_function_with_one_model_per_dataset_has_a_chi2():
    n, scale = 8, 24.0
    eta = onp.log(_disc(n) + 1e-3)

    def model(flux):
        scene = System(star=PointSource(), env=Image(eta, scale, flux=flux))
        return [scene, scene]

    truth = System(star=PointSource(), env=Image(eta, scale, flux=0.6))
    data = [
        DATA.with_model(truth, noise_scale=1.0, key=jax.random.PRNGKey(k))
        for k in (1, 2)
    ]
    priors = {"flux": dist.Uniform(0.01, 5.0)}
    report = kkt_report(FitResult(model, {"flux": 0.6}, {}), priors, data)
    assert onp.isfinite(report["chi2_red_raw"]) and report["chi2_red_raw"] > 0


# I5: `fit` decides "converged" with the certificate (design D-I 1.4-1.5).
def test_a_fit_the_solver_calls_converged_but_the_certificate_rejects_has_failed(
    monkeypatch,
):
    # gtol=0.5 stops L-BFGS-B after 3 steps on its relative test, with z_max
    # of order 10: before I5 that was converged=True. The lift would carry
    # even this fit to its optimum, so it is switched off.
    monkeypatch.setattr(imaging_module, "_lift", lambda *args: None)
    start, priors, data = _problem(10, 24.0)
    # The image's position is fitted too: the test needs a solver that says
    # converged at a poor point, and a fit that mixes pixels with other
    # parameters still takes scipy's first step at full length, so gives one.
    priors = {**priors, "env.dra": dist.Uniform(-5.0, 5.0)}
    with pytest.warns(RuntimeWarning, match="certificate failed"):
        loose = fit(start, priors, data, TSV_, method="lbfgsb", gtol=0.5)
    assert loose.info["converged"] is False
    assert loose.info["stop"] in ("stalled", "limit")
    assert loose.info["certificate"]["z_max"] > Z_TOL
    assert not kkt_report(loose, priors, data, TSV_)["certified"]
    solver = fit(
        start, priors, data, TSV_, method="lbfgsb", gtol=0.5, certify=False
    )
    assert solver.info["converged"] is True  # the pre-I5 verdict


@pytest.mark.parametrize("x64", [True, False])
def test_an_image_only_fit_takes_no_overlong_first_step(x64):
    # The same fit without the position. At full length scipy's first step
    # left the solver at a loss of 1728 in float64 and 295.5 in float32,
    # calling itself converged; it now reaches 243 and 216. The solver is
    # judged alone, and by its loss: z_max where it stops reaches 0.09 against
    # the limit 0.1 in float32 under sign flips of the AMI record's SVD modes.
    gtol = 0.1 if x64 else 0.3
    with jax.enable_x64(x64):
        start, priors, data = _problem(10, 24.0)
        result = fit(
            start,
            priors,
            data,
            TSV_,
            method="lbfgsb",
            gtol=gtol,
            certify=False,
        )
        # The reference is the lowest loss of two tight fits from different
        # starts, not a stored number: the optimum differs by platform (the
        # AMI record's SVD modes take their signs from LAPACK, and the noise
        # is drawn per mode). Neither need converge: the lowest counts, so a
        # poor one cannot loosen the bound.
        other = _scene(onp.full((10, 10), 0.9 / 100), 24.0)
        best = min(
            fit(
                begin,
                priors,
                data,
                TSV_,
                method="lbfgsb",
                gtol=1e-6,
                certify=False,
            ).info["loss"]
            for begin in (start, other)
        )
    assert result.info["converged"], result.info
    # limit: science: the overlong first step stops at least 3.5 above the
    # optimum (246.3 against 242.8 in float64, 295.5 against 216.2 in
    # float32); a correct fit at these gtols stops within 0.06 of it, so 1.0
    # catches the bug with room to spare. Approved by Ben, PR #893.
    assert result.info["loss"] - best < 1.0


@pytest.mark.parametrize("steps", [5, 30])
def test_a_step_capped_image_fit_fails_and_names_the_cap(steps):
    start, priors, data = _problem(10, 24.0, "sqrt")
    with pytest.warns(RuntimeWarning, match="max_steps") as warned:
        capped = fit(
            start, priors, data, TSV_, method="lbfgs", max_steps=steps
        )
    assert capped.info["converged"] is False and capped.info["stop"] == "limit"
    assert capped.info["steps"] <= steps
    assert "certificate failed" in str(warned[0].message)


def test_converged_is_certified_for_image_fits():
    # Wiring only: fit and kkt_report share `_certify`, so this does not check z.
    # z itself is checked against a dense Jacobian by the `_dense_z` tests.
    start, priors, data = _problem(10, 24.0)
    for options in ({}, {"gtol": 1e-2}, {"max_steps": 20}):
        result = fit(start, priors, data, TSV_, method="lbfgsb", **options)
        report = kkt_report(result, priors, data, TSV_)
        assert result.info["converged"] is report["certified"], options
        assert result.info["certificate"]["z_max"] == pytest.approx(
            report["z_max"], rel=1e-6
        )


def test_a_fit_that_was_already_certified_is_unchanged_by_the_rule():
    start, priors, data = _problem(10, 24.0, "sqrt")
    before = fit(start, priors, data, TSV_, method="lbfgs", certify=False)
    assert kkt_report(before, priors, data, TSV_)["certified"]
    after = fit(start, priors, data, TSV_, method="lbfgs")
    assert after.info["converged"] is True
    assert after.info["certificate"]["rounds"] == 1
    assert after.info["steps"] == before.info["steps"]
    assert onp.array_equal(
        after.values["env.pixels"], before.values["env.pixels"]
    )


def test_rounds_end_stalled_when_the_tolerance_cannot_be_met(monkeypatch):
    monkeypatch.setattr(imaging_module, "Z_TOL", 1e-300)
    start, priors, data = _problem(10, 24.0)
    with pytest.warns(RuntimeWarning, match="certificate failed"):
        result = fit(start, priors, data, TSV_, method="lbfgsb")
    assert result.info["converged"] is False
    assert result.info["stop"] == "stalled"


def test_an_uncertifiable_fit_keeps_the_solvers_verdict(monkeypatch):
    def refuse(*args):
        raise NotImplementedError("not certifiable here")

    monkeypatch.setattr(imaging_module, "_certify", refuse)
    start, priors, data = _problem(10, 24.0, "sqrt")
    result = fit(start, priors, data, TSV_, method="lbfgs")
    assert result.info["converged"] is True
    assert result.info["certificate"] == {
        "certified": None,
        "reason": "not certifiable here",
    }


def _dead_pixel_fit(scene):
    """``(priors, data, regularizers, init, start)`` of a softmax fit that begins
    at the truth with one lit pixel at e^-60, where its gradient has vanished."""
    eta = onp.log(_disc(8) + 1e-3)
    eta[3, 3] = eta.max() - 60.0
    if scene == "free flux":
        start, priors, data = _free_flux_problem()
        reg = [TSV(10.0, beam_mas=60.0, path="env")]
        init = {"env.log_brightness": eta, "env.flux": 0.6}
    else:
        _, start, data = _softmax_problem(8, 30.0)
        priors, reg = image_priors(start), [MaxEntropy(10.0)]
        init = {"log_brightness": eta}
    return priors, data, reg, init, start


@pytest.mark.parametrize(
    "scene, dtype",
    [
        ("free flux", "float64"),
        ("free flux", "float32"),
        ("fixed flux", "float64"),
    ],
)
def test_a_pixel_stuck_near_zero_is_lifted_and_the_fit_certifies(
    monkeypatch, scene, dtype
):
    priors, data, reg, init, start = _dead_pixel_fit(scene)
    solver = {"dtype": dtype, "certify": False}
    plain = fit(start, priors, data, reg, method="lbfgs", init=init, **solver)
    assert plain.info["converged"] is True  # the solver sees no slope
    # refit from where the solver ends, so that the first round gains nothing
    plain = _polish(plain, start, priors, data, reg, "lbfgs", **solver)
    options = {"method": "lbfgs", "init": plain.values, "dtype": dtype}
    lifted = fit(start, priors, data, reg, **options)
    assert lifted.info["converged"] is True
    assert lifted.info["certificate"]["lifts"] >= 1
    assert lifted.info["loss"] < plain.info["loss"]
    monkeypatch.setattr(imaging_module, "_lift", lambda *args: None)
    stuck = fit(start, priors, data, reg, **options)
    assert stuck.info["converged"] is False
    assert stuck.info["certificate"]["lifts"] == 0
    assert stuck.info["certificate"]["dead_fraction"] > 0


def test_a_lift_does_not_leave_a_flux_prior_that_lbfgsb_fits_directly():
    priors, data, reg, init, start = _dead_pixel_fit("free flux")
    # the data want more flux than the prior allows, so a full step oversteps it
    priors = {**priors, "env.flux": dist.Uniform(0.01, 0.06)}
    init = {**init, "env.flux": 0.057}
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        result = fit(
            start,
            priors,
            data,
            reg,
            method="lbfgsb",
            init=init,
            max_steps=3000,
        )
    assert not [w for w in seen if "outside the bounds" in str(w.message)]
    assert priors["env.flux"].support(result.model.env.flux)


def _free_flux_tsv(max_steps, weight=10.0, restart=False):
    start, priors, data = _free_flux_problem()
    reg = [TSV(weight, beam_mas=60.0, path="env")]

    def fit_from(model):
        return fit(
            model,
            priors,
            data,
            reg,
            method="lbfgs",
            max_steps=max_steps,
            gtol=1e-9,
        )

    result = fit_from(start)
    if restart:
        # From the zero image the floor sqrt(eps)*g0 sets the tolerance to
        # 1.2e-5, not gtol, so the first fit can stop at z_max 0.11.
        result = fit_from(result.model)
    return kkt_report(result, priors, data, reg)


def test_the_guard_bounds_the_box_constrained_decrement_of_a_free_flux_image():
    # The unclipped CG step drives faint softmax pixels negative and its bound
    # was 0.98 nat (a firing guard) for a fit with z_max 0.013; the clipped
    # bound was 2.5e-4 (diagnosis of 2026-12-21).
    with pytest.warns(UserWarning, match="kappa_est"):
        report = _free_flux_tsv(3000, restart=True)
    assert report["z_max"] < Z_TOL
    assert report["guard"] == "passed" and report["certified"], report
    assert 0.0 <= report["decrement_lower"] < GUARD_NATS
    assert report["guard_convex"] is False  # TSV acts on b / sum(b)


def test_the_box_clipped_guard_still_fires_on_an_unconverged_fit():
    report = _free_flux_tsv(5)
    assert report["guard"] == "fired" and not report["certified"], report
    assert report["decrement_lower"] > GUARD_NATS


def test_the_guard_bound_is_zero_at_a_corner_it_cannot_leave():
    # the move is -x: x <= 0 on a pixel at its lower bound and wanting down
    lower, _, fired = imaging_module._guard(
        lambda x: 2 * x, onp.ones(4), onp.ones(4), [],
        (onp.full(4, -1.0), onp.zeros(4)),
    )  # fmt: skip
    assert lower == 0.0 and not fired


def test_the_guard_bound_with_room_is_below_the_unconstrained_one():
    g, room = 5.0 * onp.ones(4), (onp.full(4, -9.0), onp.full(4, 0.5))
    free, _, _ = imaging_module._guard(
        lambda x: 2 * x, g, onp.ones(4), [], _NO_BOX(4)
    )
    boxed, _, fired = imaging_module._guard(
        lambda x: 2 * x, g, onp.ones(4), [], room
    )
    assert 0.0 < boxed < free and fired
    assert boxed == pytest.approx(4 * (5.0 * 0.5 - 0.5**2))  # x = 0.5 each


def _tsv_scene():
    start, priors, data = _problem(10, 24.0)
    regs = TSV_
    return start, priors, data, regs, {"gtol": 1e-6}


def _sqrt_maxent_scene():
    start, priors, data = _problem(16, 15.0, "sqrt")
    return start, priors, data, [MaxEntropy(5.0, path="env")], {}


@pytest.mark.parametrize("scene", [_tsv_scene, _sqrt_maxent_scene])
def test_a_second_certificate_of_the_same_structure_compiles_nothing(scene):
    # I5a: the certificate's diagonals and guard ran as eager lax.map of fresh
    # closures, which XLA compiled again on every call (so on every image fit).
    start, priors, data, regs, options = scene()
    result = fit(start, priors, data, regs, method="lbfgsb", **options)
    first = kkt_report(result, priors, data, regs)
    with count_compiles() as compiles:
        again = kkt_report(result, priors, data, regs)
    assert not compiles
    assert again["z_max"] == first["z_max"]


def test_certifying_another_iterate_with_other_pixels_on_the_bound_compiles_nothing():
    # the guard pads and slices the free face; its shape follows the number of
    # pixels held on a bound, so those operations must not be XLA programs
    start, priors, term, regs, truth = _linear_problem(8, 40)

    def report(zeros):
        pixels = 3 * truth  # all gradients positive: the zeros stay held
        pixels[:zeros, :zeros] = 0.0
        result = FitResult(start, {"env.pixels": pixels}, {})
        return kkt_report(result, priors, (), regs, likelihoods=[term])

    report(2)  # all 64 pixels free
    with count_compiles() as compiles:
        report(4)  # 63 free
        report(5)  # 59 free
    assert not compiles


@pytest.mark.parametrize("free_flux", [True, False])
@pytest.mark.parametrize(
    "regularizer",
    [
        TSV(1.0, beam_mas=60.0, path="env"),
        MaxEntropy(1.0, path="env"),
        Laplacian(1.0, path="env"),
    ],
)
def test_guard_convex_is_false_for_any_penalty_on_a_free_flux_image(
    regularizer, free_flux
):
    n, scale = 8, 24.0
    eta = onp.log(_disc(n) + 1e-3)
    model = System(star=PointSource(), env=Image(eta, scale, flux=0.6))
    priors = image_priors(model)
    if free_flux:
        priors["env.flux"] = dist.Uniform(0.01, 5.0)
    data = DATA.with_model(model, noise_scale=3.0, key=jax.random.PRNGKey(1))
    values = {"env.log_brightness": eta, "env.flux": 0.6}
    report = kkt_report(
        FitResult(model, values, {}), priors, data, [regularizer]
    )
    assert report["guard_convex"] is (not free_flux), report["guard"]


def test_a_guard_skipped_for_a_non_convex_penalty_reports_guard_convex_false():
    start, priors, term, _, truth = _linear_problem(8, 40)
    report = kkt_report(
        FitResult(start, {"env.pixels": truth}, {}),
        priors,
        (),
        [LogSum(1e-3, path="env")],
        likelihoods=[term],
    )
    assert report["guard"].startswith("skipped")
    assert report["guard_convex"] is False


def test_the_guard_bound_on_a_fixed_flux_group_is_not_vacuous_at_a_faint_pixel():
    # three pixels of fixed total flux, the first faint (it can fall by 1e-6
    # at most: up = 1e-6); the box optimum of the model on the zero-sum plane
    # is x = c (1, -1/2, -1/2), worth 1.5 c - 1.5 c^2
    c = 1e-6
    lower, _, fired = imaging_module._guard(
        lambda x: 2 * x,
        onp.array([1.0, -0.5, -0.5]),
        onp.ones(3),
        [onp.arange(3)],
        (onp.full(3, -onp.inf), onp.array([c, 1.0, 1.0])),
    )
    assert lower == pytest.approx(1.5 * c - 1.5 * c**2, rel=1e-6)
    assert not fired


def test_negative_curvature_at_the_first_step_still_gets_the_gradient_bound():
    # the model loses 4 + 4 = 8 nats along the clipped gradient in [-1, 1]^4
    lower, kappa, fired = imaging_module._guard(
        lambda x: -2 * x,
        onp.ones(4),
        onp.ones(4),
        [],
        (onp.full(4, -1.0), onp.ones(4)),
    )  # noqa: E501
    assert lower == pytest.approx(8.0) and fired and kappa is None


def test_the_guard_bound_on_a_group_with_unequal_curvature_is_a_descent_bound():
    # fixed-flux triple, one faint pixel, curvature spread 100: the
    # M-projected gradient gains 1.98 nats (the exact box optimum)
    h = onp.array([1.0, 1.0, 100.0])
    lower, _, fired = imaging_module._guard(
        lambda x: h * x,
        onp.array([60.0, -20.0, -40.0]),
        h,
        [onp.arange(3)],
        (onp.full(3, -onp.inf), onp.array([1e-4, 0.5, 0.5])),
    )
    assert lower == pytest.approx(1.98, rel=2e-2) and fired


def test_the_guard_bound_is_below_the_box_qp_optimum_with_a_group():
    from scipy.optimize import minimize

    rng = onp.random.default_rng(3)
    n = 8
    a = rng.normal(size=(n, n))
    h = a @ a.T + 0.1 * onp.eye(n)
    g = rng.normal(size=n)
    g -= g.mean()
    up = rng.uniform(0.01, 1.0, n)
    down = -rng.uniform(0.01, 1.0, n)
    lower, _, _ = imaging_module._guard(
        lambda x: h @ x, g, onp.diag(h), [onp.arange(n)], (down, up)
    )
    exact = minimize(
        lambda y: -(g @ y - 0.5 * y @ h @ y),
        onp.zeros(n),
        bounds=list(zip(down, up)),
        constraints={"type": "eq", "fun": onp.sum},
        method="SLSQP",
        options={"ftol": 1e-14, "maxiter": 500},
    )
    assert 0.0 < lower <= -exact.fun * (1 + 1e-6)


def test_the_guard_bound_on_an_anisotropic_group_is_positive():
    # Euclidean clipping of g/m is an ascent direction here (bound 0); the
    # M-metric projection is not (feasible z = (0, -1, 1) gains 1 nat)
    m = onp.array([0.01, 100.0, 1.0])
    lower, _, _ = imaging_module._guard(
        lambda x: m * x,
        onp.array([2.0, -1.5, -0.5]),
        m,
        [onp.arange(3)],
        (onp.full(3, -onp.inf), onp.array([0.0, 10.0, 10.0])),
    )
    assert lower > 0.0


def test_a_nan_gradient_never_passes_the_guard():
    lower, _, fired = imaging_module._guard(
        lambda x: x, onp.array([onp.nan, 1.0]), onp.ones(2), [], _NO_BOX(2)
    )
    assert onp.isnan(lower) and not fired


# The certificate describes softmax, sqrt and linear pixels with a plain flux;
# where the model is something else, `fit` keeps the solver's verdict.
def test_a_spectral_flux_keeps_the_solvers_verdict():
    n, scale = 8, 24.0
    truth = System(
        star=PointSource(),
        env=Image(onp.log(_disc(n) + 1e-3), scale, flux=0.6),
    )
    start = System(
        star=PointSource(),
        env=Image(onp.zeros((n, n)), scale, flux=PowerLaw(0.3, 0.0, 1.65e-6)),
    )
    data = DATA.with_model(truth, noise_scale=3.0, key=jax.random.PRNGKey(1))
    reg = [TSV(10.0, beam_mas=60.0, path="env")]
    result = fit(start, image_priors(start), data, reg, method="lbfgs")
    assert (
        result.info["converged"] is True
    )  # once a TypeError in `_flux_space`
    assert result.info["certificate"]["certified"] is None


def test_a_prior_on_log_brightness_keeps_the_solvers_verdict():
    # The certificate takes the pixel coordinate to be free of a prior.
    _, start, data = _softmax_problem(10, 24.0)
    priors = {
        "log_brightness": dist.Normal(np.zeros((10, 10)), 1.0).to_event(2)
    }
    result = fit(
        start, priors, data, [TSV(3.0, beam_mas=60.0)], method="lbfgs"
    )
    assert result.info["converged"] is True
    assert result.info["certificate"]["certified"] is None


@pytest.mark.parametrize(
    "bad, solver_stop, expected",
    [
        (2.0, None, "stalled"),
        (float("nan"), None, "stalled"),
        (2.0, "time", "time"),
    ],
)
def test_a_later_round_that_ends_worse_keeps_the_last_point(
    monkeypatch, bad, solver_stop, expected
):
    losses = {0.0: 5.0, 1.0: 3.0}
    monkeypatch.setattr(
        fitting_module,
        "_forward_summary",
        lambda problem, z: (
            losses.get(float(z), 4.0 if z == 2.0 else bad),
            [],
        ),
    )
    z, _, converged, stop, grad_norm, _ = fitting_module._certified(
        (None, None, lambda asked, z: {"certified": False}),
        lambda z, left: (2.0, 7, False, solver_stop, 0.2),
        (0.0, 1.0, 10, False, None, 0.5),
        (100, 1.0),
    )
    assert (z, converged, stop, grad_norm) == (1.0, False, expected, 0.5)


def test_the_failure_warning_counts_the_pixels_stuck_near_zero():
    cert = {
        "certified": False,
        "rounds": 2,
        "z_max": 3.0,
        "z_tol": 0.1,
        "guard": "passed",
        "dead_fraction": 0.25,
    }
    note = fitting_module._certificate_note(cert)
    # start='flat' raises for V² and closure phases, so it is not recommended
    assert "25% of the pixels" in note and "start='flat'" not in note
    assert "another start, such as one from starting_image(...)" in note
    assert "certify=False" in note
    few = fitting_module._certificate_note({**cert, "dead_fraction": 0.002})
    assert "fewer than 1% of the pixels" in few and "0% of" not in few
    assert fitting_module._certificate_note({"certified": None}) == ""
    assert fitting_module._certificate_note(None) == ""


def _flux_map_certificate(model, priors, init, boxed):
    with jax.enable_x64(True):
        model, priors, data = cast_tree((model, priors, DATA), "float64")
        problem = _Objective(model, priors, data, boxed=boxed)
        return imaging_module._certificate(problem, problem.init(init))


def test_the_certificate_is_given_only_where_the_flux_map_reproduces_the_loss():
    n, scale = 6, 24.0
    pixels = onp.full((n, n), 0.5 / n**2)
    scene = _scene(pixels, scale)
    given = _flux_map_certificate(
        scene, image_priors(scene), {"env.pixels": pixels}, boxed=True
    )
    assert given["certified"] is not None and "z_max" in given

    ramp = onp.linspace(0.0, 0.02, n * n).reshape(n, n)

    def offset(pixels):  # not a scale of the fitted pixels
        return LinearImage(pixels + ramp, scale, reference_flux=0.5)

    refused = _flux_map_certificate(
        offset,
        {"pixels": dist.ImproperUniform(dist.constraints.real, (), (n, n))},
        {"pixels": pixels},
        boxed=False,
    )
    assert refused["certified"] is None and "reproduce" in refused["reason"]


@pytest.mark.parametrize(
    "dtype, parametrization, told",
    [
        ("float32", "softmax", 1),
        ("float64", "softmax", 0),
        ("float32", "sqrt", 0),
    ],
)
def test_a_converged_float32_softmax_fit_says_to_use_float64(
    dtype, parametrization, told
):
    if parametrization == "softmax":
        _, start, data = _softmax_problem(8, 30.0)
        priors, reg = image_priors(start), MaxEntropy(10.0)
    else:
        start, priors, data = _problem(8, 30.0, "sqrt")
        reg = TSV(10.0, beam_mas=60.0, path="env")
    options = {"dtype": dtype, "method": "lbfgs"}

    def curve():
        return l_curve(start, priors, data, reg, [30.0, 10.0], **options)

    def caveats():
        return [w for w in caught if "nats short" in str(w.message)]

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        said = []
        result = fit(start, priors, data, [reg], **options)
        said.append(len(caveats()))
        first = curve()
        first.refit(20.0, first.results[0].values)
        said.append(len(caveats()))
        with fitting_module._float32_warned_once():  # as an ensemble does
            curve()
            curve()
        said.append(len(caveats()))
    assert result.info["converged"] is True
    assert all(r.info["converged"] for r in first.results)
    assert said == [told, 2 * told, 3 * told]
    for warning in caveats():
        assert 'dtype="float64"' in str(warning.message)
        assert warning.filename == __file__


def _function_model_fit():
    """A radio softmax image fitted through a function model with a fitted ``cal.flux``."""
    from virgil import radio

    rng = onp.random.default_rng(0)
    u, v = rng.uniform(-3e7, 3e7, (2, 60))
    noise = rng.standard_normal(60) + 1j * rng.standard_normal(60)
    data = radio.ComplexVisData.from_arrays(
        u,
        v,
        0.5 + 0.005 * noise,
        onp.full(60, 1 / 0.005**2),
        onp.full(60, 22e9),
    )
    nuis = radio.CalibrationNuisance(
        data, gains=False, offsets=False, sigmas=False, alpha=False
    )
    image = Image(onp.zeros((6, 6)), pixel_scale_mas=1.0)
    priors = {**image_priors(image), **nuis.priors()}
    init = {"log_brightness": onp.zeros((6, 6)), **nuis.defaults()}

    def scene(values):
        return image.set("log_brightness", values["log_brightness"])

    def model(**values):
        return scene(values)

    kw = {"likelihoods": [data.term(scene, nuis)]}
    reg = [MaxEntropy(10.0)]
    with pytest.warns(RuntimeWarning, match="certificate failed"):
        result = fit(model, priors, (), reg, init=init, max_steps=5, **kw)
    return result, model, priors, reg, kw


def test_kkt_report_reports_a_softmax_image_fitted_through_a_function():
    import dataclasses

    result, model, priors, reg, kw = _function_model_fit()
    given = result.info["certificate"]
    report = kkt_report(
        dataclasses.replace(result, model=model), priors, (), reg, **kw
    )
    for key in ("certified", "guard", "path"):
        assert report[key] == given[key], key
    assert "reason" not in report  # radio data: no closure phase, no null rule
    for key in ("z_max", "decrement_lower"):
        assert report[key] == pytest.approx(given[key], rel=1e-6), key
    assert report["approximate"] is given["approximate"]
    image = report["images"]["."]
    assert image["kind"] == "softmax" and image["z_max"] == report["z_max"]
    assert not {"kkt_rel", "want_grow", "kkt_w", "band_limit"} & set(image)
    with pytest.raises(ValueError, match="band_tol"):
        kkt_report(
            dataclasses.replace(result, model=model),
            priors,
            (),
            reg,
            band_tol=1.0,
            **kw,
        )
    with pytest.raises(ValueError, match="dataclasses.replace"):
        kkt_report(result, priors, (), reg, **kw)


def test_a_template_models_report_is_unchanged_and_matches_the_fit_certificate():
    _, start, data = _softmax_problem(8, 24.0)
    priors, reg = image_priors(start), [MaxEntropy(30.0)]
    result = fit(start, priors, data, reg, method="lbfgs")
    report = kkt_report(result, priors, data, reg)
    given = result.info["certificate"]
    assert {"kkt_rel", "want_grow"} <= set(report["images"]["."])
    assert report["certified"] is given["certified"]
    assert report["path"] == given["path"]
    assert report["approximate"] is given["approximate"]
    assert report["z_max"] == pytest.approx(given["z_max"], rel=1e-6)
    # a lower bound from a CG capped at _GUARD_ITERS: its digits follow the
    # rounding, but where the guard passed it is at most GUARD_NATS
    assert report["guard"] == given["guard"] == "passed"
    for bound in (report["decrement_lower"], given["decrement_lower"]):
        assert 0.0 <= bound <= GUARD_NATS


def test_a_second_certificate_with_a_loguniform_flux_compiles_nothing():
    # the flux prior's bijection is a new object for every problem: held in the
    # certificate's argument as an object, it made every certificate compile
    start, priors, data = _free_flux_problem()
    priors = {**priors, "env.flux": dist.LogUniform(0.01, 5.0)}
    reg = [TSV(10.0, beam_mas=60.0, path="env")]
    result = fit(start, priors, data, reg, method="lbfgs", max_steps=30)
    first = kkt_report(result, priors, data, reg)
    with count_compiles() as compiles:
        again = kkt_report(result, priors, data, reg)
    assert not compiles
    assert again["z_max"] == first["z_max"]


def test_a_point_whose_loss_is_nan_is_not_certified():
    # all-zero sqrt pixels: the flux floor moves the certificate to a finite point
    start, priors, data = _problem(8, 24.0, "sqrt")
    result = FitResult(start, {"env.pixels": onp.zeros((8, 8))}, {})
    report = kkt_report(result, priors, data, TSV_)
    assert onp.isnan(report["z_max"]) and not report["certified"]


@pytest.mark.parametrize("x64", [True, False])
@pytest.mark.parametrize("method", ["lbfgsb", "lbfgs"])
def test_a_flux_on_its_prior_bound_is_held_and_certified(method, x64):
    with jax.enable_x64(x64):
        # the data want less flux than the lower bound allows: a KKT point
        start, priors, data = _free_flux_problem()
        priors = {**priors, "env.flux": dist.Uniform(0.9, 2.0)}
        start = start.set("env.flux", 1.0)
        reg = [TSV(10.0, beam_mas=60.0, path="env")]
        result = fit(start, priors, data, reg, method=method, gtol=1e-9)
        assert float(result.values["env.flux"]) == pytest.approx(0.9, abs=1e-6)
        assert result.info["certificate"]["certified"] is True
        assert kkt_report(result, priors, data, reg)["certified"]
        # exactly on the bound, as the solver leaves it on some machines
        on = FitResult(
            result.model,
            {**result.values, "env.flux": np.asarray(0.9)},
            result.info,
        )
        assert kkt_report(on, priors, data, reg)["certified"]
        low = {**priors, "env.flux": dist.Uniform(0.01, 0.05)}
        top = fit(
            start.set("env.flux", 0.03),
            low,
            data,
            reg,
            method=method,
            gtol=1e-9,
        )
        top = FitResult(
            top.model, {**top.values, "env.flux": np.asarray(0.05)}, top.info
        )
        assert kkt_report(top, low, data, reg)["certified"]
        # the same point with the bound on the other side, which the data pull off
        upper = {**priors, "env.flux": dist.Uniform(0.01, 0.9)}
        assert not kkt_report(on, upper, data, reg)["certified"]


@pytest.mark.parametrize("x64", [True, False])
@pytest.mark.parametrize("excess", [0.03, -0.04])
def test_a_flux_next_to_a_bound_the_data_pull_it_off_is_refused(excess, x64):
    with jax.enable_x64(x64):
        start, priors, data = _free_flux_problem()
        reg = [TSV(10.0, beam_mas=60.0, path="env")]
        best = fit(start, priors, data, reg, method="lbfgs", gtol=1e-9)
        dtype = onp.float64 if x64 else onp.float32
        flux = dtype(float(best.values["env.flux"]) * (1 + excess))
        image = {"env.log_brightness": priors["env.log_brightness"]}
        start = best.model.set("env.flux", float(flux))
        result = fit(start, image, data, reg, method="lbfgs", gtol=1e-9)
        # the bound at the flux, on the side the data pull it away from
        # (the wide one so wide that 1e-5 of its range reaches the best flux)
        wide = float(flux) * (1 - 1e5 * excess)
        ends = (0.001, float(flux)) if excess > 0 else (float(flux), wide)
        bounded = {**priors, "env.flux": dist.Uniform(*ends)}
        step = onp.nextafter(flux, dtype(flux - onp.sign(excess)))
        for value in (flux, step):  # on the bound, one float step inside
            values = {**result.values, "env.flux": np.asarray(value)}
            point = FitResult(result.model, values, result.info)
            report = kkt_report(point, bounded, data, reg)
            assert not report["certified"] and report["z_max"] > Z_TOL
        # `fit` judges the solver's coordinate, which may have saturated
        problem = _Objective(result.model, bounded, data, reg)
        z = problem.init(values)
        z = {**z, "env.flux": np.asarray(40.0 if excess > 0 else -40.0)}
        assert not imaging_module._certificate(problem, z)["certified"]


@pytest.mark.parametrize("x64", [True, False])
@pytest.mark.parametrize("flux", [0.8999, 2.0002, [1.0, 2.5]])  # past a bound
@pytest.mark.parametrize("method", ["lbfgs", "lbfgsb"])
def test_a_flux_just_outside_either_bound_is_an_error(method, flux, x64):
    with jax.enable_x64(x64):
        start, priors, data = _free_flux_problem()
        priors = {**priors, "env.flux": dist.Uniform(0.9, 2.0)}
        values = {path: start.get(path) for path in priors}
        values["env.flux"] = np.asarray(flux)
        point = FitResult(start, values, {"method": method})
        reg = [TSV(10.0, beam_mas=60.0, path="env")]
        with pytest.raises(ValueError, match="outside its prior"):
            kkt_report(point, priors, data, reg)


@pytest.mark.parametrize("parametrization", ["linear", "sqrt", "softmax"])
def test_a_model_functions_beam_is_judged_on_the_fitted_pixels(
    parametrization,
):
    n, scale = 8, 24.0
    yy, xx = onp.mgrid[:n, :n] - (n - 1) / 2
    beam = np.asarray(onp.exp(-(xx**2 + yy**2) / (n / 2.5) ** 2))
    if parametrization == "softmax":
        key, x = "env.log_brightness", onp.log(_disc(n) + 1e-3)

        def model(**p):
            flux = p.get("env.flux", 0.6)
            env = Image(p[key] + np.log(beam), scale, flux=flux)
            return System(star=PointSource(), env=env)

        wrong = x + onp.log(onp.asarray(beam))  # the beam applied twice
    else:
        key, x = "env.pixels", _disc(n, 0.5)
        x = onp.sqrt(x) if parametrization == "sqrt" else x
        gain = np.sqrt(beam) if parametrization == "sqrt" else beam

        def model(**p):
            start = _scene(np.full((n, n), 0.1), scale, parametrization)
            return start.set(key, gain * p[key])

        wrong = x / onp.asarray(gain)  # the beam taken as already applied
    priors = {key: dist.ImproperUniform(dist.constraints.real, (), (n, n))}
    data = DATA.with_model(model(**{key: np.asarray(x)}), noise_scale=0.0)
    for point, certified in ((x, True), (wrong, False)):
        result = FitResult(model, {key: np.asarray(point)}, {})
        assert kkt_report(result, priors, data)["certified"] is certified
    if parametrization == "softmax":  # with the flux fitted too: refused
        priors = {**priors, "env.flux": dist.Uniform(0.1, 2.0)}
        values = {key: np.asarray(x), "env.flux": np.asarray(0.6)}
        with pytest.raises(NotImplementedError, match="flux is fitted"):
            kkt_report(FitResult(model, values, {}), priors, data)


@pytest.mark.parametrize("method", ["lbfgs", "lm"])
def test_a_model_function_with_negative_pixels_is_not_certified(method):
    data = DATA.with_model(
        _scene(_disc(10, 0.5), 24.0),
        noise_scale=1.0,
        key=jax.random.PRNGKey(1),
    )
    flat = np.full((10, 10), 0.005)

    def model(**p):
        return _scene(flat, 24.0).set("env.pixels", p["env.pixels"])

    real = dist.ImproperUniform(dist.constraints.real, (), (10, 10))
    with pytest.warns(RuntimeWarning, match="pixels are negative"):
        result = fit(
            model,
            {"env.pixels": real},
            data,
            [TSV(1.0, beam_mas=60.0, path="env")],
            init={"env.pixels": flat},
            method=method,
            max_steps=2000,
            gtol=1e-9,
        )
    assert float(result.values["env.pixels"].min()) < 0
    assert result.info["certificate"]["certified"] is False
    assert not result.info["converged"]


def test_kkt_report_refuses_the_model_built_from_a_function():
    start, priors, data = _problem(8, 24.0)

    def model(**p):
        return start.set("env.pixels", p["env.pixels"])

    reg = [TSV(10.0, beam_mas=60.0, path="env")]
    result = fit(
        model,
        priors,
        data,
        reg,
        init={"env.pixels": start.env.pixels},
        method="lbfgsb",
        max_steps=3,
        certify=False,
    )
    with pytest.raises(ValueError, match="function as the model"):
        kkt_report(result, priors, data, reg)


def test_pixels_fitted_under_another_name_say_so():
    start, priors, data = _problem(8, 24.0)

    def model(**p):
        return start.set("env.pixels", p["px"])

    with pytest.warns(UserWarning, match="No convergence certificate"):
        result = fit(
            model,
            {"px": priors["env.pixels"]},
            data,
            [TSV(10.0, beam_mas=60.0, path="env")],
            init={"px": start.env.pixels},
            method="lbfgsb",
            max_steps=3,
        )
    assert result.info["certificate"]["certified"] is None


def test_the_report_says_the_total_flux_is_not_tested_separately():
    start, priors, data = _free_flux_problem()
    reg = [TSV(10.0, beam_mas=60.0, path="env")]
    result = fit(start, priors, data, reg, method="lbfgs", max_steps=30)
    report = kkt_report(result, priors, data, reg)
    note = report["nuisances"]["env.flux"]["note"]
    assert "total flux is not tested separately" in note


def test_a_nuisance_only_its_prior_fixes_is_judged_on_the_priors_scale():
    # V² and closure phases cannot see a lone image's shift: the data give
    # dra no curvature, so under Normal(0, σ) its z is |dra|/σ. The baselines
    # must be float64, or the closure triangles close only to rounding and see
    # the shift (DATA's are float32)
    data = OIData(ami_grid_record(pitch_m=1.0)).with_model(
        LinearImage(_disc(10, 0.5), 24.0, reference_flux=0.5),
        noise_scale=1.0,
        key=jax.random.PRNGKey(1),
    )
    start = LinearImage(
        np.full((10, 10), onp.sqrt(0.005)),
        24.0,
        parametrization="sqrt",
        reference_flux=0.5,
    )
    priors = {**image_priors(start), "dra": dist.Normal(0.0, 5.0)}
    reg = [TSV(1.0, beam_mas=60.0)]
    result = fit(start, priors, data, reg, method="lbfgs", gtol=1e-9)
    report = kkt_report(result, priors, data, reg)
    assert report["certified"], report["z_max"]
    moved = FitResult(
        start, {**result.values, "dra": np.asarray(5.0)}, result.info
    )
    report = kkt_report(moved, priors, data, reg)
    assert report["nuisances"]["dra"]["z"] == pytest.approx(1.0, rel=1e-5)
    assert not report["certified"]


def test_a_point_where_the_pixel_floor_moves_the_loss_is_never_certified(
    monkeypatch,
):
    # many pixels under the floor move the loss more than rounding does; a
    # large floor stands in for the closure-phase fit where this happens
    start, priors, data = _free_flux_problem()
    reg = [TSV(10.0, beam_mas=60.0, path="env")]
    result = fit(start, priors, data, reg, method="lbfgs", max_steps=2000)
    assert result.info["certificate"]["certified"], result.info["certificate"]
    # 0.003 nats here, 1e-5 of the loss: more than rounding, under ½ nat
    monkeypatch.setattr(imaging_module, "_FLOOR", 1e-4)
    with pytest.warns(UserWarning, match="pixel floor"):
        report = kkt_report(result, priors, data, reg)
    # reported at the floored point, where z alone would pass
    assert report["z_max"] <= Z_TOL and report["guard"] != "fired"
    assert not report["certified"] and not report["converged"]
    with pytest.warns(RuntimeWarning, match="pixel floor"):
        # from the certified point, so that only the floor is in the way
        again = fit(
            result.model, priors, data, reg, method="lbfgs", max_steps=2000
        )
    verdict = again.info["certificate"]
    assert verdict["certified"] is False and not again.info["converged"]
    assert (verdict["rounds"], verdict["lifts"]) == (1, 0)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_a_floor_that_moves_the_loss_by_over_half_a_nat_is_not_converged(
    monkeypatch, dtype
):
    # there is no z to report, but the fit is refused: it once kept the
    # solver's own converged, which could be True
    start, priors, data = _free_flux_problem()
    reg = [TSV(10.0, beam_mas=60.0, path="env")]
    result = fit(
        start, priors, data, reg, method="lbfgs", max_steps=2000, dtype=dtype
    )
    assert result.info["converged"]
    monkeypatch.setattr(imaging_module, "_FLOOR", 1e-1)
    with pytest.warns(RuntimeWarning, match="pixel floor moves the loss"):
        again = fit(  # the same fit: only the certificate sees the floor
            start,
            priors,
            data,
            reg,
            method="lbfgs",
            max_steps=2000,
            dtype=dtype,
        )
    verdict = again.info["certificate"]
    assert verdict["certified"] is False and not again.info["converged"]
    assert "pixel floor" in verdict["reason"]
    assert verdict["rounds"] >= 2  # not final: fit restarts
    for level in (1, 2):
        with pytest.warns(UserWarning, match="pixel floor moves the loss"):
            report = kkt_report(result, priors, data, reg, level=level)
        assert report["certified"] is False and report["converged"] is False
        assert "pixel floor" in report["reason"]
    assert report["decrement_upper"] == onp.inf
    assert report["guard"] == "skipped: the point is refused"


def test_other_certificates_that_cannot_be_computed_are_unchanged(monkeypatch):
    start, priors, data = _free_flux_problem()
    reg = [TSV(10.0, beam_mas=60.0, path="env")]

    def cannot(*args, **kwargs):
        raise NotImplementedError("no certificate for this model.")

    monkeypatch.setattr(imaging_module, "_certify", cannot)
    result = fit(start, priors, data, reg, method="lbfgs", max_steps=2000)
    assert result.info["certificate"]["certified"] is None
    assert result.info["converged"]  # the solver's own verdict
    with pytest.raises(NotImplementedError, match="no certificate"):
        kkt_report(result, priors, data, reg)


def test_a_sloping_priors_edge_does_not_certify_a_wrong_flux():
    # there the log map bends: that curvature is no width of the prior
    n, scale = 6, 24.0
    root = np.asarray(onp.sqrt(_disc(n, 0.5)))

    def scene(flux):
        env = LinearImage(
            root, scale, parametrization="sqrt", reference_flux=0.5
        )
        comp = PointSource(flux=flux, dra=150.0, ddec=90.0)
        return System(star=PointSource(), comp=comp, env=env)

    data = DATA.with_model(
        scene(0.05), noise_scale=1.0, key=jax.random.PRNGKey(1)
    )
    priors = {
        **image_priors(scene(1e-12)),
        "comp.flux": dist.Exponential(20.0),
    }
    values = {"env.pixels": root, "comp.flux": np.asarray(1e-12)}
    report = kkt_report(
        FitResult(scene(1e-12), values, {"method": "lbfgs"}),
        priors,
        data,
        [TSV(3.0, beam_mas=60.0, path="env")],
    )
    assert report["nuisances"]["comp.flux"]["z"] > 1
    assert not report["certified"]


@pytest.mark.parametrize("factor,refused", [(0.5, True), (2.0, False)])
def test_the_null_rule_cuts_at_a_thousandth_of_the_largest_visibility(
    factor, refused
):
    # a binary whose flux ratio sets |V| on baseline 0, at its first null
    data = nrm_oidata()
    u, v = (
        float(x[0]) / float(onp.ravel(data.wavel)[0]) for x in (data.u, data.v)
    )
    dra, ddec = (0.5 * s / (u**2 + v**2) / MAS for s in (u, v))

    def binary(q):
        comp = PointSource(flux=(1 - q) / (1 + q), dra=dra, ddec=ddec)
        model = System(star=PointSource(), comp=comp)
        return model, onp.abs(onp.asarray(data._cvis(model)))

    largest = binary(0.0)[1].max()
    model, vis = binary(factor * 1e-3 * largest)
    assert vis[0] / vis.max() == pytest.approx(factor * 1e-3, rel=0.01)

    def on_null(d):
        problem = SimpleNamespace(
            data=[d], noise={}, constrain=lambda z: {}, build=lambda z: model
        )
        return imaging_module._on_null(problem, None)

    assert on_null(data) == refused
    # closure phases only: V² alone is never refused
    assert not on_null(data.select(observables="vis"))


@pytest.mark.parametrize("name", ["env.pixels", "px"])
def test_a_null_is_refused_where_no_certificate_can_be_formed(
    name, monkeypatch
):
    # certified=None would leave converged to the solver's own test
    start, priors, data = _problem(8, 24.0)

    def broken(*args):
        raise NotImplementedError("no flux coordinates")

    monkeypatch.setattr(imaging_module, "_on_null", lambda *args: True)
    monkeypatch.setattr(imaging_module, "_certify", broken)
    model, options = start, {}
    if name == "px":  # pixels under another name: no pixel site

        def model(**p):
            return start.set("env.pixels", p["px"])

        priors = {"px": priors["env.pixels"]}
        options = {"init": {"px": start.env.pixels}}
    with pytest.warns(RuntimeWarning, match="almost zero"):
        result = fit(
            model,
            priors,
            data,
            [TSV(10.0, beam_mas=60.0, path="env")],
            method="lbfgsb",
            max_steps=3,
            **options,
        )
    verdict = result.info["certificate"]
    assert verdict["certified"] is False and "almost zero" in verdict["reason"]
    assert not result.info["converged"]
    assert (verdict["rounds"], verdict["lifts"]) == (1, 0)


def _stuck_image():
    """A stored image stuck where V = 0 on a closure baseline, and its data."""
    stored = onp.load(Path(__file__).parent / "data" / "closure_null_trap.npz")
    log_b = np.asarray(stored["log_b"])
    data = eqx.tree_at(
        lambda d: (d.vis, d.phi),
        nrm_oidata(),
        (np.asarray(stored["vis"]), np.asarray(stored["phi"])),
    )
    return log_b, data


def test_newton_polish_reports_a_stuck_image_and_never_certifies_it():
    # that image as a sqrt LinearImage, stationary at the same sky: pixel
    # fluxes exp(-K) p and the weight times exp(K), K = sum(p ln(p N))
    log_b, data = _stuck_image()
    p = onp.exp(onp.asarray(log_b, float))
    p /= p.sum()
    k = float(onp.sum(p * onp.log(p * p.size)))
    image = LinearImage(
        np.asarray(onp.sqrt(onp.exp(-k) * p)),
        30.0,
        parametrization="sqrt",
        reference_flux=1.0,
    )
    priors, regs = image_priors(image), [MaxEntropy(10.0 * onp.exp(k))]
    hand = FitResult(image, {"pixels": image.pixels}, {})
    with pytest.warns(UserWarning, match="almost zero"):
        report = kkt_report(hand, priors, data, regs, level=2)
    assert report["z_max"] <= Z_TOL  # the zero of V is what refuses it
    assert "almost zero" in report["reason"] and not report["certified"]
    with pytest.warns(UserWarning) as warned:
        out = newton_polish(hand, priors, data, regs)
    said = [
        str(w.message) for w in warned if "newton_polish" in str(w.message)
    ]
    assert len(said) == 1 and "almost zero" in said[0]
    assert not out.info["converged"] and out.info["stop"] == "stalled"
    assert out.info["steps"] == 0  # a step would only go deeper into the zero
    cert = out.info["certificate"]
    assert not cert["certified"] and cert["reason"] == report["reason"]


def test_a_fit_stuck_at_zero_visibility_is_not_certified():
    # z = 0.02 at chi2/N = 600: certified without the null rule
    log_b, data = _stuck_image()
    model = Image(log_b, 30.0)
    real = dist.ImproperUniform(dist.constraints.real, (), log_b.shape)
    priors, reg = {"log_brightness": real}, [MaxEntropy(10.0)]
    stuck = FitResult(model, {"log_brightness": log_b}, {"method": "lbfgs"})
    with pytest.warns(UserWarning, match="almost zero"):
        report = kkt_report(stuck, priors, data, reg)
    assert report["z_max"] <= Z_TOL and report["guard"] != "fired"
    assert report["chi2_red_raw"] > 100
    assert not report["certified"] and not report["converged"]
    # A fit run to the end may escape the trap (it did on GitHub in float64),
    # so hold it there: three steps cannot leave it.
    with pytest.warns(RuntimeWarning, match="almost zero"):
        result = fit(model, priors, data, reg, method="lbfgs", max_steps=3)
    verdict = result.info["certificate"]
    assert verdict["certified"] is False and not result.info["converged"]
    assert verdict["reason"] == report["reason"]
    # neither lifted nor restarted for this
    assert (verdict["rounds"], verdict["lifts"]) == (1, 0)


def test_closure_phases_away_from_a_zero_of_visibility_still_certify():
    # the noise-free optimum of V² and closure phases, as in the test above
    n, scale = 10, 24.0
    disc = _disc(n, 0.5)
    start = _scene(onp.full((n, n), 0.5 / n**2), scale)
    data = nrm_oidata().with_model(_scene(disc, scale), noise_scale=0.0)
    result = FitResult(start, {"env.pixels": disc}, {})
    report = kkt_report(result, image_priors(start), data)
    assert data.cp_flag and report["certified"], report
    assert "reason" not in report


@pytest.mark.parametrize(
    "term", ["wavel_scale", "wavel_offset", "north_angle"]
)
def test_the_null_is_sought_where_the_fitted_terms_put_the_data(term):
    # the stuck image again, on data that reach their null only through the term
    log_b, data = _stuck_image()
    shift = 0.02 * float(onp.ravel(data.wavel)[0])
    value, moved = {
        "wavel_scale": (1.02, data.with_wavelength_scale(1 / 1.02)),
        "wavel_offset": (shift, data.with_wavelength_scale(offset=-shift)),
        "north_angle": (5.0, data.with_north_angle(-5.0)),
    }[term]
    noise = {term: dist.Normal(value, 1e-7 * value)}  # as good as fixed
    values = {"log_brightness": log_b, f"noise.{term}": np.asarray(value)}
    stuck = FitResult(Image(log_b, 30.0), values, {"method": "lbfgs"})
    real = dist.ImproperUniform(dist.constraints.real, (), log_b.shape)
    priors = {"log_brightness": real}
    with pytest.warns(UserWarning, match="almost zero"):
        report = kkt_report(
            stuck, priors, moved, [MaxEntropy(10.0)], noise=noise
        )
    assert report["z_max"] <= Z_TOL and report["guard"] != "fired"
    assert not report["certified"]


@pytest.mark.parametrize("x64", [True, False])
def test_a_fit_whose_flux_ends_at_zero_is_not_converged(x64):
    with jax.enable_x64(x64):
        start, priors, _ = _free_flux_problem()
        priors = {**priors, "env.flux": dist.Uniform(0.0, 5.0)}
        star = System(star=PointSource())  # no image: its best flux is 0
        data = DATA.with_model(
            star, noise_scale=0.0, key=jax.random.PRNGKey(1)
        )
        reg = [TSV(10.0, beam_mas=60.0, path="env")]
        with pytest.warns(RuntimeWarning, match="the fitted flux is 0"):
            result = fit(start, priors, data, reg, method="lbfgsb")
        assert float(result.values["env.flux"]) == 0
        assert not result.info["converged"]
        verdict = result.info["certificate"]
        assert verdict["certified"] is False
        for method in ("lbfgsb", "lbfgs"):  # with and without a box
            point = FitResult(result.model, result.values, {"method": method})
            with pytest.warns(UserWarning, match="the fitted flux is 0"):
                report = kkt_report(point, priors, data, reg)
            assert report["certified"] is report["converged"] is False
            assert report["reason"] == verdict["reason"]
            with pytest.warns(UserWarning, match="the fitted flux is 0"):
                two = kkt_report(point, priors, data, reg, level=2)
            assert two["decrement_upper"] == onp.inf and not two["certified"]
            assert two["level"] == 2 and two["level2_reason"]
            assert two["guard"] == "skipped: the loss has no value here"


def test_a_flux_outside_its_prior_is_an_error():
    # else it is judged as it stands, or at the bound it passed
    start, priors, data = _free_flux_problem()
    reg = [TSV(10.0, beam_mas=60.0, path="env")]
    best = fit(start, priors, data, reg, method="lbfgs", gtol=1e-9)
    flux = float(best.values["env.flux"])  # 0.1105
    outside = (
        (dist.Uniform(0.001, flux), 1.5 * flux),
        # the data's own best flux, under priors that leave it out
        (dist.Uniform(0.001, flux / 1.5), flux),
        (dist.Uniform(1.5 * flux, 5.0), flux),
    )
    for method in ("lbfgs", "lbfgsb"):
        for prior, value in outside:
            bounded = {**priors, "env.flux": prior}
            values = {**best.values, "env.flux": np.asarray(value)}
            info = {**best.info, "method": method}
            point = FitResult(best.model, values, info)
            with pytest.raises(ValueError, match="outside its prior"):
                kkt_report(point, bounded, data, reg)


@pytest.mark.parametrize("bad", [onp.nan, 0.0])
def test_level_1_refuses_a_point_with_no_loss(bad):
    flat = onp.full((8, 8), 0.5 / 64)
    scene = System(env=LinearImage(flat, 20.0, reference_flux=1.0))
    result = FitResult(scene, {"env.pixels": onp.full((8, 8), bad)}, {})
    with pytest.warns(UserWarning, match="not finite"):
        report = kkt_report(result, image_priors(scene), DATA, level=1)
    assert not report["converged"] and not report["certified"]
