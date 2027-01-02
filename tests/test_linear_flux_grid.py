"""linear_flux_grid: closed-form linearized flux map (fouriever ``lincmap``)."""

import math
import warnings

import jax
import jax.numpy as np
import numpy as onp
import numpyro.distributions as dist
import pytest
from scipy import stats
from scipy.special import logsumexp

from virgil.grid_fit import (
    Gaussian,
    LinearFluxGrid,
    LogUniform,
    laplace_flux_uncertainty_grid,
    likelihood_grid,
    linear_flux_grid,
    optimized_flux_grid,
    optimized_grid,
)
from virgil.likelihood import (
    build_model,
    model_loglike,
    whitened_residuals,
)
from virgil.models import BinaryModelCartesian
from virgil.oidata import OIData
from tests._test_data import oidata

TRUE_POS = (250.0, 150.0)


def _simulate(flux, noise_scale, seed=1):
    """Binary data on the nu Hor baselines, with errors scaled by noise_scale."""
    cvis = BinaryModelCartesian(*TRUE_POS, flux).model(
        oidata.u, oidata.v, oidata.wavel
    )
    rng = onp.random.default_rng(seed)
    d_vis, d_phi = oidata.d_vis * noise_scale, oidata.d_phi * noise_scale
    return OIData(
        {
            "u": oidata.u,
            "v": oidata.v,
            "wavel": oidata.wavel,
            "vis": oidata.to_vis(cvis)
            + rng.standard_normal(oidata.vis.shape) * d_vis,
            "d_vis": d_vis,
            "phi": oidata.to_phases(cvis)
            + rng.standard_normal(oidata.phi.shape) * d_phi,
            "d_phi": d_phi,
            "i_cps1": oidata.i_cps1,
            "i_cps2": oidata.i_cps2,
            "i_cps3": oidata.i_cps3,
            "v2_flag": oidata.v2_flag,
            "cp_flag": oidata.cp_flag,
        }
    )


def _grid():
    # The flux axis is ignored by linear_flux_grid; it only names the flux.
    return {
        "dra": np.array([TRUE_POS[0], 100.0, -300.0]),
        "ddec": np.array([TRUE_POS[1], -200.0, 50.0]),
        "flux": np.array([1e-3]),
    }


@pytest.fixture(scope="module")
def faint():
    data = _simulate(1e-3, noise_scale=0.1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        optimized = optimized_flux_grid(BinaryModelCartesian, data, _grid())
    laplace = laplace_flux_uncertainty_grid(
        BinaryModelCartesian, data, _grid(), flux=optimized
    )
    return data, optimized, laplace


def test_faint_companion_matches_optimizer_and_laplace(faint):
    data, optimized, laplace = faint
    flux, error, snr = linear_flux_grid(BinaryModelCartesian, data, _grid())[
        :3
    ]
    assert flux.shape == error.shape == snr.shape == (3, 3)
    # Measured: at the true pixel f_hat is 0.9977e-3 against 0.9992e-3
    # (0.15% apart, from O(f^2) terms), and sigma_f agrees to 0.3%.
    assert onp.isclose(flux[0, 0], optimized[0, 0], rtol=0.01)
    assert onp.isclose(flux[0, 0], 1e-3, rtol=0.05)
    assert onp.allclose(error, laplace, rtol=0.02)
    # Off-source pixels (f_hat ~ 4e-4 from the companion's leakage) agree
    # to well under a sigma_f (3e-6).
    assert onp.allclose(flux, optimized, atol=1e-5)
    assert onp.allclose(snr, flux / error)


def test_snr_peaks_at_true_position(faint):
    data = faint[0]
    fine = {
        "dra": TRUE_POS[0] + np.linspace(-30.0, 30.0, 13),
        "ddec": TRUE_POS[1] + np.linspace(-30.0, 30.0, 13),
        "flux": np.array([1e-3]),
    }
    _, _, snr = linear_flux_grid(BinaryModelCartesian, data, fine)[:3]
    assert np.unravel_index(np.argmax(snr), snr.shape) == (6, 6)


def test_bright_companion_is_biased():
    # Documented limitation: for f ~ 0.3 the linearization underestimates
    # the flux (measured 0.20 for a true 0.30, with the optimizer at 0.30),
    # so we only check the sign and the size of the bias, not agreement.
    data = _simulate(0.3, noise_scale=0.01)
    flux, _, _ = linear_flux_grid(BinaryModelCartesian, data, _grid())[:3]
    assert 0.1 < flux[0, 0] < 0.27


def test_gradient_matches_finite_difference():
    """The jvp g equals the fouriever-style finite difference at f0=1e-4.

    fouriever's ``lincmap`` (``util.clin``) uses g = model(f0)/f0 with
    f0 = 1e-4 and the same weighted least squares; here the exact
    derivative is compared with that finite difference of the whitened
    residuals, through sigma_f = (g.g)**-0.5. (fouriever itself is not
    importable in the test environment.)
    """
    data = _simulate(1e-3, noise_scale=0.1)
    _, error, _ = linear_flux_grid(BinaryModelCartesian, data, _grid())[:3]
    params = ("dra", "ddec", "flux")

    def resid(flux):
        values = [TRUE_POS[0], TRUE_POS[1], flux]
        return whitened_residuals(
            build_model(BinaryModelCartesian, params, values), data
        )

    g = (resid(1e-4) - resid(0.0)) / 1e-4
    assert onp.isclose(error[0, 0], 1.0 / np.sqrt(np.sum(g * g)), rtol=0.02)


def test_gauss_newton_fixes_bright_companion():
    data = _simulate(0.3, noise_scale=0.01)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        optimized = optimized_flux_grid(BinaryModelCartesian, data, _grid())
    laplace = laplace_flux_uncertainty_grid(
        BinaryModelCartesian, data, _grid(), flux=optimized
    )
    flux0, _, _ = linear_flux_grid(BinaryModelCartesian, data, _grid())[:3]
    flux, error, snr = linear_flux_grid(
        BinaryModelCartesian, data, _grid(), n_iter=3
    )[:3]
    # Measured at f = 0.3: n_iter=0 gives 0.198; n_iter=3 gives 0.29999995
    # against the optimizer's 0.29999986 (3e-7 relative), and sigma_f agrees
    # with the Laplace value to 2e-5 relative (5.4843e-7 vs 5.4844e-7).
    assert onp.isclose(flux[0, 0], optimized[0, 0], rtol=0.01)
    assert onp.isclose(error[0, 0], laplace[0, 0], rtol=0.05)
    assert onp.allclose(snr, flux / error)
    # n_iter=0 is the default, unchanged.
    f_def = linear_flux_grid(BinaryModelCartesian, data, _grid())[0]
    f_zero = linear_flux_grid(BinaryModelCartesian, data, _grid(), n_iter=0)[0]
    assert onp.array_equal(f_def, f_zero)


@pytest.mark.parametrize("noise_scale", [0.1, 30.0])
def test_prior_matches_numerical_marginalization(noise_scale):
    """Closed form against quadrature over f, in the linear regime (f=1e-3).

    noise_scale=0.1 is a strong detection (log B ~ 5e4) and 30 a marginal
    one (log B of order 1), where the log-det term matters.
    """
    data = _simulate(1e-3, noise_scale=noise_scale)
    mean, sd = 2e-3, 3e-3
    out = linear_flux_grid(
        BinaryModelCartesian, data, _grid(), prior=Gaussian(mean, sd)
    )
    base = linear_flux_grid(BinaryModelCartesian, data, _grid())
    assert base.posterior_mean is None and base.log_bayes_factor is None
    assert onp.array_equal(out.flux, base.flux)
    params = ("dra", "ddec", "flux")
    for ij in [(0, 0), (1, 1)]:
        dra, ddec = float(_grid()["dra"][ij[0]]), float(_grid()["ddec"][ij[1]])

        def resid(f):
            return whitened_residuals(
                build_model(BinaryModelCartesian, params, [dra, ddec, f]),
                data,
            )

        # Linear model about f = 0 (n_iter=0): r(f) = r0 + f g, with g the
        # jvp (a float32 finite difference would be too noisy here).
        r0, g = jax.jvp(resid, (0.0,), (1.0,))
        r0, g = onp.asarray(r0, dtype=float), onp.asarray(g, dtype=float)
        centre = float(out.posterior_mean[ij])
        width = 10 * float(out.posterior_sd[ij])
        fgrid = onp.linspace(centre - width, centre + width, 20001)
        # log L(f) - log L(0), up to float rounding, in log space.
        dchi = onp.sum(
            (r0[None] + fgrid[:, None] * g[None]) ** 2, axis=1
        ) - onp.sum(r0**2)
        logprior = -0.5 * ((fgrid - mean) / sd) ** 2 - onp.log(
            onp.sqrt(2 * onp.pi) * sd
        )
        logint = -0.5 * dchi + logprior
        m = logint.max()
        w = onp.exp(logint - m)
        zint = onp.trapezoid(w, fgrid)
        log_z = m + onp.log(zint)
        pm = onp.trapezoid(fgrid * w, fgrid) / zint
        psd = onp.sqrt(onp.trapezoid(fgrid**2 * w, fgrid) / zint - pm**2)
        assert onp.isclose(out.log_bayes_factor[ij], log_z, rtol=1e-3)
        assert onp.isclose(out.posterior_mean[ij], pm, rtol=1e-3)
        assert onp.isclose(out.posterior_sd[ij], psd, rtol=1e-3)


def test_numpyro_priors_match_the_named_tuples():
    data = _simulate(1e-3, noise_scale=0.1)
    for new, old in [
        (dist.LogUniform(1e-5, 1e-1), LogUniform(1e-5, 1e-1)),
        (dist.Normal(2e-3, 3e-3), Gaussian(2e-3, 3e-3)),
    ]:
        res_new = linear_flux_grid(
            BinaryModelCartesian, data, _grid(), prior=new
        )
        res_old = linear_flux_grid(
            BinaryModelCartesian, data, _grid(), prior=old
        )
        assert type(res_new) is type(res_old)
        for a, b in zip(res_new, res_old):
            assert onp.array_equal(a, b, equal_nan=True)


def test_bare_tuple_prior_is_an_error():
    data = _simulate(1e-3, noise_scale=0.1)
    with pytest.raises(TypeError, match=r"bare \(mean, sd\) tuple"):
        linear_flux_grid(
            BinaryModelCartesian, data, _grid(), prior=(2e-3, 3e-3)
        )


def test_numpyro_prior_needs_scalar_parameters():
    data = _simulate(1e-3, noise_scale=0.1)
    with pytest.raises(ValueError, match="scalar"):
        linear_flux_grid(
            BinaryModelCartesian,
            data,
            _grid(),
            prior=dist.Normal(np.zeros(2), 1.0),
        )
    with pytest.raises(ValueError, match="0 < f_min < f_max"):
        linear_flux_grid(
            BinaryModelCartesian,
            data,
            _grid(),
            prior=dist.LogUniform(1e-2, 1e-3),
        )


def test_grid_tools_take_flux_param_and_batch_size_by_keyword():
    data = _simulate(1e-3, noise_scale=0.1)
    grid = _grid()
    for fn in (
        linear_flux_grid,
        laplace_flux_uncertainty_grid,
        optimized_flux_grid,
    ):
        with pytest.raises(TypeError):
            fn(BinaryModelCartesian, data, grid, None, "flux")
    with pytest.raises(TypeError):
        linear_flux_grid(BinaryModelCartesian, data, grid, "flux")
    with pytest.raises(TypeError):
        optimized_grid(BinaryModelCartesian, data, grid, "flux")
    with pytest.raises(TypeError):
        likelihood_grid(BinaryModelCartesian, data, grid, 10**6)
    # data and grid are keyword-only in likelihood_grid
    with pytest.raises(TypeError, match="positional argument"):
        likelihood_grid(BinaryModelCartesian, data, grid)


def test_prior_validation():
    data = _simulate(1e-3, noise_scale=0.1)
    for bad in [
        LogUniform(1e-3, 1e-4),
        LogUniform(0.0, 1.0),
        LogUniform(1e-3, float("inf")),
        LogUniform(float("nan"), 1.0),
        Gaussian(0, 0),
        Gaussian(float("inf"), 1.0),
        Gaussian(0.0, float("inf")),
        Gaussian(float("nan"), 1.0),
    ]:
        with pytest.raises(ValueError):
            linear_flux_grid(BinaryModelCartesian, data, _grid(), prior=bad)
    with pytest.raises(TypeError):
        linear_flux_grid(BinaryModelCartesian, data, _grid(), prior=1.0)


def _brute_log_uniform(f_hat, sigma, f_min, f_max, n=2_000_001):
    """Evidence, mean, sd by trapezoid on a dense log grid (float64)."""
    u = onp.linspace(onp.log(f_min), onp.log(f_max), n)
    f = onp.exp(u)
    h = -((f - f_hat) ** 2 - f_hat**2) / (2 * sigma**2)
    m = h.max()
    w = onp.exp(h - m)
    z = onp.trapezoid(w, u)
    mean = onp.trapezoid(w * f, u) / z
    sd = onp.sqrt(onp.trapezoid(w * (f - mean) ** 2, u) / z)
    return m + onp.log(z) - onp.log(u[-1] - u[0]), mean, sd


@pytest.mark.parametrize("noise_scale", [0.1, 30.0])
def test_log_uniform_matches_brute_force(noise_scale):
    """Strong (log B ~ 5e4) and marginal (log B of order 1) detections."""
    data = _simulate(1e-3, noise_scale=noise_scale)
    f_min, f_max = 1e-6, 1.0
    out = linear_flux_grid(
        BinaryModelCartesian, data, _grid(), prior=LogUniform(f_min, f_max)
    )
    base = linear_flux_grid(BinaryModelCartesian, data, _grid())
    assert onp.array_equal(out.flux, base.flux)
    for ij in [(0, 0), (1, 1)]:
        f_hat = float(out.flux[ij])
        sigma = float(out.flux_error[ij])
        log_b, mean, sd = _brute_log_uniform(f_hat, sigma, f_min, f_max)
        assert onp.isclose(out.log_bayes_factor[ij], log_b, rtol=1e-4)
        assert onp.isclose(out.posterior_mean[ij], mean, rtol=1e-4)
        assert onp.isclose(out.posterior_sd[ij], sd, rtol=1e-4)


def test_log_uniform_occam_factor():
    """Widening the bounds shifts log B by -Delta ln ln(f_max / f_min)."""
    data = _simulate(1e-3, noise_scale=0.1)
    b1 = linear_flux_grid(
        BinaryModelCartesian, data, _grid(), prior=LogUniform(1e-6, 1.0)
    )
    b2 = linear_flux_grid(
        BinaryModelCartesian, data, _grid(), prior=LogUniform(1e-8, 1e2)
    )
    expected = -onp.log(onp.log(1e10) / onp.log(1e6))
    shift = onp.asarray(b2.log_bayes_factor - b1.log_bayes_factor)
    assert onp.isclose(shift[0, 0], expected, atol=1e-3)
    assert onp.allclose(b1.posterior_mean, b2.posterior_mean, rtol=1e-4)


def test_log_uniform_estimate_outside_bounds_is_finite():
    """A peak far above f_max or below f_min still gives a finite log B."""
    data = _simulate(1e-3, noise_scale=0.1)
    for bounds in [(1e-9, 1e-7), (1e-1, 1.0)]:
        out = linear_flux_grid(
            BinaryModelCartesian, data, _grid(), prior=LogUniform(*bounds)
        )
        assert onp.all(onp.isfinite(out.log_bayes_factor))
        assert onp.all(out.posterior_mean >= bounds[0] * 0.999)
        assert onp.all(out.posterior_mean <= bounds[1] * 1.001)


@pytest.mark.parametrize(
    "prior", [None, Gaussian(2e-3, 3e-3), LogUniform(1e-6, 1.0)]
)
def test_return_type_does_not_depend_on_prior(prior):
    data = _simulate(1e-3, noise_scale=0.1)
    res = linear_flux_grid(BinaryModelCartesian, data, _grid(), prior=prior)
    assert isinstance(res, LinearFluxGrid)
    assert res._fields == (
        "flux",
        "flux_error",
        "snr",
        "posterior_mean",
        "posterior_sd",
        "log_bayes_factor",
    )
    flux, error, snr = res[:3]
    assert onp.allclose(snr, flux / error)
    assert (res.log_bayes_factor is None) == (prior is None)


def test_log_uniform_float32_edge_cases():
    """Very wide bounds (f_max/f_min overflows float32) and f_hat above f_max."""
    data = _simulate(1e-3, noise_scale=0.1)
    wide = linear_flux_grid(
        BinaryModelCartesian, data, _grid(), prior=LogUniform(1e-30, 1e10)
    )
    assert onp.all(onp.isfinite(wide.log_bayes_factor))
    # f_hat (1e-3) far above f_max: compare with brute force from f_hat, sigma.
    out = linear_flux_grid(
        BinaryModelCartesian, data, _grid(), prior=LogUniform(1e-9, 1e-7)
    )
    f_hat, sigma = float(out.flux[0, 0]), float(out.flux_error[0, 0])
    log_b, _, _ = _brute_log_uniform(f_hat, sigma, 1e-9, 1e-7)
    assert onp.isclose(out.log_bayes_factor[0, 0], log_b, rtol=1e-4)


def test_flux_convergence_has_no_quarter_sigma_gate():
    """585#15: a point 0.2σ from its maximum (g = 0.2√|c|) passed the old
    gate |g| < 0.25√|c|, yet still has 0.02 nats to gain, above the float32
    rounding error (6e-3 at ℓ = -5000); one within it has converged."""
    from virgil.grid_fit import _flux_converged

    f32 = np.float32
    c, ll = f32(-100.0), f32(-5000.0)
    assert not bool(_flux_converged(f32(0.2 * 10.0), c, ll))
    assert bool(_flux_converged(f32(np.sqrt(2 * 100.0 * 1e-3)), c, ll))
    assert not bool(_flux_converged(f32(0.0), f32(1.0), ll))  # not a maximum
    # the allowance scales with |ℓ|: a 5e-3 nat decrement is rounding at
    # ℓ = -5000 (resolution 6e-3) but real at ℓ = -0.5 (1.2e-6)
    g = f32(np.sqrt(2 * 100.0 * 5e-3))
    assert bool(_flux_converged(g, c, ll))
    assert not bool(_flux_converged(g, c, f32(-0.5)))
    # the allowance at ℓ = -5000 is an offset of ~0.1σ at c = -100
    from virgil._gauss_newton import rounding_dtol

    dec = float(rounding_dtol(ll))
    assert 0.1 < np.sqrt(2 * dec / 100.0) * 10.0 < 0.12


def test_optimized_flux_grid_converges_everywhere_in_float32():
    """The rounding-error gate holds in float32 end to end: no point of a
    small synthetic binary grid is flagged unconverged (585#15)."""
    data = _simulate(0.05, noise_scale=1.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with jax.enable_x64(False):
            flux = optimized_flux_grid(BinaryModelCartesian, data, _grid())
    assert onp.all(onp.isfinite(onp.asarray(flux)))


def test_flux_convergence_allows_for_the_rounding_of_the_residuals():
    """Near a perfect fit the sum's bound is 5e-6 nats, but each residual is a
    difference of terms ~10³σ, so ℓ carries ε sqrt(2|ℓ|) rms(s) in float32.
    A decrement just inside that is rounding; just outside it, and a real
    gain, still fail: the boundary is the formula, not a tuned number."""
    from virgil.grid_fit import _flux_converged

    f32 = np.float32
    c, ll, scale = f32(-7e8), f32(-4.6), f32(3000.0)
    noise = float(np.finfo(f32).eps) * np.sqrt(2 * 4.6) * 3000.0

    def gain(nats):
        return f32(np.sqrt(2 * 7e8 * nats))

    assert not bool(_flux_converged(gain(1e-5), c, ll))  # sum's bound alone
    assert bool(_flux_converged(gain(0.9 * noise), c, ll, scale))
    assert not bool(_flux_converged(gain(1.1 * noise), c, ll, scale))
    assert not bool(_flux_converged(gain(1e-1), c, ll, scale))  # a real gain
    assert not bool(_flux_converged(f32(0.0), f32(1.0), ll, scale))  # no max


def test_refine_passes_the_scale_of_the_data_and_model_to_the_gate(
    monkeypatch,
):
    """Wiring test: the gate gets, for each grid point, the scale
    rms((|m| + |d|)/σ) of the model at the returned flux and the data, not a
    constant or another point's. The formula is the code's own; it is not
    checked against an independent float64 reference of the rounding error.
    Each scale is matched to its point by that point's log likelihood."""
    from virgil import grid_fit

    Model = BinaryModelCartesian
    seen = []
    real = grid_fit._flux_converged

    def spy(grad, curvature, loglike, scale=0.0):
        jax.debug.callback(
            lambda ll, x: seen.append((onp.ravel(ll), onp.ravel(x))),
            loglike,
            scale,
        )
        return real(grad, curvature, loglike, scale)

    data = _simulate(0.4, noise_scale=1.0)  # bright: the scale varies by cell
    grid = _grid()
    jax.clear_caches()  # a program compiled earlier would bypass the spy
    monkeypatch.setattr(grid_fit, "_flux_converged", spy)
    try:
        flux = optimized_flux_grid(Model, data, grid)
        jax.effects_barrier()
    finally:
        jax.clear_caches()
    observed, errors = data.flatten_data()
    expected = []
    for i, dra in enumerate(onp.asarray(grid["dra"])):
        for j, ddec in enumerate(onp.asarray(grid["ddec"])):
            inst = Model(dra, ddec, flux[i, j])
            m = data.model(inst)
            resid = whitened_residuals(inst, data)
            expected.append(
                (
                    -0.5 * onp.sum(onp.asarray(resid) ** 2),
                    onp.sqrt(
                        onp.mean(((abs(m) + abs(observed)) / errors) ** 2)
                    ),
                )
            )
    got = onp.array(
        sorted(
            (float(ll), float(sc))
            for lls, scs in seen
            for ll, sc in zip(lls, scs)
        )
    )
    want = onp.array(sorted(expected))
    assert got.shape == want.shape
    assert onp.all(onp.diff(want[:, 0]) > 1.0)  # the key separates every cell
    onp.testing.assert_allclose(got[:, 0], want[:, 0], rtol=1e-3)
    onp.testing.assert_allclose(got[:, 1], want[:, 1], rtol=1e-5)
    assert onp.all(
        got[:, 1] > 10.0
    )  # ~10³ here: the scale is not left at zero


@pytest.mark.parametrize("prior", [Gaussian(0.0, 0.5), LogUniform(1e-4, 1.0)])
def test_iterated_bayes_factor_matches_the_integrated_likelihood(prior):
    """A bright companion: the model is not linear in f from 0, but the peak
    is narrow, so integrating the true likelihood gives the Bayes factor."""
    with jax.enable_x64(True):
        data = _simulate(0.3, noise_scale=1.0)
        grid = {**_grid(), "dra": np.array([TRUE_POS[0]])}
        grid["ddec"] = np.array([TRUE_POS[1]])
        res = linear_flux_grid(
            BinaryModelCartesian, data, grid, n_iter=8, prior=prior
        )
        f_hat = float(res.flux[0, 0])
        half = 12.0 * float(res.flux_error[0, 0])
        f = onp.linspace(f_hat - half, f_hat + half, 4001)

        def ln_like(flux):
            return model_loglike(BinaryModelCartesian(*TRUE_POS, flux), data)

        ratio = onp.asarray(
            jax.lax.map(ln_like, np.asarray(f), batch_size=500) - ln_like(0.0)
        )
    if isinstance(prior, LogUniform):
        ln_prior = -onp.log(f * onp.log(prior.f_max / prior.f_min))
    else:
        ln_prior = stats.norm.logpdf(f, *prior)
    brute = logsumexp(ratio + ln_prior) + onp.log(f[1] - f[0])
    assert float(res.log_bayes_factor[0, 0]) == pytest.approx(brute, abs=0.05)


@pytest.mark.parametrize("f_hat", [1.5, 1e-3])
def test_log_uniform_evidence_over_many_decades_in_float32(f_hat):
    """f_max - f_min rounds to f_max: compare with quadrature in ln f."""
    from scipy.integrate import quad

    from virgil.grid_fit import _log_uniform_evidence

    sigma, f_min, f_max = 0.2, 1e-8, 1.0

    def h(u):
        return -((math.exp(u) - f_hat) ** 2 - f_hat**2) / (2 * sigma**2)

    lo, hi = math.log(f_min), math.log(f_max)
    shift = h(min(hi, math.log(f_hat)))
    area = quad(lambda u: math.exp(h(u) - shift), lo, hi, limit=200)[0]
    with jax.enable_x64(False):
        args = (np.float32(x) for x in (f_hat, sigma, f_min, f_max))
        log_b, mean, sd = _log_uniform_evidence(*args)
    assert float(log_b) == pytest.approx(
        shift + math.log(area / (hi - lo)), abs=1e-3
    )
    assert 0.0 < float(mean) < f_max and 0.0 < float(sd) < f_max


def test_diverged_iterations_are_not_reported_as_fits():
    from virgil.coverage import nrm_oidata

    truth = BinaryModelCartesian(dra=100.0, ddec=50.0, flux=0.7)
    data = nrm_oidata().with_model(
        truth, key=jax.random.PRNGKey(0), noise_scale=1.0
    )
    axis = np.linspace(-150.0, 150.0, 13)
    grid = {"dra": axis, "ddec": axis, "flux": np.array([1e-3])}
    res = linear_flux_grid(BinaryModelCartesian, data, grid, n_iter=3)
    flux = onp.asarray(res.flux)
    assert onp.nanmax(onp.abs(flux)) < 100.0  # was 1e7
    assert onp.isnan(flux).sum() > 10
    assert onp.array_equal(onp.isnan(res.flux_error), onp.isnan(flux))
