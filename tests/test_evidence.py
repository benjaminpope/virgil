import dataclasses
import warnings

import equinox as eqx
import jax
import jax.numpy as np
import numpy as onp
import numpyro.distributions as dist
import pytest
import scipy.linalg
import scipy.optimize

from virgil import imaging
from virgil._noise_scale import WhiteProblem, white_problem
from virgil._precision import cast_tree, run_in
from virgil.coverage import VLTI_UTS, vlti_oidata
from virgil.fields import GaussianField
from virgil.fitting import FitResult, fit
from virgil.imaging import (
    Centroid,
    LCurve,
    MaxEntropy,
    error_scale,
    evidence_weights,
    image_priors,
    l_curve,
    laplace_samples,
    log_evidence,
)
from virgil.likelihood import whitened_residuals
from virgil.models import GaussianDisk, Image, PointSource, System
from virgil.spectra import GaussianLine, PowerLaw, Sum

from ._compiles import count_compiles
from .test_noise_scale import (
    FIXTURES,
    LINE,
    _a6_problem,
    _dense_columns_of,
    _extras_data,
    _gains_problem,
    _oracle,
    _synthetic,
)

DATA = vlti_oidata(hour_angles_h=(-2.0, 0.0, 2.0), wavelengths_m=[3.5e-6])
N, H = 16, 1.0
TEMPLATE = onp.asarray(GaussianDisk(4.0).render(N, N * H))


def _gp_scene(latent, sigma, length=2.0):
    field = GaussianField(latent, sigma, length, mean=TEMPLATE)
    return System(star=PointSource(), env=Image(field, H, flux=0.4))


def test_the_evidence_prefers_the_field_amplitude_the_data_came_from():
    latent = jax.random.normal(jax.random.PRNGKey(0), (N, N))
    data = DATA.with_model(_gp_scene(latent, 1.5), key=jax.random.PRNGKey(1))
    evidence = {}
    for sigma in (0.3, 1.5, 6.0):
        start = _gp_scene(onp.zeros((N, N)), sigma)
        result = fit(start, image_priors(start), data)
        evidence[sigma] = log_evidence(result.model, data)
    assert max(evidence, key=evidence.get) == 1.5


def test_the_evidence_needs_a_gaussian_field():
    scene = System(
        star=PointSource(), env=Image.from_model(GaussianDisk(3.0), N, H)
    )
    with pytest.raises(TypeError, match="GaussianField"):
        log_evidence(scene, DATA)


def test_classic_maxent_lies_inside_the_sweep_and_is_bracketed():
    truth = System(
        star=PointSource(), env=GaussianDisk(3.0, dra=2.0, flux=0.4)
    )
    data = DATA.with_model(truth, key=jax.random.PRNGKey(2))
    start = System(
        star=PointSource(),
        env=Image.from_model(GaussianDisk(4.0), N, H, flux=0.4),
    )
    weights = np.logspace(-1, 3, 5)
    curve = l_curve(
        start, image_priors(start), data, MaxEntropy(1.0, path="env"), weights
    )
    weight = curve.classic_maxent(data)
    assert weight is not None and 0.1 < weight < 1000.0
    # A sweep confined to very strong weights does not bracket it.
    strong = l_curve(
        start,
        image_priors(start),
        data,
        MaxEntropy(1.0, path="env"),
        [3e4, 1e5],
    )
    assert strong.classic_maxent(data) is None

    # A fit that did not converge is left out, as if never swept.
    def keep(which, results):
        return dataclasses.replace(
            curve,
            weights=curve.weights[which],
            chi2=curve.chi2[which],
            penalty=curve.penalty[which],
            results=results,
        )

    i = int(onp.sum(onp.asarray(curve.weights) > weight))  # beside the root
    capped = list(curve.results)
    capped[i] = dataclasses.replace(
        capped[i], info=capped[i].info | {"converged": False}
    )
    others = onp.arange(len(capped)) != i
    without = keep(others, [r for r, k in zip(capped, others) if k])
    with pytest.warns(UserWarning, match="left out unconverged"):
        left_out = keep(onp.arange(len(capped)), capped).classic_maxent(data)
    assert left_out == pytest.approx(without.classic_maxent(data), rel=1e-6)
    unconverged = [
        dataclasses.replace(r, info=r.info | {"converged": False})
        for r in curve.results
    ]
    with pytest.raises(ValueError, match="two converged fits"):
        keep(onp.arange(len(capped)), unconverged).classic_maxent(data)


def test_classic_maxent_matches_an_independent_calculation():
    # Recompute the Gull-Skilling gap at each fit from scratch: a forward-
    # mode Jacobian with respect to log-brightness, the full pixel-space
    # curvature diag(1/√b) JᵀJ diag(1/√b), and its eigenvalues; then
    # interpolate the gap's zero crossing in log w.
    from virgil._precision import cast_tree, run_in
    from virgil.likelihood import whitened_residuals

    truth = System(
        star=PointSource(), env=GaussianDisk(3.0, dra=2.0, flux=0.4)
    )
    data = DATA.with_model(truth, key=jax.random.PRNGKey(3))
    start = System(
        star=PointSource(),
        env=Image.from_model(GaussianDisk(4.0), 12, 1.2, flux=0.4),
    )
    curve = l_curve(
        start,
        image_priors(start),
        data,
        MaxEntropy(1.0, path="env"),
        np.logspace(-1, 3, 5),
    )
    gaps = []
    for weight, penalty, result in zip(
        curve.weights, curve.penalty, curve.results
    ):
        with run_in("float64"):
            model, d = cast_tree((result.model, data), "float64")
            eta = model.env.log_brightness
            jac = jax.jacfwd(
                lambda x: whitened_residuals(
                    model.set("env.log_brightness", x), d
                )
            )(eta)
            jac = onp.asarray(jac).reshape(jac.shape[0], -1)
            b = onp.asarray(model.env.brightness).ravel()
        scaled = jac / onp.sqrt(b)
        lam = onp.linalg.eigvalsh(scaled.T @ scaled)
        n_good = onp.sum(lam / (lam + float(weight)))
        gaps.append(2.0 * float(weight) * float(penalty) - n_good)
    gaps = onp.asarray(gaps)
    i = int(onp.nonzero(onp.sign(gaps[:-1]) != onp.sign(gaps[1:]))[0][0])
    t = onp.log(onp.asarray(curve.weights[i : i + 2], dtype=float))
    expected = onp.exp(
        t[0] + gaps[i] / (gaps[i] - gaps[i + 1]) * (t[1] - t[0])
    )
    assert curve.classic_maxent(data) == pytest.approx(expected, rel=1e-4)


def test_error_scale_recovers_overestimated_errors():
    # Data simulated with errors twice the noise actually added: the scale
    # re-estimate is close to 1/2, and rescaling brings it back to 1.
    rich = vlti_oidata(
        hour_angles_h=(-3.0, -1.5, 0.0, 1.5, 3.0),
        wavelengths_m=[3.2e-6, 3.5e-6, 3.8e-6],
    )
    latent = jax.random.normal(jax.random.PRNGKey(4), (N, N))
    noisy = rich.with_model(
        _gp_scene(latent, 1.5), key=jax.random.PRNGKey(5), noise_scale=0.5
    )
    start = _gp_scene(onp.zeros((N, N)), 1.5)
    result = fit(start, image_priors(start), noisy)
    scale = error_scale(result.model, noisy)
    assert 0.4 < scale < 0.6
    rescaled = noisy.with_error_scale(scale)
    again = fit(start, image_priors(start), rescaled)
    assert 0.9 < error_scale(again.model, rescaled) < 1.1


def test_error_scale_rejects_bad_factors_and_pixel_images():
    with pytest.raises(ValueError, match="factor"):
        DATA.with_error_scale(0.0)
    scene = System(
        star=PointSource(), env=Image.from_model(GaussianDisk(3.0), N, H)
    )
    with pytest.raises(TypeError, match="GaussianField"):
        error_scale(scene, DATA)


def _assert_recovers_noise_scale(scale, truth, jac, n_data):
    """``scale`` is the injected noise scale to the chi-squared sampling error.

    For a MAP fitted at the true precision (data drawn from the prior, errors
    quoted at the truth), the whitened chi-squared is ``truth² (N - γ)`` times
    a chi-squared variate of ``N - γ`` degrees of freedom over ``N - γ``
    (MacKay 1992), with γ computed here from the Jacobian's singular values.
    So ``scale²/truth²`` has relative standard deviation ``sqrt(2 / (N - γ))``;
    allow 3 of them.
    """
    lam = onp.linalg.svd(jac, compute_uv=False) ** 2
    beta = 1.0 / truth**2
    gamma = onp.sum(beta * lam / (1.0 + beta * lam))
    spread = onp.sqrt(2.0 / (n_data - gamma))
    assert abs(scale**2 / truth**2 - 1.0) < 3.0 * spread, (
        scale,
        truth,
        spread,
    )


def _assert_mackay_fixed_point(scale, r, jac, n_data):
    # s² = χ² / (N − γ) with γ = Σ βλ / (1 + βλ) at β = 1/s² itself
    # (MacKay 1992, eqs. 4.9-4.10), not at β = 1; r and jac are from an
    # independent jacfwd. Only the data rows: the periodic penalty rows,
    # last, are not data.
    r, jac = r[:n_data], jac[:n_data]
    lam = onp.linalg.svd(jac, compute_uv=False) ** 2
    beta = 1.0 / scale**2
    gamma = onp.sum(beta * lam / (1.0 + beta * lam))
    assert scale**2 == pytest.approx((r @ r) / (n_data - gamma), rel=1e-6)


@pytest.mark.integration
def test_error_scale_recovers_the_injected_noise_scale():
    # Data drawn from the prior with noise 0.5 of the quoted errors. The fit
    # is made at the true precision (errors rescaled by 0.5), so the scale of
    # the rescaled data is 1 to the chi-squared sampling error, and the
    # estimate on the quoted errors solves MacKay's fixed point.
    latent = jax.random.normal(jax.random.PRNGKey(6), (N, N))
    noisy = DATA.with_model(
        _gp_scene(latent, 1.5), key=jax.random.PRNGKey(7), noise_scale=0.5
    )
    start = _gp_scene(onp.zeros((N, N)), 1.5)
    path = "env.log_brightness.latent"
    result = fit(start, image_priors(start), noisy)
    scale = error_scale(result.model, noisy)
    r, jac, _ = _hand_jacobian(result.model, noisy, [path])
    _assert_mackay_fixed_point(scale, r, jac, noisy.n_independent)
    rescaled = noisy.with_error_scale(0.5)
    again = fit(start, image_priors(start), rescaled)
    _, jac, _ = _hand_jacobian(again.model, rescaled, [path])
    _assert_recovers_noise_scale(
        error_scale(again.model, rescaled), 1.0, jac, rescaled.n_independent
    )


def test_evidence_helpers_reject_fitted_noise_and_model_lists():
    latent = onp.zeros((N, N))
    scene = _gp_scene(latent, 1.5)
    noisy_fit = FitResult(scene, {"noise.vis_scale": 1.2}, {})
    for helper in (log_evidence, error_scale):
        with pytest.raises(ValueError, match="noise"):
            helper(noisy_fit, DATA)
        with pytest.raises(TypeError, match="list of models"):
            helper([scene, scene], [DATA, DATA])
        # A FitResult without noise terms is accepted, like its model.
        clean_fit = FitResult(scene, {}, {})
        assert helper(clean_fit, DATA) == pytest.approx(helper(scene, DATA))
    pixels = System(
        star=PointSource(), env=Image.from_model(GaussianDisk(3.0), N, H)
    )
    curve = LCurve(
        weights=np.array([1.0]),
        chi2=np.array([1.0]),
        chi2_red=np.array([[1.0]]),
        penalty=np.array([1.0]),
        results=[FitResult(pixels, {"noise[0].phi_error": 0.1}, {})],
    )
    with pytest.raises(ValueError, match="noise"):
        curve.classic_maxent(DATA)


def test_the_evidence_jacobian_compiles_once():
    # The residual Jacobian is jitted once at module level. Run eagerly, it
    # compiled hundreds of small operations one at a time on its first call
    # (about 340 here); jitted, it is a handful of compilations.
    n = 11  # a grid size no other test uses, so nothing is cached

    def scene(sigma):
        field = GaussianField(onp.zeros((n, n)), sigma, 2.0)
        return System(star=PointSource(), env=Image(field, H, flux=0.4))

    first, second = scene(1.5), scene(3.0)
    with count_compiles() as compiles:
        log_evidence(first, DATA)
    assert len(compiles) < 20
    error_scale(first, DATA)  # its own programs, compiled once
    with count_compiles() as compiles:
        log_evidence(second, DATA)
        error_scale(second, DATA)
    assert not compiles


def test_the_evidence_is_finite_on_high_signal_to_noise_data():
    # Tiny errors make J huge; the same data twice make J J^T rank
    # deficient. A Cholesky factor of I + J J^T then fails to rounding
    # (error ~ eps |J J^T| > 1); the singular values of J give
    # log det(I + J^T J) without forming it, and the duplicate doubles the
    # Gaussian log-likelihood exactly.
    latent = jax.random.normal(jax.random.PRNGKey(0), (N, N))
    precise = DATA.with_model(
        _gp_scene(latent, 1.5), key=jax.random.PRNGKey(1), noise_scale=0.0
    ).with_error_scale(1e-7)
    start = _gp_scene(onp.zeros((N, N)), 1.5)
    model = fit(start, image_priors(start), precise).model
    assert onp.isfinite(log_evidence(model, [precise, precise]))


def test_the_evidence_log_determinant_matches_a_direct_one():
    from virgil.imaging import _residual_jacobian

    latent = jax.random.normal(jax.random.PRNGKey(0), (N, N))
    data = DATA.with_model(_gp_scene(latent, 1.5), key=jax.random.PRNGKey(1))
    start = _gp_scene(onp.zeros((N, N)), 1.5)
    model = fit(start, image_priors(start), data).model
    r, jac = _residual_jacobian(model, data, "env.log_brightness.latent")
    z = onp.asarray(model.get("env.log_brightness.latent"), dtype=float)
    _, logdet = onp.linalg.slogdet(onp.eye(jac.shape[0]) + jac @ jac.T)
    direct = -0.5 * float(r @ r) - 0.5 * onp.sum(z**2) - 0.5 * logdet
    assert log_evidence(model, data) == pytest.approx(direct, rel=1e-10)


@pytest.mark.parametrize("n", [N, 3])
def test_the_batched_jacobian_matches_jax(n):
    # The residual Jacobian is built in batches of VJPs (more latents than
    # residuals) or JVPs (fewer); both must equal jax.jacrev/jacfwd, which
    # push every basis vector through at once and run out of memory on
    # large datasets.
    from virgil.imaging import _residual_jacobian
    from virgil.likelihood import whitened_residuals

    latent = jax.random.normal(jax.random.PRNGKey(3), (n, n))
    template = onp.asarray(GaussianDisk(4.0).render(n, n * H))
    field = GaussianField(latent, 1.5, 2.0, mean=template)
    model = System(star=PointSource(), env=Image(field, H, flux=0.4))
    path = "env.log_brightness.latent"
    r, jac = _residual_jacobian(model, DATA, path)

    from virgil.fitting import cast_tree, run_in

    with run_in("float64"):  # as _residual_jacobian does
        model64, data64 = cast_tree((model, DATA), "float64")

        def residuals(x):
            return whitened_residuals(model64.set(path, x), data64)

        full = jax.jacrev(residuals)(model64.get(path)).reshape(r.size, -1)
    assert (r.size < latent.size) == (n == N)  # both branches are exercised
    onp.testing.assert_allclose(jac, onp.asarray(full), rtol=1e-10, atol=1e-12)


def test_plain_data_have_no_marginal_log_normalizer():
    # The evidence of plain data is unchanged by the marginal normalizer:
    # it is exactly zero without gains, offsets or extra observables.
    from virgil.imaging import _log_norm

    scene = _gp_scene(onp.zeros((N, N)), 1.5)
    assert _log_norm(scene, DATA) == 0.0
    assert _log_norm(scene, [DATA, DATA]) == 0.0


# Several channels, so that gains common to a baseline's channels stand out
# from independent noise.
CHROMATIC = vlti_oidata(
    hour_angles_h=(-2.0, 0.0, 2.0),
    wavelengths_m=onp.linspace(3.2e-6, 3.8e-6, 5),
    sigma_v2=0.01,
)
NG = 8


def _small_scene(latent, sigma=1.5):
    template = onp.asarray(GaussianDisk(4.0).render(NG, NG * H))
    field = GaussianField(latent, sigma, 2.0, mean=template)
    return System(star=PointSource(), env=Image(field, H, flux=0.4))


def test_the_evidence_with_gains_matches_model_loglike():
    from virgil._precision import cast_tree, run_in
    from virgil.imaging import _residual_jacobian
    from virgil.likelihood import model_loglike, whitened_residuals

    latent = jax.random.normal(jax.random.PRNGKey(5), (NG, NG))
    plain = CHROMATIC.with_model(
        _small_scene(latent), key=jax.random.PRNGKey(6)
    )
    gains = plain.with_gains(telescope=0.03, baseline=0.05)
    start = _small_scene(onp.zeros((NG, NG)))
    model = fit(start, image_priors(start), gains).model
    path = "env.log_brightness.latent"
    _, jac = _residual_jacobian(model, gains, path)
    z = onp.asarray(model.get(path), dtype=float)
    singular = onp.linalg.svd(jac, compute_uv=False)
    occam = -0.5 * onp.sum(z**2) - 0.5 * onp.sum(onp.log1p(singular**2))
    likelihood_term = log_evidence(model, gains) - occam
    with run_in("float64"):
        m, g, p = cast_tree((model, gains, plain), "float64")
        exact = float(model_loglike(m, g))
        # The documented constant: the normalization of the same data
        # without gains, which depends only on the quoted errors.
        r = whitened_residuals(m, p)
        constant = float(model_loglike(m, p) + 0.5 * np.sum(r**2))
    assert likelihood_term == pytest.approx(exact - constant, abs=1e-6)
    # The gains' normalizer is not negligible here: without it the two
    # would differ.
    r = onp.asarray(_residual_jacobian(model, gains, path)[0])
    assert abs(-0.5 * float(r @ r) - (exact - constant)) > 1.0


@pytest.mark.integration
def test_the_evidence_prefers_the_simulated_gain_width():
    latent = jax.random.normal(jax.random.PRNGKey(7), (NG, NG))
    truth = _small_scene(latent)
    width = 0.05
    data = CHROMATIC.with_gains(baseline=width).with_model(
        truth, key=jax.random.PRNGKey(8)
    )
    from virgil.imaging import _log_norm

    start = _small_scene(onp.zeros((NG, NG)))
    evidence, normalizer = {}, {}
    for trial in (0.005, width, 0.5):
        trial_data = data.with_gains(baseline=trial)
        result = fit(start, image_priors(start), trial_data)
        evidence[trial] = log_evidence(result.model, trial_data)
        normalizer[trial] = _log_norm(result.model, trial_data)
    assert max(evidence, key=evidence.get) == width
    # Without the gains' normalizer, wider gains would always win.
    bare = {t: evidence[t] + normalizer[t] for t in evidence}
    assert max(bare, key=bare.get) == 0.5


@pytest.mark.integration
def test_laplace_samples_have_the_gauss_newton_covariance():
    from virgil.imaging import _residual_jacobian

    n = 4
    latent = jax.random.normal(jax.random.PRNGKey(9), (n, n))
    template = onp.asarray(GaussianDisk(4.0).render(n, n * H))
    field = GaussianField(latent, 1.5, 2.0, mean=template)
    truth = System(star=PointSource(), env=Image(field, H, flux=0.4))
    data = DATA.with_model(truth, key=jax.random.PRNGKey(10))
    start = System(
        star=PointSource(),
        env=Image(
            GaussianField(onp.zeros((n, n)), 1.5, 2.0, mean=template),
            H,
            flux=0.4,
        ),
    )
    result = fit(start, image_priors(start), data)
    path = "env.log_brightness.latent"
    _, jac = _residual_jacobian(result.model, data, path)
    expected = onp.linalg.inv(onp.eye(n * n) + jac.T @ jac)
    draws = 20_000
    out = laplace_samples(result, data, draws, jax.random.PRNGKey(11))
    latents = out["latents"]
    assert latents.shape == (draws, n, n)
    flat = latents.reshape(draws, -1)
    z_map = onp.asarray(result.model.get(path), dtype=float).ravel()
    # Monte Carlo error: sd/√n on the mean, about √(2/n) on a variance.
    sd = onp.sqrt(onp.diag(expected))
    assert onp.all(onp.abs(flat.mean(0) - z_map) < 5 * sd / onp.sqrt(draws))
    cov = onp.cov(flat, rowvar=False)
    onp.testing.assert_allclose(cov, expected, atol=5 * onp.sqrt(2 / draws))
    # The data constrain some directions well below the prior's unit width.
    assert onp.linalg.eigvalsh(expected).min() < 0.5
    images = laplace_samples(
        result, data, 3, jax.random.PRNGKey(12), npix=8, fov_mas=8.0
    )["images"]
    assert images.shape == (3, 8, 8)
    onp.testing.assert_allclose(images.sum(axis=(1, 2)), 1.0, rtol=1e-5)
    assert not onp.allclose(images[0], images[1])
    with pytest.raises(ValueError, match="both npix and fov_mas"):
        laplace_samples(result, data, 3, jax.random.PRNGKey(12), npix=8)


def _laplace_chi2(truth_sigma, sigma, n_draws=400):
    """Draws, MAP and the explicit tr(J (I + JᵀJ)⁻¹ Jᵀ) of a fit at ``sigma`` to
    data made at ``truth_sigma``."""
    from virgil.imaging import _residual_jacobian

    latent = jax.random.normal(jax.random.PRNGKey(0), (N, N))
    data = DATA.with_model(
        _gp_scene(latent, truth_sigma), key=jax.random.PRNGKey(1)
    )
    start = _gp_scene(onp.zeros((N, N)), sigma)
    result = fit(start, image_priors(start), data)
    out = laplace_samples(result, data, n_draws, jax.random.PRNGKey(3))
    _, jac = _residual_jacobian(
        result.model, data, "env.log_brightness.latent"
    )
    gamma = onp.trace(
        jac @ onp.linalg.solve(onp.eye(N * N) + jac.T @ jac, jac.T)
    )
    return result, data, out, gamma


def test_laplace_draw_chi2_matches_the_gaussian_where_the_model_is_linear():
    result, data, out, gamma = _laplace_chi2(0.05, 0.05)
    path = "env.log_brightness.latent"
    for k in (0, 7):
        model = result.model.set(path, out["latents"][k])
        direct = float(np.sum(whitened_residuals(model, data) ** 2))
        assert out["chi2"][k] == pytest.approx(direct, rel=1e-3)
    map_chi2 = float(np.sum(whitened_residuals(result.model, data) ** 2))
    assert out["chi2_map"] == pytest.approx(map_chi2, rel=1e-3)
    # The mean excess is γ: within five standard errors of the draws' mean.
    chi2 = out["chi2"]
    onp.testing.assert_allclose(
        chi2.mean(),
        out["chi2_map"] + gamma,
        atol=5 * chi2.std() / onp.sqrt(chi2.size),
    )


def test_laplace_samples_warn_only_when_the_draws_misfit():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _laplace_chi2(0.05, 0.05)
    with pytest.warns(UserWarning, match="not reliable"):
        _, _, out, gamma = _laplace_chi2(1.5, 4.0)
    assert onp.median(out["chi2"]) > out["chi2_map"] + gamma


def test_the_misfit_guard_is_not_silenced_by_one_outlying_draw():
    from virgil.imaging import _warn_misfit

    chi2 = onp.append(108.0 + onp.arange(9.0), 1e12)
    with pytest.warns(UserWarning, match="not reliable"):
        _warn_misfit(chi2, onp.full(10, 8.0), 10.0, 20)


def test_the_misfit_guard_warns_on_a_non_finite_draw():
    from virgil.imaging import _warn_misfit

    chi2 = onp.array([10.0, 11.0, onp.nan, 9.0, 10.5])
    with pytest.warns(UserWarning, match="not reliable"):
        _warn_misfit(chi2, onp.full(5, 8.0), 10.0, 20)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _warn_misfit(chi2[[0, 1, 3, 4]], onp.full(4, 8.0), 10.0, 20)


def _hat_gammas(jac, rows, beta):
    """γ_b from the explicit hat matrix, B½ J (I + Jᵀ B J)⁻¹ Jᵀ B½."""
    per_row = onp.zeros(jac.shape[0])
    for kind, b in beta.items():
        per_row[rows[kind]] = b
    a = onp.eye(jac.shape[1]) + jac.T @ (per_row[:, None] * jac)
    hat = per_row * onp.einsum("ij,jk,ik->i", jac, onp.linalg.inv(a), jac)
    return {kind: hat[rows[kind]].sum() for kind in beta}


def _score(s, x, jac, rows, counts, u=None, f=None, prior=None):
    """``(r2_g/s_g² + γ_g) / N_g − 1`` from dense matrices: zero at the
    scales. ``u`` are the nuisance columns (unit prior), ``f`` the flat ones,
    ``prior`` the Jacobian of the regularizers of the latents."""
    n, n_z = jac.shape
    u = onp.zeros((n, 0)) if u is None else u
    f = onp.zeros((n, 0)) if f is None else f
    b = onp.empty(n)
    for k in rows:
        b[rows[k]] = 1.0 / s[k] ** 2
    nuis = onp.concatenate([u, f], axis=1)
    prec = onp.diag([1.0] * u.shape[1] + [0.0] * f.shape[1])
    coef = onp.linalg.solve(
        prec + nuis.T @ (b[:, None] * nuis), nuis.T @ (b * x)
    )
    resid = x - nuis @ coef
    cols = onp.concatenate([jac, nuis], axis=1)
    pi = scipy.linalg.block_diag(onp.eye(n_z), prec)
    if prior is not None:
        pi[:n_z, :n_z] += prior.T @ prior
    a = pi + cols.T @ (b[:, None] * cols)
    hat = b * onp.sum(cols * onp.linalg.solve(a, cols.T).T, axis=1)
    return onp.array(
        [
            (b[rows[k]] @ resid[rows[k]] ** 2 + hat[rows[k]].sum()) / counts[k]
            - 1.0
            for k in rows
        ]
    )


@pytest.mark.parametrize("n_wavels", [1, 3])
def test_error_scales_solve_the_coupled_fixed_point(n_wavels):
    # One scale, and one per observable, against the hat matrix of an
    # independent jacfwd: fewer data than latents (the QR-reduced form, one
    # wavelength) and more (three). Three telescopes have no penalty rows.
    three = vlti_oidata(
        stations=VLTI_UTS[:3],
        hour_angles_h=(-3.0, -1.5, 0.0, 1.5, 3.0),
        wavelengths_m=[3.2e-6, 3.5e-6, 3.8e-6][:n_wavels],
    )
    model = _two_image_scene(*_two_image_latents())
    paths = [f"{k}.log_brightness.latent" for k in ("compact", "extended")]
    data = three.with_model(model, key=jax.random.PRNGKey(5), noise_scale=0.6)
    x, jac, _ = _hand_jacobian(model, data, paths)
    assert (jac.shape[0] < jac.shape[1]) == (n_wavels == 1)
    one = error_scale(model, data, path=None)
    score = _score({"all": one}, x, jac, {"all": slice(None)}, {"all": x.size})
    onp.testing.assert_allclose(score, 0.0, atol=1e-8)
    n_vis = data.vis.size
    rows = {"vis": slice(0, n_vis), "phi": slice(n_vis, None)}
    counts = {"vis": n_vis, "phi": x.size - n_vis}
    by = error_scale(model, data, path=None, by_observable=True)
    assert set(by) == {"vis", "phi"}
    onp.testing.assert_allclose(
        _score(by, x, jac, rows, counts), 0.0, atol=1e-8
    )


def _white(model, data, paths):
    """The white residual, its Jacobian, the dense nuisance columns and the
    data rows of each observable, without error_scale's own Jacobian."""
    with run_in("float64"):
        model, data = cast_tree((model, data), "float64")
        x0 = [np.asarray(model.get(p)) for p in paths]
        edges = onp.cumsum([0] + [v.size for v in x0])
        leaf = np.concatenate([v.ravel() for v in x0])

        def residuals(x):
            changed = model
            for p, v, a, b in zip(paths, x0, edges, edges[1:]):
                changed = changed.set(p, x[a:b].reshape(v.shape))
            return white_problem(changed, data).x

        wp = white_problem(model, data)
        jac = onp.asarray(jax.jacfwd(residuals)(leaf))
    u = [onp.zeros((wp.x.shape[0], 0))]
    for name, part in wp.nuisance.items():
        dense = _dense_columns_of(part, part.x.shape[0])
        cols = onp.zeros((wp.x.shape[0], dense.shape[1]))
        cols[wp.rows[name]] = dense
        u.append(cols)
    rows = dict(zip(wp.groups.labels, wp.groups.rows))
    counts = dict(zip(wp.groups.labels, wp.groups.n))
    return onp.asarray(wp.x), jac, onp.concatenate(u, axis=1), rows, counts


def test_block_error_scales_recover_different_miscalibrations():
    # V² quoted 3 times too small and closure phases 2 times too large:
    # the block scales recover 3 and 1/2, and one scale lies between.
    rich = vlti_oidata(
        hour_angles_h=(-3.0, -1.5, 0.0, 1.5, 3.0),
        wavelengths_m=[3.2e-6, 3.5e-6, 3.8e-6],
    )
    latent = jax.random.normal(jax.random.PRNGKey(4), (N, N))
    truth = _gp_scene(latent, 1.5)
    noisy = rich.with_model(truth, key=jax.random.PRNGKey(5))
    quoted = noisy.with_error_scale({"vis": 1.0 / 3.0, "phi": 2.0})
    start = _gp_scene(onp.zeros((N, N)), 1.5)
    model = fit(start, image_priors(start), quoted).model
    scales = error_scale(model, quoted, by_observable=True)
    assert set(scales) == {"vis", "phi"}
    # Compare with the scatter this noise draw actually has about the
    # truth: 90 V² scatter by ~8%, and the draw (which depends on the
    # dtype under JAX_ENABLE_X64) can sit 20% below 1.
    m_vis = onp.asarray(noisy.model(truth))[: noisy.vis.size]
    realized = onp.sqrt(
        onp.mean(((onp.asarray(noisy.vis) - m_vis) / noisy.d_vis) ** 2)
    )
    assert scales["vis"] == pytest.approx(3.0 * realized, rel=0.12)
    # 45 independent closure phases: s_phi scatters by ~13%.
    assert 0.35 < scales["phi"] < 0.7
    single = error_scale(model, quoted)
    assert scales["phi"] < single < scales["vis"]


def test_with_error_scale_takes_a_scale_per_observable():
    scaled = DATA.with_error_scale({"phi": 2.0})
    onp.testing.assert_allclose(scaled.d_vis, DATA.d_vis)
    onp.testing.assert_allclose(scaled.d_phi, 2.0 * DATA.d_phi)
    both = DATA.with_error_scale({"vis": 3.0, "phi": 3.0})
    onp.testing.assert_allclose(both.d_vis, DATA.with_error_scale(3.0).d_vis)
    onp.testing.assert_allclose(both.d_phi, DATA.with_error_scale(3.0).d_phi)
    # A kind these data lack (no OI_FLUX) is ignored; a non-kind is not.
    DATA.with_error_scale({"flux": 2.0})
    with pytest.raises(ValueError, match="Unknown observables"):
        DATA.with_error_scale({"v2": 2.0})
    with pytest.raises(ValueError, match="factor"):
        DATA.with_error_scale({"vis": -1.0})


@pytest.mark.parametrize(
    "widths", ["with_gains", "with_closure_offsets", "both"]
)
def test_error_scales_weight_the_nuisances_at_their_stated_widths(widths):
    # Gains and closure offsets add covariance that no scale multiplies: they
    # are refitted at each trial scale, and count towards γ.
    model = _gp_scene(jax.random.normal(jax.random.PRNGKey(4), (N, N)), 1.5)
    # Three wavelengths: the offsets are achromatic, so at one they would
    # absorb every closure phase and leave their noise without a scale.
    rich = vlti_oidata(
        hour_angles_h=(-3.0, 0.0, 3.0),
        wavelengths_m=[3.2e-6, 3.5e-6, 3.8e-6],
    )
    data = rich.with_model(model, key=jax.random.PRNGKey(5), noise_scale=1.5)
    if widths != "with_closure_offsets":
        data = data.with_gains(telescope=0.05)
    if widths != "with_gains":
        data = data.with_closure_offsets(triangle=0.05)
    x, jac, u, rows, counts = _white(
        model, data, ["env.log_brightness.latent"]
    )
    assert u.shape[1]
    by = error_scale(model, data, by_observable=True)
    onp.testing.assert_allclose(
        _score(by, x, jac, rows, counts, u), 0.0, atol=1e-8
    )
    one = error_scale(model, data)
    everything = {"all": onp.arange(x.size)}
    onp.testing.assert_allclose(
        _score({"all": one}, x, jac, everything, {"all": x.size}, u),
        0.0,
        atol=1e-8,
    )
    # Errors multiplied by c give s / c (nuisance widths fixed), and so the
    # rescaled data give 1.
    doubled = error_scale(model, data.with_error_scale(2.0))
    assert doubled == pytest.approx(one / 2.0, rel=1e-10)
    again = error_scale(model, data.with_error_scale(by), by_observable=True)
    # (To the rounding of the rescaled float32 errors.)
    assert again == pytest.approx({"vis": 1.0, "phi": 1.0}, rel=1e-6)
    s, report = error_scale(model, data, full=True)
    assert s == one == report["groups"]["all"]["s"]
    assert list(report)[:2] == ["chi2_total", "n_total"]
    assert report["converged"] and report["n_total"] == data.n_independent
    _, report = error_scale(model, data, by_observable=True, full=True)
    # The periodic penalty rows of four telescopes are not data.
    assert report["groups"]["phi"]["n"] == data.cp_noise.size


def test_error_scales_that_did_not_converge_are_not_returned(monkeypatch):
    from virgil import imaging

    real = imaging.group_scales

    def stuck(*args, **kwargs):
        return real(*args, **kwargs) | {"converged": False}

    monkeypatch.setattr(imaging, "group_scales", stuck)
    model = _gp_scene(onp.zeros((N, N)), 1.5)
    data = DATA.with_model(model, key=jax.random.PRNGKey(5), noise_scale=1.5)
    with pytest.warns(UserWarning, match="did not converge"):
        s, report = error_scale(model, data, full=True)
    assert s == 1.0 and not report["converged"]
    with pytest.warns(UserWarning, match="did not converge"):
        by = error_scale(model, data, by_observable=True)
    assert by == {"vis": 1.0, "phi": 1.0}


def test_error_scale_ignores_parameters_the_data_cannot_see():
    # Shifting the only source changes no V² or closure phase, so the rounding
    # noise in those two columns is not two more fitted parameters.
    latent = jax.random.normal(jax.random.PRNGKey(4), (N, N))
    field = GaussianField(latent, 1.5, 2.0, mean=TEMPLATE)
    model = System(env=Image(field, H, flux=1.0))
    data = DATA.with_model(model, key=jax.random.PRNGKey(5), noise_scale=1.5)
    plain = error_scale(model, data)
    shifted = error_scale(model, data, priors=["env.dra", "env.ddec"])
    assert shifted == pytest.approx(plain, rel=1e-8)


def test_refitting_at_each_scale_reaches_the_dense_maximum(monkeypatch):
    # A linear model d = A z + F θ + noise in two groups, so the MAP is exact.
    # The caller's loop (refit at the returned scales, ask again) reaches the
    # maximum of the dense restricted likelihood of S² + A P⁻¹ Aᵀ, where P is
    # the latents' prior precision with a probabilistic regularizer's.
    from virgil import imaging
    from virgil._noise_scale import NoiseGroups, WhiteProblem

    rng = onp.random.default_rng(3)
    n, n_z = 50, 64
    gidx = onp.repeat([0, 1], [30, 20])
    a = rng.standard_normal((n, n_z)) * onp.geomspace(1.0, 0.05, n_z)
    f = rng.standard_normal((n, 3))
    j_reg = 0.5 * rng.standard_normal((2, n_z))
    precision = onp.eye(n_z) + j_reg.T @ j_reg
    noise = onp.array([0.7, 2.0])[gidx] * rng.standard_normal(n)
    d = a @ rng.standard_normal(n_z) + f @ [1.0, -2.0, 0.5] + noise
    total = onp.ones(2)  # the factors applied to the errors so far
    groups = NoiseGroups(
        ("a", "b"),
        (onp.arange(30), onp.arange(30, n)),
        (30, 20),
    )

    def white(model, datasets, by_observable):
        cols = onp.concatenate([a, f], axis=1) / total[gidx][:, None]
        pi = scipy.linalg.block_diag(precision, onp.zeros((3, 3)))
        y = d / total[gidx]
        best = onp.linalg.solve(pi + cols.T @ cols, cols.T @ y)
        return WhiteProblem(np.asarray(cols @ best - y), {}, {}, groups)

    def jacobian(model, datasets, paths, regularizers):
        cols = onp.concatenate([a, f], axis=1) / total[gidx][:, None]
        rows = onp.concatenate([j_reg, onp.zeros((2, 3))], axis=1)
        return np.asarray(onp.concatenate([cols, rows]))

    monkeypatch.setattr(imaging, "_pooled_white_problem", white)
    monkeypatch.setattr(imaging, "_jitted_white_jacobian", jacobian)
    field = GaussianField(onp.zeros((8, 8)), 1.5, 2.0)
    model = System(star=PointSource(), env=Image(field, H, flux=0.4))
    for _ in range(100):
        step = error_scale(
            model,
            DATA,
            by_observable=True,
            priors=["env.flux", "env.dra", "env.ddec"],
            regularizers=[Centroid(1.0, path="env")],
        )
        step = onp.array([step["a"], step["b"]])
        total = total * step
        if onp.max(onp.abs(step - 1.0)) < 1e-11:
            break

    with jax.enable_x64(True):
        q = np.asarray(scipy.linalg.null_space(f.T))
        signal = np.asarray(a @ onp.linalg.solve(precision, a.T))

        def nll(t):
            c = q.T @ (np.diag(np.exp(2 * t)[gidx]) + signal) @ q
            y = q.T @ np.asarray(d)
            return 0.5 * (np.linalg.slogdet(c)[1] + y @ np.linalg.solve(c, y))

        best = scipy.optimize.root(
            jax.grad(nll),
            onp.log(total) + 0.1,
            jac=jax.hessian(nll),
            tol=1e-13,
        )
    onp.testing.assert_allclose(total, onp.exp(best.x), rtol=1e-8)


def test_error_scales_with_nuisances_priors_and_free_parameters():
    # More latents than rows, with gains, a Centroid on the image and free
    # fluxes, which are fitted out of the data with no prior.
    model = _gp_scene(jax.random.normal(jax.random.PRNGKey(4), (N, N)), 1.5)
    data = DATA.with_model(model, key=jax.random.PRNGKey(5), noise_scale=1.5)
    data = data.with_gains(telescope=0.05)
    path = "env.log_brightness.latent"
    centroid = Centroid(1.0, path="env")
    x, jac, u, rows, counts = _white(model, data, [path])
    _, f, _, _, _ = _white(model, data, ["env.flux"])
    with jax.enable_x64(True):
        latent = np.asarray(model.get(path), float)
        prior = onp.asarray(
            jax.jacfwd(lambda z: centroid.residuals(model.set(path, z)))(
                latent
            )
        ).reshape(-1, latent.size)
    assert x.size < jac.shape[1]
    by = error_scale(
        model,
        data,
        by_observable=True,
        priors=["env.flux"],
        regularizers=[centroid],
    )
    onp.testing.assert_allclose(
        _score(by, x, jac, rows, counts, u, f, prior), 0.0, atol=1e-8
    )
    # The prior and the free flux each matter.
    loose = _score(by, x, jac, rows, counts, u)
    assert onp.abs(loose).max() > 1e-4


def _linear_error_scale(
    monkeypatch, x, groups, dense=None, flat=None, reg=None, gains=None, **kw
):
    """``error_scale`` on a linear problem given as matrices: the white
    residual ``x``, the latents' columns, the flat ones and the regularizers'."""
    from virgil import imaging

    n = x.shape[0]
    dense = onp.zeros((n, 1)) if dense is None else dense
    flat = onp.zeros((n, 0)) if flat is None else flat
    reg = onp.zeros((0, dense.shape[1])) if reg is None else reg
    nuisance = {} if gains is None else {"gains": gains}
    jac = onp.block(
        [[dense, flat], [reg, onp.zeros((reg.shape[0], flat.shape[1]))]]
    )
    monkeypatch.setattr(
        imaging,
        "_pooled_white_problem",
        lambda *a: WhiteProblem(
            np.asarray(x),
            nuisance,
            {name: onp.arange(n) for name in nuisance},
            groups,
        ),
    )
    monkeypatch.setattr(
        imaging, "_jitted_white_jacobian", lambda *a: np.asarray(jac)
    )
    field = GaussianField(onp.zeros((1, dense.shape[1])), 1.5, 2.0)
    model = System(star=PointSource(), env=Image(field, H, flux=0.4))
    return error_scale(model, DATA, by_observable=True, **kw)


def test_error_scale_of_linear_models_matches_the_dense_oracles(monkeypatch):
    # Design A1, A3, A6, A15 and A18.
    with jax.enable_x64(True):
        rng, _, groups, _ = _synthetic([50], 1)
        f = rng.standard_normal((50, 4))
        eps = 0.8 * rng.standard_normal(50)
        x = eps - f @ onp.linalg.solve(f.T @ f, f.T @ eps)  # the LS fit
        by, report = _linear_error_scale(
            monkeypatch, x, groups, flat=f, full=True
        )
        assert by["g0"] ** 2 == pytest.approx(x @ x / 46, rel=1e-10)
        g = report["groups"]["g0"]
        assert g["s_se"] == pytest.approx(g["s"] / onp.sqrt(92), rel=1e-10)
        plain = _linear_error_scale(monkeypatch, x, groups)
        assert plain["g0"] ** 2 == pytest.approx(x @ x / 50, rel=1e-10)
        # Gains and no latents: exact ML, one-way ANOVA and plain χ²/N.
        for width in (1e-6, 0.7, 1e6):
            x, gidx, groups, gains, rows = _gains_problem(width)
            s = _linear_error_scale(monkeypatch, x, groups, gains=gains)["g0"]
            if width == 0.7:
                u = _dense_columns_of(gains, x.size)
                assert s == pytest.approx(_oracle(x, u, gidx)[0], rel=1e-10)
            elif width > 1:
                within = sum(((x[r] - x[r].mean()) ** 2).sum() for r in rows)
                assert s**2 == pytest.approx(within / (x.size - 6), rel=1e-6)
            else:
                assert s**2 == pytest.approx(x @ x / x.size, rel=1e-6)
        # Flat columns shared by two groups: REML in one call.
        x, f, gidx, groups = _a6_problem()
        by = _linear_error_scale(monkeypatch, x, groups, flat=f)
        reml = _oracle(
            x, onp.zeros((70, 0)), gidx, scipy.linalg.null_space(f.T)
        )
        onp.testing.assert_allclose([by["g0"], by["g1"]], reml, rtol=1e-8)
        twice = onp.hstack([f, f[:, :1]])
        again = _linear_error_scale(monkeypatch, x, groups, flat=twice)
        assert again == pytest.approx(by, rel=1e-10)
        with pytest.raises(ValueError, match="g1"):
            _linear_error_scale(
                monkeypatch, onp.where(gidx == 1, 0.0, x), groups
            )


@pytest.mark.parametrize("regularized", [False, True])
@pytest.mark.parametrize("n_z", [3, 60])
def test_error_scale_of_latents_is_the_mackay_fixed_point(
    monkeypatch, n_z, regularized
):
    # Design A2 and A17: brentq on the generalized eigenvalues, with fewer
    # latents than data and more (the QR-reduced form).
    with jax.enable_x64(True):
        rng, _, groups, x0 = _synthetic([40], 4)
        a = rng.standard_normal((40, n_z)) / onp.sqrt(n_z)
        reg = rng.standard_normal((5, n_z)) if regularized else None
        pi = onp.eye(n_z) + (0 if reg is None else reg.T @ reg)
        x = x0 - a @ onp.linalg.solve(pi + a.T @ a, a.T @ x0)  # at the MAP
        lam = scipy.linalg.eigh(a.T @ a, pi, eigvals_only=True)

        def score(lnb):
            b = onp.exp(lnb)
            return b * (x @ x) + (b * lam / (1 + b * lam)).sum() - 40

        root = scipy.optimize.brentq(score, -10, 10, xtol=1e-15, rtol=1e-15)
        s = _linear_error_scale(monkeypatch, x, groups, dense=a, reg=reg)
        assert s["g0"] == pytest.approx(onp.exp(-0.5 * root), rel=1e-10)


def test_error_scale_warns_of_a_large_scale_with_the_raw_chi2(monkeypatch):
    # Design A16.
    _, _, groups, x = _synthetic([60], 6, scale=2.5)
    with pytest.warns(UserWarning, match="raw chi2/N = "):
        _linear_error_scale(monkeypatch, x, groups)
    _, _, groups, x = _synthetic([60], 6, scale=1.9)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        _linear_error_scale(monkeypatch, x, groups)


def _modes_data():
    data = _extras_data()
    n = int(onp.size(data.u))
    modes = onp.random.default_rng(0).standard_normal((2, n)) * 0.05
    return data.with_continuum(lines=[LINE], order=1, modes=modes)


@pytest.mark.parametrize(
    "make",
    [
        FIXTURES["gains"],
        FIXTURES["extras+gains"],
        FIXTURES["diffphase prior"],
        _modes_data,
    ],
    ids=["gains", "extras+gains", "diffphase prior", "diffphase modes"],
)
def test_error_scale_on_nuisance_blocks_solves_the_dense_score(make):
    # Design A5, A13 and A14: gains coupling kinds, flux spectra and
    # differential phases with a prior width or modes.
    model = _gp_scene(jax.random.normal(jax.random.PRNGKey(4), (N, N)), 1.5)
    data = make().with_model(model, key=jax.random.PRNGKey(5))
    x, jac, u, rows, counts = _white(
        model, data, ["env.log_brightness.latent"]
    )
    assert u.shape[1]
    by = error_scale(model, data, by_observable=True)
    onp.testing.assert_allclose(
        _score(by, x, jac, rows, counts, u), 0.0, atol=1e-8
    )


def test_error_scale_of_a_very_wide_differential_phase_prior_is_the_flat_one():
    # Design A14, the limit. It needs every channel in the continuum: with a
    # line window the flat form counts the line rows only, and a finite prior
    # counts the continuum rows too.
    model = _gp_scene(jax.random.normal(jax.random.PRNGKey(4), (N, N)), 1.5)
    base = _extras_data().with_model(model, key=jax.random.PRNGKey(5))
    flat = base.with_continuum(lines=None, order=1)
    wide = base.with_continuum(lines=None, order=1, prior_width=(1e6, 1e6))
    expected = error_scale(model, flat, by_observable=True)
    got = error_scale(model, wide, by_observable=True)
    assert got == pytest.approx(expected, rel=1e-6)
    # Collinear columns this wide must not swamp the noise in the Gram sums.
    first, second = (
        error_scale(
            model,
            base.with_continuum(lines=[LINE], order=1, prior_width=(w, w)),
            by_observable=True,
        )
        for w in (1e6, 1e8)
    )
    assert first == pytest.approx(second, rel=1e-6)


def test_error_scale_ignores_the_penalty_rows():
    # Design A7: neither the periodic penalty rows nor their width enter.
    model = _gp_scene(jax.random.normal(jax.random.PRNGKey(4), (N, N)), 1.5)
    other = _gp_scene(jax.random.normal(jax.random.PRNGKey(8), (N, N)), 1.5)
    rich = vlti_oidata(
        hour_angles_h=(-3.0, 0.0, 3.0),
        wavelengths_m=[3.2e-6, 3.5e-6, 3.8e-6],
    )
    scales = []
    for penalty in (True, False):
        data = rich.with_closure_offsets(triangle=0.05, scale_penalty=penalty)
        data = data.with_model(model, key=jax.random.PRNGKey(5))
        by, report = error_scale(other, data, by_observable=True, full=True)
        assert report["converged"]
        assert report["groups"]["phi"]["n"] == data.cp_noise.size
        scales.append(by)
    assert scales[0] == pytest.approx(scales[1], rel=1e-12)


def test_error_scale_keeps_free_parameters_beside_one_in_small_units():
    # ``line_wavel`` is in metres, so its column is 1e8 times the others'.
    def scene(amplitude, line_wavel, flux):
        brg = GaussianLine(
            amplitude=amplitude, line_wavel=line_wavel, fwhm=3e-9
        )
        star = Sum(cont=PowerLaw(1.0, 0.0, wavel0=2.166e-6), brg=brg)
        latent = jax.random.normal(jax.random.PRNGKey(4), (8, 8))
        env = Image(GaussianField(latent, 1.0, 2.0), 0.6, flux=flux)
        return System(star=PointSource(flux=star), env=env)

    data = vlti_oidata(
        hour_angles_h=(0.0,),
        wavelengths_m=list(onp.linspace(2.160e-6, 2.172e-6, 5)),
    ).with_model(
        scene(0.5, 2.166e-6, 0.4),
        key=jax.random.PRNGKey(5),
        noise_scale=1.5,
    )
    line = "star.flux.brg."
    free = ["env.flux", "env.dra", "env.ddec"]
    free += [line + "amplitude", line + "line_wavel"]
    # A fit of the free parameters to these data.
    model = scene(0.589398, 2.1671173e-6, 0.434475)
    model = model.set(["env.dra", "env.ddec"], [-0.086405, 0.011409])
    s, report = error_scale(model, data, priors=free, full=True)
    # By hand: project the normalized free columns out, then solve MacKay's
    # s² = χ²/(N − k − γ) with γ = Σ λ/(λ + s²).
    r, jac, _ = _hand_jacobian(
        model, data, ["env.log_brightness.latent", *free]
    )
    n = data.n_independent
    columns = jac[:n, -5:] / onp.linalg.norm(jac[:n, -5:], axis=0)
    assert onp.linalg.matrix_rank(columns) == 5
    q = onp.linalg.qr(columns, mode="complete")[0][:, 5:]
    y, a = q.T @ r[:n], q.T @ jac[:n, :-5]
    lam = onp.linalg.svd(a, compute_uv=False) ** 2
    s2 = scipy.optimize.brentq(
        lambda t: y @ y / t + onp.sum(lam / (lam + t)) - (n - 5), 1e-3, 1e3
    )
    assert report["n_flat"] == 5
    assert s == pytest.approx(onp.sqrt(s2), rel=1e-6)


def test_error_scale_warns_of_closure_phases_flipped_by_180_degrees():
    # The independent combinations see sin Δ, and sin(Δ + π) = −sin Δ: the
    # scales cannot show a flip, so a warning has to.
    latent = 0.3 * jax.random.normal(jax.random.PRNGKey(0), (8, 8))
    env = Image(GaussianField(latent, 1.0, 2.0), 0.6, flux=0.3)
    model = System(star=PointSource(), env=env)
    data = vlti_oidata(
        hour_angles_h=(-2.0, 0.0, 2.0),
        wavelengths_m=[3.2e-6, 3.5e-6, 3.8e-6],
    ).with_model(model, key=jax.random.PRNGKey(1))
    assert data.cp_noise is not None  # four telescopes: penalty rows
    flipped = eqx.tree_at(lambda d: d.phi, data, data.phi + np.pi)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        good = error_scale(model, data, by_observable=True)
    assert not any("180 degrees" in str(w.message) for w in caught)
    with pytest.warns(UserWarning, match="180 degrees"):
        bad = error_scale(model, flipped, by_observable=True)
    assert bad["phi"] == pytest.approx(good["phi"], rel=1e-5)
    with pytest.warns(UserWarning, match="180 degrees"):
        error_scale(model, [data, flipped])


def _visphi_scale_by_hand(block, width):
    """The differential-phase noise scale of a point source (model phase 0)
    on one frame: flat prior (``width=None``) or its wide-width limit."""
    rows = onp.unique(block.row)
    wavel = onp.unique(block.wavel)
    phase, sigma = onp.zeros((2, rows.size, wavel.size))
    incidence = onp.zeros((rows.size, 5))
    for i, row in enumerate(rows):
        at = onp.flatnonzero(block.row == row)
        at = at[onp.argsort(block.wavel[at])]
        phase[i], sigma[i] = block.values[at], block.errors[at]
        a, b = block.stations[at[0]]
        incidence[i, a], incidence[i, b] = 1.0, -1.0
    u, sv, _ = onp.linalg.svd(incidence, full_matrices=False)
    q = u[:, sv > 1e-10].T  # telescope differences: no closure phase
    basis = onp.stack([onp.ones(wavel.size), wavel.mean() / wavel], axis=1)
    line = (wavel >= LINE[0]) & (wavel <= LINE[1])
    if width is None:
        # Offset and slope fitted to the continuum, counted on the line.
        fit_cont = onp.zeros((wavel.size, wavel.size))
        fit_cont[:, ~line] = basis @ onp.linalg.pinv(basis[~line])
        a = onp.kron(q, (onp.eye(wavel.size) - fit_cont)[line])
        columns = onp.zeros((a.shape[0], 0))
    else:
        # Offset and slope marginalized, flat, over every channel.
        a = onp.kron(q, onp.eye(wavel.size))
        columns = onp.kron(onp.eye(q.shape[0]), basis)
    cov = (a * sigma.ravel() ** 2) @ a.T
    chol = onp.linalg.cholesky(cov)
    y = scipy.linalg.solve_triangular(chol, a @ phase.ravel(), lower=True)
    if columns.shape[1]:
        x = scipy.linalg.solve_triangular(chol, columns, lower=True)
        y = y - x @ onp.linalg.lstsq(x, y, rcond=None)[0]
    dof = a.shape[0] - columns.shape[1]
    return onp.sqrt(y @ y / dof), dof


def test_error_scale_of_a_line_window_depends_on_the_differential_phase_prior():
    # The two likelihoods use different data when there is a line window: the
    # default counts the line rows, a finite prior the continuum too.
    # One noise draw in both CI precisions: the last check depends on it.
    with jax.enable_x64(False):
        latent = jax.random.normal(jax.random.PRNGKey(4), (N, N))
        env = Image(GaussianField(latent, 1.5, 2.0), H, flux=0.0)
        model = System(star=PointSource(), env=env)  # a point source
        base = _extras_data().with_model(model, key=jax.random.PRNGKey(5))
    got = {}
    for width in (None, 1e6):
        data = base.with_continuum(
            lines=[LINE],
            order=1,
            prior_width=None if width is None else (width, width),
        )
        (block,) = [b for b in data.extras if b.kind == "visphi"]
        expected, dof = _visphi_scale_by_hand(block, width)
        assert dof == (6 if width is None else 30)
        got[width] = error_scale(model, data, by_observable=True)["visphi"]
        assert got[width] == pytest.approx(expected, rel=1e-5)
    assert abs(got[None] / got[1e6] - 1) > 0.1


@pytest.mark.parametrize("n_telescopes", [3, 4])
def test_observable_blocks_map_residual_rows(n_telescopes):
    # The rows labelled "phi" are exactly those that change when only the
    # phase errors change: for four telescopes, the whitened independent
    # combinations and the penalty rows; N_phi counts only the former.
    from virgil.coverage import VLTI_UTS
    from virgil._residuals import rows_by_kind as _observable_blocks
    from virgil.likelihood import whitened_residuals

    data = vlti_oidata(
        stations=VLTI_UTS[:n_telescopes],
        hour_angles_h=(-2.0, 0.0, 2.0),
        wavelengths_m=[3.5e-6],
    )
    scene = System(star=PointSource(), env=GaussianDisk(3.0, flux=0.4))
    data = data.with_model(scene, key=jax.random.PRNGKey(0))
    other = System(star=PointSource(), env=GaussianDisk(3.0, dra=1.0))
    rows, counts = _observable_blocks([data, data])
    n_vis, n_phi = data.vis.size, data.phi.size
    n_comb = n_phi if data.cp_noise is None else data.cp_noise.size
    assert (data.cp_noise is None) == (n_telescopes == 3)
    assert counts == {"vis": 2 * n_vis, "phi": 2 * n_comb}
    assert sum(counts.values()) == 2 * data.n_independent
    assert sum(v.size for v in rows.values()) == 2 * data.n_residuals
    base = onp.concatenate([whitened_residuals(other, data)] * 2)
    halved = onp.concatenate(
        [whitened_residuals(other, data.with_error_scale({"phi": 2.0}))] * 2
    )
    onp.testing.assert_allclose(halved[rows["vis"]], base[rows["vis"]])
    onp.testing.assert_allclose(
        halved[rows["phi"]], 0.5 * base[rows["phi"]], rtol=1e-5
    )


# --- Several field Images in one model (a compact and an extended Image) ---

_NC, _NE = 3, 4


def _two_image_scene(latent_c, latent_e, sigmas=(1.0, 1.0)):
    compact = Image(GaussianField(latent_c, sigmas[0], 0.7), 0.5, flux=0.2)
    extended = Image(GaussianField(latent_e, sigmas[1], 3.0), 2.0, flux=0.5)
    return System(star=PointSource(), compact=compact, extended=extended)


def _two_image_latents():
    return [
        0.5 * jax.random.normal(jax.random.PRNGKey(20), (_NC, _NC)),
        0.5 * jax.random.normal(jax.random.PRNGKey(21), (_NE, _NE)),
    ]


def _two_image_problem():
    latents = _two_image_latents()
    model = _two_image_scene(*latents)
    data = DATA.with_model(model, key=jax.random.PRNGKey(22))
    return model, data


def _hand_jacobian(model, data, paths):
    """dr/dz over several leaves by jax.jacfwd, with no virgil helpers."""
    from virgil._precision import cast_tree, run_in
    from virgil.likelihood import whitened_residuals

    with run_in("float64"):
        model, data = cast_tree((model, data), "float64")
        x0 = np.concatenate([np.ravel(model.get(p)) for p in paths])
        shapes = [np.shape(model.get(p)) for p in paths]
        edges = onp.cumsum([0] + [int(onp.prod(s)) for s in shapes])

        def residuals(x):
            parts = [
                x[edges[i] : edges[i + 1]].reshape(s)
                for i, s in enumerate(shapes)
            ]
            changed = model
            for p, part in zip(paths, parts):
                changed = changed.set(p, part)
            return whitened_residuals(changed, data)

        return (
            onp.asarray(residuals(x0), float),
            onp.asarray(jax.jacfwd(residuals)(x0), float),
            onp.asarray(x0, float),
        )


def test_single_image_helpers_are_unchanged():
    # The helpers' old algorithm, rebuilt from the single-leaf Jacobian (the
    # trace they had before taking several paths), at a fixed model (no fit,
    # so no optimizer in the numbers). Pinned numbers would not travel
    # between float32 and x64, or between platforms.
    from virgil.imaging import _log_norm, _residual_jacobian

    n = 6
    template = onp.asarray(GaussianDisk(2.0).render(n, n * H))
    latent = 0.5 * jax.random.normal(jax.random.PRNGKey(3), (n, n))
    field = GaussianField(latent, 1.2, 1.5, mean=template)
    model = System(star=PointSource(), env=Image(field, H, flux=0.4))
    data = DATA.with_model(model, key=jax.random.PRNGKey(4))
    path = "env.log_brightness.latent"
    r, jac = _residual_jacobian(model, data, path)
    z = onp.asarray(model.get(path), dtype=float)
    singular = onp.linalg.svd(jac, compute_uv=False)
    old_evidence = float(
        -0.5 * (r @ r)
        - _log_norm(model, data)
        - 0.5 * onp.sum(z**2)
        - 0.5 * onp.sum(onp.log1p(singular**2))
    )
    evidence = log_evidence(model, data)
    assert evidence == pytest.approx(old_evidence, rel=1e-12)
    # error_scale: s² = χ²/(N − γ) with γ from the same Jacobian.
    # (The data rows only: the periodic penalty rows, last, are not data.)
    scale = error_scale(model, data)
    beta = 1.0 / scale**2
    rows = data.n_independent
    lam = onp.linalg.svd(jac[:rows], compute_uv=False) ** 2
    gamma = onp.sum(beta * lam / (1.0 + beta * lam))
    assert scale**2 == pytest.approx(
        (r[:rows] @ r[:rows]) / (rows - gamma), rel=1e-6
    )
    key = jax.random.PRNGKey(5)
    out = laplace_samples(model, data, 3, key, npix=8, fov_mas=8.0)
    assert out["latents"].shape == (3, n, n)
    # The old draws: V diag((1+s²)^-½) ε₁ + (I − VVᵀ) ε₂ about z.
    # The right singular vectors are fixed only up to sign, which differs
    # between LAPACK and the device SVD, so the reference takes the device
    # signs: each row of Vᵀ agrees with NumPy's up to a sign.
    from virgil.imaging import _svd

    s_vals, vt = _svd(jac)
    _, s_ref, vt_ref = onp.linalg.svd(jac, full_matrices=False)
    onp.testing.assert_allclose(s_vals, s_ref, rtol=1e-9, atol=1e-9)
    # (Only the well-determined vectors: a numerically null direction of
    # this rank-deficient Jacobian is arbitrary.)
    sure = s_ref > 1e-6 * s_ref[0]
    onp.testing.assert_allclose(
        onp.abs(onp.sum(vt * vt_ref, axis=1))[sure], 1.0, atol=1e-6
    )
    first, second = jax.random.split(key)
    e1 = onp.asarray(jax.random.normal(first, (3, s_vals.size)), float)
    e2 = onp.asarray(jax.random.normal(second, (3, z.size)), float)
    old = z.ravel() + (e1 / onp.sqrt(1.0 + s_vals**2)) @ vt
    old += e2 - (e2 @ vt.T) @ vt
    onp.testing.assert_allclose(
        out["latents"].reshape(3, -1), old, rtol=1e-9, atol=1e-12
    )
    assert out["images"].shape == (3, 8, 8)
    # However the one Image is named, the numbers are the same, exactly.
    for path in (("env",), None):
        assert log_evidence(model, data, path=path) == evidence
        assert error_scale(model, data, path=path) == scale
        again = laplace_samples(model, data, 3, key, path=path)
        assert (again["latents"] == out["latents"]).all()


def test_the_evidence_of_two_images_is_the_joint_laplace():
    from virgil.imaging import _log_norm

    model, data = _two_image_problem()
    paths = ("compact.log_brightness.latent", "extended.log_brightness.latent")
    r, jac, z = _hand_jacobian(model, data, paths)
    assert jac.shape == (r.size, _NC**2 + _NE**2)
    _, logdet = onp.linalg.slogdet(onp.eye(z.size) + jac.T @ jac)
    log_norm = _log_norm(model, data)
    direct = -0.5 * (r @ r) - log_norm - 0.5 * (z @ z) - 0.5 * logdet
    evidence = log_evidence(model, data, path=None)
    assert evidence == pytest.approx(direct, rel=1e-10)
    assert log_evidence(model, data, path=("compact", "extended")) == evidence
    # The joint Laplace is not the sum of the Images' own: their latents
    # are correlated through the shared data.
    _, logdet_c = onp.linalg.slogdet(
        onp.eye(_NC**2) + jac[:, : _NC**2].T @ jac[:, : _NC**2]
    )
    _, logdet_e = onp.linalg.slogdet(
        onp.eye(_NE**2) + jac[:, _NC**2 :].T @ jac[:, _NC**2 :]
    )
    assert abs(logdet - logdet_c - logdet_e) > 1e-3
    # One Image alone is the evidence with the other's latents held fixed.
    assert log_evidence(model, data, path="compact") != evidence


def test_laplace_samples_of_two_images_have_the_joint_covariance():
    from virgil.imaging import _residual_jacobian

    model, data = _two_image_problem()
    paths = ("compact.log_brightness.latent", "extended.log_brightness.latent")
    _, jac = _residual_jacobian(model, data, paths)
    expected = onp.linalg.inv(onp.eye(jac.shape[1]) + jac.T @ jac)
    draws = 20_000
    out = laplace_samples(
        model,
        data,
        draws,
        jax.random.PRNGKey(30),
        path=None,
        npix=8,
        fov_mas=8.0,
    )
    latents = out["latents"]
    assert set(latents) == {"compact", "extended"}
    assert latents["compact"].shape == (draws, _NC, _NC)
    assert latents["extended"].shape == (draws, _NE, _NE)
    flat = onp.concatenate(
        [latents["compact"].reshape(draws, -1)]
        + [latents["extended"].reshape(draws, -1)],
        axis=1,
    )
    z = onp.concatenate([onp.ravel(model.get(p)) for p in paths])
    sd = onp.sqrt(onp.diag(expected))
    assert onp.all(onp.abs(flat.mean(0) - z) < 5 * sd / onp.sqrt(draws))
    cov = onp.cov(flat, rowvar=False)
    onp.testing.assert_allclose(cov, expected, atol=5 * onp.sqrt(2 / draws))
    # The cross-covariance between the Images is not zero.
    assert onp.abs(expected[: _NC**2, _NC**2 :]).max() > 1e-3
    assert out["images"].shape == (draws, 8, 8)
    onp.testing.assert_allclose(out["images"].sum(axis=(1, 2)), 1.0, rtol=1e-5)


def test_error_scale_of_two_images_counts_every_latent():
    model, data = _two_image_problem()
    scale = error_scale(model, data, path=None)
    assert scale == error_scale(model, data, path=("compact", "extended"))
    # γ ≤ the number of latents, and with both Images it exceeds the
    # compact Image's alone (it can only gain constrained directions).
    n_latent = _NC**2 + _NE**2

    paths = ("compact.log_brightness.latent", "extended.log_brightness.latent")
    r, jac, _ = _hand_jacobian(model, data, paths)
    lam = onp.linalg.svd(jac[: data.n_independent], compute_uv=False) ** 2
    beta = 1.0 / scale**2
    gamma = onp.sum(beta * lam / (1.0 + beta * lam))
    assert gamma <= n_latent
    _assert_mackay_fixed_point(scale, r, jac, data.n_independent)
    # The noise was drawn at the quoted errors (injected scale 1) and `model`
    # is the unfitted truth, so nothing was absorbed by a fit: |r|² is N times
    # a chi-squared variate of N dof over N, and the fixed point returns
    # scale² = |r|² / (N - γ), i.e. N / (N - γ) times 1 to within
    # 3 sqrt(2 / N). (The fitted-MAP recovery is the single-image test above.)
    n = data.n_independent
    expected = n / (n - gamma)
    assert abs(scale**2 / expected - 1.0) < 3.0 * onp.sqrt(2.0 / n)
    only = error_scale(model, data, path="compact")
    assert only != scale
    blocks = error_scale(model, data, path=None, by_observable=True)
    assert set(blocks) == {"vis", "phi"}


def test_image_priors_gives_one_latent_prior_per_field_image():
    model, _ = _two_image_problem()
    priors = image_priors(model)
    assert set(priors) == {
        "compact.log_brightness.latent",
        "extended.log_brightness.latent",
    }
    assert priors["extended.log_brightness.latent"].event_shape == (
        _NE,
        _NE,
    )


def test_the_evidence_helpers_say_when_there_is_no_field_latent():
    pixels = System(
        star=PointSource(), env=Image.from_model(GaussianDisk(3.0), N, H)
    )
    bare = System(star=PointSource(), env=GaussianDisk(3.0, flux=0.4))
    for scene in (pixels, bare):
        for helper in (log_evidence, error_scale):
            with pytest.raises(TypeError, match="found no Image with a Gauss"):
                helper(scene, DATA, path=None)
        with pytest.raises(TypeError, match="found no Image with a Gauss"):
            laplace_samples(scene, DATA, 2, jax.random.PRNGKey(0), path=None)
    # An explicit path to a pixel Image, or to one in a tuple, is named.
    model, data = _two_image_problem()
    mixed = System(
        star=PointSource(),
        env=Image.from_model(GaussianDisk(3.0), N, H, flux=0.4),
        extended=model.components["extended"],
    )
    with pytest.raises(TypeError, match="GaussianField at 'env'"):
        log_evidence(mixed, data, path=("extended", "env"))
    with pytest.raises(ValueError, match="repeated"):
        log_evidence(model, data, path=("compact", "compact"))
    with pytest.raises(ValueError, match="at least one"):
        log_evidence(model, data, path=())
    # path=None skips the pixel Image and finds the field one.
    assert log_evidence(mixed, data, path=None) == log_evidence(
        mixed, data, path="extended"
    )


def test_the_two_image_jacobian_compiles_once():
    n = 7  # grid sizes no other test uses, so nothing is cached

    def scene(sigma):
        return _two_image_scene(
            onp.zeros((n, n)), onp.zeros((n + 1, n + 1)), (sigma, sigma)
        )

    first, second = scene(1.0), scene(2.0)
    with count_compiles() as compiles:
        log_evidence(first, DATA, path=None)
    assert len(compiles) < 20
    error_scale(first, DATA, path=None)  # its own programs, compiled once
    with count_compiles() as compiles:
        log_evidence(second, DATA, path=None)
        error_scale(second, DATA, path=None)
    assert not compiles


@pytest.mark.parametrize("shape", [(120, 20), (20, 120), (30, 25)])
def test_the_device_singular_values_match_a_numpy_svd(shape):
    # log_evidence, error_scale and friends take their spectrum from
    # _singular_values (JAX, float64, QR-reduced when the matrix is far from
    # square); it must agree with NumPy's SVD of the whole matrix, including
    # a spectrum over twelve decades, whose small values a Gram matrix loses.
    from virgil.imaging import _singular_values, _svd

    rng = onp.random.default_rng(0)
    m, n = shape
    k = min(m, n)
    u, _ = onp.linalg.qr(rng.normal(size=(m, k)))
    w, _ = onp.linalg.qr(rng.normal(size=(n, k)))
    s = onp.logspace(6, -6, k)
    jac = (u * s) @ w.T
    reference = onp.linalg.svd(jac, compute_uv=False)
    got = _singular_values(jac)
    onp.testing.assert_allclose(got, reference, rtol=1e-9, atol=1e-9)
    onp.testing.assert_allclose(
        onp.sum(onp.log1p(got**2)),
        onp.sum(onp.log1p(reference**2)),
        rtol=1e-12,
    )
    ss, vt = _svd(jac)
    onp.testing.assert_allclose(ss, reference, rtol=1e-9, atol=1e-9)
    # The rows of Vᵀ are the right singular vectors, up to sign: J v = s u.
    onp.testing.assert_allclose(
        onp.linalg.norm(jac @ vt.T, axis=0), ss, rtol=1e-9, atol=1e-9
    )
    onp.testing.assert_allclose(vt @ vt.T, onp.eye(k), atol=1e-9)


def test_the_evidence_jacobian_stays_on_the_device_for_the_spectrum():
    from virgil.imaging import _residual_jacobian, _singular_values

    latent = jax.random.normal(jax.random.PRNGKey(0), (N, N))
    data = DATA.with_model(_gp_scene(latent, 1.5), key=jax.random.PRNGKey(1))
    model = _gp_scene(onp.zeros((N, N)), 1.5)
    path = "env.log_brightness.latent"
    _, host = _residual_jacobian(model, data, path)
    _, dev = _residual_jacobian(model, data, path, on_device=True)
    assert isinstance(host, onp.ndarray) and isinstance(dev, jax.Array)
    onp.testing.assert_allclose(
        _singular_values(dev),
        onp.linalg.svd(host, compute_uv=False),
        rtol=1e-9,
        atol=1e-9,
    )


@pytest.mark.parametrize("beside_crossing", [False, True])
def test_classic_maxent_skips_a_non_finite_sweep_point(
    monkeypatch, beside_crossing
):
    from virgil import imaging

    truth = System(
        star=PointSource(), env=GaussianDisk(3.0, dra=2.0, flux=0.4)
    )
    data = DATA.with_model(truth, key=jax.random.PRNGKey(2))
    start = System(
        star=PointSource(),
        env=Image.from_model(GaussianDisk(4.0), N, H, flux=0.4),
    )
    curve = l_curve(
        start,
        image_priors(start),
        data,
        MaxEntropy(1.0, path="env"),
        np.logspace(-1, 3, 5),
    )
    expected = curve.classic_maxent(data)
    assert expected is not None
    # Poison a sweep point away from the crossing: its neighbours' pairs are
    # never a crossing, but a NaN compares unequal, so it used to be one.
    weights = onp.asarray(curve.weights, dtype=float)
    crossing = int(onp.searchsorted(weights, expected)) - 1
    poisoned_index = (
        crossing + 1
        if beside_crossing
        else next(
            k for k in range(len(weights)) if k not in (crossing, crossing + 1)
        )
    )
    real = imaging._singular_values
    calls = []

    def poisoned(matrix):
        values = real(matrix)
        calls.append(1)
        return values * onp.nan if len(calls) == poisoned_index + 1 else values

    monkeypatch.setattr(imaging, "_singular_values", poisoned)
    weight = curve.classic_maxent(data)
    if beside_crossing:
        # The crossing is now interpolated across the skipped point.
        assert weight is not None
        assert weights.min() < weight < weights.max()
    else:
        assert weight == pytest.approx(expected, rel=1e-6)


def test_angle_vector_prior_enters_the_evidence_as_a_density_on_the_angle():
    # 764#3: log_evidence crashed on an AngleVector prior. A uniform angle has
    # density 1/360 per degree and no curvature, so it must equal Uniform(0, 360).
    import numpyro.distributions as dist

    from virgil.angles import AngleVector
    from virgil.models import EllipticalGaussian

    def scene(latent, pa=40.0):
        return System(
            star=PointSource(),
            env=Image(GaussianField(latent, 1.0, 2.0), H, flux=0.4),
            blob=EllipticalGaussian(3.0, ratio=0.5, pa=pa, flux=0.3),
        )

    truth = scene(onp.zeros((1, 2)) + 0.5)
    data = DATA.with_model(truth, key=jax.random.PRNGKey(1))
    model = scene(onp.zeros((1, 2)))
    result = FitResult(model, {"blob.pa": np.asarray(40.0)}, {})
    base = image_priors(model)
    angle = log_evidence(
        result, data, priors={**base, "blob.pa": AngleVector()}
    )
    flat = log_evidence(
        result, data, priors={**base, "blob.pa": dist.Uniform(0.0, 360.0)}
    )
    assert onp.isfinite(angle)
    onp.testing.assert_allclose(angle, flat, rtol=0, atol=1e-8)


@pytest.mark.parametrize("axial", [False, True])
def test_angle_log_prob_is_a_normalized_von_mises_density_per_degree(axial):
    from scipy.stats import vonmises

    from virgil.angles import AngleVector

    mean, kappa = 70.0, 3.0
    prior = AngleVector(mean, kappa, axial=axial)
    grid = onp.linspace(0.0, 360.0, 3601)[:-1]
    with jax.enable_x64(True):
        got = onp.asarray(prior.angle_log_prob(grid))
    k = 2.0 if axial else 1.0
    # von Mises of k*(theta - mean) (rad), density per degree of theta
    want = vonmises.logpdf(onp.deg2rad(k * (grid - mean)), kappa) + onp.log(
        onp.pi / 180.0
    )
    onp.testing.assert_allclose(got, want, atol=1e-6)
    onp.testing.assert_allclose(onp.sum(onp.exp(got)) * 0.1, 1.0, atol=1e-6)


def _gaussian_log_z(means, widths, *coords):
    """A Gaussian in the logarithm of each coordinate, on their grid."""
    grids = onp.meshgrid(*[onp.log(c) for c in coords], indexing="ij")
    return sum(
        -0.5 * ((g - m) / w) ** 2 for g, m, w in zip(grids, means, widths)
    )


def test_evidence_weights_are_the_cell_masses_of_a_gaussian():
    # A Gaussian hyperposterior in (log ℓ, log σ) on a non-uniform grid whose
    # spacing is 0.5-0.7 standard deviations: the trapezoid weights are its
    # cell masses to 4% of the largest (the midpoint rule's O(h²) error), and
    # give its mean to 1% and variance to 2% of a standard deviation.
    from math import erf, sqrt

    centre, width = (onp.log(5.0), onp.log(2.0)), (0.5, 0.4)
    steps = onp.array(
        [-4, -3.4, -2.7, -2.0, -1.3, -0.8, -0.3, 0.2, 0.8, 1.5, 2.2, 2.8, 4.0]
    )
    ls = onp.exp(centre[0] + width[0] * steps)
    ss = onp.exp(centre[1] + width[1] * steps)
    weights = evidence_weights(_gaussian_log_z(centre, width, ls, ss), ls, ss)
    assert weights.sum() == pytest.approx(1.0)
    edges = onp.r_[-onp.inf, (steps[1:] + steps[:-1]) / 2, onp.inf]
    cdf = 0.5 * (1 + onp.vectorize(erf)(edges / sqrt(2)))
    mass = onp.diff(cdf)
    expected = onp.outer(mass, mass)
    assert onp.max(onp.abs(weights - expected)) < 0.04 * expected.max()
    t = onp.log(ls)
    marginal = weights.sum(axis=1)
    mean = (marginal * t).sum()
    assert mean == pytest.approx(centre[0], abs=0.01 * width[0])
    var = (marginal * (t - mean) ** 2).sum()
    assert var == pytest.approx(width[0] ** 2, rel=0.02)


def test_constant_evidence_gives_equal_interior_and_half_edge_weights():
    x = 2.0 ** onp.arange(6)
    w = evidence_weights(onp.zeros(6), x)
    assert onp.allclose(w[1:-1], w[1])
    assert w[0] == pytest.approx(0.5 * w[1])
    assert w[-1] == pytest.approx(0.5 * w[1])
    grid = evidence_weights(onp.zeros((6, 4)), x, 2.0 ** onp.arange(4))
    assert grid[0, 0] == pytest.approx(0.25 * grid[2, 1])


def test_a_linear_axis_gets_cell_widths_in_the_coordinate_not_its_logarithm():
    x = [1.0, 2.0, 4.0]
    assert evidence_weights(onp.zeros(3), x) == pytest.approx(
        [0.25, 0.5, 0.25]
    )
    linear = evidence_weights(onp.zeros(3), x, log=False)
    assert linear == pytest.approx([0.5 / 3, 1.5 / 3, 1.0 / 3])
    # One flag per axis; an axis that is not a scale may be zero or negative.
    mixed = evidence_weights(
        onp.zeros((3, 2)), x, [-1.0, 1.0], log=(True, False)
    )
    assert mixed[:, 0] == pytest.approx([0.125, 0.25, 0.125])


def test_evidence_weights_in_one_and_three_dimensions_and_a_lone_point():
    log_z = onp.random.default_rng(0).normal(size=(3, 1, 4))
    w = evidence_weights(log_z, [1.0, 2.0, 8.0], [3.0], [1.0, 3.0, 4.0, 9.0])
    assert w.shape == (3, 1, 4) and w.sum() == pytest.approx(1.0)
    # A length-1 axis has width 1 and so changes no ratio.
    flat = evidence_weights(log_z[:, 0], [1.0, 2.0, 8.0], [1.0, 3.0, 4.0, 9.0])
    assert onp.allclose(w[:, 0], flat)
    assert evidence_weights([-3.0], [2.0]) == pytest.approx([1.0])


def test_axes_that_do_not_match_the_grid_are_rejected():
    with pytest.raises(ValueError, match="one axis per dimension"):
        evidence_weights(onp.zeros((3, 2)), [1.0, 2.0, 4.0])
    with pytest.raises(ValueError, match="ascending"):
        evidence_weights(onp.zeros(4), [1.0, 4.0, 2.0, 8.0])
    with pytest.raises(ValueError, match="ascending"):
        evidence_weights(onp.zeros(3), [4.0, 2.0, 1.0])
    with pytest.raises(ValueError, match="positive"):
        evidence_weights(onp.zeros(3), [-1.0, 1.0, 2.0])
    evidence_weights(onp.zeros(3), [-1.0, 1.0, 2.0], log=False)


def test_non_finite_evidences_get_no_weight():
    log_z = onp.array([[0.0, onp.nan], [-onp.inf, 1.0]])
    w = evidence_weights(log_z, [1.0, 2.0], [1.0, 2.0])
    assert w[0, 1] == 0.0 and w[1, 0] == 0.0 and w.sum() == pytest.approx(1.0)
    with pytest.raises(ValueError, match="finite"):
        evidence_weights(onp.full(3, onp.nan), [1.0, 2.0, 3.0])


def test_laplace_draws_use_the_priors_of_the_other_parameters(monkeypatch):
    # A companion flux the data hardly constrain: its position and flux keep
    # their priors' widths and bounds.
    n = 8
    field = GaussianField(
        onp.zeros((n, n)),
        1.0,
        2.0,
        mean=onp.asarray(GaussianDisk(3.0).render(n, n * H)),
    )
    truth = System(
        star=PointSource(),
        companion=PointSource(flux=1e-3, dra=5.0, ddec=0.0),
        env=Image(field, H, flux=0.1),
    )
    data = DATA.with_model(truth, key=jax.random.PRNGKey(0))
    priors = {
        "companion.flux": dist.LogUniform(1e-5, 1e-2),
        "companion.dra": dist.Normal(5.0, 0.05),
    }
    result = fit(truth, {**image_priors(truth), **priors}, data)
    # The draws of the other parameters are not returned: read them on the
    # way to the models' chi2.
    seen = {}
    chi2 = imaging._draw_chi2

    def spy(model, data, regularizers, paths, pieces):
        seen.update(zip(paths, (onp.asarray(x) for x in pieces)))
        return chi2(model, data, regularizers, paths, pieces)

    monkeypatch.setattr(imaging, "_draw_chi2", spy)
    laplace_samples(result, data, 400, jax.random.PRNGKey(1), priors=priors)
    flux, dra = seen["companion.flux"], seen["companion.dra"]
    assert onp.all((flux >= 1e-5) & (flux <= 1e-2))
    # limit: statistical: 400 draws give sd to 3.5%, so 0.8 and 1.2 are 5.7
    # of those, p = 1e-8
    assert 0.8 * 0.05 < dra.std() < 1.2 * 0.05


@pytest.mark.parametrize(
    "prior", [dist.Uniform(0.0, 1.0), dist.HalfNormal(0.1)]
)
def test_laplace_draws_of_a_flux_at_its_bound_are_a_truncated_gaussian(
    monkeypatch, prior
):
    # A companion fainter than its flux error: the Gaussian is cut at zero,
    # and no wider than the data allow (the flux sd is about 2e-3).
    n = 8
    field = GaussianField(
        onp.zeros((n, n)),
        1.0,
        2.0,
        mean=onp.asarray(GaussianDisk(3.0).render(n, n * H)),
    )
    truth = System(
        star=PointSource(),
        companion=PointSource(flux=1e-3, dra=5.0, ddec=0.0),
        env=Image(field, H, flux=0.1),
    )
    data = DATA.with_model(truth, key=jax.random.PRNGKey(0))
    priors = {"companion.flux": prior, "companion.dra": dist.Normal(5.0, 0.05)}
    result = fit(truth, {**image_priors(truth), **priors}, data)
    seen = {}
    chi2 = imaging._draw_chi2

    def spy(model, data, regularizers, paths, pieces):
        seen.update(zip(paths, (onp.asarray(x) for x in pieces)))
        return chi2(model, data, regularizers, paths, pieces)

    monkeypatch.setattr(imaging, "_draw_chi2", spy)
    laplace_samples(result, data, 400, jax.random.PRNGKey(1), priors=priors)
    flux = seen["companion.flux"]
    assert onp.all(flux >= 0.0)
    # limit: science: flux draws of order the bound (1) or the prior (0.1)
    # would be wrong by far more than this
    assert onp.quantile(flux, 0.99) < 0.03
