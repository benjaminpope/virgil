import warnings

import jax
import jax.numpy as np
import numpy as onp
import numpyro
import numpyro.distributions as dist
import pytest

from virgil.coverage import vlti_oidata
from virgil.fields import GaussianField, field_spectrum
from virgil.fitting import fit
from virgil.imaging import diagnose, image_priors
from virgil.likelihood import numpyro_model
from virgil.models import GaussianDisk, Image, PointSource, System


def _neumann_laplacian(n, h):
    """The 1D graph Laplacian with reflecting ends, divided by h²."""
    lap = 2.0 * onp.eye(n) - onp.eye(n, k=1) - onp.eye(n, k=-1)
    lap[0, 0] = lap[-1, -1] = 1.0
    return lap / h**2


def _covariance(field, h):
    """Covariance of η = f(latent) under a standard-normal latent."""
    jac = jax.jacfwd(lambda z: field.set("latent", z).evaluate(h).ravel())(
        field.latent
    )
    jac = onp.asarray(jac).reshape(field.latent.size, -1)
    return jac @ jac.T


@pytest.mark.parametrize("order", [1, 2])
def test_covariance_is_the_inverse_of_a_matern_operator(order):
    nrow, ncol, h, length, sigma = 8, 6, 0.5, 1.5, 2.0
    field = GaussianField(onp.zeros((nrow, ncol)), sigma, length, order)
    lap = onp.kron(_neumann_laplacian(nrow, h), onp.eye(ncol)) + onp.kron(
        onp.eye(nrow), _neumann_laplacian(ncol, h)
    )
    operator = onp.linalg.matrix_power(
        lap + onp.eye(lap.shape[0]) / length**2, order
    )
    # The constant mode is removed; then scale to a mean variance of σ².
    centre = onp.eye(lap.shape[0]) - 1.0 / lap.shape[0]
    expected = centre @ onp.linalg.inv(operator) @ centre
    expected *= sigma**2 / onp.mean(onp.diag(expected))
    assert onp.allclose(_covariance(field, h), expected, atol=1e-5 * sigma**2)


def test_order_one_is_total_squared_variation_plus_l2():
    # For a zero-mean field, ½|z|² = c (κ²|η|² + |∇η|²/h²) / 2: TSV + L2 on η.
    n, h, length, sigma = 10, 0.7, 2.0, 1.3
    latent = onp.random.default_rng(0).normal(size=(n, n))
    latent[0, 0] = 0.0  # the constant mode carries no prior
    field = GaussianField(latent, sigma, length, order=1)
    eta = onp.asarray(field.evaluate(h))
    tsv = onp.sum(onp.diff(eta, axis=0) ** 2) + onp.sum(
        onp.diff(eta, axis=1) ** 2
    )
    lam = [(2 / h * onp.sin(onp.pi * onp.arange(n) / (2 * n))) ** 2] * 2
    unscaled = 1.0 / (length**-2.0 + lam[0][:, None] + lam[1][None, :])
    unscaled[0, 0] = 0.0
    c = unscaled.sum() / (sigma**2 * n * n)
    expected = 0.5 * c * (length**-2.0 * onp.sum(eta**2) + tsv / h**2)
    assert 0.5 * onp.sum(latent**2) == pytest.approx(expected, rel=1e-4)


def test_sigma_and_length_are_calibrated():
    n, h = 16, 1.0
    for sigma in (0.5, 2.0):
        cov = _covariance(GaussianField(onp.zeros((n, n)), sigma, 3.0), h)
        assert onp.mean(onp.diag(cov)) == pytest.approx(sigma**2, rel=1e-4)
        spectrum = field_spectrum((n, n), h, sigma, 3.0)
        assert float(spectrum[0, 0]) == 0.0
        assert float(onp.mean(spectrum)) == pytest.approx(sigma**2, rel=1e-5)

    def neighbour_correlation(length):
        cov = _covariance(GaussianField(onp.zeros((n, n)), 1.0, length), h)
        i = (n // 2) * n + n // 2
        return cov[i, i + 1] / onp.sqrt(cov[i, i] * cov[i + 1, i + 1])

    assert neighbour_correlation(1.0) < neighbour_correlation(4.0) < 1.0


def test_zero_latents_reproduce_the_template_image():
    template = onp.asarray(GaussianDisk(4.0).render(npix=24, fov_mas=24.0))
    field = GaussianField(onp.zeros((24, 24)), 2.0, 3.0, mean=template)
    image = Image(field, pixel_scale_mas=1.0)
    expected = template / template.max() + 1e-3
    assert onp.allclose(image.brightness, expected / expected.sum(), atol=1e-7)


def test_field_parameters_have_finite_gradients():
    template = onp.asarray(GaussianDisk(4.0).render(npix=16, fov_mas=16.0))
    image = Image(
        GaussianField(onp.zeros((16, 16)), 1.0, 2.0, mean=template), 1.0
    )
    u, v = onp.array([20.0, -35.0]), onp.array([15.0, 40.0])

    def power(sigma, length):
        field = image.log_brightness.set(
            ["sigma", "length_mas", "latent"],
            [sigma, length, np.ones((16, 16))],
        )
        return np.sum(
            np.abs(image.set("log_brightness", field).model(u, v, 1.6e-6)) ** 2
        )

    grads = jax.grad(power, argnums=(0, 1))(1.0, 2.0)
    assert all(onp.isfinite(float(g)) and float(g) != 0.0 for g in grads)


# Compile-dominated (three LM-sized compiles): ~6 s on a laptop, 15.5 s on a
# CI runner, against the 15 s pull-request budget.
@pytest.mark.integration
def test_a_gaussian_field_image_fits_by_least_squares_and_diagnoses():
    data = vlti_oidata(hour_angles_h=(-2.0, 0.0, 2.0), wavelengths_m=[3.5e-6])
    truth = System(
        star=PointSource(), env=GaussianDisk(3.0, dra=2.0, flux=0.4)
    )
    data = data.with_model(truth, key=jax.random.PRNGKey(0))
    template = onp.asarray(GaussianDisk(4.0).render(npix=24, fov_mas=24.0))
    field = GaussianField(onp.zeros((24, 24)), 2.0, 2.0, mean=template)
    start = System(star=PointSource(), env=Image(field, 1.0, flux=0.4))
    priors = image_priors(start)
    assert list(priors) == ["env.log_brightness.latent"]
    result = fit(start, priors, data)
    assert result.info["method"] == "lm" and result.info["converged"]
    first = fit(start, priors, data, max_steps=1)
    assert result.info["chi2_red"] < first.info["chi2_red"]
    assert diagnose(result.model, data).checks["anchored"]


def test_fitting_field_hyperparameters_by_map_warns():
    field = GaussianField(onp.zeros((8, 8)), 1.0, 2.0)
    start = System(star=PointSource(), env=Image(field, 1.0, flux=0.4))
    data = vlti_oidata(hour_angles_h=(0.0,), wavelengths_m=[3.5e-6])
    priors = image_priors(start) | {
        "env.log_brightness.sigma": dist.Uniform(0.1, 5.0)
    }
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fit(start, priors, data, max_steps=1)
    assert any(
        "hyperparameters of a Gaussian field" in str(w.message) for w in caught
    )


@pytest.mark.parametrize(
    "bad",
    [
        {"length_mas": 0.0},
        {"length_mas": -1.0},
        {"sigma": -1.0},
        {"order": 0.5},
        {"order": float("nan")},
        {"order": float("inf")},
        {"order": (1.5, 2.5)},
        {"mean": onp.zeros((4, 4))},
        {"mean": -onp.ones((4, 4))},
        {"mean_floor": 0.0},
        {"mean_floor": -1e-3},
        {"mean_floor": float("nan")},
    ],
)
def test_bad_field_parameters_are_rejected(bad):
    with pytest.raises(ValueError):
        GaussianField(onp.zeros((4, 4)), **bad)
    with pytest.raises(ValueError, match="pixel_scale_mas"):
        field_spectrum((4, 4), 0.0, 1.0, 1.0)


def test_equal_anisotropic_lengths_are_the_isotropic_field():
    iso = field_spectrum((12, 16), 1.5, 2.0, 3.0)
    pair = field_spectrum((12, 16), 1.5, 2.0, np.array([3.0, 3.0]))
    assert onp.allclose(iso, pair, rtol=1e-5)


def test_anisotropic_field_is_correlated_along_its_long_axis():
    n, h = 16, 1.0
    field = GaussianField(onp.zeros((n, n)), 1.0, np.array([6.0, 1.0]))
    cov = _covariance(field, h)
    i = (n // 2) * n + n // 2  # flattened row-major: +1 is a column step
    corr = cov / onp.sqrt(onp.outer(onp.diag(cov), onp.diag(cov)))
    # Long along the columns (row to row), short along the rows.
    assert corr[i, i + n] > 0.9 > 0.6 > corr[i, i + 1]
    with pytest.raises(ValueError, match="pair"):
        GaussianField(onp.zeros((n, n)), 1.0, np.array([1.0, 2.0, 3.0]))


# Spectra printed by the integer-order code that preceded real orders.
INTEGER_ORDER_SPECTRA = {
    1: [
        [0.0, 9.758253, 3.1635518, 1.8877773],
        [6.0589137, 3.9442804, 2.1406183, 1.4689081],
        [2.1406183, 1.7997253, 1.2999448, 1.0174116],
    ],
    2: [
        [0.0, 18.516207, 1.946067, 0.69296217],
        [7.1383433, 3.0251262, 0.891018, 0.41956303],
        [0.89101774, 0.62982565, 0.32859257, 0.20128028],
    ],
    3: [
        [0.0, 25.112001, 0.8556376, 0.18180989],
        [6.0110364, 1.6583207, 0.26508364, 0.085654266],
        [0.2650835, 0.1575374, 0.059366275, 0.028461322],
    ],
}


@pytest.mark.parametrize("order", [1, 2, 3])
def test_integer_orders_keep_the_spectra_they_had_before_real_orders(order):
    new = onp.asarray(field_spectrum((3, 4), 0.7, 1.7, 2.3, order))
    assert new == pytest.approx(
        onp.array(INTEGER_ORDER_SPECTRA[order]), rel=1e-5
    )
    # An integer and the same number as a float are the same order.
    same = field_spectrum((3, 4), 0.7, 1.7, 2.3, float(order))
    assert onp.array_equal(new, onp.asarray(same))


def test_a_fractional_order_is_a_power_law_with_the_same_normalization():
    shape, h, sigma, length, order = (16, 16), 1.0, 1.3, 2.0, 1.5
    spectrum = onp.asarray(field_spectrum(shape, h, sigma, length, order))
    assert spectrum.sum() == pytest.approx(sigma**2 * spectrum.size, rel=1e-5)
    lam = (2.0 / h * onp.sin(onp.pi * onp.arange(16) / 32)) ** 2
    x = (length**-2.0 + lam[:, None] + lam[None, :]).ravel()
    keep = onp.arange(x.size) != 0  # the constant mode has no variance
    slope = onp.polyfit(onp.log(x[keep]), onp.log(spectrum.ravel()[keep]), 1)[
        0
    ]
    assert slope == pytest.approx(-order, abs=1e-4)


@pytest.mark.parametrize("length", [2.0, (1.3, 2.9)])
def test_order_has_a_finite_gradient_through_evaluate(length):
    field = GaussianField(
        onp.random.default_rng(1).normal(size=(12, 12)), 1.0, length, order=1.5
    )

    def energy(order):
        return np.sum(field.set("order", order).evaluate(1.0) ** 2)

    grad = float(jax.grad(energy)(1.5))
    assert onp.isfinite(grad) and grad != 0.0
    step = 1e-2  # a central difference on a smooth function of order
    fd = (energy(1.5 + step) - energy(1.5 - step)) / (2 * step)
    assert grad == pytest.approx(float(fd), rel=2e-2)


def _order_scene():
    field = GaussianField(onp.zeros((8, 8)), 1.0, 2.0)
    start = System(star=PointSource(), env=Image(field, 1.0, flux=0.4))
    data = vlti_oidata(hour_angles_h=(0.0,), wavelengths_m=[3.5e-6])
    return start, data


def test_a_prior_on_order_is_a_sample_site_and_warns_in_a_map_fit():
    start, data = _order_scene()
    priors = image_priors(start) | {
        "env.log_brightness.order": dist.Uniform(1.0, 4.0)
    }
    model = numpyro_model(start, priors, data)
    with numpyro.handlers.seed(rng_seed=0):
        trace = numpyro.handlers.trace(model).get_trace()
    assert trace["env.log_brightness.order"]["type"] == "sample"
    with pytest.warns(UserWarning, match="hyperparameters of a Gaussian"):
        fit(start, priors, data, max_steps=1)


def test_doubling_sigma_and_halving_the_latents_lowers_the_map_loss():
    # Whitened coordinates: at a fixed image, z ∝ 1/σ, so the prior's ½|z|²
    # falls as σ grows while the data term is unchanged. This is why a MAP
    # over σ drifts to a weak prior.
    rng = onp.random.default_rng(3)
    z = rng.normal(size=(8, 8))
    data = vlti_oidata(hour_angles_h=(-1.0, 1.0), wavelengths_m=[3.5e-6])

    def scene(sigma, latent):
        field = GaussianField(latent, sigma, 2.0)
        return System(star=PointSource(), env=Image(field, 1.0, flux=0.4))

    def loss(model):
        priors = image_priors(model) | {
            "env.log_brightness.sigma": dist.LogUniform(0.1, 10.0)
        }
        with pytest.warns(UserWarning, match="hyperparameters of a Gaussian"):
            return fit(model, priors, data, max_steps=0).info["loss"]

    base, scaled = scene(1.0, z), scene(2.0, z / 2)
    assert onp.allclose(
        base.env.log_brightness.evaluate(1.0),
        scaled.env.log_brightness.evaluate(1.0),
        atol=1e-5,
    )
    assert loss(scaled) < loss(base)
