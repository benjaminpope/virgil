"""Variational inference: ``virgil.svi.variational`` (virgil#12).

Everything here is tiny: two- or three-parameter posteriors, short SVI and
NUTS runs. Each test runs with flat coordinates on and off, since
``flat_coordinates`` is opt-in (design/sampler_flat_coordinates.md).
"""

import jax
import jax.numpy as np
import numpy as onp
import numpyro.distributions as dist
import pytest
from numpyro.distributions.transforms import biject_to
from numpyro.infer import MCMC, NUTS, init_to_value

from virgil._flat import flat_sampled
from virgil._precision import cast_tree, run_in
from virgil.angles import AngleVector
from virgil.coverage import nrm_oidata
from virgil.fitting import _Objective, fit, gauss_newton_mass
from virgil.likelihood import numpyro_model
from virgil.models import BinaryModelAngular, BinaryModelCartesian
from virgil.svi import _start_values, variational

# Not in alphabetical order, so that the exact test pins the map from
# sites to the guide's latent vector (insertion order, not sorted keys).
PRIORS = {"x": dist.Uniform(-5.0, 5.0), "s": dist.LogUniform(1e-3, 1.0)}
MU = onp.array([0.3, -0.5])
COV = onp.array([[0.16, 0.04], [0.04, 0.04]])  # σ = 0.4, 0.2; ρ = 0.5


def _no_model(**_):
    return None


class _GaussianInZ:
    """A likelihood that makes the posterior exactly N(MU, COV) in the
    unconstrained coordinates z of the sampler.

    ``loglike`` is the Gaussian in z minus the prior's density in z (the
    prior times the Jacobian of z → x), so the product is the Gaussian.
    ``__call__`` gives its whitened residuals, for ``gauss_newton_mass``.
    When ``subtract_p=True``, ``gauss_newton_mass`` adds the curvature P of
    the priors' transforms to JᵀJ, so the residuals carry what is left of
    the precision, JᵀJ = COV⁻¹ - diag(P), and the Gauss–Newton matrix is
    exactly COV; when ``subtract_p=False``, ``__call__`` uses ``COV⁻¹``
    directly so ``gauss_newton_mass`` starts at ``(COV⁻¹ + diag(P))⁻¹ ≠ COV``.
    """

    def __init__(self, flat, subtract_p=True):
        self.flat = flat
        self.chol = onp.linalg.cholesky(COV)
        if subtract_p:
            with run_in("float64"):
                problem = cast_tree(
                    _Objective(_no_model, PRIORS, (), flat=flat), "float64"
                )
                z = {k: np.asarray(m, float) for k, m in zip(PRIORS, MU)}
                # (The problem's coordinates are in sorted order.)
                by_key = dict(
                    zip(
                        problem.coordinate_keys,
                        problem.curvature_diag(z, True),
                    )
                )
                p = onp.array([float(by_key[k]) for k in PRIORS])
            self.row_chol = onp.linalg.cholesky(
                onp.linalg.inv(onp.linalg.inv(COV) - onp.diag(p))
            )
        else:
            self.row_chol = self.chol

    def _z(self, values):
        zs, log_prior = [], 0.0
        for name in PRIORS:
            prior = PRIORS[name]
            support = (flat_sampled(prior) if self.flat else prior).support
            transform = biject_to(support)
            x = values[name]
            z = transform.inv(x)
            log_prior += prior.log_prob(x) + transform.log_abs_det_jacobian(
                z, x
            )
            zs.append(z)
        return np.stack(zs), log_prior

    def _whitened(self, values, chol):
        z, log_prior = self._z(values)
        white = jax.scipy.linalg.solve_triangular(
            np.asarray(chol, z.dtype), z - MU, lower=True
        )
        return white, log_prior

    def __call__(self, values):
        return self._whitened(values, self.row_chol)[0]

    def loglike(self, values):
        white, log_prior = self._whitened(values, self.chol)
        return -0.5 * np.sum(white**2) - log_prior


def _in_site_order(guide, loc, tril):
    """The guide's centre and covariance in the order of PRIORS, through
    the guide's own map from its latent vector to sites."""
    latent = guide._unpack_latent(np.arange(guide.latent_dim, dtype=float))
    index = [int(latent[name]) for name in PRIORS]
    cov = tril @ tril.T
    return loc[index], cov[onp.ix_(index, index)]


def _x_of_z(z, flat):
    out = {}
    for i, name in enumerate(PRIORS):
        prior = PRIORS[name]
        support = (flat_sampled(prior) if flat else prior).support
        out[name] = biject_to(support)(np.asarray(z[..., i]))
    return out


def _z_of_x(samples, flat):
    zs = []
    for name in PRIORS:
        prior = PRIORS[name]
        support = (flat_sampled(prior) if flat else prior).support
        zs.append(onp.asarray(biject_to(support).inv(samples[name])))
    return onp.stack(zs, axis=-1)


@pytest.mark.parametrize("flat", [True, False])
def test_a_posterior_gaussian_in_z_is_recovered_exactly(flat):
    """With the posterior exactly Gaussian in z, the Gaussian guide is
    exact. Started at the fit's values, the Gauss–Newton width is exact:
    log q - log p is then the same constant for every draw, the
    normalization 0.5 log det(2πΣ), so the loss is exactly that. (The
    gradient's score term still has zero mean but not zero variance, which
    Adam would follow, so that check uses a negligible step size.) Started
    from a shifted mean with uncompensated ``(COV⁻¹ + diag(P))⁻¹`` preload or
    from unit width, SVI converges to the posterior."""
    term = _GaussianInZ(flat)
    with jax.enable_x64(True):
        start = {k: float(v) for k, v in _x_of_z(MU, flat).items()}
        shifted = {
            k: float(v)
            for k, v in _x_of_z(MU + onp.array([0.25, -0.2]), flat).items()
        }
    common = dict(
        likelihoods=[term], start=start, guide="mvn", flat_coordinates=flat
    )
    exact = variational(
        _no_model, PRIORS, (), steps=20, learning_rate=1e-12, **common
    )
    loc, tril = map(onp.asarray, exact.guide.gaussian(exact.params))
    loc, cov = _in_site_order(exact.guide, loc, tril)
    onp.testing.assert_allclose(loc, MU, atol=1e-8)
    onp.testing.assert_allclose(cov, COV, atol=1e-8)
    assert exact.info["dense_start"]
    normalization = 0.5 * onp.log(onp.linalg.det(2 * onp.pi * COV))
    # PRIORS are float32 inside the term, float64 in the model: 1e-7.
    onp.testing.assert_allclose(exact.losses, -normalization, atol=1e-6)

    preloaded = variational(
        _no_model,
        PRIORS,
        (),
        steps=500,
        num_particles=32,
        learning_rate=1e-2,
        likelihoods=[_GaussianInZ(flat, subtract_p=False)],
        start=shifted,
        guide="mvn",
        flat_coordinates=flat,
    )
    loc, tril = map(onp.asarray, preloaded.guide.gaussian(preloaded.params))
    loc, cov = _in_site_order(preloaded.guide, loc, tril)
    onp.testing.assert_allclose(loc, MU, atol=0.02)
    onp.testing.assert_allclose(cov, COV, rtol=0.1, atol=5e-3)
    assert preloaded.info["dense_start"]
    onp.testing.assert_allclose(
        preloaded.losses[-50:].mean(), -normalization, atol=0.02
    )

    learnt = variational(
        _no_model,
        PRIORS,
        (),
        steps=3000,
        learning_rate=1e-2,
        dense_start=False,
        init_scale=1.0,
        **common,
    )
    loc, tril = map(onp.asarray, learnt.guide.gaussian(learnt.params))
    loc, cov = _in_site_order(learnt.guide, loc, tril)
    onp.testing.assert_allclose(loc, MU, atol=0.02)
    onp.testing.assert_allclose(
        onp.sqrt(onp.diag(cov)), onp.sqrt(onp.diag(COV)), rtol=0.05
    )
    # The draws, carried back to z, have the posterior's moments.
    z = _z_of_x(learnt.samples, flat)
    onp.testing.assert_allclose(z.mean(0), MU, atol=0.03)
    onp.testing.assert_allclose(onp.cov(z.T), COV, rtol=0.1, atol=3e-3)


def _binary_data(flux=0.02, key=0):
    truth = BinaryModelCartesian(120.0, -80.0, flux)
    return nrm_oidata().with_model(truth, key=jax.random.PRNGKey(key))


BINARY_PRIORS = {
    "dra": dist.Uniform(-400.0, 400.0),
    "ddec": dist.Uniform(-400.0, 400.0),
    "flux": dist.LogUniform(1e-4, 1.0),
}
BINARY = BinaryModelCartesian(110.0, -70.0, 0.01)


# numpyro's MAP includes the flat priors' logistic potential, fit's does
# not, so the Laplace guide's loss still creeps down from fit's values.
@pytest.mark.filterwarnings("ignore:The SVI loss had not settled")
@pytest.mark.parametrize("flat", [True, False])
def test_laplace_guide_covariance_matches_gauss_newton(flat):
    """numpyro's Laplace guide (the Hessian of the log posterior at its
    MAP) against ``gauss_newton_mass`` (JᵀJ at the fit) on noiseless data,
    where the residuals vanish at the optimum and the two curvatures agree
    up to the flat priors' logistic potential, which the data swamp."""
    data = nrm_oidata().with_model(BinaryModelCartesian(120.0, -80.0, 0.02))
    result = fit(BINARY, BINARY_PRIORS, data)
    vi = variational(
        BINARY,
        BINARY_PRIORS,
        data,
        start=result,
        guide="laplace",
        steps=200,
        learning_rate=1e-4,  # numpyro's Adam on the MAP, already there
        flat_coordinates=flat,
    )
    with run_in("float64"):
        transform = vi.guide.get_transform(vi.params)
        tril = onp.asarray(transform.scale_tril)
    laplace = tril @ tril.T
    # Sites in the order of the guide's latent vector, from its own map.
    n = vi.guide.latent_dim
    latent = vi.guide._unpack_latent(np.arange(n, dtype=float))
    order = sorted(latent, key=lambda site: float(latent[site]))
    mass = gauss_newton_mass(
        BINARY, BINARY_PRIORS, data, result.values, flat_coordinates=flat
    )
    ((sites, gn),) = mass["inverse_mass_matrix"].items()
    index = [list(sites).index(s) for s in order]
    gn = onp.asarray(gn)[onp.ix_(index, index)]
    onp.testing.assert_allclose(
        onp.sqrt(onp.diag(laplace)), onp.sqrt(onp.diag(gn)), rtol=0.02
    )
    corr = laplace / onp.sqrt(onp.outer(onp.diag(laplace), onp.diag(laplace)))
    corr_gn = gn / onp.sqrt(onp.outer(onp.diag(gn), onp.diag(gn)))
    onp.testing.assert_allclose(corr, corr_gn, atol=0.02)


def _nuts(model, priors, data, values, flat, dtype):
    with run_in(dtype):
        model, priors, data = cast_tree((model, priors, data), dtype)
        values = cast_tree(dict(values), dtype)
        mcmc = MCMC(
            NUTS(
                numpyro_model(model, priors, data, flat_coordinates=flat),
                init_strategy=init_to_value(values=values),
            ),
            num_warmup=500,
            num_samples=2000,
            progress_bar=False,
        )
        mcmc.run(jax.random.PRNGKey(3))
        return {k: onp.asarray(v) for k, v in mcmc.get_samples().items()}


# float32 with flat coordinates takes about 40 s on a CI runner.
@pytest.mark.parametrize(
    "dtype, flat",
    [
        pytest.param(
            "float32", True, marks=pytest.mark.integration, id="float32-True"
        ),
        pytest.param("float32", False, id="float32-False"),
        pytest.param("float64", True, id="float64-True"),
        pytest.param("float64", False, id="float64-False"),
    ],
)
def test_default_guide_agrees_with_nuts_on_a_binary(dtype, flat):
    data = _binary_data()
    result = fit(BINARY, BINARY_PRIORS, data, dtype=dtype)
    reference = _nuts(BINARY, BINARY_PRIORS, data, result.values, flat, dtype)
    vi = variational(
        BINARY,
        BINARY_PRIORS,
        data,
        start=result,
        steps=1500,
        flat_coordinates=flat,
        dtype=dtype,
    )
    assert vi.info["dense_start"]
    for name in BINARY_PRIORS:
        got, want = vi.samples[name], reference[name]
        assert got.dtype == onp.dtype(dtype)
        assert abs(got.mean() - want.mean()) < 0.25 * want.std(), name
        assert got.std() == pytest.approx(want.std(), rel=0.15), name


@pytest.mark.parametrize("flat", [True, False])
def test_samples_are_keyed_like_nuts(flat):
    """Draws are in the model's parameters under NUTS's site names, the
    angle of an AngleVector prior (degrees) and its vector included."""
    data = nrm_oidata().with_model(
        BinaryModelAngular(140.0, 60.0, 0.02), key=jax.random.PRNGKey(1)
    )
    priors = {
        "sep": dist.LogUniform(10.0, 500.0),
        "pa": AngleVector(),
        "flux": dist.LogUniform(1e-4, 1.0),
    }
    template = BinaryModelAngular(130.0, 50.0, 0.01)
    result = fit(template, priors, data)
    vi = variational(
        template,
        priors,
        data,
        start=result,
        guide="mvn",
        steps=300,
        num_samples=50,
        flat_coordinates=flat,
        psis=False,
    )
    reference = _nuts(template, priors, data, result.values, flat, "float64")
    assert (
        set(vi.samples)
        == set(reference)
        == {
            "sep",
            "pa",
            "pa_vec",
            "flux",
        }
    )
    for name, draws in vi.samples.items():
        assert draws.shape == (50,) + reference[name].shape[1:]
    # In the parameters, not the unconstrained coordinates.
    assert onp.all((vi.samples["sep"] > 10.0) & (vi.samples["sep"] < 500.0))
    assert abs(onp.median(vi.samples["sep"]) - 140.0) < 10.0
    assert vi.losses.shape == (300,)
    assert set(vi.info) >= {"guide", "elbo", "khat", "time", "dtype"}


def test_unknown_guide_is_rejected():
    with pytest.raises(ValueError, match="guide must be"):
        variational(
            _no_model, PRIORS, (), likelihoods=[_GaussianInZ(True)], guide="x"
        )


def test_default_flow_follows_a_banana():
    """x ~ N(0, 1), y | x ~ N(x²/2, 0.3²): E[y] = 0.5 and y is skewed to
    the right. The Laplace start (and a Gaussian guide) is centred at
    y = 0 with no skew; the default flow must learn both. Uniform priors
    have no flat coordinate, so ``flat_coordinates`` does not matter."""
    priors = {"x": dist.Uniform(-10.0, 10.0), "y": dist.Uniform(-10.0, 10.0)}

    def banana(v):
        return np.stack([v["x"], (v["y"] - 0.5 * v["x"] ** 2) / 0.3])

    common = dict(
        likelihoods=[banana],
        start={"x": 0.0, "y": 0.0},
        steps=3000,
        num_samples=4000,
        psis=False,
    )

    def mean_and_skew(guide):
        vi = variational(_no_model, priors, (), guide=guide, **common)
        y = vi.samples["y"]
        return y.mean(), ((y - y.mean()) ** 3).mean() / y.std() ** 3

    mean, skew = mean_and_skew("bnaf")
    assert mean == pytest.approx(0.5, abs=0.12)
    assert skew > 0.5  # 2.2 for the exact posterior
    mean, skew = mean_and_skew("mvn")
    assert mean < 0.25 and abs(skew) < 0.3  # what the flow must beat


def test_the_dense_guides_refuse_more_coordinates_than_the_limit(monkeypatch):
    from numpyro.infer import autoguide

    from virgil import fitting

    monkeypatch.setattr(fitting, "_DENSE_MASS_MAX", 1)
    start = BinaryModelCartesian(120.0, -80.0, 0.02)
    priors = {
        "dra": dist.Uniform(100.0, 140.0),
        "ddec": dist.Uniform(-100.0, -60.0),
    }
    data = nrm_oidata().with_model(start, key=jax.random.PRNGKey(0))
    for guide in ("mvn", "bnaf", "iaf", "laplace"):
        with pytest.raises(ValueError, match="dense 2 × 2 matrix.*AutoNormal"):
            variational(start, priors, data, guide=guide, steps=2)
    result = variational(
        start,
        priors,
        data,
        guide=autoguide.AutoNormal,
        steps=2,
        num_samples=10,
        psis=False,
    )
    assert result.samples["dra"].shape == (10,)


def test_the_settling_rule_passes_only_in_a_band_of_noise():
    """585#9: ``drop <= 2 se`` alone passed a run the more, the noisier it was.

    Now a run passes only for drop/2 <= se <= (1 - drop)/2 (no measured
    fall, and the upper 2σ bound on the fall under one nat): never when
    2 se > 1, and not a measured fall (a 0.3-nat drop at 21 se, which the
    #665 rule passed). The rule is not monotone in the noise: a drop of 0.3
    passes at se ≈ 0.21 but not at se ≈ 0.014.
    """
    from virgil.svi import _loss_settled

    window = 100
    rng = onp.random.default_rng(0)
    z = rng.standard_normal(2 * window)
    z[:window] -= z[:window].mean()
    z[window:] -= z[window:].mean()
    z /= z.std()  # unit variance in the pooled draws; se = sqrt(2/window)·σ

    def losses(sigma, drop):
        out = sigma * z
        out[:window] += drop
        return out

    assert _loss_settled(losses(0.1, 0.02), window)
    assert not _loss_settled(losses(0.1, 0.3), window)  # measured, 21 se
    assert _loss_settled(losses(1.5, 0.3), window)  # inside the band
    assert not _loss_settled(losses(10.0, 0.02), window)  # 2 se > 1
    assert not _loss_settled(losses(10.0, 0.0), window)
    assert not _loss_settled(losses(0.1, 3.0), window)  # a real fall


def test_a_large_khat_warns_and_is_in_info(monkeypatch):
    """585#8: the PSIS diagnostic's warnings were silenced, and a k̂ above
    0.7 passed without a word."""
    importance = pytest.importorskip(
        "numpyro.infer.importance"
    )  # numpyro >= 0.20

    monkeypatch.setattr(importance, "psis_diagnostic", lambda *a, **k: 0.9)
    with pytest.warns(RuntimeWarning, match="Pareto k̂"):
        vi = variational(
            _no_model,
            PRIORS,
            (),
            likelihoods=[_GaussianInZ(True)],
            guide="mvn",
            steps=20,
            num_samples=50,
        )
    assert vi.info["khat"] == pytest.approx(0.9)


def test_the_diagnostics_own_warnings_are_not_suppressed(monkeypatch):
    import warnings

    importance = pytest.importorskip(
        "numpyro.infer.importance"
    )  # numpyro >= 0.20

    def noisy(*args, **kwargs):
        warnings.warn("tail too short for the GPD fit", UserWarning)
        return 0.2

    monkeypatch.setattr(importance, "psis_diagnostic", noisy)
    with pytest.warns(UserWarning, match="tail too short"):
        variational(
            _no_model,
            PRIORS,
            (),
            likelihoods=[_GaussianInZ(True)],
            guide="mvn",
            steps=20,
            num_samples=50,
        )


def test_a_dict_start_on_a_bound_is_nudged_inside_it():
    data = nrm_oidata().with_model(BinaryModelCartesian(120.0, -80.0, 0.02))
    vi = variational(
        BINARY,
        BINARY_PRIORS,
        data,
        start={"dra": 400.0, "ddec": -80.0, "flux": 0.02},
        guide="mvn",
        steps=3,
    )
    assert onp.isfinite(onp.asarray(vi.losses)).all()


def test_a_noise_start_on_a_bound_is_nudged_inside_it():
    data = nrm_oidata().with_model(BinaryModelCartesian(120.0, -80.0, 0.02))
    vi = variational(
        BINARY,
        BINARY_PRIORS,
        data,
        noise={"vis_scale": dist.LogUniform(0.1, 10.0)},
        start={
            "dra": 120.0,
            "ddec": -80.0,
            "flux": 0.02,
            "noise.vis_scale": 0.1,  # on the lower bound
        },
        guide="mvn",
        steps=3,
    )
    assert onp.isfinite(onp.asarray(vi.losses)).all()


def test_start_values_nudges_prior_and_noise_sites_inside_their_bounds():
    data = nrm_oidata()
    start = {"dra": 400.0, "flux": 0.02, "noise.vis_scale": 0.1}
    values = _start_values(
        start,
        BINARY_PRIORS,
        {"vis_scale": dist.LogUniform(0.1, 10.0)},
        data,
        "float32",
    )
    assert 399.9 < float(values["dra"]) < 400.0
    assert 0.1 < float(values["noise.vis_scale"]) < 0.1001
    assert float(values["flux"]) == pytest.approx(0.02)
    assert _start_values(None, BINARY_PRIORS, {}, data, "float32") is None


def test_progress_bar_does_not_change_the_result(monkeypatch):
    common = dict(
        likelihoods=[_GaussianInZ(True)],
        start={"x": 0.3, "s": 0.1},
        guide="mvn",
        flat_coordinates=True,
        steps=20,
        num_samples=10,
        psis=False,
        key=jax.random.PRNGKey(1),
    )
    from numpyro.infer import SVI

    seen = []
    real = SVI.run

    def spy(self, *args, **kwargs):
        seen.append(kwargs.get("progress_bar"))
        return real(self, *args, **kwargs)

    monkeypatch.setattr(SVI, "run", spy)
    quiet = variational(_no_model, PRIORS, (), **common)
    shown = variational(_no_model, PRIORS, (), progress=True, **common)
    assert seen == [False, True]
    onp.testing.assert_array_equal(quiet.losses, shown.losses)
    for name in PRIORS:
        onp.testing.assert_array_equal(
            quiet.samples[name], shown.samples[name]
        )


def test_a_rising_loss_is_not_settled():
    """An ELBO loss climbing by hundreds of nats has diverged, not settled."""
    from virgil.svi import _loss_settled

    steps = onp.arange(200.0)
    assert not _loss_settled(50.0 + 4.5 * steps, 100)  # rises 450 nats
    assert not _loss_settled(50.0 + onp.exp(steps / 40.0), 100)
    broken = onp.zeros(200)
    broken[0] = onp.nan  # in the window before the last
    assert not _loss_settled(broken, 100)
