"""The orbit posterior's NUTS preconditioner, start and time budget."""

import jax
import jax.numpy as np
import numpy as onp
import numpyro
import numpyro.distributions as dist
from jax.flatten_util import ravel_pytree

import virgil.pipeline.orbit as orbit_module
from virgil.pipeline._common import (
    _deadline_factor,
    _diagnostics,
    _draws,
    _run_chains,
)

LO = onp.array([-1.0, 0.0, -2.0])
HI = onp.array([1.0, 4.0, 2.0])
X = onp.array([0.2, 1.0, -0.5])
SETTINGS = {
    "num_chains": 2,
    "num_warmup": 150,
    "num_samples": 300,
    "seed": 0,
    "chain_method": "vectorized",
}


def _precision(scale=(0.01, 0.02, 0.005)):
    sd = onp.array(scale)
    corr = onp.array([[1, 0.97, 0.2], [0.97, 1, 0.4], [0.2, 0.4, 1.0]])
    return onp.linalg.inv(corr * sd[:, None] * sd[None, :])


def test_laplace_mass_is_the_covariance_in_logit_coordinates():
    h = _precision()
    mass, chol, kind = orbit_module._laplace_mass(-h, LO, HI, X)
    s = (X - LO) / (HI - LO)
    g = 1.0 / ((HI - LO) * s * (1 - s))
    assert kind == "laplace"
    assert onp.allclose(mass, g[:, None] * onp.linalg.inv(h) * g[None, :])
    assert onp.allclose(chol @ chol.T, mass)


def test_a_hessian_that_is_not_positive_definite_is_clipped_not_dropped():
    h = _precision()
    h[0, 0] = -1.0  # a saddle: one negative eigenvalue of the curvature
    mass, chol, kind = orbit_module._laplace_mass(-h, LO, HI, X)
    assert kind == "laplace-clipped"
    assert onp.all(onp.linalg.eigvalsh(mass) > 0)
    assert onp.all(onp.isfinite(chol))
    bad = onp.full((3, 3), onp.nan)
    assert orbit_module._laplace_mass(bad, LO, HI, X) == (
        None,
        None,
        "adaptive",
    )


def test_numpyro_order_is_the_sorted_site_order():
    sites = ["log_period", "tau", "ecc", "cos_inc", "omega"]
    flat, _ = ravel_pytree(
        {k: np.asarray(float(i)) for i, k in enumerate(sites)}
    )
    order = orbit_module._numpyro_order(sites)
    assert onp.array_equal(onp.asarray(flat), order.astype(float))


def _correlated_model(precision):
    cov = onp.linalg.inv(precision)

    def model():
        x = np.stack(
            [
                numpyro.sample(k, dist.Uniform(float(a), float(b)))
                for k, a, b in zip("cab", LO, HI)  # sorted order is a, b, c
            ]
        )
        numpyro.factor(
            "loglike",
            dist.MultivariateNormal(np.asarray(X), np.asarray(cov)).log_prob(
                x
            ),
        )

    return model


def _run(h, permute=True, spy=None):
    """The toy posterior (sites c, a, b; numpyro orders them a, b, c) run
    with the Laplace mass, in numpyro's order or, wrongly, in the model's."""
    mass, chol, _ = orbit_module._laplace_mass(-h, LO, HI, X)
    order = orbit_module._numpyro_order(list("cab"))
    if not permute:
        order = onp.arange(3)
    priors = {
        k: dist.Uniform(float(a), float(b)) for k, a, b in zip("cab", LO, HI)
    }
    mcmc = _run_chains(
        _correlated_model(h),
        SETTINGS,
        dict(zip("cab", X)),
        dense_mass=True,
        priors=priors,
        inverse_mass=mass[onp.ix_(order, order)],
        jitter=chol[onp.ix_(order, order)],
        max_tree_depth=6,
        adapt_mass=False,
    )
    drawn, stats = _draws(mcmc)
    return (
        _diagnostics(list(drawn.values()))["ess_bulk"],
        int(onp.sum(stats["num_steps"])),
        mass,
    )


def test_dense_mass_reaches_the_ess_in_budget_and_its_order_matters():
    """Correlated posterior, scales 1e-2 in a unit box: the Laplace mass in
    numpyro's site order reaches ESS 100 in a few gradients per draw; the
    same matrix in the wrong order does not."""
    h = _precision()
    ess, grads, _ = _run(h)
    assert ess >= 100
    assert grads <= 300 * 2 * 12  # the gradient budget
    ess_bad, grads_bad, _ = _run(h, permute=False)
    assert grads_bad > 1.5 * grads or ess_bad < 0.5 * ess


def test_chains_start_at_the_mode_and_the_others_are_jittered(monkeypatch):
    import numpyro.infer as infer

    seen = {}

    class Spy(infer.MCMC):
        def run(self, rng_key, *args, init_params=None, **kwargs):
            seen["init"] = init_params
            return super().run(
                rng_key, *args, init_params=init_params, **kwargs
            )

    monkeypatch.setattr(infer, "MCMC", Spy)
    _, _, mass = _run(_precision())
    init = onp.stack([onp.asarray(seen["init"][k]) for k in "abc"], axis=1)
    s = (X - LO) / (HI - LO)  # the mode, in the logit coordinates of a, b, c
    mode = onp.log(s / (1 - s))[[1, 2, 0]]
    sd = onp.sqrt(onp.diag(mass))[[1, 2, 0]]
    assert onp.allclose(init[0], mode, atol=1e-6)
    gap = onp.abs(init[1] - mode)
    assert onp.all(gap > 0)  # jittered ...
    assert onp.all(gap < 2 * sd)  # ... by a fraction of the posterior width


def test_a_passed_deadline_drains_the_chains_at_once(monkeypatch):
    calls = []

    class Clock:  # the deadline passes after the start is checked
        @staticmethod
        def monotonic():
            calls.append(0)
            return 0.0 if len(calls) < 50 else 10.0

    monkeypatch.setattr("virgil.pipeline._common.time", Clock)

    def model():
        x = numpyro.sample("x", dist.Uniform(-1.0, 1.0))
        numpyro.factor("loglike", -0.5 * (x / 0.1) ** 2)
        numpyro.factor("deadline", _deadline_factor(5.0, x))

    mcmc = _run_chains(model, SETTINGS, {"x": onp.array(0.0)}, dense_mass=True)
    diverging = onp.asarray(mcmc.get_extra_fields()["diverging"])
    assert diverging.mean() > 0.5  # nearly every transition after the deadline


def test_the_clock_is_read_inside_the_compiled_function(monkeypatch):
    now = [0.0]

    class Clock:
        @staticmethod
        def monotonic():
            return now[0]

    monkeypatch.setattr("virgil.pipeline._common.time", Clock)
    alive = jax.jit(lambda x: _deadline_factor(5.0, x))
    assert float(alive(np.asarray(0.0))) == 0.0
    now[0] = 10.0  # the same compiled function, after the deadline
    assert float(alive(np.asarray(0.0))) == -np.inf


def _walled_model(half_width):
    """A unit normal with the log-density -inf outside |x| < half_width."""

    def model():
        x = numpyro.sample("x", dist.Normal(0.0, 1.0))
        numpyro.factor("wall", np.where(np.abs(x) < half_width, 0.0, -np.inf))

    return model


def test_a_jittered_start_off_the_support_is_redrawn_not_copied(monkeypatch):
    from numpyro.infer import MCMC

    seen = {}
    run = MCMC.run

    def spy(self, *args, init_params=None, **kwargs):
        seen["x"] = onp.asarray(init_params["x"])
        return run(self, *args, init_params=init_params, **kwargs)

    monkeypatch.setattr(MCMC, "run", spy)
    _run_chains(
        _walled_model(0.3),
        {**SETTINGS, "num_chains": 3, "num_warmup": 5, "num_samples": 5},
        {"x": onp.array(0.0)},
        dense_mass=False,
        jitter=onp.array([[1.0]]),
        max_tree_depth=3,
    )
    x = seen["x"]
    assert x[0] == 0.0
    assert len(set(x.tolist())) == 3  # no chain copies another's start
    assert onp.all(onp.abs(x) < 0.3)  # every start has a finite density


def test_no_finite_jittered_start_raises_instead_of_copying_the_mode():
    import pytest

    with pytest.raises(ValueError, match="No jittered start for chain 1"):
        _run_chains(
            _walled_model(1e-4),
            {**SETTINGS, "num_warmup": 5, "num_samples": 5},
            {"x": onp.array(0.0)},
            dense_mass=False,
            jitter=onp.array([[1.0]]),
            max_tree_depth=3,
        )


def test_finite_jittered_starts_are_the_seeded_draws_of_each_chain(
    monkeypatch,
):
    """With every start finite, chain k starts at 0.3 L eps[k] for the rows
    of one seeded (n, d) normal draw, as before the redraw."""
    from numpyro.infer import MCMC

    seen = {}
    run = MCMC.run

    def spy(self, *args, init_params=None, **kwargs):
        seen["x"] = onp.asarray(init_params["x"])
        return run(self, *args, init_params=init_params, **kwargs)

    monkeypatch.setattr(MCMC, "run", spy)
    _run_chains(
        _walled_model(1e3),
        {**SETTINGS, "num_chains": 3, "num_warmup": 5, "num_samples": 5},
        {"x": onp.array(0.0)},
        dense_mass=False,
        jitter=onp.array([[2.0]]),
        max_tree_depth=3,
    )
    eps = onp.random.default_rng(SETTINGS["seed"]).standard_normal((3, 1))
    assert onp.allclose(seen["x"], [0.0, 0.6 * eps[1, 0], 0.6 * eps[2, 0]])


def test_a_budget_gone_during_start_up_gives_a_flagged_token_run(monkeypatch):
    """The deadline passes after the band is entered: the start-up fallback
    runs disarmed and reports ``budget_exhausted``, instead of failing again."""
    import types

    import virgil.aliases as aliases

    ticks = []

    class Clock:  # 0 for the entry checks, then past the deadline (5.0)
        @staticmethod
        def monotonic():
            ticks.append(0)
            return 0.0 if len(ticks) < 3 else 10.0

    monkeypatch.setattr("time.monotonic", Clock.monotonic)
    monkeypatch.setattr("virgil.pipeline._common.time", Clock)
    x0 = onp.zeros(6)
    problem = types.SimpleNamespace(
        hessian=lambda x: -onp.eye(6),
        surfaces=None,
        data=None,
        cfg=None,
        dof=None,
        log_broad=None,
    )
    bounds = types.SimpleNamespace(
        lower=-onp.ones(6) * 9, upper=onp.ones(6) * 9
    )
    monkeypatch.setattr(
        aliases, "_band_target", lambda *a: (problem, bounds, x0, None)
    )
    monkeypatch.setattr(
        aliases, "_loglike", lambda s, x, *a: -0.5 * np.sum(x**2)
    )
    monkeypatch.setattr(aliases, "_physical", lambda flat: {"a": flat[:, 0]})
    monkeypatch.setattr(
        orbit_module, "_laplace_mass", lambda *a: (None, None, "clipped")
    )
    monkeypatch.setattr(
        orbit_module,
        "_band_summary",
        lambda *a: {"r_hat_max": 1.0, "ess_bulk_min": 1e9},
    )
    monkeypatch.setattr(orbit_module, "_optimum_gap", lambda *a: 0.0)
    p = types.SimpleNamespace(
        settings={**SETTINGS, "posterior_max_tree_depth": 4}
    )
    runs, real = [], orbit_module._run_chains

    def spy(model, s, start, **kw):
        runs.append((s["num_warmup"], s["num_samples"], kw["jitter"]))
        return real(model, s, start, **kw)

    monkeypatch.setattr(orbit_module, "_run_chains", spy)
    _, stats, summary = orbit_module._sample_band(p, None, [], 1, deadline=5.0)
    # The armed run failed at the start-up; the fallback is the token run.
    assert len(runs) == 2
    assert runs[0][:2] == (150, 300) and runs[0][2] is None
    assert runs[1] == (0, 8, None)
    assert onp.asarray(stats["num_steps"]).shape[-1] == 8
    assert summary["sampler"]["budget_exhausted"] is True
    assert summary["sampler"]["token_run"] is True
    assert summary["converged"] is False
