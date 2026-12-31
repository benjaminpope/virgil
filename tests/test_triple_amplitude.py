"""Triple amplitudes: correlated triangles and the bias of a modulus.

Expected values come from NumPy written out here: the binary's visibility,
the triangle-by-baseline matrix and dense covariances.
"""

import itertools

import equinox as eqx
import jax
import jax.numpy as np
import numpy as onp
import pytest

from virgil.likelihood import model_loglike, whitened_residuals
from virgil.models import BinaryModelCartesian, GaussianDisk, PointSource
from virgil.models import System
from virgil.oidata import OIData

DRA, DDEC, FLUX = 7.0, -4.0, 0.3
MAS = onp.pi / 180 / 3600 / 1000
WAVEL = 2.2e-6


def binary():
    return BinaryModelCartesian(DRA, DDEC, FLUX)


N_FRAME, SIGMA_T3, SIGMA_V2 = 2, 0.05, 0.02
WIDTH_TEL, WIDTH_BASE = 0.03, 0.02


def record(n_tel, n_frame=N_FRAME, seed=1):
    """A random array observing the binary, with offsets on the data."""
    pairs = list(itertools.combinations(range(n_tel), 2))
    rng = onp.random.default_rng(seed)
    u, v, legs, stations = [], [], [], []
    for frame in range(n_frame):
        xy = rng.uniform(-60, 60, (n_tel, 2))
        delta = onp.array([xy[b] - xy[a] for a, b in pairs])
        u.append(delta[:, 0])
        v.append(delta[:, 1])
        stations += [(a + 1, b + 1) for a, b in pairs]
        for a, b, c in itertools.combinations(range(n_tel), 3):
            start = frame * len(pairs)
            legs.append(
                [start + pairs.index(p) for p in [(a, b), (b, c), (a, c)]]
            )
    u, v, legs = onp.concatenate(u), onp.concatenate(v), onp.array(legs)
    phase = -2j * onp.pi * (u * DRA + v * DDEC) * MAS / WAVEL
    amp = onp.abs((1 + FLUX * onp.exp(phase)) / (1 + FLUX))
    triple = amp[legs].prod(axis=1)
    frames = onp.repeat(onp.arange(n_frame), len(pairs))
    n = len(legs)
    data = {
        "u": u,
        "v": v,
        "wavel": WAVEL,
        "vis": amp**2 + SIGMA_V2 * rng.standard_normal(u.size),
        "d_vis": onp.full(u.size, SIGMA_V2),
        "phi": onp.zeros(n),
        "d_phi": onp.full(n, 0.07),
        "i_cps1": legs[:, 0],
        "i_cps2": legs[:, 1],
        "i_cps3": legs[:, 2],
        "stations": onp.array(stations),
        "frame": frames,
        "mjd": 60000.0 + 2.0 * frames,
        "t3amp": {
            "value": triple + SIGMA_T3 * rng.standard_normal(n),
            "error": onp.full(n, SIGMA_T3),
        },
    }
    return data, amp, triple


def dense_loglike(n_tel, gains):
    """χ² and log-likelihood of V² and T3AMP from dense covariances."""
    data, amp, triple = record(n_tel)
    u, legs = data["u"], data["i_cps1"]
    legs = onp.stack([data[f"i_cps{k}"] for k in (1, 2, 3)], axis=1)
    n_base, n = u.size, len(legs)
    t = onp.zeros((n, n_base))
    onp.put_along_axis(t, legs, 1.0, axis=1)
    values, vectors = onp.linalg.eigh(t @ t.T / 3)
    q = vectors[:, values > 1e-9]  # the independent combinations
    sigma = onp.full(n, SIGMA_T3)

    biased = onp.sqrt(triple**2 + sigma**2)
    x = onp.concatenate(
        [
            (amp**2 - data["vis"]) / SIGMA_V2,
            q.T @ ((biased - data["t3amp"]["value"]) / sigma),
        ]
    )
    project = onp.zeros((x.size, n_base + n))
    project[:n_base, :n_base] = onp.eye(n_base)
    project[n_base:, n_base:] = q.T
    cov = onp.zeros((x.size, x.size))
    cov[:n_base, :n_base] = onp.eye(n_base)
    cov[n_base:, n_base:] = q.T @ (t @ t.T / 3) @ q
    if gains:
        modes = []  # ln|V| per baseline and frame, one column per gain
        frame, stations = data["frame"], data["stations"]
        for f in range(N_FRAME):
            for tel in range(1, n_tel + 1):
                on = (frame == f) & (stations == tel).any(axis=1)
                modes.append(WIDTH_TEL * on)
            for k in onp.flatnonzero(frame == f):
                modes.append(WIDTH_BASE * (onp.arange(n_base) == k))
        modes = onp.array(modes).T
        u_vis = 2 * amp[:, None] ** 2 * modes / SIGMA_V2
        u_t3 = (triple**2 / biased / sigma)[:, None] * (t @ modes)
        columns = project @ onp.concatenate([u_vis, u_t3])
        cov = cov + columns @ columns.T
    chi2 = x @ onp.linalg.solve(cov, x)
    log_det = onp.linalg.slogdet(cov)[1]
    log_det += onp.linalg.slogdet(q.T @ onp.diag(sigma**2) @ q)[1]
    log_det += 2 * n_base * onp.log(SIGMA_V2)
    return chi2, -0.5 * (chi2 + log_det + x.size * onp.log(2 * onp.pi))


def observed(n_tel, gains):
    data = OIData(record(n_tel)[0]).select(observables=("vis", "t3amp"))
    if gains:
        data = data.with_gains(telescope=WIDTH_TEL, baseline=WIDTH_BASE)
    return data


@pytest.mark.parametrize("gains", [False, True])
@pytest.mark.parametrize("n_tel, rank", [(4, 4), (6, 15)])
def test_matches_the_dense_covariance(n_tel, rank, gains):
    with jax.enable_x64(True):
        data = observed(n_tel, gains)
        chi2, loglike = dense_loglike(n_tel, gains)
        assert data.n_independent == data.u.size + N_FRAME * rank
        r = whitened_residuals(binary(), data)
        onp.testing.assert_allclose(np.sum(r**2), chi2, rtol=1e-9)
        onp.testing.assert_allclose(
            model_loglike(binary(), data), loglike, rtol=1e-9
        )
        # Epochs share no noise and no gain: their likelihoods add.
        parts = data.split_by_epoch()
        total = sum(model_loglike(binary(), part) for part in parts)
        onp.testing.assert_allclose(total, loglike, rtol=1e-9)


@pytest.mark.parametrize("n_tel", [4, 6])
def test_simulated_data_follow_the_likelihood(n_tel):
    data = observed(n_tel, gains=True)

    @jax.jit
    def chi2_of(key):
        drawn = data.with_model(binary(), key=key)
        return np.sum(whitened_residuals(binary(), drawn) ** 2)

    chi2 = [chi2_of(k) for k in jax.random.split(jax.random.PRNGKey(0), 2000)]
    # The sd of the mean is √(2 / (2000 n)) < 0.8 % for n ≥ 20: over 6 sd.
    assert abs(onp.mean(chi2) / data.n_independent - 1) < 0.05


def test_the_quoted_error_of_a_mean_amplitude_matches_its_scatter():
    n_frame, sigma, n_draw = 10, 0.01, 400
    halo = 0.2  # an over-resolved halo: |V| = 1 / (1 + halo) everywhere
    data = record(4, n_frame=n_frame)[0]
    triple = (1 + halo) ** -3
    data["t3amp"]["error"] = onp.full(4 * n_frame, sigma)
    # Independent equal noise on each baseline reaches its two triangles.
    t = onp.zeros((4 * n_frame, 6 * n_frame))
    legs = onp.stack([data[f"i_cps{k}"] for k in (1, 2, 3)], axis=1)
    onp.put_along_axis(t, legs, 1.0, axis=1)
    rng = onp.random.default_rng(3)
    noise = sigma * rng.standard_normal((n_draw, t.shape[1])) @ t.T / 3**0.5
    values = onp.hypot(triple, sigma) + noise
    obs = OIData(data).select(observables="t3amp")

    def loglike(flux, value):
        drawn = eqx.tree_at(lambda d: d.extras[0].values, obs, value)
        model = System(star=PointSource(), halo=GaussianDisk(1e4, flux=flux))
        return model_loglike(model, drawn)

    with jax.enable_x64(True):
        slope = jax.vmap(jax.grad(loglike), (None, 0))(halo, values)
        curve = -jax.vmap(jax.hessian(loglike), (None, 0))(halo, values)
    error = 1 / onp.sqrt(curve.mean())
    scatter = onp.std(slope / curve)  # one Newton step from the truth
    # Sampling gives the scatter to 1 / √800 = 3.5 %; 15 % is 4 sd.
    assert abs(scatter / error - 1) < 0.15


def test_three_telescopes_change_only_by_the_bias():
    data, _, triple = record(3)
    obs = OIData(data).select(observables="t3amp")
    r = (onp.hypot(triple, SIGMA_T3) - data["t3amp"]["value"]) / SIGMA_T3
    loglike = onp.sum(
        -0.5 * r**2 - onp.log(SIGMA_T3) - 0.5 * onp.log(2 * onp.pi)
    )
    assert obs.n_independent == r.size
    # The sign of a whitened residual is that of the basis, so compare squares.
    onp.testing.assert_allclose(
        whitened_residuals(binary(), obs) ** 2, r**2, rtol=2e-4
    )
    onp.testing.assert_allclose(
        model_loglike(binary(), obs), loglike, rtol=1e-5
    )
