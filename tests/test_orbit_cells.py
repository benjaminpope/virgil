"""Cells, period domain and the position-level search and evidence."""

import dataclasses
import functools
import math
import time
import types

import jax
import jax.numpy as np
import numpy as onp
import pytest
from scipy import integrate, stats
from scipy.special import logsumexp
from scipy.stats import qmc

pytest.importorskip("jaxoplanet")
pytest.importorskip("blackjax")

from virgil import _orbit_coordinates as oc  # noqa: E402
from virgil import orbit_cells as oc_cells  # noqa: E402
from virgil._precision import run_in  # noqa: E402
from virgil.aliases import alias_bands, period_cut  # noqa: E402
from virgil.mode_search import (  # noqa: E402
    Mode,
    laplace_log_evidence,
    pool_evidence,
)
from virgil.night_summaries import NightPeak, NightSummary  # noqa: E402
from virgil.orbits import KeplerOrbit  # noqa: E402

BLOCKS = ("vis",)
N_OBS = 40.0
FRAMES = onp.arange(6) * 0.02  # one night: six frames over 0.1 d
T_SS = float(onp.sum((FRAMES - FRAMES.mean()) ** 2))


def x64(test):
    """Run ``test`` in float64 (opted in locally, not globally)."""

    @functools.wraps(test)
    def wrapper(*args, **kwargs):
        with jax.enable_x64(True):
            return test(*args, **kwargs)

    return wrapper


def _state(orbit, t):
    pos = onp.stack([onp.asarray(c, float) for c in orbit.relative(t)[:2]])
    vel = onp.stack(
        [onp.asarray(c, float) for c in orbit.relative_velocity(t)[:2]]
    )
    return onp.concatenate([pos.T, vel.T], axis=1)


def _night_state(orbit, times):
    """``(K, 4)`` ``(p̂, v̂)``: the least-squares line through ``orbit``'s
    positions at the six frames of each night, as a summary fits it."""
    off = FRAMES - FRAMES.mean()
    times = onp.asarray(times, float)
    pos = _state(orbit, (times[:, None] + off).ravel())[:, :2].reshape(
        len(times), len(off), 2
    )
    return onp.concatenate(
        [pos.mean(1), onp.einsum("f,kfc->kc", off / T_SS, pos)], axis=1
    )


def _summaries(
    orbit, times, sigma=0.05, ln_f=-2.0, seed=0, sign=1.0, sigma_f=0.05
):
    """Night summaries of ``orbit``: one peak per night at the truth's
    projection plus a draw from the quoted covariance (the Gaussian a
    visibility fit gives)."""
    rng = onp.random.default_rng(seed)
    truth = _night_state(orbit, times)
    cov = onp.diag(
        [sigma**2, sigma**2, sigma**2 / T_SS, sigma**2 / T_SS, sigma_f**2]
    )
    out = []
    for t, s in zip(times, truth):
        mean = onp.append(sign * s, ln_f) + rng.multivariate_normal(
            onp.zeros(5), cov
        )
        peak = NightPeak(
            mean, cov, -30.0, onp.array([N_OBS]), onp.array([N_OBS]),
            onp.linalg.inv(cov)[None],
        )  # fmt: skip
        out.append(NightSummary(float(t), T_SS, 6, BLOCKS, (peak,), -200.0))
    return tuple(out)


def _orbit(
    period=11.3, a=8.0, ecc=0.3, inc=55.0, omega=40.0, Omega=70.0, t0=0.0
):
    return KeplerOrbit(period, 2.0, ecc, inc, omega, Omega, a, t_ref=t0)


TIMES = onp.array([0.0, 3.1, 9.7, 17.2, 31.0, 44.6, 59.3, 80.1])
LOG_B = -30.0 - 25.0  # b_k: 25 nats below a true peak (a typical floor)


def _cells(summaries, p_range):
    domain = oc_cells.period_domain(summaries, p_range=p_range)
    return domain, oc_cells.make_cells(TIMES[0], TIMES[-1], domain)


# --- domain, anchors, cells -------------------------------------------------


def test_the_period_domain_is_p_cut_to_p_max_and_p_range_overrides_it():
    s = _summaries(_orbit(), TIMES)
    d = oc_cells.period_domain(s, a_range=(1.0, 20.0))
    assert d.p_cut == pytest.approx(2 * onp.diff(TIMES).min())
    assert not d.overridden
    sigma = min(oc_cells._sigma_p(n) for n in s)
    assert d.p_max == pytest.approx(2 * onp.pi * 20.0 * onp.ptp(TIMES) / sigma)
    d2 = oc_cells.period_domain(s, p_range=(2.0, 500.0))
    assert (d2.p_cut, d2.p_max, d2.overridden) == (2.0, 500.0, True)
    with pytest.raises(ValueError, match="empty"):
        oc_cells.period_domain(s, p_range=(5.0, 5.0))


def test_a_short_circular_period_is_inside_the_new_domain_not_the_old():
    times = onp.array([0.0, 1.0, 3.2, 7.9, 12.0, 20.4])
    truth = 2.6  # d, below the old P_night = 12.6 d, above 2 dt_min = 2 d
    s = _summaries(_orbit(period=truth, ecc=0.0), times)
    d = oc_cells.period_domain(s)
    assert d.p_cut <= truth <= d.p_max
    old = period_cut(times, oc_cells.A_RANGE[1], 0.1, resolution=3.0)
    assert old > truth  # the old rule excluded it
    cells = oc_cells.make_cells(times[0], times[-1], d)
    assert any(c.p_lo <= truth <= c.p_hi for c in cells)


def test_the_period_domain_reports_its_binding_term_and_inputs():
    # nights 0.3 d apart merge: the shortest gap is 5.85 d, not 0.3 d
    times = onp.array([0.0, 0.3, 6.0, 12.0])
    d = oc_cells.period_domain(_summaries(_orbit(), times))
    assert d.binding == "2dt_min"
    assert d.p_cut == pytest.approx(2 * 5.85)
    # with no merging the floor binds at gap_days below p_floor / 2
    times = onp.array([0.0, 0.08, 5.0])
    s = _summaries(_orbit(), times)
    f = oc_cells.period_domain(s, gap_days=0.05)
    assert f.binding == "p_floor" and f.p_cut == pytest.approx(0.2)
    assert f.a_hi == oc_cells.A_RANGE[1] and f.span == pytest.approx(5.0)
    sigma = min(oc_cells._sigma_p(n) for n in s)
    assert f.sigma_min == pytest.approx(sigma)
    # the N = 0 band is P > span of the log-uniform prior
    assert f.n0_mass == pytest.approx(
        math.log(f.p_max / 5.0) / math.log(f.p_max / f.p_cut)
    )
    assert oc_cells.period_domain(s, p_range=(1.0, 9.0)).binding == "p_range"


@x64
def test_the_summary_prediction_is_the_projection_not_the_instant_state():
    # an eccentric short-period orbit: the curvature of a night's six frames
    # biases the instantaneous state by many sigma
    a, sigma = 8.0, 1e-3 * 8.0
    orbit = _orbit(period=1.5, a=a, ecc=0.5)
    s = _summaries(orbit, TIMES, sigma=sigma)
    _, _, cell = _true_cell(1.5, TIMES, s, (1.0, 400.0))
    space = _space(s, cell)
    x = _truth_chart(space, orbit, TIMES[0])
    c = space.decode(np.asarray(x))
    ti = oc.z_to_ti(c["z"])
    fit = onp.asarray(space.states(c["period"], ti, c["zeta"]))
    inst = onp.asarray(space.states_at(space.t_k, c["period"], ti, c["zeta"]))
    want = _night_state(orbit, TIMES)
    assert onp.max(onp.abs(fit[:, :2] - want[:, :2])) < sigma
    assert onp.max(onp.abs(inst[:, :2] - want[:, :2])) > 5 * sigma
    sigma_v = sigma / math.sqrt(T_SS)
    assert onp.max(onp.abs(fit[:, 2:] - want[:, 2:])) < sigma_v


def test_the_projection_is_the_weighted_least_squares_line_at_the_mean_time():
    # offsets that do not average to zero, unequal weights
    off = (-0.03, 0.0, 0.01, 0.05, 0.08)
    w = (1.0, 3.0, 0.5, 2.0, 1.5)
    night = NightSummary(0.0, 0.01, 5, BLOCKS, (), -200.0, off, w)
    proj = night.projection()
    rng = onp.random.default_rng(0)
    pos = rng.normal(size=(5, 2))  # arbitrary positions: the map is linear
    design = onp.stack([onp.ones(5), onp.array(off)], axis=1)
    sw = onp.sqrt(onp.array(w))[:, None]
    coef = onp.linalg.lstsq(design * sw, pos * sw, rcond=None)[0]
    onp.testing.assert_allclose(proj @ pos, coef, rtol=1e-10, atol=1e-12)


@x64
def test_a_single_frame_night_predicts_the_instantaneous_state():
    orbit = _orbit(period=11.3)
    s = [
        NightSummary(n.t_ref, 0.0, 1, BLOCKS, n.peaks, n.loglike_null)
        for n in _summaries(orbit, TIMES)
    ]
    _, _, cell = _true_cell(11.3, TIMES, s, (6.0, 400.0))
    space = _space(s, cell)
    c = space.decode(np.asarray(_truth_chart(space, orbit, TIMES[0])))
    ti = oc.z_to_ti(c["z"])
    onp.testing.assert_allclose(
        space.states(c["period"], ti, c["zeta"]),
        space.states_at(space.t_k, c["period"], ti, c["zeta"]),
        rtol=1e-12, atol=1e-12,
    )  # fmt: skip


def test_the_anchors_are_the_best_night_of_the_first_and_last_quarter():
    s = list(_summaries(_orbit(), TIMES))
    first, last = oc_cells.choose_anchors(s)
    assert (first, last) == (0, 7)  # one night in each quarter: that night

    def with_sigma(night, scale):
        p = night.peaks[0]
        cov = p.cov.copy()
        cov[:2, :2] *= scale
        peak = NightPeak(p.mean, cov, p.loglike, p.n, p.chi2, p.hessian)
        return NightSummary(
            night.t_ref,
            night.t_ss,
            6,
            night.blocks,
            (peak,),
            night.loglike_null,
        )

    # a second night in the first quarter with a smaller error wins
    s[1] = with_sigma(s[1], 0.25)
    assert oc_cells.choose_anchors(s)[0] == 1
    # a night with no peak never anchors
    s[7] = NightSummary(s[7].t_ref, s[7].t_ss, 6, BLOCKS, (), -200.0)
    assert oc_cells.choose_anchors(s)[1] == 6
    with pytest.raises(ValueError):
        oc_cells.choose_anchors(s[:1])


def test_the_cells_partition_the_domain_exactly_for_any_edges():
    s = _summaries(_orbit(), TIMES)
    domain, cells = _cells(s, (6.0, 400.0))
    t = TIMES[-1] - TIMES[0]
    assert [c.n for c in cells] == [b.n for b in alias_bands([0, t], (6, 400))]
    for default in (None, "moved"):
        if default:
            edges = onp.array([c.p_lo for c in cells[:-1]])
            edges = edges * onp.linspace(0.9, 1.1, len(edges))
            cells = oc_cells.make_cells(0.0, t, domain, edges)
        assert cells[0].p_hi == domain.p_max
        assert cells[-1].p_lo == domain.p_cut
        for upper, lower in zip(cells[:-1], cells[1:]):
            assert upper.p_lo == lower.p_hi
        assert sum(onp.exp(c.log_mass) for c in cells) == pytest.approx(1.0)
    # the long-period band is N = 0 and reaches P_max
    assert cells[0].n == 0 and cells[0].p_hi == domain.p_max
    with pytest.raises(ValueError, match="edges"):
        oc_cells.make_cells(0.0, t, domain, edges[::-1])


# --- the likelihood ---------------------------------------------------------


@x64
@pytest.mark.parametrize("prior", [(1.0, 9.0), (0.5, 0.5)])
@pytest.mark.parametrize("k", [5, 12, 20])
def test_the_epsilon_rule_integrates_the_night_product_exactly(k, prior):
    eps, log_w = oc_cells._eps_rule((k + 2) // 2, *prior)
    assert onp.exp(log_w).sum() == pytest.approx(1.0, rel=1e-13)
    rng = onp.random.default_rng(k)
    ra, rb = rng.uniform(0.1, 3.0, (2, k))
    prod = lambda e: onp.prod((1 - e) * ra[:, None] + e * rb[:, None], axis=0)
    exact = integrate.quad(
        lambda e: prod(onp.array([e]))[0] * stats.beta(*prior).pdf(e),
        0, 1, epsabs=0, epsrel=1e-13, limit=200,
    )[0]  # fmt: skip
    got = float(onp.sum(onp.exp(log_w) * prod(eps)))
    assert got == pytest.approx(exact, rel=1e-12)


@x64
def test_the_beta_half_rule_reproduces_the_chebyshev_mixture(monkeypatch):
    """With Beta(½, ½) the Gauss–Jacobi rule is the old Gauss–Chebyshev one."""
    s = _summaries(_orbit(), TIMES)
    monkeypatch.setattr(oc_cells, "EPS_PRIOR", (0.5, 0.5))
    cat = oc_cells._Catalogue(s, LOG_B)
    n = (len(s) + 2) // 2
    cheb = onp.sin((2 * onp.arange(1, n + 1) - 1) * onp.pi / (4 * n)) ** 2
    assert onp.allclose(onp.sort(cat.eps), cheb, rtol=1e-12, atol=0)
    assert onp.allclose(onp.exp(cat.log_w_eps), 1.0 / n, rtol=1e-12)


@x64
def test_the_mixture_and_its_inlier_count_match_quadrature_under_beta_1_9():
    s = _summaries(_orbit(), TIMES)
    cat = oc_cells._Catalogue(s, LOG_B)
    a, b = oc_cells.EPS_PRIOR
    cat64 = cat.cast(np.float64)
    ln_s = np.zeros(len(cat.n[0]))
    pv = np.asarray(onp.random.default_rng(1).normal(size=(len(s), 4)))
    got, got_n = oc_cells._log_mixture(
        cat64, ln_s, 0.0, pv, -1.0, np.float64, inliers=True
    )
    log_b = onp.asarray(cat.log_b)
    z = onp.zeros(
        2
    )  # per sign: ∫ Beta Π_k night_k, and ∫ Beta Π_k night_k Σ_k r_k
    zn = onp.zeros(2)
    for i, sign in enumerate((1.0, -1.0)):
        st = np.concatenate([sign * pv, np.full((len(s), 1), -1.0)], axis=1)
        ak = onp.asarray(
            jax.scipy.special.logsumexp(
                oc_cells._peak_terms(cat64, ln_s, 0.0, st, np.float64), axis=1
            )
        )

        def night(e):
            return (1 - e) * onp.exp(ak) + e * onp.exp(log_b)

        def dens(e):
            return stats.beta(a, b).pdf(e)

        z[i] = integrate.quad(
            lambda e: onp.prod(night(e)) * dens(e),
            0,
            1,
            epsabs=0,
            epsrel=1e-12,
        )[0]
        zn[i] = integrate.quad(
            lambda e: onp.prod(night(e))
            * onp.sum((1 - e) * onp.exp(ak) / night(e))
            * dens(e),
            0, 1, epsabs=0, epsrel=1e-12,
        )[0]  # fmt: skip
    assert float(got) == pytest.approx(onp.log(z.sum() / 2), rel=1e-10)
    assert float(got_n) == pytest.approx(zn.sum() / z.sum(), rel=1e-9)


@x64
def test_the_floor_is_the_expected_epsilon_power():
    a, b = oc_cells.EPS_PRIOR
    for k in (5, 12, 20):
        direct = integrate.quad(
            lambda e: e**k * stats.beta(a, b).pdf(e), 0, 1, epsrel=1e-13
        )[0]
        got = oc_cells._ln_beta(a + k, b) - oc_cells._ln_beta(a, b)
        assert math.exp(got) == pytest.approx(direct, rel=1e-10)


@x64
def test_a_peak_term_is_the_gaussian_convolved_with_the_between_night_jitter():
    s = _summaries(_orbit(), TIMES)
    cat = oc_cells._Catalogue(s, LOG_B).cast(np.float64)
    state = onp.asarray(cat.mean[:, 0]) + onp.random.default_rng(1).normal(
        size=(len(TIMES), 5)
    ) * onp.array([0.3, 0.3, 2.0, 2.0, 0.3])
    for jitter in (0.0, 0.2):
        got = onp.asarray(
            oc_cells._peak_terms(
                cat, np.zeros(1), jitter, np.asarray(state), np.float64
            )
        )[:, 0]
        for k, night in enumerate(s):
            p = night.peaks[0]
            # the between-night jitter: one offset of the position, none on v
            cov = p.cov + onp.diag([jitter**2] * 2 + [0.0] * 3)
            # ln L_j (N(d; 0, Σ_total) / N(0; 0, Σ_data)) with unit scale
            want = (
                p.loglike
                + stats.multivariate_normal(onp.zeros(5), cov).logpdf(
                    state[k] - p.mean
                )
                - stats.multivariate_normal(onp.zeros(5), p.cov).logpdf(
                    onp.zeros(5)
                )
            )
            assert got[k] == pytest.approx(want, abs=1e-6)


@x64
def test_a_night_without_a_peak_has_a_finite_gradient():
    s = list(_summaries(_orbit(), TIMES))
    s[3] = NightSummary(s[3].t_ref, s[3].t_ss, 6, BLOCKS, (), -200.0)
    domain, cells = _cells(tuple(s), (6.0, 400.0))
    space = oc_cells._Space(
        oc_cells._Catalogue(s, LOG_B), cells[2], 0.0,
        TIMES - TIMES[0], (1.0, 30.0), 0.9, 1e-4, 0.0, np.float64,
    )  # fmt: skip
    x = space.sample(jax.random.key(0), 4)[0]
    g = jax.grad(space.loglike)(x)
    assert onp.all(onp.isfinite(onp.asarray(g)))


def _space(summaries, cell, dtype=np.float64, log_b=LOG_B):
    return oc_cells._Space(
        oc_cells._Catalogue(summaries, log_b),
        cell,
        0.0,
        onp.array([n.t_ref for n in summaries]) - summaries[0].t_ref,
        (1.0, 30.0),
        0.9,
        1e-4,
        0.0,
        dtype,
    )


@pytest.mark.integration
@x64
def test_the_prior_through_the_cells_is_the_declared_prior():
    s = _summaries(_orbit(), TIMES)
    domain, cells = _cells(s, (6.0, 400.0))
    rng = onp.random.default_rng(0)
    n = 40000
    mass = onp.array([onp.exp(c.log_mass) for c in cells])
    which = rng.choice(len(cells), size=n, p=mass)
    keys = jax.random.split(jax.random.key(1), len(cells))
    draws = {k: [] for k in ("ln_p", "cos_inc", "ln_a", "ecc", "ln_f", "ln_s")}
    for i, cell in enumerate(cells):
        m = int((which == i).sum())
        if not m:
            continue
        space = _space(s, cell)
        c = space.decode(space.sample(keys[i], m))
        inv = oc.invariants(c["period"], c["z"], c["zeta"])
        draws["ln_p"] += list(onp.log(onp.asarray(c["period"])))
        draws["cos_inc"] += list(onp.asarray(inv["cos_inc"]))
        draws["ln_a"] += list(onp.log(onp.asarray(inv["a"])))
        draws["ecc"] += list(onp.asarray(inv["ecc"]))
        draws["ln_f"] += list(onp.asarray(c["ln_f"]))
        draws["ln_s"] += list(onp.asarray(c["ln_s"])[:, 0])
    uniform = {
        "ln_p": (onp.log(6.0), onp.log(400.0)),
        "cos_inc": (-1.0, 1.0),
        "ln_a": (0.0, onp.log(30.0)),
        "ecc": (0.0, 0.9),
        "ln_f": (onp.log(1e-4), 0.0),
        "ln_s": (-onp.log(10.0), onp.log(10.0)),
    }
    for name, (lo, hi) in uniform.items():
        x = onp.asarray(draws[name])
        assert stats.kstest(x, stats.uniform(lo, hi - lo).cdf).pvalue > 1e-3, (
            name
        )


@x64
def test_the_eccentricity_chart_density_integrates_to_the_disc_measure():
    # density at the origin is 1/π, and the radial integral is 1 (the chart's
    # ζ prior is uniform on the disc, 2:1 covered by k + ih = ζ²)
    s = _summaries(_orbit(), TIMES)
    _, cells = _cells(s, (6.0, 400.0))
    space = _space(s, cells[2])
    base = onp.zeros(space.d)

    def density(r):
        x = np.asarray(base).at[6].set(r)
        return float(
            np.exp(space.logprior(x) - space.logprior(np.asarray(base)))
        )

    total = integrate.quad(lambda r: density(r) * 2 * onp.pi * r, 0, onp.inf)[
        0
    ]
    assert total == pytest.approx(onp.pi, rel=1e-6)


@x64
def test_the_evidence_agrees_between_campbell_and_the_new_coordinates():
    """Z = E_prior[L] by Sobol quadrature in Campbell elements and in
    ``(ln P, z, ζ)``, on a low-dimensional toy (three nights, scales and flux
    fixed): the maps and priors are the same measure."""
    sigma, n = 4.0, 2**17
    nights = TIMES[[0, 2, 5]]
    s = _summaries(_orbit(), nights, sigma=sigma)
    cell = oc_cells.Cell(0, 20.0, 60.0, 0.0)
    cat = oc_cells._Catalogue(s, LOG_B).cast(np.float64)
    zero = np.zeros(1)
    ln_f = float(s[0].peaks[0].mean[4])

    def ln_like(pv):
        return jax.vmap(
            lambda q: oc_cells._log_mixture(
                cat, zero, 0.0, q, ln_f, np.float64
            )
        )(pv)

    # new coordinates: (ln P, y_z, w_a, y_ζ) from a Sobol cube
    space = oc_cells._Space(
        oc_cells._Catalogue(s, LOG_B), cell, 0.0, nights - nights[0],
        (1.0, 30.0), 0.9, 1e-4, 0.0, np.float64,
    )  # fmt: skip
    u = qmc.Sobol(8, scramble=True, seed=1).random(n)
    clip = lambda v: onp.clip(v, 1e-12, 1 - 1e-12)  # noqa: E731
    ppf = stats.norm.ppf
    logit = lambda v: onp.log(clip(v) / (1 - clip(v)))  # noqa: E731
    disc = onp.sqrt(u[:, 6])
    zeta_c = onp.stack(
        [
            disc * onp.cos(2 * onp.pi * u[:, 7]),
            disc * onp.sin(2 * onp.pi * u[:, 7]),
        ],
        1,
    )
    x = onp.concatenate(
        [
            logit(u[:, :1]), ppf(clip(u[:, 1:5])), logit(u[:, 5:6]),
            zeta_c / onp.sqrt(1 - onp.sum(zeta_c**2, 1, keepdims=True)),
            onp.zeros((n, 1)), onp.zeros((n, 1)),
        ],
        axis=1,
    )  # fmt: skip
    # the y_z coordinates need 4 normals and w_a one uniform: columns above
    # use u[:, 1:5] for y_z, u[:, 5] for w_a; w_f and w_s are fixed (ln f
    # replaced by the peak's)
    c = space.decode(np.asarray(x))
    ti = oc.z_to_ti(c["z"])
    pv = jax.vmap(space.states)(c["period"], np.stack(ti, axis=-1), c["zeta"])
    new = onp.asarray(ln_like(pv))
    # Campbell elements from a Sobol cube
    v = qmc.Sobol(7, scramble=True, seed=2).random(n)
    period = onp.exp(onp.log(20.0) + onp.log(3.0) * v[:, 0])
    orbit = KeplerOrbit(
        period, v[:, 1] * period, 0.9 * v[:, 2],
        onp.degrees(onp.arccos(2 * v[:, 3] - 1)),
        360 * v[:, 4], 360 * v[:, 5],
        onp.exp(onp.log(30.0) * v[:, 6]),
    )  # fmt: skip
    t = onp.asarray(nights, float) - nights[0]
    pos, vel = jax.vmap(
        lambda o: jax.jvp(
            lambda tt: np.stack(o._relative(tt)[:2]),
            (np.asarray(t),),
            (np.ones(len(t)),),
        )
    )(orbit)
    campbell = onp.asarray(
        ln_like(
            np.concatenate([pos.transpose(0, 2, 1), vel.transpose(0, 2, 1)], 2)
        )
    )
    ln_z = lambda ll: onp.log(onp.mean(onp.exp(ll - ll.max()))) + ll.max()  # noqa: E731
    # Campbell's periastron time is uniform over the period; the new path's
    # is the anchor's mean anomaly: both uniform, equal measures
    err = (
        lambda ll: onp.std(onp.exp(ll - ll.max()))
        / onp.sqrt(n)
        / onp.mean(  # noqa: E731
            onp.exp(ll - ll.max())
        )
    )
    tol = 4 * onp.hypot(err(new), err(campbell))
    assert abs(ln_z(new) - ln_z(campbell)) < max(tol, 0.02)


# --- the search and the evidence ------------------------------------------------


def _true_cell(period, times, s, p_range):
    domain = oc_cells.period_domain(s, p_range=p_range)
    cells = oc_cells.make_cells(times[0], times[-1], domain)
    return domain, cells, [c for c in cells if c.p_lo <= period <= c.p_hi][0]


def _two_season_times(rng, k=8):
    """``k`` nights in two seasons a year apart (about 30 d each)."""
    n1 = k // 2
    return onp.sort(
        onp.r_[rng.uniform(0, 30, n1), 365.0 + rng.uniform(0, 30, k - n1)]
    ).round(3)


def _truth_chart(space, orbit, t_anchor, ln_f=-2.0):
    """The chart vector of ``orbit`` (``y_z`` at unit radius; the radius is
    free: the likelihood depends on its direction only)."""
    z, zeta = (onp.asarray(a, float) for a in oc.campbell_to_coordinates(
        orbit, t_anchor
    ))  # fmt: skip
    la = onp.log(space.a_range[0])
    da = onp.log(space.a_range[1] / space.a_range[0])

    def logit(u):
        return onp.log(u) - onp.log1p(-u)

    u_p = (onp.log(float(orbit.period)) - float(space.ln_lo)) / float(
        space.ln_hi - space.ln_lo
    )
    a = float(oc.semimajor(z))
    x = onp.zeros(space.d)
    x[0] = logit(u_p)
    x[1:5] = z / onp.linalg.norm(z)
    x[5] = logit((onp.log(a) - la) / da)
    x[6:8] = zeta / onp.sqrt(space.e_max - (zeta**2).sum())
    x[8] = logit(1.0 - ln_f / space.ln_f_floor)
    return x


def _truth_distance2(fit, orbit, t_anchor):
    """Squared Mahalanobis distance from the nearest mode to the truth (over
    the target's symmetry images, the radius of ``y_z`` set to the mode's)."""
    xt = _truth_chart(fit.space, orbit, t_anchor)
    images = [onp.eye(fit.space.d)] + oc_cells._symmetry_images(fit.space.d)
    best = onp.inf
    for m in fit.modes:
        for g in images:
            x = g @ xt
            x[1:5] *= onp.linalg.norm(m.x[1:5])
            r = m.x - x
            best = min(best, float(r @ onp.linalg.solve(m.cov, r)))
    return best


@x64
def test_the_symmetry_images_leave_the_target_invariant():
    """At points where the likelihood dominates (the truth and small steps
    from it, every night labelled an inlier), not at prior draws, where every
    night sits at the outlier floor and any prior-preserving map would pass."""
    orbit = _orbit()
    s = _summaries(orbit, TIMES)
    _, cells = _cells(s, (6.0, 400.0))
    space = _space(s, [c for c in cells if c.p_lo <= 11.3 <= c.p_hi][0])
    images = oc_cells._symmetry_images(space.d)
    assert len(images) == 15
    xt = _truth_chart(space, orbit, TIMES[0])
    xt[1:5] *= onp.sqrt(3.0)
    rng = onp.random.default_rng(0)
    x = xt + 1e-4 * rng.standard_normal((6, space.d))  # the period is a needle
    target = jax.jit(jax.vmap(oc_cells._target, in_axes=(0, None)))
    labels = jax.vmap(oc_cells._labels, in_axes=(0, None))(x, space)
    assert onp.all(onp.asarray(labels) >= 0)
    base = onp.asarray(target(x, space))
    floor = LOG_B * len(TIMES)
    assert onp.all(base > floor + 50.0)
    for g in images:
        moved = onp.asarray(target(x @ np.asarray(g).T, space))
        onp.testing.assert_allclose(moved, base, rtol=1e-10, atol=1e-10)


@x64
def test_a_failed_cell_makes_the_probabilities_undefined(monkeypatch):
    s = _summaries(_orbit(), TIMES, sigma=0.3)
    domain, cells = _cells(s, (60.0, 400.0))
    real = oc_cells.position_leg

    def leg(summaries, log_outlier, cell, key, **kw):
        fit = types.SimpleNamespace(
            cell=cell, log_z=0.0, log_z_error=0.0, modes=[], draws=None,
            at_floor=cell.n == cells[1].n, plan=None,
        )  # fmt: skip
        fit.failed, fit.unreliable, fit.nonfinite = fit.at_floor, False, False
        fit.log_l_sup = 0.0
        return fit

    monkeypatch.setattr(oc_cells, "position_leg", leg)
    out = oc_cells.position_cells(
        s, domain, jax.random.key(0), log_outlier=onp.full(len(TIMES), LOG_B),
        jitter=0.0,
    )  # fmt: skip
    assert out.failed.sum() == 1 and onp.all(onp.isnan(out.p_pos))
    assert real is not leg


@x64
def test_the_scale_start_is_the_conditional_mle_per_block_of_the_inliers():
    """Two error blocks at different χ² / n: the start's ``ln s`` is
    ``½ ln(Σχ² / Σn)`` of each block over the nights it is given (here
    ``-ln c_g``), not a value pooled across blocks."""
    lnc = onp.array([0.7, -1.2])
    s = tuple(
        dataclasses.replace(
            night,
            blocks=("vis", "phi"),
            peaks=(
                dataclasses.replace(
                    night.peaks[0],
                    n=onp.full(2, N_OBS),
                    chi2=N_OBS * onp.exp(-2 * lnc),
                    hessian=onp.tile(night.peaks[0].hessian, (2, 1, 1)) / 2,
                ),
            ),
        )
        for night in _summaries(_orbit(), TIMES, seed=2)
    )
    space = _space(s, _cells(s, (9.0, 14.0))[1][0])
    keep = onp.arange(len(TIMES)) != 3  # the sums run over a subset of nights
    chi2 = onp.asarray(space.cat.chi2[keep, 0]).sum(0)
    n = onp.asarray(space.cat.n[keep, 0]).sum(0)
    x = oc_cells._chart_from(
        space, np.zeros(3), onp.array([1.0, 2.0, 0.5, 0.3]), -2.0, chi2, n
    )
    onp.testing.assert_allclose(space.decode(x)["ln_s"], -lnc, atol=1e-6)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_one_frame_carries_no_velocity_penalty(dtype):
    # a 1 uas position and no velocity: the velocity precision is zero
    sigma = 1e-3
    hess = onp.diag([sigma**-2, sigma**-2, 0.0, 0.0, 400.0])
    peak = NightPeak(
        onp.array([3.0, 4.0, 0.0, 0.0, -2.0]), onp.linalg.pinv(hess), -30.0,
        onp.array([N_OBS]), onp.array([N_OBS]), hess[None],
    )  # fmt: skip
    night = NightSummary(0.0, 0.0, 1, BLOCKS, (peak,), -200.0)
    with run_in(dtype):
        cat = oc_cells._Catalogue((night,), LOG_B).cast(dtype)
        zero = np.zeros(len(cat.blocks), dtype)

        def term(velocity):
            state = np.array([[3.0, 4.0, velocity, velocity, -2.0]], dtype)
            return float(
                oc_cells._peak_terms(cat, zero, 0.0, state, dtype)[0, 0]
            )

        tol = 1e-6 if dtype == "float64" else 0.0
        assert abs(term(20.0) - term(0.0)) <= tol


@pytest.mark.integration
@pytest.mark.acceptance
def test_the_position_fit_runs_in_float32():
    rng = onp.random.default_rng(3)
    times = _two_season_times(rng, 6)
    orbit = _orbit(period=11.3, a=6.0, ecc=0.0)
    s = _summaries(orbit, times, sigma=0.3)
    _, _, cell = _true_cell(11.3, times, s, (9.0, 14.0))
    fit = oc_cells.position_leg(
        s, onp.full(len(times), LOG_B), cell, jax.random.key(0),
        t_anchor=times[0], t_nights=times, n_is=1024, dtype="float32",
    )  # fmt: skip
    assert fit.draws.dtype == onp.float32 and onp.isfinite(fit.log_z)
    assert not fit.at_floor


@pytest.mark.integration
@x64
@pytest.mark.acceptance
def test_the_position_evidence_of_a_tiny_case_matches_prior_importance(
    monkeypatch,
):
    """K = 3 nights, a circular orbit (``e_max`` -> 1e-6): the search and
    defensive evidence of the cell against 2**20 plain draws from its prior."""
    times = onp.array([0.0, 4.1, 9.3])
    orbit = _orbit(period=11.3, a=6.0, ecc=0.0)
    s = _summaries(orbit, times, sigma=0.9, seed=2)
    domain = oc_cells.period_domain(s, p_range=(8.0, 14.0))
    cells = oc_cells.make_cells(times[0], times[-1], domain)
    cell = [c for c in cells if c.p_lo <= 11.3 <= c.p_hi][0]
    log_b = onp.full(3, LOG_B)
    seen = {}
    real_mixture = oc_cells.DefensiveMixture

    def spy(modes, *args, **kwargs):
        seen["modes"], seen["images"] = len(modes), len(kwargs["images"])
        return real_mixture(modes, *args, **kwargs)

    monkeypatch.setattr(oc_cells, "DefensiveMixture", spy)
    fit = oc_cells.position_leg(
        s, log_b, cell, jax.random.key(0), t_anchor=times[0], t_nights=times,
        e_max=1e-6, n_is=20000, posterior_draws=False,
    )  # fmt: skip
    # the tolerance below (about 2 nats at this ESS) cannot tell a search from
    # none, nor dropped images (importance weights are exact either way): check
    # that the mixture has the modes and the 15 images of the symmetry group
    assert seen["modes"] >= 1 and seen["images"] == 15
    space = oc_cells._Space(
        oc_cells._Catalogue(s, log_b), cell, times[0], times - times[0],
        oc_cells.A_RANGE, 1e-6, oc_cells.FLUX_FLOOR, 0.0, np.float64,
    )  # fmt: skip
    ll = jax.jit(jax.vmap(space.loglike))
    # log_l_sup is the largest ln L at the modes and the importance draws
    seen_l = [float(space.loglike(m.x)) for m in fit.modes]
    seen_l.append(float(onp.max(onp.asarray(ll(np.asarray(fit.x_is))))))
    assert abs(fit.log_l_sup - max(seen_l)) < 1e-6 * (1 + abs(max(seen_l)))
    assert fit.log_l_sup >= fit.log_z
    chunks = [
        onp.asarray(ll(space.sample(jax.random.key(10 + i), 2**15)))
        for i in range(32)
    ]
    ref = onp.concatenate(chunks)
    lz = onp.log(onp.mean(onp.exp(ref - ref.max()))) + ref.max()
    w = onp.exp(ref - ref.max())
    ess = w.sum() ** 2 / (w**2).sum()
    err = onp.sqrt(1 / ess)
    assert abs(fit.log_z - lz) < 4 * onp.hypot(fit.log_z_error, err) + 0.02


@x64
@pytest.mark.parametrize(
    "e_max, y_zeta",
    [
        (1e-6, (2e-9, 3e-9)),
        (oc_cells.E_MAX, (2e-9, 3e-9)),
        (oc_cells.E_MAX, (0.6, -0.4)),
    ],
)
def test_the_likelihood_derivatives_match_finite_differences(e_max, y_zeta):
    """The autodiff gradient of ``ln L`` and its Hessian in ``(w_P, y_ζ)``,
    velocities included, match central differences, at ``ζ ≈ 0`` (where
    near-circular modes sit; through ``M_a = arg ζ²`` the Hessian was rounding
    noise of order 10³) and at ``e ≈ 0.3``."""
    times = onp.array([0.0, 4.1, 9.3])
    s = _summaries(
        _orbit(period=11.3, a=6.0, ecc=0.0), times, sigma=0.9, seed=2
    )
    domain = oc_cells.period_domain(s, p_range=(8.0, 14.0))
    cell = [
        c
        for c in oc_cells.make_cells(times[0], times[-1], domain)
        if c.p_lo <= 11.3 <= c.p_hi
    ][0]
    catalogue = oc_cells._Catalogue(s, onp.full(3, LOG_B))
    space = oc_cells._Space(
        catalogue,
        cell,
        times[0],
        times - times[0],
        oc_cells.A_RANGE,
        e_max,
        oc_cells.FLUX_FLOOR,
        0.0,
        np.float64,
    )
    # near the cell's best mode (P = 11.5 d), every night an inlier
    x = np.array([0.59, 1.53, 0.58, 0.48, -0.3, -0.41, 0.0, 0.0, 1.3, 0.02])
    x = x.at[6:8].set(np.array(y_zeta))
    assert float(space.loglike(x)) > 3 * LOG_B + 10.0
    idx = [0, 6, 7]
    step, eye = 1e-3, onp.eye(space.d)

    def f(dx):
        return float(space.loglike(x + step * dx))

    grad_fd = [(f(eye[i]) - f(-eye[i])) / (2 * step) for i in idx]
    hess_fd = onp.array(
        [
            [
                (
                    f(eye[i] + eye[j])
                    - f(eye[i] - eye[j])
                    - f(eye[j] - eye[i])
                    + f(-eye[i] - eye[j])
                )
                / (4 * step**2)
                for j in idx
            ]
            for i in idx
        ]
    )
    grad = onp.asarray(jax.grad(space.loglike)(x))[idx]
    hess = onp.asarray(jax.hessian(space.loglike)(x))[onp.ix_(idx, idx)]
    scale = abs(hess_fd).max()
    onp.testing.assert_allclose(
        grad, grad_fd, rtol=1e-4, atol=1e-5 * abs(onp.array(grad_fd)).max()
    )
    onp.testing.assert_allclose(
        hess, hess_fd, rtol=1e-3, atol=1e-3 * scale + 1e-7
    )


# --- review hardening ---------------------------------------------------------


def test_the_anchors_differ_and_need_two_nights_with_a_peak():
    s = list(_summaries(_orbit(), TIMES))
    empty = lambda n: NightSummary(n.t_ref, n.t_ss, 6, BLOCKS, (), -200.0)  # noqa: E731
    # peaks only in the first quarter, the best of them the later night
    few = [s[0], s[1]] + [empty(n) for n in s[2:]]
    few[1] = NightSummary(
        s[1].t_ref, s[1].t_ss, 6, BLOCKS, s[1].peaks, s[1].loglike_null
    )
    first, last = oc_cells.choose_anchors(few)
    assert first != last and {first, last} == {0, 1}
    with pytest.raises(ValueError, match="two nights"):
        oc_cells.choose_anchors([s[0]] + [empty(n) for n in s[1:]])
    with pytest.raises(ValueError, match="two nights"):
        oc_cells.period_domain(
            [s[0]] + [empty(n) for n in s[1:]],
        )


def _without_rescaling(night):
    p = night.peaks[0]
    peak = NightPeak(
        p.mean, p.cov, p.loglike, p.n, p.chi2, p.hessian, rescalable=False
    )
    return NightSummary(
        night.t_ref,
        night.t_ss,
        night.n_frames,
        BLOCKS,
        (peak,),
        night.loglike_null,
    )


@x64
def test_gains_and_offsets_fix_the_error_scale_at_one():
    s = tuple(_without_rescaling(n) for n in _summaries(_orbit(), TIMES))
    domain, cells = _cells(s, (6.0, 400.0))
    prior = oc_cells.outlier_prior(domain, n=2**14)
    b = oc_cells.outlier_log_density(s, prior)  # no NotImplementedError
    assert onp.all(onp.isfinite(b))
    space = oc_cells._Space(
        oc_cells._Catalogue(s, b), cells[2], 0.0, TIMES - TIMES[0],
        (1.0, 30.0), 0.9, 1e-4, 0.0, np.float64,
    )  # fmt: skip
    c = space.decode(space.sample(jax.random.key(0), 8))
    assert onp.all(onp.asarray(c["ln_s"]) == 0.0)


@x64
def test_the_velocity_marginal_of_the_outlier_prior_integrates_the_velocity():
    # ∫ π(p, v) d²v on a (ln|v|, ψ) grid equals the position-only density
    s = _summaries(_orbit(), TIMES)
    domain, _ = _cells(s, (6.0, 400.0))
    prior = oc_cells.outlier_prior(domain, n=2**14)
    mean = onp.array([[3.0, -2.0, 0.0, 0.0, -1.0]])
    lv = onp.linspace(-12.0, 4.0, 101)
    psi = onp.linspace(-onp.pi, onp.pi, 73)
    lvg, psig = onp.meshgrid(lv, psi, indexing="ij")
    ang = psig + onp.arctan2(mean[0, 1], mean[0, 0])
    grid = onp.tile(mean, (lvg.size, 1))
    grid[:, 2] = (onp.exp(lvg) * onp.cos(ang)).ravel()
    grid[:, 3] = (onp.exp(lvg) * onp.sin(ang)).ravel()
    dens = onp.exp(prior.log_density(grid)).reshape(lvg.shape)
    # d²v = |v|² d ln|v| dψ; the density carries π(f), common to both sides
    total = onp.trapezoid(
        onp.trapezoid(dens * onp.exp(2 * lvg), psi, axis=1), lv
    )
    marginal = float(onp.exp(prior.log_density(mean, velocity=False))[0])
    assert total == pytest.approx(marginal, rel=0.05)


@x64
@pytest.mark.parametrize("sigma_f", [0.01, 0.05, 0.5])
def test_the_flux_box_integral_matches_quadrature_and_is_finite_everywhere(
    sigma_f,
):
    s = _summaries(_orbit(), TIMES)
    domain, _ = _cells(s, (6.0, 400.0))
    prior = oc_cells.outlier_prior(domain, n=2**10)
    ell = prior.ln_f_floor
    for m in (ell - 0.1, ell, ell + 0.01, -1.0, -0.02, 0.0, 0.03, 0.3):
        got = float(prior.log_flux_box(m, sigma_f))
        assert onp.isfinite(got)
        want, _ = integrate.quad(
            lambda x: stats.norm.pdf(x, m, sigma_f) / -ell,
            ell, 0.0, points=[min(max(m, ell), 0.0)], epsabs=0, epsrel=1e-12,
        )  # fmt: skip
        if want > 1e-300:
            assert onp.exp(got) == pytest.approx(want, rel=1e-8)
    # far from both ends the integral is the old box value: continuity
    assert float(prior.log_flux_box(-3.0, 0.01)) == pytest.approx(
        -math.log(-ell), abs=1e-12
    )


@x64
@pytest.mark.integration
def test_a_night_with_an_observed_flux_above_one_fits_without_error():
    s = _summaries(_orbit(), TIMES, ln_f=0.05)  # truth ln f above 0
    assert any(n.peaks[0].mean[4] > 0 for n in s)
    domain, cells = _cells(s, (9.0, 14.0))
    prior = oc_cells.outlier_prior(domain, n=2**14)
    b = oc_cells.outlier_log_density(s, prior)
    assert onp.all(onp.isfinite(b))
    cell = next(c for c in cells if c.p_lo <= 11.3 <= c.p_hi)
    fit = oc_cells.position_leg(
        s, b, cell, jax.random.key(0), t_anchor=TIMES[0], t_nights=TIMES,
        n_is=256, posterior_draws=False,
    )  # fmt: skip
    assert onp.isfinite(fit.log_z)


# --- the search plan -----------------------------------------------------------


@x64
def test_above_the_set_budget_every_span_pair_is_kept(monkeypatch):
    """The pair that spans the inliers pins the period: it is never sampled
    away (design 6.1), and each pair of nights has interior triplet fills."""
    s = _summaries(_orbit(), TIMES)
    _, cells = _cells(s, (6.0, 400.0))
    space = _space(s, cells[2])
    monkeypatch.setattr(oc_cells, "N_SET_MAX", 10)
    plan = oc_cells.search_plan(space, jax.random.key(0))
    nights, w = onp.asarray(plan["nights"]), onp.asarray(plan["w"])
    is_pair = onp.all(w[:, 2] == 0.0, axis=(1, 2))
    pairs = {(int(a), int(b)) for a, b, _ in nights[is_pair]}
    k = len(TIMES)
    assert pairs == {(a, b) for a in range(k) for b in range(a + 1, k)}
    trips = {tuple(int(i) for i in n) for n in nights[~is_pair]}
    assert all(a < c < b for a, c, b in trips)
    spans = {(a, b) for a, _, b in trips}
    assert spans == {(a, b) for a in range(k) for b in range(a + 2, k)}


@x64
def test_the_ln_p_grid_is_sized_by_the_widest_set_span():
    """``⌈K_COH Δ ν_w⌉ + 1`` nodes: a set spanning twice the anchor baseline
    still has ``K_COH`` nodes per cycle."""
    s = _summaries(_orbit(), TIMES)
    _, cells = _cells(s, (6.0, 400.0))
    space = _space(s, cells[2])
    t = TIMES[-1] - TIMES[0]
    wide = oc_cells.search_plan(space, nu_width=2.0 / t)
    narrow = oc_cells.search_plan(space, nu_width=1.0 / t)
    assert len(narrow["grid"]) == oc_cells.K_COH + 1
    assert len(wide["grid"]) == 2 * oc_cells.K_COH + 1


@pytest.mark.integration
@x64
def test_a_large_orbit_without_a_rescalable_scale_still_finds_the_true_mode():
    """Gains and offsets, ``a = 25`` mas: the old ridge-inclusive cut removed
    every true set (ln Z biased by -100 nats, no flag)."""
    rng = onp.random.default_rng(0)
    times = _two_season_times(rng)
    orbit = _orbit(period=11.3, a=25.0, ecc=0.0)
    s = tuple(
        _without_rescaling(n)
        for n in _summaries(orbit, times, sigma=25e-3, seed=1)
    )
    _, _, cell = _true_cell(11.3, times, s, (9.0, 14.0))
    fit = oc_cells.position_leg(
        s, onp.full(len(times), LOG_B), cell, jax.random.key(0),
        t_anchor=times[0], t_nights=times, n_is=4000, posterior_draws=False,
    )  # fmt: skip
    assert not fit.at_floor and fit.evidence.ess > 100
    assert fit.modes[0].n_inliers > len(times) - 0.5
    # the evidence is the true mode's (the cut bug gave -80 nats from it)
    laplace = laplace_log_evidence(fit.modes[0])
    assert abs(fit.log_z - laplace) < 3.0


# --- failure paths and robustness ----------------------------------------------


@pytest.mark.integration
@x64
def test_an_eccentric_orbit_with_a_decoy_night_finds_the_true_mode_first():
    """``e = 0.5``, and on one night a false peak 6 nats above the true one."""
    rng = onp.random.default_rng(0)
    times = _two_season_times(rng)
    orbit = _orbit(period=11.3, a=8.0, ecc=0.5)
    s = list(_summaries(orbit, times, sigma=25e-3, seed=0))
    true = s[3].peaks[0]
    mean = true.mean.copy()
    mean[:2] = -mean[:2]  # the point-reflected sidelobe
    decoy = NightPeak(
        mean, true.cov, true.loglike + 6.0, true.n, true.chi2, true.hessian
    )
    s[3] = dataclasses.replace(s[3], peaks=(decoy, true))
    s = tuple(s)
    _, _, cell = _true_cell(11.3, times, s, (9.0, 14.0))
    fit = oc_cells.position_leg(
        s,
        onp.full(len(times), LOG_B),
        cell,
        jax.random.key(0),
        t_anchor=times[0],
        t_nights=times,
        n_is=4000,
        posterior_draws=False,
    )
    assert fit.modes and not fit.at_floor and not fit.nonfinite
    best = types.SimpleNamespace(space=fit.space, modes=fit.modes[:1])
    d2 = _truth_distance2(best, orbit, times[0])
    # limit: statistical: d2 of one right mode is chi-squared with d - 1
    # degrees of freedom (the radial direction is projected out), p = 1e-4.
    assert d2 < stats.chi2.isf(1e-4, fit.space.d - 1)
    # limit: science: a count of nights, 8 when the true peak is chosen on the
    # decoy night and 7 when it is not.
    assert fit.modes[0].n_inliers > 7.5


@x64
def test_a_search_that_drops_the_true_mode_fails_the_cell(monkeypatch):
    """The sentinel at orbit level: a mode with inliers far above the floor
    that the draws never reach."""
    times = TIMES[:5]
    s = _summaries(_orbit(), times, sigma=0.05)
    _, cells = _cells(s, (6.0, 400.0))
    log_b = onp.full(5, LOG_B)
    a, b = oc_cells.EPS_PRIOR  # ln E[ε^5], written out
    floor = log_b.sum() + (
        math.lgamma(a + 5) + math.lgamma(a + b)
        - math.lgamma(a) - math.lgamma(a + b + 5)
    )  # fmt: skip

    def fake(space, key=None, *, plan=None, info=None):
        info.update(evaluations=0.0)
        x = onp.asarray(space.sample(jax.random.key(5), 1))[0]
        return [Mode(x, floor + 100.0, 0.01 * onp.eye(space.d), 2.0)]

    monkeypatch.setattr(oc_cells, "search_cell", fake)
    fit = oc_cells.position_leg(
        s, log_b, cells[2], jax.random.key(0), t_anchor=times[0],
        t_nights=times, n_is=2000, posterior_draws=False,
    )  # fmt: skip
    assert fit.at_floor and fit.failed and fit.draws is None


@pytest.mark.integration
@x64
@pytest.mark.acceptance
def test_a_non_finite_target_fails_the_cell(monkeypatch):
    times = TIMES[:5]
    s = _summaries(_orbit(), times, sigma=0.3)
    _, cells = _cells(s, (6.0, 400.0))
    real = oc_cells.importance_evidence

    def nan_half(log_target, theta, *a, **k):
        def bad(x, th):
            return np.where(x[0] > 0.0, np.nan, log_target(x, th))

        return real(bad, theta, *a, **k)

    monkeypatch.setattr(oc_cells, "importance_evidence", nan_half)
    fit = oc_cells.position_leg(
        s, onp.full(5, LOG_B), cells[2], jax.random.key(0), t_anchor=times[0],
        t_nights=times, n_is=512, posterior_draws=False,
    )  # fmt: skip
    assert fit.nonfinite and fit.failed


def test_the_time_cap_raises():
    s = _summaries(_orbit(), TIMES, sigma=0.3)
    domain, _ = _cells(s, (60.0, 400.0))
    with pytest.raises(RuntimeError, match="max_seconds"):
        oc_cells.position_cells(
            s, domain, jax.random.key(0),
            log_outlier=onp.full(len(TIMES), LOG_B), jitter=0.0,
            max_seconds=-1.0,
        )  # fmt: skip


@pytest.mark.integration
@x64
@pytest.mark.timeout(1200)
@pytest.mark.acceptance
def test_pruning_does_not_change_the_evidence(monkeypatch):
    """A needle among many candidates (K = 8, e = 0.5, sigma / a = 1e-4): the
    evidence with the prune and without it agree within their errors."""
    rng = onp.random.default_rng(5 * 10**3 + 10)
    times = _two_season_times(rng)
    orbit = _orbit(period=11.3, a=6.0, ecc=0.5)
    s = _summaries(orbit, times, sigma=6e-4, seed=1)
    _, _, cell = _true_cell(11.3, times, s, (9.0, 14.0))

    def run():
        return oc_cells.position_leg(
            s, onp.full(len(times), LOG_B), cell, jax.random.key(0),
            t_anchor=times[0], t_nights=times, n_is=4000,
            posterior_draws=False,
        )  # fmt: skip

    pruned = run()
    monkeypatch.setattr(oc_cells, "W_PRUNE", float("inf"))
    full = run()
    assert len(full.modes) >= len(pruned.modes)
    tol = 4 * onp.hypot(pruned.log_z_error, full.log_z_error) + 0.02
    assert abs(pruned.log_z - full.log_z) < tol


@x64
@pytest.mark.parametrize("gap", [3.0, 40.0])
def test_a_low_ess_cell_fails_the_system_only_if_it_could_matter(
    monkeypatch, gap
):
    """An unreliable cell (ESS < ESS_FAIL) within W of the best cell makes the
    probabilities undefined; one far below it is information only."""
    s = _summaries(_orbit(), TIMES, sigma=0.3)
    domain, cells = _cells(s, (60.0, 400.0))
    best, odd = cells[0].n, cells[1].n

    def leg(summaries, log_outlier, cell, key, **kw):
        low = cell.n == odd
        z = -cell.log_mass - (gap if low else 0.0)
        return types.SimpleNamespace(
            cell=cell, log_z=z, log_l_sup=z, log_z_error=0.0, modes=[_MODE], space=_SPACE,
            draws=None, at_floor=False, failed=False, nonfinite=False,
            unreliable=low, plan=None,
        )  # fmt: skip

    monkeypatch.setattr(oc_cells, "position_leg", leg)
    monkeypatch.setattr(oc_cells, "_draw", lambda f, k: None)
    # fake cells have no space to draw from: no tighter bound
    monkeypatch.setattr(
        oc_cells, "_prior_bound", lambda *a: (onp.inf, onp.nan)
    )
    out = oc_cells.position_cells(
        s, domain, jax.random.key(0), log_outlier=onp.full(len(TIMES), LOG_B),
        jitter=0.0,
    )  # fmt: skip
    assert best != odd
    if gap < math.log(len(cells) / oc_cells.DELTA):
        assert out.failed.sum() == 1 and onp.all(onp.isnan(out.p_pos))
    else:
        assert not out.failed.any() and onp.isclose(out.p_pos.sum(), 1.0)


# --- shared neighbour modes (design 6.11) ----------------------------------------


@pytest.mark.integration
@x64
def test_a_mode_beside_an_edge_gives_both_cells_the_exact_evidence():
    """K = 3 nights in two seasons, a circular orbit a few hundredths of a cell
    inside the edge of cell 35: the mode is interior to one cell, and its
    neighbour (cell 36) reaches it through a shared component. Both cells' ``ln Ẑ``
    against 2**20 plain prior draws each."""
    times = onp.array([0.0, 4.1, 365.0])
    t, period = times[-1] - times[0], 365.0 / (35.5 - 0.03)
    s = _summaries(_orbit(period=period, a=6.0, ecc=0.0), times, sigma=1.5)
    domain = oc_cells.period_domain(s, p_range=(t / 37.5, t / 33.5))
    out = oc_cells.position_cells(
        s, domain, jax.random.key(0), log_outlier=onp.full(3, LOG_B),
        jitter=0.0, e_max=1e-6, n_is=20000,
    )  # fmt: skip
    for n in (35, 36):
        fit = [f for f in out.fits if f.cell.n == n][0]
        ll = jax.jit(jax.vmap(fit.space.loglike))
        ref = onp.concatenate(
            [
                onp.asarray(
                    ll(fit.space.sample(jax.random.key(10 + i), 2**15))
                )
                for i in range(32)
            ]
        )
        w = onp.exp(ref - ref.max())
        lz = onp.log(onp.mean(w)) + ref.max()
        err = onp.sqrt(1 / (w.sum() ** 2 / (w**2).sum()))
        assert abs(fit.log_z - lz) < 4 * onp.hypot(fit.log_z_error, err) + 0.02
    # the neighbour has the shared component (its own mode too: a short-span
    # ridge is kept, design 6.11, so absence is not promised)
    assert [f for f in out.fits if f.cell.n == 36][0].shared


# --- the speed measures are exact --------------------------------------------


def test_a_failing_cell_cancels_the_queued_ones():
    done = []

    def fn(i):
        done.append(i)
        if i == 1:
            raise ValueError("boom")
        time.sleep(0.05)
        return i

    with pytest.raises(ValueError, match="boom"):
        oc_cells._map(fn, list(range(200)), 2)
    assert len(done) < 20
    assert oc_cells._map(lambda i: i * i, [1, 2, 3], 2) == [1, 4, 9]
    assert oc_cells._map(lambda i: i * i, [1, 2, 3], 1) == [1, 4, 9]


# --- the velocity criterion for the triplet fills (design 6.11, fix 4) --------


@x64
def test_the_prediction_cost_does_not_depend_on_the_error_scale():
    """``λ_k`` is the same when every covariance is multiplied by ``c²``."""
    rng = onp.random.default_rng(0)
    gg = np.asarray(rng.normal(size=(5, 4, 4)))
    a = rng.normal(size=(5, 2, 4, 4))
    prec = onp.einsum("kjab,kjcb->kjac", a, a) + 4 * onp.eye(4)
    nights, valid = np.asarray([0, 3, 3]), np.ones((5, 2), bool)
    w = np.asarray(prec[[0, 3, 3], 0] * onp.array([1, 1, 0])[:, None, None])

    def cost(c):
        chol = np.linalg.cholesky(np.asarray(prec) / c**2)
        return oc_cells._prediction_cost(gg, nights, w / c**2, chol, valid)

    assert onp.allclose(cost(1.0), cost(7.0), rtol=1e-8)
    assert onp.all(onp.asarray(cost(1.0)) > 0)


@x64
@pytest.mark.parametrize("gap", [3.0, 200.0])
def test_a_floor_cell_fails_the_system_only_if_it_could_matter(
    monkeypatch, gap
):
    """The floor sentinel obeys the same rule as the low-ESS flag: a cell at
    the floor within W of the best cell (in its upper bound on the mass) fails
    the system; one far below stays flagged on its fit but does not."""
    s = _summaries(_orbit(), TIMES, sigma=0.3)
    domain, cells = _cells(s, (60.0, 400.0))
    odd = cells[1].n

    def leg(summaries, log_outlier, cell, key, **kw):
        low = cell.n == odd
        z = -cell.log_mass - (gap if low else 0.0)
        return types.SimpleNamespace(
            cell=cell, log_z=z, log_l_sup=z, log_z_error=0.0, modes=[_MODE], space=_SPACE,
            draws=None, at_floor=low, failed=low, nonfinite=False,
            unreliable=False, plan=None,
        )  # fmt: skip

    monkeypatch.setattr(oc_cells, "position_leg", leg)
    monkeypatch.setattr(oc_cells, "_draw", lambda f, k: None)
    # fake cells have no space to draw from: no tighter bound
    monkeypatch.setattr(
        oc_cells, "_prior_bound", lambda *a: (onp.inf, onp.nan)
    )
    out = oc_cells.position_cells(
        s, domain, jax.random.key(0), log_outlier=onp.full(len(TIMES), LOG_B),
        jitter=0.0,
    )  # fmt: skip
    assert out.fits[1].at_floor
    if gap < math.log(len(cells) / oc_cells.DELTA):
        assert out.failed.sum() == 1 and onp.all(onp.isnan(out.p_pos))
    else:
        assert not out.failed.any() and onp.isclose(out.p_pos.sum(), 1.0)


def test_a_non_finite_outlier_density_is_an_error():
    s = _summaries(_orbit(), TIMES[:5], sigma=0.3)
    _, cells = _cells(s, (6.0, 400.0))
    log_b = onp.full(5, LOG_B)
    log_b[2] = -onp.inf
    with pytest.raises(ValueError, match="all-outlier floor is undefined"):
        oc_cells.position_leg(
            s, log_b, cells[2], jax.random.key(0), t_anchor=TIMES[0],
            t_nights=TIMES[:5], n_is=64, posterior_draws=False,
        )  # fmt: skip


# a narrow mode of a stub fit: its mass never crosses a cell edge (no shared mode)
_MODE = Mode(onp.zeros(1), 0.0, onp.full((1, 1), 1e-12), 2.0)
_SPACE = types.SimpleNamespace(ln_lo=0.0, ln_hi=1.0)


# --- `matters` is a bound -----------------------------------------------------


def _stub_cells(log_mass, log_z, log_l_sup, flagged, modes=True):
    """Cells and fits as `_matters` reads them."""
    cells = [types.SimpleNamespace(log_mass=m) for m in log_mass]
    fits = [
        types.SimpleNamespace(
            log_z=z,
            log_l_sup=s,
            at_floor=bool(f),
            unreliable=False,
            failed=bool(f),
            modes=[object()] if modes else [],
        )  # fmt: skip
        for z, s, f in zip(log_z, log_l_sup, flagged)
    ]
    log_p = onp.array(log_mass) + onp.array(log_z)
    return cells, fits, log_p


def test_matters_switches_at_the_union_bound_threshold_for_170_cells():
    n, delta = 170, oc_cells.DELTA
    margin = math.log(n / delta)
    eps = 0.01 * onp.where(onp.arange(n - 1) % 2 == 0, 1.0, -1.0)
    # cell 0 is the unflagged reference, R = 0; the others are flagged at the floor
    log_mass = onp.zeros(n)
    log_z = onp.r_[0.0, onp.full(n - 1, -500.0)]
    sup = onp.r_[0.0, -margin + eps]
    flagged = onp.r_[False, onp.ones(n - 1, bool)]
    cells, fits, log_p = _stub_cells(log_mass, log_z, sup, flagged)
    upper, matters, _, _ = oc_cells._matters(cells, fits, log_p, delta)
    assert onp.array_equal(matters[1:], eps > 0)
    # the per-cell W of the earlier rule would have called all of them negligible
    assert margin > 1.5 * oc_cells.W


@pytest.mark.parametrize("seed", range(20))
def test_the_true_omitted_mass_is_below_the_bound_and_delta_on_random_stubs(
    seed,
):
    rng = onp.random.default_rng(seed)
    n, delta = 170, oc_cells.DELTA
    log_mass = -onp.log(n) + rng.normal(0, 1, n)
    log_z = rng.normal(0, 10, n)
    sup = log_z + rng.exponential(10, n)  # Z_N <= sup L
    flagged = rng.random(n) < 0.6
    flagged[rng.integers(n)] = False
    cells, fits, log_p = _stub_cells(log_mass, log_z, sup, flagged)
    _, matters, _, omitted = oc_cells._matters(cells, fits, log_p, delta)
    neg = flagged & ~matters
    # the mass of the stub's own evidences (Σ mass·Z) that the rule omits
    true = onp.exp(log_p[neg]).sum() / onp.exp(log_p).sum()
    assert true <= omitted <= delta
    assert neg.any() and true < omitted  # the bound uses sup L, not Ẑ


def test_a_ridge_whose_laplace_exceeds_sup_l_follows_sup_l():
    """A flagged cell with a huge Laplace ln Z but a low sup L is negligible:
    the earlier rule took the Laplace and called it mattering."""
    n = 4
    cells, fits, log_p = _stub_cells(
        onp.zeros(n), [0.0, -300.0, -300.0, -300.0], [0.0, -90.0, -5.0, -90.0],
        [False, True, True, True],
    )  # fmt: skip
    ridge = Mode(onp.zeros(3), 200.0, onp.eye(3) * 1e-6, 2.0)
    assert laplace_log_evidence(ridge) > 100.0  # the old bound: it matters
    for f in fits[1:]:
        f.modes = [ridge]
    _, matters, _, _ = oc_cells._matters(cells, fits, log_p, oc_cells.DELTA)
    assert not matters[1] and not matters[3]  # -90 < -ln(n/δ)
    assert matters[2]  # -5 is above it


def test_a_flagged_cell_with_no_mode_matters_and_so_does_every_one_if_none_is_free():
    cells, fits, log_p = _stub_cells(
        onp.zeros(3), [0.0, -300.0, -300.0], [0.0, -900.0, -900.0],
        [False, True, True],
    )  # fmt: skip
    fits[2].modes = []
    _, matters, _, _ = oc_cells._matters(cells, fits, log_p, oc_cells.DELTA)
    assert onp.array_equal(matters, [True, False, True])
    cells, fits, log_p = _stub_cells(
        onp.zeros(3), [-300.0] * 3, [-900.0] * 3, [True] * 3
    )
    _, matters, _, omitted = oc_cells._matters(
        cells, fits, log_p, oc_cells.DELTA
    )
    assert matters.all() and omitted == 0.0


def test_position_cells_fails_on_a_flagged_cell_within_the_bound(monkeypatch):
    s = _summaries(_orbit(), TIMES, sigma=0.3)
    domain, cells = _cells(s, (60.0, 400.0))
    n = len(cells)
    margin = math.log(n / oc_cells.DELTA)

    def run(sup_gap):
        def leg(summaries, log_outlier, cell, key, **kw):
            low = cell.n == cells[1].n
            z = -cell.log_mass - (300.0 if low else 0.0)
            return types.SimpleNamespace(
                cell=cell, log_z=z, log_z_error=0.0, modes=[_MODE], space=_SPACE,
                draws=None, at_floor=low, failed=low, nonfinite=False,
                unreliable=False, plan=None,
                log_l_sup=-cell.log_mass - (sup_gap if low else 0.0),
            )  # fmt: skip

        monkeypatch.setattr(oc_cells, "position_leg", leg)
        monkeypatch.setattr(oc_cells, "_draw", lambda f, k: None)
        # fake cells have no space to draw from: no tighter bound
        monkeypatch.setattr(
            oc_cells, "_prior_bound", lambda *a: (onp.inf, onp.nan)
        )
        return oc_cells.position_cells(
            s, domain, jax.random.key(0),
            log_outlier=onp.full(len(TIMES), LOG_B), jitter=0.0,
        )  # fmt: skip

    assert run(margin - 0.01).failed.sum() == 1
    out = run(margin + 0.01)
    assert not out.failed.any() and out.omitted_bound <= oc_cells.DELTA


@x64
def test_the_label_terms_are_the_two_halves_of_the_target_label_sum():
    """``sign_log_likelihood`` gives the two terms of the label sum in the
    likelihood: their mean (``½ Σ_σ``) is ``loglike``."""
    orbit = _orbit()
    s = _summaries(orbit, TIMES)
    _, _, cell = _true_cell(11.3, TIMES, s, (6.0, 400.0))
    space = _space(s, cell)
    x = np.asarray(_truth_chart(space, orbit, TIMES[0]))
    terms = space.sign_log_likelihood(x)
    assert terms.shape == (2,)
    onp.testing.assert_allclose(
        float(np.logaddexp(terms[0], terms[1]) - math.log(2.0)),
        float(space.loglike(x)),
        rtol=1e-12,
    )
    # data at +track: the +1 label dominates
    assert float(terms[0] - terms[1]) > 20.0


def _true_state(sigma, k_times, b=None, p_range=(9.0, 14.0), sigma_last=None):
    """A small system at its truth: ``(space, plan, truth chart)``; the last
    night has ``sigma_last`` if given."""
    orbit = _orbit(period=11.3, a=6.0, ecc=0.5)
    s = _summaries(orbit, k_times, sigma=sigma, seed=1)
    if sigma_last is not None:
        s = s[:-1] + _summaries(orbit, k_times[-1:], sigma=sigma_last, seed=2)
    _, _, cell = _true_cell(11.3, k_times, s, p_range)
    space = _space(s, cell, log_b=LOG_B if b is None else b)
    plan = oc_cells.search_plan(space, None, 1.0 / (k_times[-1] - k_times[0]))
    xt = _truth_chart(space, orbit, k_times[0])
    xt[1:5] *= math.sqrt(3.0)
    return space, plan, xt


@x64
def test_the_prune_score_never_exceeds_the_likelihood_so_a_flat_candidate_cannot_drop_the_truth():
    """``Z_mode <= sup L`` (design 6.10): the Laplace score of a point is at
    most ``ln L`` there. A candidate with every night an outlier is flat in the
    orbit; flooring its Hessian eigenvalues credits it ``½ ln 10^12`` nats per
    flat direction (13.8). Its floor is set 5 nats inside the prune margin
    above the truth's score, so only that credit puts it more than the margin
    over the truth's basin."""
    rng = onp.random.default_rng(5 * 10**3 + 10)
    times = _two_season_times(rng)
    space, _, xt = _true_state(6e-4, times)
    flat = xt.copy()
    flat[5:] = 14.0  # a saturated chart: every night an outlier, no curvature
    assert (onp.asarray(oc_cells._labels(np.asarray(flat), space)) < 0).all()
    at = lambda x: np.asarray(x)[None]  # noqa: E731
    truth_score = float(oc_cells._scores(space, at(xt))[0])
    margin = max(oc_cells.W_PRUNE, math.log(2 / oc_cells.DELTA))
    # ln L of the flat point is K b + const: move b so that it sits 5 nats
    # inside the margin over the truth's score
    ll = lambda b: float(  # noqa: E731
        _true_state(6e-4, times, b)[0].loglike(np.asarray(flat))
    )
    slope = ll(0.0) - ll(-1.0)
    b = LOG_B + (truth_score + margin - 5.0 - ll(LOG_B)) / slope
    space, _, xt = _true_state(6e-4, times, b)
    truth_score = float(oc_cells._scores(space, at(xt))[0])
    flat_ll = float(space.loglike(np.asarray(flat)))
    assert flat_ll < truth_score + margin
    keep = oc_cells._prune(space, onp.stack([flat, xt]))
    assert 1 in keep


@pytest.mark.integration
@x64
def test_add_one_recovers_an_inlier_night_the_c_steps_leave_out():
    """Eight nights within 80 d (``sigma`` 0.05) and one at 1000 d, ten times
    more precise, all inliers of one orbit. The C-steps from the truth with
    the last night labelled an outlier fit the other eight alone: their fit
    errs by a fraction of ``sigma``, which the 88 cycles to the last night
    magnify far beyond its own ``sigma``, so it relabels as an outlier (a fixed
    point of the C-steps). Add-one puts it back and the objective rises."""
    times = onp.r_[TIMES, 1000.0]
    space, plan, xt = _true_state(0.05, times, sigma_last=0.005)
    lab = onp.asarray(oc_cells._labels(np.asarray(xt), space)).copy()
    assert (lab >= 0).all()
    lab[-1] = -1
    v, lab, x = oc_cells._converge_csteps(
        space, plan, xt[[0, 6, 7]][None], lab[None]
    )
    assert lab[0, -1] == -1 and (lab[0, :-1] >= 0).all()
    f0 = float(oc_cells._refine(space, np.asarray(x[0]), oc_cells.N_NEWTON)[2])
    info = {"evaluations": 0.0}
    x1 = oc_cells._add_one(space, plan, x[0], info)
    assert float(oc_cells._objective(np.asarray(x1), space)) > f0
    assert (onp.asarray(oc_cells._labels(np.asarray(x1), space)) >= 0).all()


@x64
def test_an_all_outlier_c_step_row_gives_a_finite_chart():
    """With every night an outlier there are no inliers, ``TI' = 0`` and ``z``
    has no direction: the chart takes a fixed one at radius ``R0`` instead of
    dividing ``0 / 0``, so the candidate stays finite through the filters of
    ``search_cell`` (it is a flat candidate: ``_prune`` scores it capped at
    ``ln L``)."""
    times = onp.r_[TIMES]
    space, plan, xt = _true_state(0.05, times)
    lab = -onp.ones((1, len(times)), int)
    res = oc_cells._cstep_chunk(
        space, plan, np.asarray(xt[[0, 6, 7]][None]), np.asarray(lab), 4
    )
    x = onp.asarray(res[2])[0]
    assert onp.isfinite(x).all() and onp.isfinite(onp.asarray(res[1])).all()
    assert abs(onp.linalg.norm(x[1:5]) - math.sqrt(3.0)) < 1e-9
    assert oc_cells._prune(space, x[None]).tolist() == [0]


@pytest.mark.integration
@x64
def test_the_add_one_results_join_the_survivors_instead_of_replacing_them(
    monkeypatch,
):
    """A survivor whose add-one result differs in its labels stays a candidate
    next to it, so a partial-label mode with its own mass is not dropped. The
    add-one result is stubbed with a point labelling every night an outlier,
    which no survivor does."""
    times = onp.r_[TIMES, 1000.0]
    space, plan, xt = _true_state(0.05, times, sigma_last=0.005)
    other = xt.copy()
    other[5:] = 14.0
    survivors, batch = [], []
    monkeypatch.setattr(
        oc_cells,
        "_add_one",
        lambda space, plan, x, info: survivors.append(x.copy()) or other,
    )
    monkeypatch.setattr(
        oc_cells,
        "_laplace_modes",
        lambda space, x, info: batch.extend(x) or [],
    )
    oc_cells.search_cell(space, plan=plan)

    def labels(x):
        return onp.asarray(oc_cells._labels(np.asarray(x), space))

    assert (labels(other) < 0).all()
    assert survivors and all((labels(x) >= 0).any() for x in survivors)
    for x in survivors:
        assert any(onp.array_equal(x, b) for b in batch)
    assert any(onp.array_equal(other, b) for b in batch)


def _brute_outlier(peak, prior, s_max=10.0):
    """``b_k`` of one peak by a fine trapezoid over its error scales."""
    lim = math.log(s_max)
    n_blocks = len(peak.n)
    n_uniform, n_end = (4001, 2000) if n_blocks == 1 else (301, 200)
    end = lim - onp.geomspace(1e-5, 2 * lim, n_end)
    u = onp.unique(
        onp.concatenate([onp.linspace(-lim, lim, n_uniform), end, -end])
    )
    u = u[onp.abs(u) <= lim]
    w = onp.gradient(u)
    w[[0, -1]] *= 0.5
    grid = onp.stack(
        [g.ravel() for g in onp.meshgrid(*[u] * n_blocks, indexing="ij")], 1
    )
    ln_w = sum(
        g.ravel()
        for g in onp.meshgrid(
            *[onp.log(w / (2 * lim))] * n_blocks, indexing="ij"
        )
    )
    prec = onp.einsum("mg,gij->mij", onp.exp(-2 * grid), peak.hessian)
    cov = onp.linalg.inv(prec)
    log_l = (
        peak.loglike
        - grid @ peak.n
        - 0.5 * (onp.exp(-2 * grid) - 1) @ peak.chi2
    )
    log_p = prior.log_density(peak.mean, sigma_f=onp.sqrt(cov[:, 4, 4]))
    state = 2.5 * math.log(2 * math.pi) + 0.5 * onp.linalg.slogdet(cov)[1]
    return float(logsumexp(ln_w + log_l + state + log_p))


@pytest.mark.parametrize("ratio", [1.0, 4.0, 90.0, 150.0, 1000.0])
@pytest.mark.parametrize(
    "n", [(8.0,), (24.0,), (200.0,), (40.0, 15.0), (12.0, 12.0)]
)
def test_the_outlier_density_integrates_the_error_scale(n, ratio):
    """Against brute-force quadrature, up to and past the scale's limit."""
    hess = onp.diag([400.0, 400.0, 11.0, 11.0, 11.0])
    share = [1.0] if len(n) == 1 else [onp.array([0.65, 0.35, 0.6, 0.4, 0.7])]
    if len(n) == 2:
        share.append(1.0 - share[0])
    blocks = onp.stack([hess * k for k in share])
    n = onp.array(n)
    both = len(n) == 1 or n[0] == n[1]
    ratios = n * (ratio if both else onp.array([ratio, 1.0]))
    peak = NightPeak(
        onp.array([3.0, 4.0, 0.1, -0.2, -2.0]),
        onp.linalg.inv(blocks.sum(0)), 110.0, n, ratios, blocks,
    )  # fmt: skip
    night = NightSummary(0.0, T_SS, 6, ("vis",) * len(n), (peak,), -20.0)
    dom = oc_cells.PeriodDomain(p_cut=7.0, p_max=17.0, overridden=True)
    prior = oc_cells.outlier_prior(dom, n=256, seed=4)
    got = oc_cells.outlier_log_density((night,), prior)[0]
    err = got - _brute_outlier(peak, prior)
    assert abs(err) < 0.01


def test_the_outlier_density_projects_an_indefinite_block():
    """Only the blocks' sum need be positive: reweighted, an indefinite block
    can give a sum that is not, and a huge volume."""
    first = onp.diag([400.0, 400.0, 11.0, 11.0, 11.0])
    second = onp.diag([100.0, 100.0, -3.0, 4.0, 4.0])
    peak = NightPeak(
        onp.array([3.0, 4.0, 0.1, -0.2, -2.0]),
        onp.linalg.inv(first + second), 110.0, onp.array([24.0, 12.0]),
        onp.array([24.0, 12.0]), onp.stack([first, second]),
    )  # fmt: skip
    night = NightSummary(0.0, T_SS, 6, ("vis", "phi"), (peak,), -20.0)
    dom = oc_cells.PeriodDomain(p_cut=7.0, p_max=17.0, overridden=True)
    prior = oc_cells.outlier_prior(dom, n=256, seed=4)
    got = oc_cells.outlier_log_density((night,), prior)[0]
    clipped = dataclasses.replace(
        peak,
        hessian=onp.stack([first, onp.diag([100.0, 100.0, 0.0, 4.0, 4.0])]),
    )
    assert abs(got - _brute_outlier(clipped, prior)) < 0.01


@pytest.mark.integration
@x64
def test_a_circular_orbit_without_noise_is_not_unreliable():
    """The likelihood is quartic in zeta at e = 0, so the Laplace width is the
    prior's and nearly every draw is wasted (virgil-validation F36)."""
    times = onp.array([0.0, 2.0, 5.0, 9.0, 14.0, 19.0, 24.0])
    orbit = KeplerOrbit(12.0, 0.0, 0.0, 45.0, 0.0, 105.0, 9.0)
    cov = onp.diag([0.05**2] * 2 + [0.3**2] * 2 + [0.05**2])
    nights = []
    for t, state in zip(times, _night_state(orbit, times)):
        peak = NightPeak(
            onp.append(state, math.log(0.14)), cov, 110.0, onp.array([24.0]),
            onp.array([24.0]), onp.linalg.inv(cov)[None],
        )  # fmt: skip
        nights.append(NightSummary(float(t), T_SS, 6, BLOCKS, (peak,), -20.0))
    dom = oc_cells.PeriodDomain(p_cut=7.0, p_max=17.0, overridden=True)
    bounds = dict(a_range=(2.0, 20.0), e_max=0.8, flux_floor=1e-3)
    prior = oc_cells.outlier_prior(dom, n=2048, seed=4, **bounds)
    i, j = oc_cells.choose_anchors(nights)
    cell = next(
        c
        for c in oc_cells.make_cells(times[i], times[j], dom)
        if c.p_lo < 12.0 <= c.p_hi
    )
    fit = oc_cells.position_leg(
        nights, oc_cells.outlier_log_density(nights, prior), cell,
        jax.random.key(0), t_anchor=times[i], t_nights=times, jitter=0.0,
        posterior_draws=False, **bounds,
    )  # fmt: skip
    assert not fit.unreliable and not fit.at_floor
    assert fit.evidence.ess > 5 * oc_cells.ESS_FAIL


def test_only_an_unreliable_estimate_is_repeated(monkeypatch):
    keys, widened, runs, pairs = [], [], [], []

    def evidence(target, space, mixture, key, n, **kw):
        keys.append(key)
        runs.append(types.SimpleNamespace(ess=space.ess[len(keys) - 1]))
        return runs[-1]

    monkeypatch.setattr(oc_cells, "importance_evidence", evidence)
    pooled = types.SimpleNamespace(pooled=True)

    def pool(first, second, **kw):
        pairs.append((first, second))
        return pooled

    monkeypatch.setattr(oc_cells, "pool_evidence", pool)
    monkeypatch.setattr(oc_cells, "_mixture", lambda space, modes: modes)
    monkeypatch.setattr(
        oc_cells, "_half_nat_modes", lambda s, m: widened.append(m) or m
    )
    key = jax.random.key(0)
    cat = types.SimpleNamespace(log_b=onp.zeros(3))
    for ess, calls in ([(50.0,), 1], [(3.0, 60.0), 2]):
        keys.clear(), widened.clear(), runs.clear(), pairs.clear()
        space = types.SimpleNamespace(cat=cat, ess=ess)
        ev = oc_cells._cell_evidence(space, [_MODE], key, 100)
        assert (len(keys), len(widened)) == (calls, calls - 1)
        if calls == 1:
            assert ev is runs[0] and not pairs
        else:  # the pool of both runs is returned, not either run
            assert ev is pooled
            assert len(pairs) == 1 and pairs[0][0] is runs[0]
            assert pairs[0][1] is runs[1]
        # the first run keeps the given key, so its draws do not change
        assert keys[0] is key


def test_the_new_keys_are_not_split_children():
    # fold_in(key, i) is split(key, n)[i], so the repeat's and the prior
    # draws' keys must lie beyond any count of cells or chunks
    key = jax.random.key(0)
    children = onp.asarray(jax.random.key_data(jax.random.split(key, 2**16)))
    for data in (oc_cells.KEY_REPEAT, oc_cells.KEY_BOUND):
        new = onp.asarray(jax.random.key_data(jax.random.fold_in(key, data)))
        assert not (children == new).all(axis=1).any()


def _normal_log_prior(x):
    return -0.5 * np.sum(x**2 / 25.0) - math.log(2.0 * math.pi * 25.0)


def _normal_prior_sampler(key, n):
    return 5.0 * jax.random.normal(key, (n, 2))


def _two_runs(n=2000):
    """Two importance runs of a standard normal target, from proposals of
    different widths."""
    from virgil import mode_search as ms

    mode = ms.Mode(onp.zeros(2), 0.0, onp.eye(2), 20.0)
    runs = []
    for seed, width in enumerate([1.0, 4.0]):
        mixture = ms.DefensiveMixture(
            [ms.Mode(mode.x, 0.0, width * mode.cov, mode.n_inliers)],
            _normal_log_prior, _normal_prior_sampler, dim=2,
        )  # fmt: skip
        runs.append(
            ms.importance_evidence(
                lambda x, theta: -0.5 * np.sum(x**2),
                0.0,
                mixture,
                jax.random.key(seed),
                n,
                inliers_fn=lambda x, theta: 20.0,
                log_floor=-1e9,
            )  # fmt: skip
        )
    return runs


@x64
def test_pooled_runs_are_one_sample_of_the_average_proposal():
    first, second = _two_runs()
    ev = pool_evidence(first, second, log_floor=-1e9)
    x = np.asarray(ev.x)
    q1 = jax.vmap(first.proposal.log_q)(x)
    q2 = jax.vmap(second.proposal.log_q)(x)
    mean = onp.logaddexp(onp.asarray(q1), onp.asarray(q2)) - math.log(2.0)
    assert len(ev.log_w) == len(first.log_w) + len(second.log_w)
    assert onp.allclose(ev.log_q, mean)
    lt = -0.5 * onp.sum(onp.asarray(x) ** 2, 1)
    assert onp.allclose(ev.log_w, lt - mean)
    assert onp.allclose(jax.vmap(ev.proposal.log_q)(x), mean)
    assert abs(ev.log_z - math.log(2.0 * math.pi)) < 5 * ev.log_z_error + 0.01


@x64
def test_pooling_keeps_a_non_finite_and_a_stray_draw():
    first, second = _two_runs()
    bad = dataclasses.replace(first, n_nonfinite=1)
    assert pool_evidence(bad, second, log_floor=-1e9).n_nonfinite == 1
    # a draw of huge weight (a mode the proposals miss) still rules the ESS
    lw = first.log_w.copy()
    lw[7] += 40.0
    stray = dataclasses.replace(first, log_w=lw)
    ev = pool_evidence(stray, second, log_floor=-1e9)
    assert ev.ess < oc_cells.ESS_FAIL
    assert int(onp.argmax(ev.log_w)) == 7


@x64
@pytest.mark.parametrize("gap", [0.0, 4.0])
def test_the_prior_bound_of_a_cell_covers_a_known_evidence(gap):
    """``L = M`` on a tenth of a uniform prior, else almost 0: ``Z = M / 10``."""
    log_m = 30.0

    @jax.tree_util.register_pytree_node_class
    class Square:
        dtype = np.float64

        def tree_flatten(self):
            return (), None

        @classmethod
        def tree_unflatten(cls, aux, children):
            return cls()

        def sample(self, key, n):
            return jax.random.uniform(key, (n, 1))

        def loglike(self, x):
            return np.where(x[0] < 0.1, log_m, -1e30)

    fit = types.SimpleNamespace(space=Square(), log_l_sup=log_m - 5.0)
    log_z, sup = oc_cells._prior_bound(
        fit, gap, jax.random.key(0), 0.01
    )  # fmt: skip
    assert sup == log_m
    true = log_m + math.log(0.1)
    assert true <= log_z < true + 0.1


@pytest.mark.parametrize("p, m", [(0.5, 100), (0.01, 400), (1e-4, 20000)])
def test_the_prior_bound_covers_a_known_evidence(p, m):
    """``L = M`` with probability ``p``, else 0, so ``Z = p M``: the bound
    misses it in at most ``eta`` of trials and is not slack."""
    log_sup, eta = 400.0, 0.05
    rng = onp.random.default_rng(0)
    hits = rng.binomial(m, p, size=2000)
    draws = onp.where(onp.arange(m) < hits[:, None], log_sup, -onp.inf)
    bounds = onp.array(
        [oc_cells._log_z_bound(row, log_sup, eta) for row in draws]
    )
    log_z = math.log(p) + log_sup
    assert onp.mean(bounds < log_z) <= eta
    # within the factor that m draws can resolve, and never above twice M
    c = 2.0 * math.log(1.0 / eta) / m
    assert onp.median(bounds) - log_z < math.log(1.0 + 3.0 * c / p + 0.5)
    assert bounds.max() <= log_sup + math.log(2.0)


def test_a_flagged_cell_that_the_prior_bound_rules_out_does_not_fail(
    monkeypatch,
):
    cells = [types.SimpleNamespace(log_mass=math.log(0.5))] * 2

    def fit(log_z, unreliable):
        return types.SimpleNamespace(
            log_l_sup=log_z + 5.0, failed=False, at_floor=False,
            unreliable=unreliable, modes=[_MODE],
        )  # fmt: skip

    fits = [fit(0.0, False), fit(-10.0, True)]
    log_p = onp.log(0.5) + onp.array([0.0, -10.0])
    asked = []

    def prior_bound(f, gap, key, eta):
        asked.append((gap, eta))
        return -12.0, f.log_l_sup + 1.0

    monkeypatch.setattr(oc_cells, "_prior_bound", prior_bound)
    assert oc_cells._matters(cells, fits, log_p, 1e-3)[1][1]
    bound = oc_cells._bound_cells(cells, fits, log_p, 1e-3, jax.random.key(0))
    upper, matters, flagged, _ = oc_cells._matters(
        cells, fits, log_p, 1e-3, bound
    )
    assert flagged[1] and not matters[1]
    assert upper[1] == math.log(0.5) - 12.0
    # only the flagged cell is drawn, at eta = delta / n, by its gap
    assert len(asked) == 1 and asked[0][1] == 5e-4
    onp.testing.assert_allclose(asked[0][0], -5.0 + math.log(2 / 1e-3))
    assert fits[1].log_l_sup == -4.0


@pytest.mark.integration
@x64
def test_the_largest_likelihood_counts_the_shared_modes(monkeypatch):
    """``sup L`` of a cell includes what its neighbours' modes reach."""
    times = onp.array([0.0, 2.0, 5.0, 9.0, 14.0, 19.0, 24.0])
    s = _summaries(
        KeplerOrbit(9.6, 1.0, 0.2, 42.0, 30.0, 100.0, 8.0), times, sigma=0.3,
        seed=1,
    )  # fmt: skip
    dom = oc_cells.PeriodDomain(p_cut=7.0, p_max=17.0, overridden=True)
    leg = oc_cells.position_leg

    def without_sup(*args, **kw):
        fit = leg(*args, **kw)
        fit.log_l_sup = -float("inf")
        return fit

    monkeypatch.setattr(oc_cells, "position_leg", without_sup)
    monkeypatch.setattr(oc_cells, "_draw", lambda fit, key: None)
    out = oc_cells.position_cells(
        s, dom, jax.random.key(1), log_outlier=onp.full(len(times), LOG_B),
        jitter=0.0, a_range=(2.0, 20.0), e_max=0.8, flux_floor=1e-3,
    )  # fmt: skip
    shared = [f for f in out.fits if f.shared]
    assert shared
    for f in shared:
        with run_in("float64"):
            best = max(float(f.space.loglike(m.x)) for m in f.shared)
        assert f.log_l_sup >= best
