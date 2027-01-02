"""Orbit conventions (design/orbit_scene_joint_fitting.md §2, §5.1–5.2)."""

import re
import itertools
import pathlib
import warnings

import jax
import jax.numpy as np
import numpy as onp
import pytest
from scipy.optimize import brentq

pytest.importorskip("jaxoplanet")

from virgil.orbits import (  # noqa: E402
    KeplerOrbit,
    PositionData,
    RVData,
    ThieleInnesOrbit,
    _phase_drift,
    period_grid,
    starting_orbits,
)

T_REF = 60500.0
ORBIT = dict(
    period=400.0, dt_peri=30.0, ecc=0.4, inc=60.0, omega=40.0, Omega=110.0
)


def _orbit(**changes):
    return KeplerOrbit(**{**ORBIT, "a_mas": 20.0, **changes}, t_ref=T_REF)


def _reference(mjd, period, dt_peri, ecc, inc, omega, Omega, a_mas, t_ref):
    """An independent NumPy ephemeris: Kepler's equation by root finding,
    then the orbit rotated onto the sky (no Thiele–Innes constants)."""
    out = []
    for t in onp.atleast_1d(mjd):
        mean = 2 * onp.pi * (t - t_ref - dt_peri) / period
        mean = onp.mod(mean, 2 * onp.pi)
        ecc_anomaly = brentq(
            lambda e: e - ecc * onp.sin(e) - mean, 0.0, 2 * onp.pi
        )
        # In the orbital plane: x towards periastron, y along the motion.
        x = a_mas * (onp.cos(ecc_anomaly) - ecc)
        y = a_mas * onp.sqrt(1 - ecc**2) * onp.sin(ecc_anomaly)
        w, n, i = onp.deg2rad([omega, Omega, inc])
        # Rotate by ω from the node, tilt by i about the line of nodes, then
        # turn the node to position angle Ω (North through East).
        u = x * onp.cos(w) - y * onp.sin(w)  # along the node
        v = x * onp.sin(w) + y * onp.cos(w)  # in the plane, ⟂ to the node
        north = u * onp.cos(n) - v * onp.cos(i) * onp.sin(n)
        east = u * onp.sin(n) + v * onp.cos(i) * onp.cos(n)
        away = v * onp.sin(i)
        out.append((east, north, away))
    return onp.array(out).T


def _angles(**changes):
    return {**ORBIT, "a_mas": 20.0, **changes, "t_ref": T_REF}


def test_positions_match_an_independent_ephemeris():
    mjd = T_REF + onp.linspace(-300.0, 500.0, 17)
    grid = itertools.product(
        (0.0, 0.3, 0.9), (5.0, 60.0, 120.0), (0.0, 140.0), (20.0, 250.0)
    )
    with jax.enable_x64(True):
        for ecc, inc, omega, Omega in grid:
            kw = _angles(ecc=ecc, inc=inc, omega=omega, Omega=Omega)
            ours = onp.array(KeplerOrbit(**kw).relative(mjd))
            assert onp.allclose(
                ours, _reference(mjd, **kw), rtol=0, atol=1e-10 * kw["a_mas"]
            )
    # float32, with times relative to t_ref computed on the host.
    kw = _angles(ecc=0.3, inc=60.0)
    ours = onp.array(KeplerOrbit(**kw).relative(mjd))
    assert onp.allclose(ours, _reference(mjd, **kw), rtol=0, atol=1e-5 * 20)


def test_inclination_below_90_turns_the_position_angle_forward():
    mjd = T_REF + onp.linspace(0.0, 400.0, 401)
    with jax.enable_x64(True):
        for inc, sign in ((30.0, 1), (150.0, -1)):
            _, pa = _orbit(inc=inc).separation_pa(mjd)
            steps = onp.diff(onp.unwrap(onp.deg2rad(onp.asarray(pa))))
            assert onp.all(sign * steps > 0)


def test_the_node_ambiguity_and_the_primary_swap():
    mjd = T_REF + onp.linspace(0.0, 400.0, 23)
    with jax.enable_x64(True):
        base = onp.array(_orbit().relative(mjd))
        both = onp.array(_orbit(omega=220.0, Omega=290.0).relative(mjd))
        swap = onp.array(_orbit(omega=220.0).relative(mjd))
    # (Ω + 180°, ω + 180°): the same sky, dz reversed.
    assert onp.allclose(both[:2], base[:2], atol=1e-10)
    assert onp.allclose(both[2], -base[2], atol=1e-10)
    # ω + 180° alone is r -> -r: the primary and secondary swapped.
    assert onp.allclose(swap, -base, atol=1e-10)


@pytest.mark.integration
def test_the_secondary_recedes_at_the_node_with_position_angle_omega():
    orbit = _orbit()
    with jax.enable_x64(True):

        def dz(t):
            return float(orbit.relative(T_REF + t)[2])

        # The ascending node: dz crosses zero going up.
        t = onp.linspace(0.0, 400.0, 4001)
        z = onp.array([dz(x) for x in t])
        up = onp.flatnonzero((z[:-1] < 0) & (z[1:] >= 0))[0]
        node = brentq(dz, t[up], t[up + 1])
        _, pa = orbit.separation_pa(T_REF + node)
        assert float(pa) == pytest.approx(ORBIT["Omega"], abs=1e-6)
        # The velocity is the exact derivative of the position.
        times = T_REF + onp.array([10.0, 123.4, 300.0])
        velocity = onp.array(orbit.relative_velocity(times))
        h = 1e-4
        step = (
            onp.array(orbit.relative(times + h))
            - onp.array(orbit.relative(times - h))
        ) / (2 * h)
        assert onp.allclose(velocity, step, rtol=1e-6, atol=1e-9)


def test_thiele_innes_to_kepler_jits_and_vmaps_over_a_batch():
    with jax.enable_x64(True):
        orbits = [
            _orbit(inc=i, Omega=o)
            for i, o in [(30, 20), (90, 100), (150, 300)]
        ]
        tis = [orb.to_thiele_innes() for orb in orbits]
        consts = np.array([[t.A, t.B, t.F, t.G] for t in tis]).T

        def elements(a, b, f, g):
            k = ThieleInnesOrbit(
                400.0, 30.0, 0.4, a, b, f, g, t_ref=T_REF
            ).to_kepler()
            return k.inc, k.omega, k.Omega, k.a_mas

        batch = jax.jit(jax.vmap(elements))(*consts)
        for i, t in enumerate(tis):
            one = t.to_kepler()
            got = [float(x[i]) for x in batch]
            want = [
                float(getattr(one, k))
                for k in ("inc", "omega", "Omega", "a_mas")
            ]
            assert onp.allclose(got, want, rtol=1e-12)
        grad = jax.grad(lambda a: elements(a, *consts[1:, 0])[0])(consts[0, 0])
        assert onp.isfinite(float(grad))


@pytest.mark.parametrize(
    "changes",
    [{}, {"ecc": 0.0}, {"inc": 0.0}, {"inc": 150.0, "Omega": 300.0}],
)
def test_thiele_innes_round_trip(changes):
    mjd = T_REF + onp.linspace(-200.0, 600.0, 31)
    with jax.enable_x64(True):
        orbit = _orbit(**changes)
        ti = orbit.to_thiele_innes()
        assert isinstance(ti, ThieleInnesOrbit)
        assert onp.allclose(
            onp.array(ti.sky(mjd)), onp.array(orbit.relative(mjd))[:2]
        )
        back = ti.to_kepler()
        assert 0.0 <= float(back.Omega) < 180.0
        assert onp.allclose(
            onp.array(back.relative(mjd))[:2],
            onp.array(orbit.relative(mjd))[:2],
            atol=1e-9,
        )
        assert float(back.inc) == pytest.approx(float(orbit.inc), abs=1e-6)
        assert float(back.a_mas) == pytest.approx(20.0, rel=1e-10)


def test_jaxoplanet_round_trip_and_conventions():
    mjd = T_REF + onp.linspace(0.0, 400.0, 9)
    with jax.enable_x64(True):
        orbit = _orbit()
        body, scale = orbit.to_jaxoplanet()
        x, y, z = body.relative_position(mjd - T_REF)
        # (dra, ddec, dz) = (Y, X, -Z): jaxoplanet's Z points to us.
        assert onp.allclose(
            onp.array([y, x, -z]) * scale, onp.array(orbit.relative(mjd))
        )
        # Our ω is the secondary's, jaxoplanet's the primary's.
        assert float(
            onp.rad2deg(onp.arctan2(body.sin_omega_peri, body.cos_omega_peri))
        ) == pytest.approx(ORBIT["omega"] - 180.0)
        # The primary's radial velocity (redshift positive) is positive
        # while the secondary approaches (dz falling).
        vz = onp.array(orbit.relative_velocity(mjd)[2])
        rv = onp.array(body.radial_velocity(mjd - T_REF))
        assert onp.all(onp.sign(rv) == -onp.sign(vz))
        back = KeplerOrbit.from_jaxoplanet(body, a_mas=20.0, t_ref=T_REF)
        for name in ("period", "dt_peri", "ecc", "inc", "omega", "Omega"):
            assert float(getattr(back, name)) == pytest.approx(
                ORBIT[name], abs=1e-9
            )


def test_orbits_are_differentiable_under_jit():
    dt = onp.linspace(0.0, 400.0, 5)

    @jax.jit
    def separation(orbit, dt):
        dra, ddec, _ = orbit._relative(dt)
        return (dra**2 + ddec**2).sum()

    grads = jax.grad(separation)(_orbit(), dt)
    assert onp.all(onp.isfinite(onp.array([grads.ecc, grads.omega])))


def _positions(orbit, mjd, sigma=0.05, key=None):
    dra, ddec, _ = (onp.asarray(x) for x in orbit.relative(mjd))
    if key is not None:
        noise = sigma * onp.asarray(jax.random.normal(key, (2, mjd.size)))
        dra, ddec = dra + noise[0], ddec + noise[1]
    cov = onp.broadcast_to(sigma**2 * onp.eye(2), (mjd.size, 2, 2))
    return PositionData(mjd, dra, ddec, cov)


def test_starting_orbits_recover_the_true_grid_point():
    # §5.2.8: noiseless positions, with the truth on the grid.
    truth = _orbit(period=400.0, dt_peri=100.0, ecc=0.3)
    mjd = T_REF + onp.array([0.0, 37.0, 81.0, 150.0, 210.0, 299.0, 340.0])
    with jax.enable_x64(True):
        positions = _positions(truth, mjd)
        (best, chi2), *_ = starting_orbits(
            positions, periods=[300.0, 400.0, 500.0], n_phase=8
        )
        assert chi2 < 1e-6  # zero, up to the grid's rounding of e
        # Exact up to the grid's rounding of e (0.30000000000000004).
        assert float(best.Omega) == pytest.approx(110.0, abs=1e-4)
        for name, value in (("inc", 60.0), ("omega", 40.0), ("a_mas", 20.0)):
            assert float(getattr(best, name)) == pytest.approx(value, abs=1e-4)
        assert float(best.ecc) == pytest.approx(0.3)


def test_starting_orbits_batches_equal_one_vmap():
    from virgil.orbits import _thiele_innes_fit

    truth = _orbit(period=400.0, dt_peri=100.0, ecc=0.3)
    mjd = T_REF + onp.array([0.0, 37.0, 81.0, 150.0, 210.0, 299.0, 340.0])
    positions = _positions(truth, mjd, key=jax.random.PRNGKey(3))
    periods, eccs = onp.array([300.0, 400.0, 530.0]), onp.array([0.1, 0.4])
    kwargs = dict(eccs=eccs, n_phase=5, n_best=4)
    whole = starting_orbits(positions, periods, batch_size=10**6, **kwargs)
    split = starting_orbits(positions, periods, batch_size=7, **kwargs)
    # The old grid: one vmap, periods outermost, then eccentricity, phase.
    grid = onp.array(
        [
            (p, f * p, e)
            for p in periods
            for e in eccs
            for f in onp.arange(5) / 5
        ]
    )
    _, chi2 = jax.vmap(_thiele_innes_fit, in_axes=(None,) * 4 + (0, 0, 0))(
        positions.dt, positions.dra, positions.ddec, positions.whitener,
        *(np.asarray(grid[:, k]) for k in range(3)),
    )  # fmt: skip
    best = onp.sort(onp.asarray(chi2))[:4]
    for result in (whole, split):
        onp.testing.assert_allclose([c for _, c in result], best, rtol=1e-5)
    assert [float(o.period) for o, _ in whole] == [
        float(o.period) for o, _ in split
    ]


def test_starting_orbits_share_one_compile_across_period_counts():
    from virgil import orbits

    mjd = T_REF + onp.array([0.0, 37.0, 81.0, 150.0, 210.0, 299.0])
    positions = _positions(_orbit(), mjd)
    kwargs = dict(n_phase=4, eccs=[0.1, 0.4], batch_size=16)
    starting_orbits(positions, [300.0, 400.0, 500.0], **kwargs)
    size = orbits._fit_batch._cache_size()
    starting_orbits(positions, onp.linspace(200.0, 600.0, 7), **kwargs)
    assert orbits._fit_batch._cache_size() == size


def test_starting_orbits_default_batch_is_not_padded_past_the_grid(
    monkeypatch,
):
    # The default batch holds ~1e6 position-epochs, far more than a small
    # grid: padding to it once made every fit solve ~60x more points.
    from virgil import orbits

    sizes = []
    real = orbits._fit_batch

    def spy(fitter, dt, dra, ddec, whitener, period, *rest):
        sizes.append(period.shape[0])
        return real(fitter, dt, dra, ddec, whitener, period, *rest)

    monkeypatch.setattr(orbits, "_fit_batch", spy)
    mjd = T_REF + onp.array([0.0, 37.0, 81.0, 150.0, 210.0, 299.0])
    positions = _positions(_orbit(), mjd)
    starting_orbits(
        positions, [300.0, 400.0, 500.0], eccs=[0.1, 0.4], n_phase=5
    )
    assert sizes == [32]  # 3 * 2 * 5 = 30 grid points


def test_starting_orbits_sign_free_recovers_orbit_from_random_signs():
    # A near-equal-flux binary: each epoch's position is known up to a sign.
    truth = _orbit(period=400.0, dt_peri=100.0, ecc=0.3)
    mjd = T_REF + onp.array(
        [0.0, 37.0, 81.0, 150.0, 210.0, 299.0, 340.0, 361.0]
    )
    signs = onp.array([1, -1, -1, 1, -1, 1, 1, -1.0])
    with jax.enable_x64(True):
        true = _positions(truth, mjd)
        flipped = PositionData(
            mjd,
            onp.asarray(true.dra) * signs,
            onp.asarray(true.ddec) * signs,
            onp.tile(onp.eye(2) * 1e-4, (len(mjd), 1, 1)),
            t_ref=true.t_ref,
        )
        periods = [300.0, 400.0, 500.0]
        (plain, c_plain), *_ = starting_orbits(flipped, periods, n_phase=8)
        (free, c_free), *_ = starting_orbits(
            flipped, periods, n_phase=8, sign_free=True
        )
        assert c_plain > 1e3
        assert c_free < 1e-3
        assert float(free.period) == pytest.approx(400.0)


def test_starting_orbits_find_a_noisy_orbit_off_the_grid():
    truth = _orbit(period=430.0, dt_peri=55.0, ecc=0.35)
    mjd = T_REF + onp.linspace(0.0, 420.0, 12)
    with jax.enable_x64(True):
        positions = _positions(truth, mjd, key=jax.random.PRNGKey(3))
        results = starting_orbits(
            positions, periods=onp.geomspace(200, 900, 40)
        )
        best, chi2 = results[0]
        assert [c for _, c in results] == sorted(c for _, c in results)
        assert float(best.period) == pytest.approx(430.0, rel=0.05)
        # Close enough to start a fit: positions within a few mas.
        offset = (
            onp.array(best.relative(mjd))[:2]
            - onp.array(truth.relative(mjd))[:2]
        )
        assert onp.max(onp.abs(offset)) < 2.0


def test_starting_orbits_in_float32():
    # JAX's default precision: the grid solve still finds the orbit.
    truth = _orbit(period=430.0, dt_peri=55.0, ecc=0.35)
    mjd = T_REF + onp.linspace(0.0, 420.0, 12)
    positions = _positions(truth, mjd, key=jax.random.PRNGKey(3))
    results = starting_orbits(positions, periods=onp.geomspace(200, 900, 40))
    best, _ = results[0]
    assert [c for _, c in results] == sorted(c for _, c in results)
    assert float(best.period) == pytest.approx(430.0, rel=0.05)
    offset = (
        onp.array(best.relative(mjd))[:2] - onp.array(truth.relative(mjd))[:2]
    )
    assert onp.max(onp.abs(offset)) < 2.0


def test_period_grid_stays_in_phase_across_the_baseline():
    # Gl 229 B-like: P ~ 12 d over a 410-day baseline. A grid that is
    # uniform in log P spends its points on long periods, and neighbouring
    # short periods drift apart by many cycles.
    times = 59000.0 + onp.array([0.0, 30.0, 200.0, 410.0])
    periods = period_grid(times, 5.0, 50.0)
    assert periods[0] == pytest.approx(5.0) and periods[-1] == pytest.approx(
        50.0
    )
    assert onp.all(onp.diff(periods) > 0)
    # δP <= P²/(kT): neighbouring periods drift by at most 1/k cycles.
    assert _phase_drift(periods, 410.0) <= 1 / 9 + 1e-12
    steps = onp.diff(periods)
    assert onp.all(steps <= periods[1:] ** 2 / (9 * 410.0) * (1 + 1e-12))
    # No more periods than needed (one more than the drift requires).
    assert len(periods) == int(onp.ceil((1 / 5 - 1 / 50) * 9 * 410)) + 1
    assert len(period_grid(times, 5.0, 50.0, k=3)) < len(periods) / 2
    assert _phase_drift(onp.geomspace(5.0, 50.0, 100), 410.0) > 1.0
    assert _phase_drift([12.0], 410.0) == 0.0
    with pytest.raises(ValueError):
        period_grid(times, 50.0, 5.0)
    with pytest.raises(ValueError):
        period_grid([59000.0], 5.0, 50.0)


def test_positions_at_the_origin_have_no_orbit():
    mjd = T_REF + onp.arange(4.0)
    zero = PositionData(
        mjd, onp.zeros(4), onp.zeros(4), onp.eye(2)[None] * onp.ones((4, 1, 1))
    )
    with pytest.raises(ValueError, match="no orbit"):
        starting_orbits(zero, periods=[100.0], n_phase=4)


def test_position_likelihood_matches_a_gaussian():
    from scipy.stats import multivariate_normal

    orbit = _orbit()
    mjd = T_REF + onp.array([10.0, 90.0, 200.0])
    cov = onp.array([[[0.04, 0.01], [0.01, 0.09]]] * 3)
    with jax.enable_x64(True):
        dra, ddec, _ = (onp.asarray(x) + 0.1 for x in orbit.relative(mjd))
        data = PositionData(mjd, dra, ddec, cov)
        expected = sum(
            multivariate_normal(onp.array([a, d]) - 0.1, c).logpdf([a, d])
            for a, d, c in zip(dra, ddec, cov)
        )
        assert float(data.loglike(orbit)) == pytest.approx(expected, rel=1e-10)
        # Separation and position angle with their errors give the same
        # positions and, to first order, the same covariance.
        sep, pa = (onp.asarray(x) for x in orbit.separation_pa(mjd))
        polar = PositionData.from_sep_pa(mjd, sep, pa, 0.2, 0.5)
        assert onp.allclose(polar.whitened_residuals(orbit), 0.0, atol=1e-9)


@pytest.mark.parametrize(
    "changes, match",
    [
        ({"period": 0.0}, "period"),
        ({"ecc": 1.0}, "ecc"),
        ({"inc": 200.0}, "inc"),
        ({"inc": 180.0}, "inc"),
        ({"a_mas": -1.0}, "a_mas"),
        ({"omega": float("nan")}, "omega"),
    ],
)
def test_out_of_domain_orbits_are_rejected(changes, match):
    with pytest.raises(ValueError, match=match):
        _orbit(**changes)
    # Traced values are not checked (they may be mid-optimization).
    jax.jit(lambda p: _orbit(period=p).period)(0.0)


def test_missing_jaxoplanet_names_the_extra(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "jaxoplanet", None)
    with pytest.raises(ImportError, match=r"virgil-astro\[orbits\]"):
        _orbit().to_jaxoplanet()
    with pytest.raises(ImportError, match=r"virgil-astro\[orbits\]"):
        _orbit().relative(T_REF)


def test_position_data_checks_its_shapes():
    mjd = T_REF + onp.arange(3.0)
    cov = onp.broadcast_to(onp.eye(2), (3, 2, 2))
    with pytest.raises(ValueError, match="dra has shape"):
        PositionData(mjd, onp.zeros(2), onp.zeros(3), cov)
    with pytest.raises(ValueError, match="ddec has shape"):
        PositionData(mjd, onp.zeros(3), 0.0, cov)


# --- State vectors for short arcs (design R4) ---


@pytest.mark.parametrize(
    "changes",
    [
        {},
        {"ecc": 0.9, "omega": 300.0, "Omega": 20.0},
        {"ecc": 1e-6},
        {"inc": 2.0},
        {"inc": 150.0, "Omega": 250.0},
    ],
)
def test_state_vector_round_trip(changes):
    from virgil.orbits import StateVectorOrbit

    mjd = T_REF + onp.linspace(-300.0, 500.0, 41)
    with jax.enable_x64(True):
        orbit = _orbit(**changes)
        state = StateVectorOrbit.from_kepler(orbit)
        back = state.to_kepler()
        # The orbit itself (all three axes, so the node is the true one).
        assert onp.allclose(
            onp.array(back.relative(mjd)),
            onp.array(orbit.relative(mjd)),
            atol=1e-7,
        )
        for name in ("period", "ecc", "a_mas"):
            assert float(getattr(back, name)) == pytest.approx(
                float(getattr(orbit, name)), rel=1e-7, abs=1e-9
            )
        if changes.get("ecc", 0.4) > 1e-3 and changes.get("inc", 60.0) > 5.0:
            for name in ("inc", "omega", "Omega"):
                assert float(getattr(back, name)) == pytest.approx(
                    float(getattr(orbit, name)), abs=1e-6
                )


def test_unbound_states_are_rejected_and_gradients_are_finite():
    import equinox as eqx

    from virgil.orbits import StateVectorOrbit

    with pytest.raises(ValueError, match="unbound"):
        StateVectorOrbit(10.0, 0.0, 0.0, 1e4, 0.0, 0.0, 1.0)
    with pytest.raises(ValueError, match="away from the primary"):
        StateVectorOrbit(0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
    with pytest.raises(ValueError, match="no angular momentum"):
        StateVectorOrbit(10.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1e3)
    state = StateVectorOrbit.from_kepler(_orbit())

    def separation(vra):
        orbit = eqx.tree_at(lambda s: s.vra, state, vra).to_kepler()
        dra, ddec, _ = orbit._relative(onp.array([50.0, 100.0]))
        return (dra**2 + ddec**2).sum()

    grad = jax.jit(jax.grad(separation))(state.vra)
    assert onp.isfinite(float(grad))


# --- Radial velocities, masses and the axial prior (design R5, R6) ---


def test_rv_semi_amplitude_matches_keplers_laws():
    from virgil.orbits import RVData

    orbit = _orbit()  # P 400 d, e 0.4, i 60, a 20 mas
    q, distance = 0.5, 50.0
    mjd = T_REF + onp.linspace(0.0, 400.0, 4001)
    with jax.enable_x64(True):
        rv = onp.asarray(
            RVData(mjd, onp.zeros(mjd.size), 1.0).model(
                orbit, q, 3.0, distance
            )
        )
    # K1 = 2π a1 sin i / (P √(1 - e²)), a1 = a q / (1 + q) in km.
    a_km = 20e-3 * distance * 1.495978707e8
    k1 = (
        2
        * onp.pi
        * a_km
        * q
        / (1 + q)
        * onp.sin(onp.deg2rad(60.0))
        / (400.0 * 86400 * onp.sqrt(1 - 0.4**2))
    )
    assert (rv.max() - rv.min()) / 2 == pytest.approx(k1, rel=1e-4)
    assert (rv.max() + rv.min()) / 2 != pytest.approx(3.0)  # e ≠ 0: skewed
    # The primary recedes while the secondary approaches, and vice versa.
    with jax.enable_x64(True):
        vz = onp.asarray(orbit.relative_velocity(mjd)[2])
        secondary = RVData(mjd, onp.zeros(mjd.size), 1.0, star="secondary")
        rv2 = onp.asarray(secondary.model(orbit, q, 3.0, distance))
    assert onp.all(
        onp.sign(rv - 3.0)[onp.abs(vz) > 1e-6]
        == -onp.sign(vz)[onp.abs(vz) > 1e-6]
    )
    assert onp.allclose((rv - 3.0) * (1 + q) / q, -(rv2 - 3.0) * (1 + q))


def test_total_mass_and_distance_are_inverse():
    from virgil.orbits import distance_pc, total_mass

    # 1 au at 1 pc is 1000 mas; an orbit with P = 2π sqrt(au³ / GM☉) (the
    # Gaussian year, 365.256898 d) then has 1 solar mass.
    gm_sun, au, day = 1.3271244e20, 149597870700.0, 86400.0
    period = 2 * onp.pi * onp.sqrt(au**3 / gm_sun) / day
    assert period == pytest.approx(365.256898, abs=1e-6)
    with jax.enable_x64(True):
        earth = _orbit(period=period, a_mas=1000.0)
        assert float(total_mass(earth, 1.0)) == pytest.approx(1.0, abs=1e-12)
        assert float(distance_pc(earth, 1.0)) == pytest.approx(1.0, abs=1e-12)
        # At the same period M scales as a^3: 4 times larger a is 64 times the mass.
        wide = _orbit(period=period, a_mas=4000.0)
        assert float(total_mass(wide, 1.0)) == pytest.approx(64.0, rel=1e-12)
    # The old M = a³/P² with P in Julian years was 3.8e-5 low.
    julian = _orbit(period=365.25, a_mas=1000.0)
    assert float(total_mass(julian, 1.0)) == pytest.approx(1.0, rel=1e-4)
    orbit = _orbit()
    assert float(
        distance_pc(orbit, total_mass(orbit, 123.0))
    ) == pytest.approx(123.0)


def test_axial_von_mises_batch_of_means_draws_independent_deviates():
    from virgil.orbits import AxialVonMises

    means = onp.array([10.0, 100.0, 200.0])
    prior = AxialVonMises(means, 4.0)
    for shape in [(), (5,)]:
        draws = onp.asarray(prior.sample(jax.random.PRNGKey(0), shape))
        assert draws.shape == shape + (3,)
        deviates = (draws - means + 90.0) % 180.0 - 90.0
        assert len(onp.unique(deviates.round(3))) == deviates.size


def test_axial_von_mises_is_a_normalized_prior_with_period_180():
    from virgil.orbits import AxialVonMises

    prior = AxialVonMises(100.0, 4.0)
    theta = onp.linspace(0.0, 360.0, 36001)[:-1]
    density = onp.exp(onp.asarray(prior.log_prob(theta)))
    assert density.sum() * 0.01 == pytest.approx(1.0, rel=1e-6)
    assert float(prior.log_prob(100.0)) == pytest.approx(
        float(prior.log_prob(280.0))
    )
    draws = onp.asarray(prior.sample(jax.random.PRNGKey(0), (4000,)))
    assert draws.min() >= 0.0 and draws.max() < 360.0
    near = onp.abs((draws - 100.0 + 90.0) % 180.0 - 90.0) < 30.0
    assert near.mean() > 0.9
    assert (
        0.4
        < (onp.abs((draws - 100.0 + 180.0) % 360.0 - 180.0) < 90.0).mean()
        < 0.6
    )


def test_positions_and_rvs_fix_the_node_in_a_joint_fit():
    import numpyro.distributions as dist

    from virgil.fitting import fit
    from virgil.orbits import RVData

    truth = _orbit()
    mjd = T_REF + onp.linspace(0.0, 380.0, 10)
    with jax.enable_x64(True):
        positions = _positions(truth, mjd)
        rvs = RVData(
            mjd,
            onp.asarray(
                RVData(mjd, onp.zeros(10), 1.0).model(truth, 0.5, 3.0, 50.0)
            ),
            0.1,
        )
    names = ("period", "dt_peri", "ecc", "inc", "omega", "Omega", "a_mas")

    def orbit(v):
        return KeplerOrbit(*(v[k] for k in names), t_ref=T_REF)

    priors = {
        "period": dist.Uniform(300.0, 500.0),
        "dt_peri": dist.Uniform(-200.0, 200.0),
        "ecc": dist.Uniform(0.0, 0.9),
        "inc": dist.Uniform(0.0, 180.0),
        "omega": dist.Uniform(-360.0, 720.0),
        "Omega": dist.Uniform(-360.0, 720.0),
        "a_mas": dist.Uniform(1.0, 50.0),
        "gamma": dist.Uniform(-50.0, 50.0),
    }
    # Positions alone cannot tell the node from (Omega + 180, omega + 180):
    # fit from both, and the radial velocities pick the true one.
    terms = [
        positions.term(orbit),
        rvs.term(lambda v: (orbit(v), 0.5, v["gamma"], 50.0)),
    ]
    results = []
    for flip in (0.0, 180.0):
        start = {**{k: float(getattr(truth, k)) for k in names}, "gamma": 0.0}
        start["Omega"] += flip
        start["omega"] += flip
        results.append(
            fit(lambda **kw: None, priors, (), init=start, likelihoods=terms)
        )
    right, wrong = results
    assert right.info["converged"]
    assert right.info["ndata"] == [20, 10]
    assert float(right.values["Omega"]) == pytest.approx(110.0, abs=0.1)
    assert float(right.values["gamma"]) == pytest.approx(3.0, abs=0.01)
    # From the other node the velocities' signs are reversed: no orbit fits
    # both the positions and the velocities there.
    assert sum(right.info["chi2"]) < 1e-3
    assert sum(wrong.info["chi2"]) > 1e3


def test_a_plain_function_is_a_likelihood_term_and_axial_priors_work_in_fit():
    import numpyro.distributions as dist

    from virgil.fitting import fit
    from virgil.orbits import AxialVonMises, RVData

    truth = _orbit()
    mjd = T_REF + onp.linspace(0.0, 380.0, 10)
    with jax.enable_x64(True):
        positions = _positions(truth, mjd)
    fixed = {
        k: float(getattr(truth, k))
        for k in ("period", "dt_peri", "ecc", "inc", "omega", "a_mas")
    }

    def residuals(values):  # a plain function, as the docs allow
        orbit = KeplerOrbit(**fixed, Omega=values["Omega"], t_ref=T_REF)
        return positions.whitened_residuals(orbit)

    result = fit(
        lambda **kw: None,
        {"Omega": AxialVonMises(110.0, 2.0)},
        (),
        init={"Omega": 100.0},
        likelihoods=[residuals],
    )
    assert result.info["ndata"] == [20]
    assert float(result.values["Omega"]) == pytest.approx(110.0, abs=1e-3)
    with pytest.raises(ValueError, match="d_rv"):
        RVData(mjd, onp.zeros(10), 0.0)
    with pytest.raises(ValueError, match="d_rv"):
        RVData(mjd, onp.zeros(10), onp.nan)
    assert isinstance(AxialVonMises(1.0, 2.0), dist.Distribution)


def _numpyro_setup():
    import numpyro.distributions as dist

    truth = _orbit()
    mjd = T_REF + onp.linspace(0.0, 380.0, 6)
    with jax.enable_x64(True):
        positions = _positions(
            truth, mjd, sigma=0.3, key=jax.random.PRNGKey(2)
        )
    priors = {"a_mas": dist.Uniform(5.0, 50.0), "ecc": dist.Uniform(0.0, 0.9)}

    def orbit(v):
        return _orbit(a_mas=v["a_mas"], ecc=v["ecc"])

    return positions, priors, orbit


def _log_density(model, values):
    from numpyro.infer.util import log_density

    return float(log_density(model, (), {}, values)[0])


def test_numpyro_model_adds_a_position_term_to_the_prior():
    from virgil.likelihood import numpyro_model

    positions, priors, orbit = _numpyro_setup()
    model = numpyro_model(
        lambda **kw: None, priors, (), likelihoods=[positions.term(orbit)]
    )
    values = {"a_mas": 19.0, "ecc": 0.35}
    log_prior = sum(float(priors[k].log_prob(v)) for k, v in values.items())
    chi2 = float(onp.sum(positions.whitened_residuals(orbit(values)) ** 2))
    # Matching constant: the data's own normalization, from ``loglike``.
    constant = float(positions.loglike(orbit(values))) + 0.5 * chi2
    assert _log_density(model, values) == pytest.approx(
        log_prior - 0.5 * chi2 + constant, rel=1e-5
    )
    # A plain callable of whitened residuals adds -chi2/2 alone.
    plain = numpyro_model(
        lambda **kw: None,
        priors,
        (),
        likelihoods=[lambda v: positions.whitened_residuals(orbit(v))],
    )
    assert _log_density(plain, values) == pytest.approx(
        log_prior - 0.5 * chi2, rel=1e-5
    )


def test_term_loglike_is_the_datas_loglike():
    positions, _, orbit = _numpyro_setup()
    values = {"a_mas": 19.0, "ecc": 0.35}
    term = positions.term(orbit)
    assert float(term.loglike(values)) == pytest.approx(
        float(positions.loglike(orbit(values))), rel=1e-6
    )


def test_numpyro_model_sums_oidata_and_likelihood_terms():
    import numpyro.distributions as dist

    from virgil.coverage import vlti_oidata
    from virgil.likelihood import numpyro_model
    from virgil.models import PointSource

    positions, priors, orbit = _numpyro_setup()
    priors = priors | {"flux": dist.Uniform(0.5, 2.0)}
    data = vlti_oidata(hour_angles_h=(0.0,), wavelengths_m=[3.5e-6])

    def source(flux, **kw):
        return PointSource(flux=flux)

    term = [positions.term(orbit)]
    both = numpyro_model(source, priors, data, likelihoods=term)
    oidata = numpyro_model(source, priors, data)
    terms = numpyro_model(source, priors, (), likelihoods=term)
    values = {"a_mas": 19.0, "ecc": 0.35, "flux": 1.0}
    log_prior = sum(float(priors[k].log_prob(v)) for k, v in values.items())
    assert _log_density(both, values) == pytest.approx(
        _log_density(oidata, values) + _log_density(terms, values) - log_prior,
        rel=1e-5,
    )


def _rv_setup(n=30, jitter=1.0, d_rv=0.1, seed=3):
    from virgil.orbits import RVData

    truth = _orbit()
    mjd = T_REF + onp.linspace(0.0, 380.0, n)
    with jax.enable_x64(True):
        clean = RVData(mjd, onp.zeros(n), d_rv)
        model = onp.asarray(clean.model(truth, 0.5, 3.0, 50.0))
        noise = onp.random.default_rng(seed).normal(
            0.0, onp.hypot(d_rv, jitter), n
        )
        rvs = RVData(mjd, model + noise, d_rv)
    return truth, rvs


def _rv_term(truth, rvs, jitter="rv_jitter"):
    return rvs.term(lambda v: (truth, 0.5, v["gamma"], 50.0), jitter=jitter)


def test_rv_jitter_loglike_is_the_gaussian_with_inflated_errors():
    from scipy.stats import norm

    truth, rvs = _rv_setup(n=8)
    s = 0.7
    values = {"gamma": 2.5, "rv_jitter": s}
    with jax.enable_x64(True):
        model = onp.asarray(rvs.model(truth, 0.5, 2.5, 50.0))
        sigma = onp.sqrt(onp.asarray(rvs.d_rv) ** 2 + s**2)
        expected = norm.logpdf(onp.asarray(rvs.rv), model, sigma).sum()
        term = _rv_term(truth, rvs)
        assert float(term.loglike(values)) == pytest.approx(expected)
        assert float(term.log_norm(values)) == pytest.approx(
            onp.log(sigma).sum()
        )


def test_rv_jitter_zero_matches_the_plain_term():
    truth, rvs = _rv_setup(n=8)
    zero = {"gamma": 2.5, "rv_jitter": 0.0}
    with jax.enable_x64(True):
        term, plain = _rv_term(truth, rvs), _rv_term(truth, rvs, None)
        assert float(term.loglike(zero)) == pytest.approx(
            float(plain.loglike(zero))
        )
        onp.testing.assert_allclose(term(zero), plain(zero))
    assert term.has_log_norm and not plain.has_log_norm


def test_numpyro_model_includes_the_rv_jitter_normalization():
    import numpyro.distributions as dist

    from virgil.likelihood import numpyro_model

    truth, rvs = _rv_setup(n=8)
    priors = {
        "gamma": dist.Normal(0.0, 10.0),
        "rv_jitter": dist.HalfNormal(2.0),
    }
    values = {"gamma": 2.5, "rv_jitter": 0.7}
    with jax.enable_x64(True):
        term = _rv_term(truth, rvs)
        model = numpyro_model(
            lambda **kw: None, priors, (), likelihoods=[term]
        )
        expected = sum(
            float(priors[k].log_prob(v)) for k, v in values.items()
        ) + float(term.loglike(values))
        assert _log_density(model, values) == pytest.approx(expected)


def test_fit_with_rv_jitter_uses_lbfgs_and_rejects_lm():
    import numpyro.distributions as dist

    from virgil.fitting import fit

    truth, rvs = _rv_setup(n=10)
    priors = {
        "gamma": dist.Uniform(-50.0, 50.0),
        "rv_jitter": dist.HalfNormal(5.0),
    }
    init = {"gamma": 0.0, "rv_jitter": 0.5}
    with jax.enable_x64(True):
        term = _rv_term(truth, rvs)
        result = fit(
            lambda **k: None, priors, (), init=init, likelihoods=[term]
        )
        assert result.info["method"] == "lbfgs"
        with pytest.raises(TypeError, match="least-squares"):
            fit(
                lambda **k: None,
                priors,
                (),
                init=init,
                likelihoods=[term],
                method="lm",
            )


def test_fit_recovers_an_injected_rv_jitter():
    import numpyro.distributions as dist

    from virgil.fitting import fit

    truth, rvs = _rv_setup(n=30, jitter=1.0)
    priors = {
        "gamma": dist.Uniform(-50.0, 50.0),
        "rv_jitter": dist.HalfNormal(5.0),
    }
    with jax.enable_x64(True):
        result = fit(
            lambda **k: None,
            priors,
            (),
            init={"gamma": 0.0, "rv_jitter": 0.5},
            likelihoods=[_rv_term(truth, rvs)],
        )
    s = float(result.values["rv_jitter"])
    assert s == pytest.approx(1.0, abs=3 / onp.sqrt(2 * 30))
    assert float(result.values["gamma"]) == pytest.approx(3.0, abs=0.6)


# -- Gaia along-scan astrometry ---------------------------------------------

GAIA_STAR = (120.0, -30.0)  # RA, Dec (deg)
GAIA_TRUTH = dict(
    phot_scale=0.3, dra0=1.5, ddec0=-2.0, pm_ra=5.0, pm_dec=-3.0, plx=2.0
)
GAIA_FREE = ("dra0", "ddec0", "pm_ra", "pm_dec", "plx")


def _observer(mjd):
    """Barycentric position (au, equatorial) of an observer on a circular
    1-au orbit in the ecliptic."""
    lon = 2 * onp.pi * (onp.asarray(mjd) - T_REF) / 365.25
    obliquity = onp.deg2rad(23.44)
    return onp.array(
        [
            onp.cos(lon),
            onp.sin(lon) * onp.cos(obliquity),
            onp.sin(lon) * onp.sin(obliquity),
        ]
    )


def _parallax_factors(mjd, psi):
    """Along-scan parallax factors of GAIA_STAR at scan angles psi (deg)."""
    x, y, z = _observer(mjd)
    ra, dec = onp.deg2rad(GAIA_STAR)
    east = x * onp.sin(ra) - y * onp.cos(ra)
    north = (x * onp.cos(ra) + y * onp.sin(ra)) * onp.sin(dec)
    north -= z * onp.cos(dec)
    psi = onp.deg2rad(psi)
    return east * onp.sin(psi) + north * onp.cos(psi)


def _gaia_setup(n=30, jitter=1.0, d_cp=0.1, seed=3):
    from virgil.orbits import GaiaEpochAstrometry

    rng = onp.random.default_rng(seed)
    mjd = T_REF + onp.sort(rng.uniform(-900.0, 900.0, n))  # ~5 yr
    psi = rng.uniform(-180.0, 180.0, n)
    plxf = _parallax_factors(mjd, psi)
    truth = _orbit()
    with jax.enable_x64(True):
        clean = GaiaEpochAstrometry(mjd, onp.zeros(n), d_cp, psi, plxf, T_REF)
        model = onp.asarray(clean.model(truth, **GAIA_TRUTH))
        noise = rng.normal(0.0, onp.hypot(d_cp, jitter), n)
        data = GaiaEpochAstrometry(mjd, model + noise, d_cp, psi, plxf, T_REF)
    return truth, data


def _gaia_term(truth, data, jitter="gaia_jitter"):
    def params(v):
        free = (v[k] for k in GAIA_FREE)
        return (truth, GAIA_TRUTH["phot_scale"], *free)

    return data.term(params, jitter=jitter)


def _gaia_scans(mjd, psi, plxf=0.0, t_ref=None):
    """Noiseless scans: only the model is used."""
    from virgil.orbits import GaiaEpochAstrometry

    zeros = onp.zeros(onp.size(mjd))
    return GaiaEpochAstrometry(mjd, zeros, 1.0, psi, zeros + plxf, t_ref)


def test_gaia_scan_measures_the_offset_along_the_scan_direction():
    # Pairs of scans 90 deg apart.
    psi = onp.array([0.0, 90.0, 180.0, 270.0, -60.0, 30.0, 125.0, 215.0])
    with jax.enable_x64(True):
        data = _gaia_scans(onp.full(psi.size, T_REF), psi)

        def along(dra0, ddec0):
            model = data.model(_orbit(), 0.0, dra0, ddec0, 0.0, 0.0, 0.0)
            return onp.asarray(model)

        # A scan at position angle 0 runs North, at 90 East.
        north, east = along(0.0, 2.0), along(2.0, 0.0)
        # An offset of 3 mas at position angle 35 deg.
        length, pa = 3.0, onp.deg2rad(35.0)
        offset = along(length * onp.sin(pa), length * onp.cos(pa))
    onp.testing.assert_allclose(north[:4], [2.0, 0.0, -2.0, 0.0], atol=1e-12)
    onp.testing.assert_allclose(east[:4], [0.0, 2.0, 0.0, -2.0], atol=1e-12)
    onp.testing.assert_allclose(
        offset, length * onp.cos(onp.deg2rad(psi) - pa), atol=1e-12
    )
    # Two perpendicular scans recover the offset's length.
    onp.testing.assert_allclose(
        onp.hypot(*offset.reshape(-1, 2).T), length, rtol=1e-12
    )


def test_gaia_proper_motion_is_in_mas_per_julian_year():
    years = onp.array([-0.5, 0.0, 1.0, 2.0])
    psi = onp.tile([0.0, 90.0], years.size)  # North, East
    with jax.enable_x64(True):
        data = _gaia_scans(
            T_REF + 365.25 * onp.repeat(years, 2), psi, 0, T_REF
        )
        model = data.model(_orbit(), 0.0, 1.0, -2.0, 4.0, -3.0, 0.0)
        north, east = onp.asarray(model).reshape(-1, 2).T
    onp.testing.assert_allclose(north, -2.0 - 3.0 * years, atol=1e-12)
    onp.testing.assert_allclose(east, 1.0 + 4.0 * years, atol=1e-12)


def test_gaia_photocentre_moves_against_the_relative_orbit():
    orbit = _orbit()
    epochs = T_REF + onp.linspace(-100.0, 400.0, 9)
    psi = onp.tile([0.0, 90.0], epochs.size)  # North, East
    with jax.enable_x64(True):
        east, north, _ = (onp.asarray(x) for x in orbit.relative(epochs))
        # A reference time other than the orbit's: the orbit is still
        # evaluated at the absolute times.
        data = _gaia_scans(onp.repeat(epochs, 2), psi, 0.0, 60123.0)
        for s in (0.3, -0.6):
            model = data.model(orbit, s, 0.0, 0.0, 0.0, 0.0, 0.0)
            along = onp.asarray(model).reshape(-1, 2).T
            onp.testing.assert_allclose(along[0], -s * north, atol=1e-10)
            onp.testing.assert_allclose(along[1], -s * east, atol=1e-10)


def test_gaia_parallax_factors_give_the_shift_of_a_nearby_star():
    # The exact direction of a star 100 pc away (parallax 10 mas) seen from
    # the observer, against its direction from the barycentre.
    mjd = T_REF + onp.linspace(0.0, 365.25, 13)
    psi = onp.linspace(-170.0, 170.0, 13)
    ra, dec = onp.deg2rad(GAIA_STAR)
    distance_au = 100.0 * 648000 / onp.pi
    star = distance_au * onp.array(
        [onp.cos(dec) * onp.cos(ra), onp.cos(dec) * onp.sin(ra), onp.sin(dec)]
    )
    seen = star[:, None] - _observer(mjd)
    dra = onp.arctan2(seen[1], seen[0]) - ra
    dra = (dra + onp.pi) % (2 * onp.pi) - onp.pi
    ddec = onp.arcsin(seen[2] / onp.linalg.norm(seen, axis=0)) - dec
    mas = 648000e3 / onp.pi
    east, north = dra * onp.cos(dec) * mas, ddec * mas
    shift, pa = onp.hypot(east, north), onp.arctan2(east, north)
    with jax.enable_x64(True):
        data = _gaia_scans(mjd, psi, _parallax_factors(mjd, psi))
        model = data.model(_orbit(), 0.0, 0.0, 0.0, 0.0, 0.0, 10.0)
    assert shift.max() == pytest.approx(10.0, rel=0.1)
    onp.testing.assert_allclose(
        onp.asarray(model), shift * onp.cos(onp.deg2rad(psi) - pa), atol=1e-5
    )


def test_gaia_jitter_loglike_is_the_gaussian_with_inflated_errors():
    from scipy.stats import norm

    truth, data = _gaia_setup(n=8)
    s = 0.7
    values = {k: GAIA_TRUTH[k] + 0.2 for k in GAIA_FREE} | {"gaia_jitter": s}
    args = (truth, GAIA_TRUTH["phot_scale"], *(values[k] for k in GAIA_FREE))
    with jax.enable_x64(True):
        model = onp.asarray(data.model(*args))
        sigma = onp.sqrt(onp.asarray(data.d_cp) ** 2 + s**2)
        expected = norm.logpdf(onp.asarray(data.cp), model, sigma).sum()
        term = _gaia_term(truth, data)
        assert float(term.loglike(values)) == pytest.approx(expected)
        assert float(data.loglike(*args, jitter=s)) == pytest.approx(expected)
        assert float(term.log_norm(values)) == pytest.approx(
            onp.log(sigma).sum()
        )


def test_gaia_jitter_zero_matches_the_plain_term():
    truth, data = _gaia_setup(n=8)
    zero = {k: GAIA_TRUTH[k] for k in GAIA_FREE} | {"gaia_jitter": 0.0}
    with jax.enable_x64(True):
        term, plain = _gaia_term(truth, data), _gaia_term(truth, data, None)
        assert float(term.loglike(zero)) == pytest.approx(
            float(plain.loglike(zero))
        )
        onp.testing.assert_allclose(term(zero), plain(zero))
    assert term.has_log_norm and not plain.has_log_norm


def test_fit_recovers_an_injected_gaia_jitter_and_the_barycentre():
    import numpyro.distributions as dist

    from virgil.fitting import fit

    n, jitter, d_cp = 40, 1.0, 0.1
    truth, data = _gaia_setup(n=n, jitter=jitter, d_cp=d_cp)
    priors = {k: dist.Uniform(-50.0, 50.0) for k in GAIA_FREE}
    priors["gaia_jitter"] = dist.HalfNormal(5.0)
    init = {k: 0.0 for k in GAIA_FREE} | {"gaia_jitter": 0.5}
    with jax.enable_x64(True):
        result = fit(
            lambda **k: None,
            priors,
            (),
            init=init,
            likelihoods=[_gaia_term(truth, data)],
        )
    assert result.info["method"] == "lbfgs"
    s = float(result.values["gaia_jitter"])
    assert s == pytest.approx(jitter, abs=3 / onp.sqrt(2 * n))
    # The barycentre to 4 sigma of linear least squares: the positions are
    # linear in it, with derivatives the scan direction's East and North
    # components, those times the epoch (yr), and the parallax factor.
    psi = onp.deg2rad(onp.asarray(data.scan_angle))
    unit = onp.stack([onp.sin(psi), onp.cos(psi)], axis=1)
    years = onp.asarray(data.dt)[:, None] / 365.25
    design = onp.hstack([unit, years * unit, onp.asarray(data.plxf)[:, None]])
    cov = onp.hypot(d_cp, jitter) ** 2 * onp.linalg.inv(design.T @ design)
    for k, sd in zip(GAIA_FREE, onp.sqrt(onp.diag(cov))):
        assert float(result.values[k]) == pytest.approx(
            GAIA_TRUTH[k], abs=4 * sd
        )


def test_gaia_epoch_astrometry_checks_its_inputs():
    from virgil.orbits import GaiaEpochAstrometry

    mjd = T_REF + onp.arange(3.0)
    zeros = onp.zeros(3)
    for d_cp in (0.0, -1.0, onp.nan, [1.0, onp.inf, 1.0]):
        with pytest.raises(ValueError, match="d_cp"):
            GaiaEpochAstrometry(mjd, zeros, d_cp, zeros, zeros)
    columns = {"cp": zeros, "scan_angle": zeros, "plxf": zeros}
    for name in columns:
        with pytest.raises(ValueError, match=f"^{name} has shape"):
            GaiaEpochAstrometry(
                mjd, d_cp=1.0, **(columns | {name: onp.zeros(2)})
            )
    with pytest.raises(ValueError, match="empty"):
        GaiaEpochAstrometry([], [], 1.0, [], [])
    data = GaiaEpochAstrometry(mjd, zeros, 0.5, zeros, zeros)
    onp.testing.assert_array_equal(data.d_cp, [0.5, 0.5, 0.5])
    assert data.t_ref == T_REF  # the first epoch by default


def test_the_advised_t_ref_conversion_keeps_the_positions():
    # An orbit built with t_ref = 0 counted dt_peri from MJD 0: move t_ref
    # and subtract it from dt_peri, as the error says.
    mjd = T_REF + onp.linspace(-200.0, 500.0, 7)
    elements = {**ORBIT, "a_mas": 20.0, "dt_peri": 60123.0}
    with jax.enable_x64(True):
        old = KeplerOrbit(**elements)
        with pytest.raises(ValueError, match="subtract it from dt_peri"):
            old.relative(mjd)
        new = KeplerOrbit(
            **{**elements, "dt_peri": 60123.0 - T_REF}, t_ref=T_REF
        )
        onp.testing.assert_allclose(
            onp.array(new.relative(mjd)),
            onp.array(old._relative(np.asarray(mjd))),
            rtol=1e-9,
        )


def test_gaia_model_rejects_an_orbit_without_t_ref():
    # The orbit's t_ref = 0 puts the times near MJD 60500, as in KeplerOrbit.
    data = _gaia_scans([T_REF, T_REF + 10.0], [0.0, 90.0])
    bare = KeplerOrbit(**{**ORBIT, "a_mas": 20.0})
    with pytest.raises(ValueError, match="t_ref"):
        data.model(bare, 0.3, 0.0, 0.0, 0.0, 0.0, 0.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        data.model(_orbit(), 0.3, 0.0, 0.0, 0.0, 0.0, 0.0)


# A Gaia ID above 2**53: as a float it cannot be told from GAIA_ID + 1.
GAIA_ID = 5_000_000_000_000_000_001
GAIA_DAY0 = 2739.5  # days after JD 2455197.5 (MJD 55197), Gaia's time zero
GAIA_FIELDS = {
    "source_id": "long",
    "transit_id": "long",
    "ra0": "double",
    "dec0": "double",
    "obs_time_tcb": "long*",
    "obs_time_bary_corr": "float",
    "scan_pos_angle": "double*",
    "parallax_factor_al": "float",
    "centroid_pos_al": "double*",
    "centroid_pos_error_al": "float*",
    "used_by_agis_al": "boolean*",
    "multipeak": "boolean",
    "blended": "boolean",
}


def _gaia_transit(source, transit, hours, cp, d_cp=1.0, **changes):
    """One row: per-CCD (SM, AF1-9) values, NaN for masked."""
    ccd = onp.arange(10)
    row = {
        "source_id": source,
        "transit_id": transit,
        "ra0": GAIA_STAR[0],
        "dec0": GAIA_STAR[1],
        # ns, 4.4 s between CCDs
        "obs_time_tcb": (GAIA_DAY0 + hours / 24) * 86400e9 + 4.4e9 * ccd,
        "obs_time_bary_corr": -256e9,  # ns
        "scan_pos_angle": 40.0 + 0.001 * ccd,
        "parallax_factor_al": 0.4,
        "centroid_pos_al": cp,
        "centroid_pos_error_al": d_cp,
        "used_by_agis_al": True,
        "multipeak": False,
        "blended": False,
    } | changes
    for name, kind in GAIA_FIELDS.items():
        if kind.endswith("*"):
            dtype = {"long": onp.int64, "boolean": bool}.get(kind[:-1], float)
            value = onp.broadcast_to(row[name], 10)
            mask = onp.isnan(value.astype(float))
            row[name] = onp.ma.array(value.astype(dtype), mask=mask)
    return row


def _gaia_votable(path, release="Gaia DR4", rows=None):
    """An epoch_astrometry VOTable with Gaia DR4's column types: per-CCD
    columns hold variable-length arrays, masked where missing. No release
    PARAM if ``release`` is None.

    By default, source GAIA_ID has five transits: 1001 has AF3's centroid,
    AF7's scan angle and AF8's error masked, AF5 unused by AGIS and AF1 with
    half the others' error; 1002 is scanned across ±180 deg; 1003 has no
    centroids, scan angles, parallax factor or barycentric correction; 1004
    (multipeak) only lacks its barycentric correction and 1005 (blended) its
    parallax factor. GAIA_ID + 1 has one multipeak and blended transit.
    """
    from astropy.io.votable.tree import (
        Field,
        Param,
        Resource,
        TableElement,
        VOTableFile,
    )

    ccd = onp.arange(10)
    if rows is None:
        rows = [
            _gaia_transit(
                GAIA_ID,
                1001,
                0.0,
                onp.where(ccd == 3, onp.nan, 1.0 + 0.01 * ccd),
                onp.select([ccd == 1, ccd == 8], [0.5, onp.nan], 1.0),
                used_by_agis_al=ccd != 5,
                scan_pos_angle=onp.where(
                    ccd == 7, onp.nan, 40.0 + 0.001 * ccd
                ),
            ),
            _gaia_transit(
                GAIA_ID,
                1002,
                6.0,
                2.0 + 0.01 * ccd,
                scan_pos_angle=(359.55 + 0.1 * ccd) % 360.0 - 180.0,
                parallax_factor_al=-0.2,
            ),
            _gaia_transit(
                GAIA_ID,
                1003,
                12.0,
                onp.nan,
                onp.nan,
                scan_pos_angle=onp.nan,
                parallax_factor_al=onp.nan,
                obs_time_bary_corr=onp.nan,
            ),
            _gaia_transit(
                GAIA_ID,
                1004,
                18.0,
                4.0 + 0.01 * ccd,
                obs_time_bary_corr=onp.nan,
                multipeak=True,
            ),
            _gaia_transit(
                GAIA_ID,
                1005,
                24.0,
                5.0 + 0.01 * ccd,
                parallax_factor_al=onp.nan,
                blended=True,
            ),
            _gaia_transit(
                GAIA_ID + 1,
                2001,
                0.0,
                3.0 + 0.01 * ccd,
                multipeak=True,
                blended=True,
            ),
        ]

    votable = VOTableFile()
    resource = Resource()
    votable.resources.append(resource)
    table = TableElement(votable)
    resource.tables.append(table)
    if release is not None:
        table.params.append(
            Param(
                votable,
                name="release",
                datatype="char",
                arraysize="*",
                value=release,
            )
        )
    for name, kind in GAIA_FIELDS.items():
        array = "*" if kind.endswith("*") else None
        table.fields.append(
            Field(
                votable, name=name, datatype=kind.rstrip("*"), arraysize=array
            )
        )
    table.create_arrays(len(rows))
    for i, row in enumerate(rows):
        for name, value in row.items():
            if onp.ndim(value) == 0 and onp.isnan(value):
                table.array.mask[name][i] = True
            else:
                table.array.data[name][i] = value
    # TABLEDATA: astropy 8.0 writes boolean arrays in BINARY2 (the archive's
    # format) unreadably; both parse to the same masked cells.
    table.format = "tabledata"
    votable.to_xml(str(path))
    # astropy 6.1's writer prints numpy 2 scalars by repr, "np.float64(1.5)",
    # which no reader parses: keep the number.
    text = re.sub(r"np\.(?:float|int)\d+\(([^()]*)\)", r"\1", path.read_text())
    path.write_text(text)
    return path


def test_gaia_from_votable_selects_one_source(tmp_path):
    from virgil.orbits import GaiaEpochAstrometry

    path = _gaia_votable(tmp_path / "epochs.xml")
    with pytest.raises(ValueError, match="2 sources: pass source_id"):
        GaiaEpochAstrometry.from_votable(path)
    with pytest.raises(ValueError, match="no source_id"):
        GaiaEpochAstrometry.from_votable(path, GAIA_ID + 2)
    with pytest.raises(TypeError, match="cannot be interpreted as an integer"):
        GaiaEpochAstrometry.from_votable(path, float(GAIA_ID))
    # No warning: GAIA_ID's flagged transits are all dropped.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        data = GaiaEpochAstrometry.from_votable(path, GAIA_ID)
        same = GaiaEpochAstrometry.from_votable(path, onp.int64(GAIA_ID))
    onp.testing.assert_array_equal(data.cp, same.cp)
    assert onp.all(onp.asarray(data.cp) < 3.0)  # not the other source's
    with (
        pytest.warns(UserWarning, match="multipeak"),
        pytest.warns(UserWarning, match="blended"),
    ):
        other = GaiaEpochAstrometry.from_votable(path, GAIA_ID + 1)
    onp.testing.assert_allclose(other.cp, 3.0 + 0.01 * onp.arange(1, 10))


def test_gaia_from_votable_drops_unusable_ccds_and_makes_times_barycentric(
    tmp_path,
):
    from virgil.orbits import GaiaEpochAstrometry

    path = _gaia_votable(tmp_path / "epochs.xml")
    with jax.enable_x64(True):
        data = GaiaEpochAstrometry.from_votable(path, GAIA_ID)
        unflagged = GaiaEpochAstrometry.from_votable(
            path, GAIA_ID, drop_agis_flagged=False
        )
    # Not SM (1.00) nor AF3, AF7 or AF8 (masked) of transit 1001, nor AF5
    # (flagged) unless asked; none of transits 1003-1005.
    kept = [1.01, 1.02, 1.04, 1.06, 1.09]
    kept += list(2.0 + 0.01 * onp.arange(1, 10))
    cp = onp.asarray(data.cp)
    onp.testing.assert_allclose(onp.sort(cp), kept)
    onp.testing.assert_allclose(
        onp.sort(onp.asarray(unflagged.cp)), sorted(kept + [1.05])
    )
    # AF1 of transit 1001: 4.4 s after SM, 256 s barycentric correction.
    mjd = data.t_ref + onp.asarray(data.dt)
    af1 = onp.argmin(onp.abs(cp - 1.01))
    assert mjd[af1] == pytest.approx(
        55197.0 + GAIA_DAY0 + (4.4 - 256.0) / 86400, abs=1e-9
    )
    assert data.t_ref == 57936.375  # J2017.5
    assert (data.ra_ref, data.dec_ref) == GAIA_STAR
    onp.testing.assert_allclose(
        onp.asarray(data.plxf), onp.where(cp < 2.0, 0.4, -0.2), rtol=1e-6
    )
    onp.testing.assert_allclose(
        onp.asarray(data.d_cp), onp.where(onp.isclose(cp, 1.01), 0.5, 1.0)
    )


def test_gaia_from_votable_merges_transits_by_inverse_variance(tmp_path):
    from virgil.orbits import GaiaEpochAstrometry

    path = _gaia_votable(tmp_path / "epochs.xml")
    with jax.enable_x64(True):
        data = GaiaEpochAstrometry.from_votable(
            path, GAIA_ID, merge_transits=True
        )
    # Transit 1001: weight 4 for AF1 (1.01), 1 for AF2, 4, 6 and 9.
    # Transit 1002: equal weights for AF1-9, at 179.65 to 180.45 deg.
    cp = (4 * 1.01 + 1.02 + 1.04 + 1.06 + 1.09) / 8
    onp.testing.assert_allclose(onp.asarray(data.cp), [cp, 2.05])
    onp.testing.assert_allclose(
        onp.asarray(data.d_cp), [1 / onp.sqrt(8.0), 1 / 3.0]
    )
    # Mean CCD index (4.4 s each): (4 * 1 + 2 + 4 + 6 + 9) / 8 = 3.125 and 5.
    mjd = data.t_ref + onp.asarray(data.dt)
    day0 = 55197.0 + GAIA_DAY0
    onp.testing.assert_allclose(
        mjd,
        [
            day0 + (3.125 * 4.4 - 256) / 86400,
            day0 + 0.25 + (5 * 4.4 - 256) / 86400,
        ],
        rtol=0,
        atol=1e-9,
    )
    psi = onp.asarray(data.scan_angle)
    assert psi[0] == pytest.approx(40.003125)
    # 180.05 deg, wrapped: not the ~0 of a plain mean across ±180.
    assert (psi[1] - 180.05 + 180.0) % 360.0 - 180.0 == pytest.approx(
        0.0, abs=1e-9
    )
    onp.testing.assert_allclose(onp.asarray(data.plxf), [0.4, -0.2], rtol=1e-6)


@pytest.mark.parametrize(
    "release, rows, error, match",
    [
        ("Gaia DR5", None, NotImplementedError, "DR5 is not supported"),
        (
            "Gaia DR3",
            None,
            ValueError,
            "no reference epoch known for Gaia DR3",
        ),
        (None, None, ValueError, "no Gaia data release"),
        ("Gaia DR4", [], ValueError, "contains no sources"),
        (
            "Gaia DR4",
            [_gaia_transit(GAIA_ID, 1, 0.0, onp.nan)],
            ValueError,
            "no valid along-scan measurements",
        ),
        (
            "Gaia DR4",
            [
                _gaia_transit(GAIA_ID, 1, 0.0, 1.0),
                _gaia_transit(GAIA_ID, 2, 6.0, 1.0, ra0=GAIA_STAR[0] + 1e-6),
            ],
            ValueError,
            "inconsistent tangent point ra0",
        ),
    ],
)
def test_gaia_from_votable_rejects_unusable_files(
    tmp_path, release, rows, error, match
):
    from virgil.orbits import GaiaEpochAstrometry

    path = _gaia_votable(tmp_path / "epochs.xml", release, rows)
    with pytest.raises(error, match=match):
        GaiaEpochAstrometry.from_votable(path)


# Seven transits of a public DR4 epoch_astrometry file for one source
# (tests/data/README.md; astropy re-serialised the XML when trimming): the
# source, its tangent point and the release are PARAMs, not columns. Transit 4 has no CCD
# used by AGIS and transit 6 has no barycentric correction or parallax factor.
GAIA_DR4_FIXTURE = pathlib.Path(__file__).parent / "data"
GAIA_DR4_FIXTURE = GAIA_DR4_FIXTURE / "gaia_dr4_epoch_fixture.vot"


def test_gaia_from_votable_reads_a_public_dr4_single_source_file():
    from virgil.orbits import GaiaEpochAstrometry

    # Counts and the first epoch were taken from the file with astropy alone.
    per_ccd = GaiaEpochAstrometry.from_votable(GAIA_DR4_FIXTURE)
    merged = GaiaEpochAstrometry.from_votable(
        GAIA_DR4_FIXTURE, source_id=1386158505321789696, merge_transits=True
    )
    assert per_ccd.dt.shape == (45,)  # 5 usable transits of 9 AF CCDs
    assert merged.dt.shape == (5,)
    for data in (per_ccd, merged):
        assert data.t_ref == 57936.375  # J2017.5
        assert data.ra_ref == pytest.approx(242.19222569426245)
        assert data.dec_ref == pytest.approx(44.93508469973611)
        year = 2000.0 + (data.t_ref + onp.asarray(data.dt) - 51544.5) / 365.25
        assert 2014.6 < year.min() and year.max() < 2020.1  # DR4's span
        assert onp.all(onp.asarray(data.d_cp) > 0)
    # First usable CCD: MJD, centroid (mas), error (mas), scan angle (deg).
    mjd0 = per_ccd.t_ref + float(per_ccd.dt[0])
    assert mjd0 == pytest.approx(57852.46643385327, abs=1e-3)
    assert float(per_ccd.cp[0]) == pytest.approx(19.896631863089986, rel=1e-6)
    assert float(per_ccd.d_cp[0]) == pytest.approx(1.0473836660385132)
    assert float(per_ccd.scan_angle[0]) == pytest.approx(99.76558301105933)
    assert float(per_ccd.plxf[0]) == pytest.approx(0.5838873386383057)
    # The merged first transit is the inverse-variance weighted mean of its
    # nine AF CCDs, computed here from the file with astropy and numpy only.
    from astropy.io.votable import parse

    row = parse(GAIA_DR4_FIXTURE).get_first_table().array[0]
    cp = onp.ma.getdata(row["centroid_pos_al"])[1:].astype(float)
    err = onp.ma.getdata(row["centroid_pos_error_al"])[1:].astype(float)
    weight = 1.0 / err**2
    assert float(merged.cp[0]) == pytest.approx(
        onp.sum(weight * cp) / onp.sum(weight), rel=1e-5
    )
    assert float(merged.d_cp[0]) == pytest.approx(
        1.0 / onp.sqrt(onp.sum(weight)), rel=1e-5
    )


# -- analytic marginalization of the instrument zero points ----------------


def _two_instruments(n=12, jitter=0.4, seed=5):
    """RVs from two spectrographs with zero points 3 and 7 km/s."""
    from virgil.orbits import RVData

    truth = _orbit()
    rng = onp.random.default_rng(seed)
    mjd = T_REF + onp.sort(rng.uniform(0.0, 380.0, n))
    inst = onp.where(onp.arange(n) % 3 == 0, "B", "A")
    d_rv = rng.uniform(0.05, 0.3, n)
    with jax.enable_x64(True):
        clean = RVData(mjd, onp.zeros(n), d_rv, instrument=inst)
        model = onp.asarray(clean.model(truth, 0.5, 0.0, 50.0))
        zero = onp.where(inst == "B", 7.0, 3.0)
        noise = rng.normal(0.0, onp.hypot(d_rv, jitter))
        rvs = RVData(mjd, model + zero + noise, d_rv, instrument=inst)
    return truth, rvs


def _dense_marginal(rvs, model, s, mean, sd):
    from scipy.stats import multivariate_normal

    A = (
        onp.asarray(rvs.inst)[:, None]
        == onp.arange(len(rvs.instruments))[None, :]
    ).astype(float)
    C = onp.diag(onp.asarray(rvs.d_rv) ** 2 + s**2)
    cov = C + A @ onp.diag(sd**2) @ A.T
    return multivariate_normal(model + A @ mean, cov).logpdf(
        onp.asarray(rvs.rv)
    ), (A, C)


def _marginal_term(truth, rvs, mean, sd):
    return rvs.term(
        lambda v: (truth, 0.5, 0.0, 50.0),
        jitter="rv_jitter",
        marginalize_offsets=(mean, sd),
    )


def test_marginal_zero_points_match_the_dense_gaussian():
    truth, rvs = _two_instruments()
    s, mean, sd = 0.4, onp.array([1.0, -2.0]), onp.array([5.0, 20.0])
    with jax.enable_x64(True):
        term = _marginal_term(truth, rvs, mean, sd)
        values = {"rv_jitter": s}
        model = onp.asarray(rvs.model(truth, 0.5, 0.0, 50.0))
        expected, _ = _dense_marginal(rvs, model, s, mean, sd)
        assert rvs.instruments == ("A", "B")
        assert float(term.loglike(values)) == pytest.approx(expected)
        u = onp.asarray(term(values))
        assert u.shape == (rvs.rv.size,)
        # the whitened residuals and log_norm give the same density
        logp = (
            -0.5 * u @ u
            - float(term.log_norm(values))
            - (u.size / 2) * onp.log(2 * onp.pi)
        )
        assert logp == pytest.approx(expected)


def test_zero_point_posterior_matches_dense_conditioning():
    truth, rvs = _two_instruments()
    s, mean, sd = 0.4, onp.array([1.0, -2.0]), onp.array([5.0, 20.0])
    with jax.enable_x64(True):
        term = _marginal_term(truth, rvs, mean, sd)
        post_mean, post_cov = term.posterior({"rv_jitter": s})
        model = onp.asarray(rvs.model(truth, 0.5, 0.0, 50.0))
        _, (A, C) = _dense_marginal(rvs, model, s, mean, sd)
        Lam = onp.diag(sd**2)
        gain = Lam @ A.T @ onp.linalg.inv(C + A @ Lam @ A.T)
        resid = onp.asarray(rvs.rv) - model - A @ mean
        assert onp.asarray(post_mean) == pytest.approx(
            mean + gain @ resid, rel=1e-8
        )
        assert onp.asarray(post_cov) == pytest.approx(
            Lam - gain @ A @ Lam, rel=1e-8, abs=1e-12
        )


def test_marginalized_fit_recovers_the_orbit_like_free_offsets():
    import numpyro.distributions as dist

    from virgil.fitting import fit

    truth, rvs = _two_instruments(n=16, jitter=0.0)
    is_b = rvs.inst == 1
    with jax.enable_x64(True):
        free = fit(
            lambda **k: None,
            {
                "gamma": dist.Uniform(-50.0, 50.0),
                "off": dist.Uniform(-50.0, 50.0),
                "dist": dist.Uniform(10.0, 200.0),
            },
            (),
            init={"gamma": 0.0, "off": 0.0, "dist": 40.0},
            likelihoods=[
                rvs.term(
                    lambda v: (
                        truth,
                        0.5,
                        v["gamma"] + v["off"] * is_b,
                        v["dist"],
                    )
                )
            ],
        )
        marg = fit(
            lambda **k: None,
            {"dist": dist.Uniform(10.0, 200.0)},
            (),
            init={"dist": 40.0},
            likelihoods=[
                rvs.term(
                    lambda v: (truth, 0.5, 0.0, v["dist"]),
                    marginalize_offsets=(0.0, 100.0),
                )
            ],
        )
    assert float(free.values["dist"]) == pytest.approx(50.0, rel=0.05)
    assert float(marg.values["dist"]) == pytest.approx(
        float(free.values["dist"]), rel=2e-3
    )


def test_single_instrument_tiny_prior_is_a_fixed_gamma():
    truth, rvs = _rv_setup(n=8)
    with jax.enable_x64(True):
        term = rvs.term(
            lambda v: (truth, 0.5, 0.0, 50.0),
            jitter="rv_jitter",
            marginalize_offsets=(2.5, 1e-6),
        )
        fixed = _rv_term(truth, rvs)
        values = {"rv_jitter": 0.7, "gamma": 2.5}
        # the prior sd adds a constant: compare the data part of the density
        assert float(term.loglike(values)) == pytest.approx(
            float(fixed.loglike(values)), abs=1e-5
        )
        assert onp.asarray(term(values)) == pytest.approx(
            onp.asarray(fixed(values)), abs=1e-5
        )


def test_true_zero_point_prior_is_an_error_and_flat_prior_is_rejected():
    truth, rvs = _rv_setup(n=8)
    with pytest.raises(ValueError, match=r"state the .*prior.*\(mean, sd\)"):
        rvs.term(lambda v: (truth, 0.5, 0.0, 50.0), marginalize_offsets=True)
    with pytest.raises(ValueError, match="finite sd"):
        rvs.term(
            lambda v: (truth, 0.5, 0.0, 50.0),
            marginalize_offsets=(0.0, onp.inf),
        )
    for bad in (onp.nan, onp.inf):
        with pytest.raises(ValueError, match="finite mean"):
            rvs.term(
                lambda v: (truth, 0.5, 0.0, 50.0),
                marginalize_offsets=(bad, 10.0),
            )


@pytest.mark.parametrize("positions_only", [True, False])
def test_varpi_orientation_round_trips_and_the_flip_collapses(
    positions_only,
):
    # design/orbit_prior_art.md §4.1 test 5: (Ω, ω) → (2Ω or Ω, ϖ) → back
    # gives the same sky orbit, and both members of the flip pair
    # (Ω + 180°, ω + 180°) map to one point when positions alone fit.
    from virgil.angles import AngleVector
    from virgil.orbits import orientation_from_varpi, orientation_priors

    priors = orientation_priors(positions_only, prefix="orbit.")
    node = "orbit.two_Omega" if positions_only else "orbit.Omega"
    assert set(priors) == {node, "orbit.varpi"}
    assert all(
        isinstance(p, AngleVector) and p.uniform for p in priors.values()
    )

    rng = onp.random.default_rng(3)
    mjd = T_REF + onp.linspace(0.0, 400.0, 9)
    for Omega, omega in rng.uniform(0.0, 360.0, (20, 2)):
        truth = _orbit(Omega=Omega, omega=omega)
        flipped = _orbit(Omega=Omega + 180.0, omega=omega + 180.0)
        varpi = onp.mod(Omega + omega, 360.0)
        node_value = (
            {"two_Omega": onp.mod(2 * Omega, 360.0)}
            if positions_only
            else {"Omega": Omega}
        )
        flipped_varpi = onp.mod(Omega + omega + 360.0, 360.0)
        flipped_node = (
            {"two_Omega": onp.mod(2 * (Omega + 180.0), 360.0)}
            if positions_only
            else {"Omega": Omega + 180.0}
        )
        if positions_only:  # one point for both modes
            assert flipped_varpi == pytest.approx(varpi)
            assert flipped_node["two_Omega"] == pytest.approx(
                node_value["two_Omega"]
            )
        rebuilt = KeplerOrbit.from_varpi(
            ORBIT["period"],
            ORBIT["dt_peri"],
            ORBIT["ecc"],
            ORBIT["inc"],
            varpi,
            20.0,
            t_ref=T_REF,
            **node_value,
        )
        omega_back, Omega_back = orientation_from_varpi(varpi, **node_value)
        assert float(rebuilt.omega) == pytest.approx(float(omega_back))
        sky = onp.asarray(rebuilt.relative(mjd)[:2])
        onp.testing.assert_allclose(
            sky, onp.asarray(truth.relative(mjd)[:2]), atol=1e-3
        )
        onp.testing.assert_allclose(
            sky, onp.asarray(flipped.relative(mjd)[:2]), atol=1e-3
        )
        if positions_only:
            assert 0.0 <= float(rebuilt.Omega) < 180.0
        else:  # the node, and so dz, is the truth's
            onp.testing.assert_allclose(
                onp.asarray(rebuilt.relative(mjd)[2]),
                onp.asarray(truth.relative(mjd)[2]),
                atol=1e-3,
            )
    with pytest.raises(ValueError, match="exactly one"):
        orientation_from_varpi(10.0)


def test_an_orbit_fit_in_two_omega_and_varpi_through_the_wrap():
    # A position-only fit samples 2Ω and ϖ as vectors, starting across the
    # wrap from the truth (ϖ = 350°, 2Ω = 20°).
    from virgil.fitting import fit
    from virgil.orbits import orientation_priors

    truth = _orbit(Omega=10.0, omega=340.0)
    mjd = T_REF + onp.linspace(0.0, 380.0, 10)
    with jax.enable_x64(True):
        positions = _positions(truth, mjd)

    def orbit_fn(v):
        return KeplerOrbit.from_varpi(
            ORBIT["period"],
            ORBIT["dt_peri"],
            ORBIT["ecc"],
            ORBIT["inc"],
            v["varpi"],
            20.0,
            two_Omega=v["two_Omega"],
            t_ref=T_REF,
        )

    result = fit(
        lambda **kw: None,
        orientation_priors(),
        (),
        init={"two_Omega": 340.0, "varpi": 15.0},
        likelihoods=[positions.term(orbit_fn)],
    )
    assert result.info["method"] == "lm"
    assert float(result.values["varpi"]) == pytest.approx(350.0, abs=1e-3)
    assert float(result.values["two_Omega"]) == pytest.approx(20.0, abs=1e-3)


def _random_elements(rng, n, edge_on_margin=0.05):
    """Random elements, prograde and retrograde, away from edge-on."""
    cos_i = rng.uniform(edge_on_margin, 1.0, n) * rng.choice([-1, 1], n)
    return dict(
        period=rng.uniform(50.0, 5000.0, n),
        ecc=rng.uniform(0.0, 0.95, n),
        inc=onp.rad2deg(onp.arccos(cos_i)),
        omega=rng.uniform(0.0, 360.0, n),
        Omega=rng.uniform(0.0, 360.0, n),
        a_mas=rng.uniform(1.0, 100.0, n),
    )


def test_position_angle_at_t_ref_round_trips_through_dt_peri():
    # design/orbit_prior_art.md §4.2: KeplerOrbit → PA at t_ref → back,
    # over random elements in float64, and the PA of the orbit built from
    # θ at t_ref is θ.
    rng = onp.random.default_rng(7)
    n = 200
    elements = _random_elements(rng, n)
    dt_peri = rng.uniform(-0.5, 0.5, n) * elements["period"]
    theta_in = rng.uniform(0.0, 360.0, n)
    mjd = T_REF + rng.uniform(-300.0, 300.0, 5)
    with jax.enable_x64(True):
        for k in range(n):
            el = {key: value[k] for key, value in elements.items()}
            orbit = KeplerOrbit(dt_peri=dt_peri[k], **el, t_ref=T_REF)
            _, theta = orbit.separation_pa(T_REF)
            back = KeplerOrbit.from_position_angle(
                theta=theta, **el, t_ref=T_REF
            )
            offset = (float(back.dt_peri) - dt_peri[k]) / el["period"]
            assert abs(offset - round(offset)) < 1e-12
            onp.testing.assert_allclose(
                onp.asarray(back.relative(mjd)),
                onp.asarray(orbit.relative(mjd)),
                atol=1e-9 * el["a_mas"],
            )
            from_theta = KeplerOrbit.from_position_angle(
                theta=theta_in[k], **el, t_ref=T_REF
            )
            _, pa = from_theta.separation_pa(T_REF)
            wrapped = (float(pa) - theta_in[k] + 180.0) % 360.0 - 180.0
            assert abs(wrapped) < 1e-9


def _mean_anomaly(theta, el):
    """M at ``t_ref`` from the orbit with position angle ``theta`` there."""
    orbit = KeplerOrbit.from_position_angle(
        **{**el, "theta": theta, "a_mas": 1.0, "period": 1.0}
    )
    return -2.0 * onp.pi * onp.asarray(orbit.dt_peri)


def test_position_angle_jacobian_matches_finite_differences():
    from virgil.orbits import position_angle_log_jacobian

    rng = onp.random.default_rng(11)
    elements = _random_elements(rng, 50)
    step = 1e-5  # degrees
    with jax.enable_x64(True):
        for k in range(50):
            el = {key: value[k] for key, value in elements.items()}
            theta = rng.uniform(0.0, 360.0)
            dm = _mean_anomaly(theta + step, el) - _mean_anomaly(
                theta - step, el
            )
            dm = (dm + onp.pi) % (2 * onp.pi) - onp.pi
            numeric = abs(dm / onp.deg2rad(2 * step))
            log_j = float(
                position_angle_log_jacobian(
                    theta, el["ecc"], el["inc"], el["omega"], el["Omega"]
                )
            )
            assert onp.exp(log_j) == pytest.approx(numeric, rel=1e-6)


def test_theta_weighted_by_the_jacobian_is_uniform_in_mean_anomaly():
    # Monte Carlo: θ uniform, weighted by |∂M/∂θ|, gives uniform M; θ
    # uniform alone does not (so the term matters), and the weights
    # average to 1 (the prior stays normalized).
    from virgil.orbits import position_angle_log_jacobian

    el = dict(ecc=0.7, inc=130.0, omega=75.0, Omega=200.0)
    theta = onp.random.default_rng(5).uniform(0.0, 360.0, 400_000)
    with jax.enable_x64(True):
        weights = onp.exp(
            onp.asarray(position_angle_log_jacobian(theta, **el))
        )
        mean = _mean_anomaly(theta, el)
    assert weights.mean() == pytest.approx(1.0, rel=0.02)
    edges = onp.linspace(-onp.pi, onp.pi, 13)
    weighted = onp.histogram(mean, edges, weights=weights)[0]
    onp.testing.assert_allclose(weighted / weights.sum(), 1 / 12, rtol=0.03)
    unweighted = onp.histogram(mean, edges)[0] / mean.size
    assert onp.max(onp.abs(unweighted * 12 - 1)) > 0.5


def test_position_angle_is_singular_edge_on():
    from virgil.orbits import position_angle_log_jacobian

    el = dict(period=400.0, ecc=0.3, omega=40.0, Omega=110.0, a_mas=20.0)
    with pytest.raises(ValueError, match="singular"):
        KeplerOrbit.from_position_angle(theta=150.0, inc=90.0, **el)
    # Near edge-on, θ away from the node line hardly moves the orbit's
    # phase: |∂M/∂θ| → 0 there, and diverges on the node line, where all
    # the phases crowd (density ∝ 1/|cos i| on a width ∝ |cos i|).
    with jax.enable_x64(True):
        log_j = [
            float(
                position_angle_log_jacobian(
                    theta, 0.3, inc, el["omega"], el["Omega"]
                )
            )
            for inc in (60.0, 89.99)
            for theta in (el["Omega"] + 60.0, el["Omega"])
        ]
    assert log_j[2] < log_j[0] - 7.0
    assert log_j[3] > log_j[1] + 7.0


def test_position_angle_prior_term_in_numpyro_and_fit():
    import numpyro.distributions as dist
    from numpyro.infer.util import log_density

    from virgil.angles import AngleVector
    from virgil.fitting import fit
    from virgil.likelihood import numpyro_model
    from virgil.orbits import position_angle_log_jacobian, position_angle_prior

    truth = _orbit()
    _, theta_true = truth.separation_pa(T_REF)
    el = {k: ORBIT[k] for k in ("period", "ecc", "inc", "omega", "Omega")}

    def orbit_fn(v):
        return KeplerOrbit.from_position_angle(
            theta=v["theta"], a_mas=20.0, t_ref=T_REF, **el
        )

    # Both terms see the fitted eccentricity (the numpyro check fixes it).
    prior_term = position_angle_prior(_ecc_free(orbit_fn))
    # numpyro: the vector's density plus the log-Jacobian at θ.
    model = numpyro_model(
        lambda **kw: None,
        {"theta": AngleVector(), "ecc": dist.Delta(el["ecc"])},
        (),
        likelihoods=[prior_term],
    )
    v = jax.numpy.array([0.3, -1.1])
    theta = float(onp.mod(onp.rad2deg(onp.arctan2(-1.1, 0.3)), 360.0))
    expected = float(AngleVector().log_prob(v)) + float(
        position_angle_log_jacobian(
            theta, el["ecc"], el["inc"], el["omega"], el["Omega"]
        )
    )
    value, _ = log_density(model, (), {}, {"theta_vec": v, "ecc": el["ecc"]})
    assert float(value) == pytest.approx(expected, rel=1e-5)
    # fit: L-BFGS by default (no least-squares form), through the wrap.
    mjd = T_REF + onp.linspace(-20.0, 20.0, 5)  # a short arc
    with jax.enable_x64(True):
        positions = _positions(truth, mjd)
    result = fit(
        lambda **kw: None,
        {"theta": AngleVector(), "ecc": dist.Uniform(0.0, 0.9)},
        (),
        init={"theta": float(theta_true) + 30.0, "ecc": 0.4},
        likelihoods=[positions.term(_ecc_free(orbit_fn)), prior_term],
    )
    assert result.info["method"] == "lbfgs"
    wrapped = (float(result.values["theta"]) - float(theta_true) + 180) % 360
    assert abs(wrapped - 180) < 0.05
    with pytest.raises(TypeError, match="log_norm"):
        fit(
            lambda **kw: None,
            {"theta": AngleVector(), "ecc": dist.Uniform(0.0, 0.9)},
            (),
            init={"theta": float(theta_true), "ecc": 0.4},
            likelihoods=[prior_term],
            method="lm",
        )


def _ecc_free(orbit_fn):
    """``orbit_fn`` with its eccentricity taken from ``values["ecc"]``."""

    def build(v):
        orbit = orbit_fn(v)
        return KeplerOrbit.from_position_angle(
            orbit.period,
            v["theta"],
            v["ecc"],
            orbit.inc,
            orbit.omega,
            orbit.Omega,
            orbit.a_mas,
            t_ref=orbit.t_ref,
        )

    return build


def test_gauss_newton_mass_includes_likelihood_terms():
    # Regression (virgil#211 review): with data=() and the positions as a
    # likelihoods= term, the mass matrix must see the term's residuals, or
    # the angular directions are singular. At noiseless truth the
    # Gauss–Newton matrix is the Hessian of the loss in the vectors.
    from virgil.angles import AngleVector
    from virgil.fitting import gauss_newton_mass
    from virgil.orbits import orientation_priors

    truth = _orbit(Omega=10.0, omega=340.0)
    mjd = T_REF + onp.linspace(0.0, 380.0, 10)
    with jax.enable_x64(True):
        positions = _positions(truth, mjd)

    def orbit_fn(v):
        return KeplerOrbit.from_varpi(
            ORBIT["period"],
            ORBIT["dt_peri"],
            ORBIT["ecc"],
            ORBIT["inc"],
            v["varpi"],
            20.0,
            two_Omega=v["two_Omega"],
            t_ref=T_REF,
        )

    priors = orientation_priors()
    values = {"two_Omega": 20.0, "varpi": 350.0}
    mass = gauss_newton_mass(
        lambda **kw: None,
        priors,
        (),
        values,
        likelihoods=[positions.term(orbit_fn)],
    )
    sites = ("two_Omega_vec", "varpi_vec")
    covariance = onp.asarray(mass["inverse_mass_matrix"][sites])
    assert mass["dense_mass"] == [sites]
    assert onp.all(onp.linalg.eigvalsh(covariance) > 0)

    # Independently: J of all the residuals (the term's and the rings')
    # with respect to the two vectors, and (JᵀJ)⁻¹.
    with jax.enable_x64(True):
        ring = AngleVector()

        def residuals(x):
            v = {"two_Omega": _angle(x[:2]), "varpi": _angle(x[2:])}
            return jax.numpy.concatenate(
                [
                    positions.whitened_residuals(orbit_fn(v)),
                    ring.residuals(x[:2]),
                    ring.residuals(x[2:]),
                ]
            )

        angles = onp.deg2rad([20.0, 20.0, 350.0, 350.0])
        x = jax.numpy.asarray(
            onp.where([1, 0, 1, 0], onp.cos(angles), onp.sin(angles))
        )
        jac = onp.asarray(jax.jacfwd(residuals)(x))
    onp.testing.assert_allclose(
        (jac.T @ jac) @ covariance, onp.eye(4), atol=1e-6
    )


def _angle(vector):
    from virgil.angles import vector_angle

    return vector_angle(vector)


def test_position_angle_keeps_a_small_mean_anomaly_in_float32():
    """Near periastron M is tiny; float32 must not round it to zero."""
    kw = dict(
        period=1000.0,
        theta=5.0,
        ecc=0.9999,
        inc=0.0,
        omega=0.0,
        Omega=0.0,
        a_mas=20.0,
        t_ref=T_REF,
    )
    with jax.enable_x64(True):
        expected = float(KeplerOrbit.from_position_angle(**kw).dt_peri)
    with jax.enable_x64(False):  # float32 even in the x64 CI job
        orbit = KeplerOrbit.from_position_angle(**kw)
    assert orbit.dt_peri.dtype == jax.numpy.float32
    assert expected != 0.0
    assert float(orbit.dt_peri) == pytest.approx(expected, rel=1e-3)


def test_plot_orbit_ensemble_draws_east_left_and_one_period_per_orbit():
    import matplotlib.pyplot as plt

    from virgil.plotting import plot_orbit_ensemble

    plt.switch_backend("Agg")
    # Two orbits as one batched KeplerOrbit, and the truth on its own.
    batch = KeplerOrbit(
        period=onp.array([400.0, 420.0]),
        dt_peri=onp.array([30.0, 35.0]),
        ecc=onp.array([0.4, 0.38]),
        inc=onp.array([60.0, 61.0]),
        omega=onp.array([40.0, 41.0]),
        Omega=onp.array([110.0, 111.0]),
        a_mas=onp.array([20.0, 20.5]),
        t_ref=T_REF,
    )
    truth = _orbit()
    mjd = T_REF + onp.array([0.0, 100.0, 200.0])
    dra, ddec, _ = (onp.asarray(x) for x in truth.relative(mjd))
    sigma = onp.array([0.5, 1.0, 2.0])
    cov = sigma[:, None, None] ** 2 * onp.eye(2)
    positions = PositionData(mjd, dra, ddec, cov)

    fig, ax = plot_orbit_ensemble(batch, positions, truth, n_points=50)

    # East (positive dra) to the left, North up.
    assert ax.get_xlim()[0] > ax.get_xlim()[1]
    assert ax.get_ylim()[0] < ax.get_ylim()[1]
    # Each track is one closed period that starts at periastron.
    tracks = ax.collections[0].get_segments()
    assert len(tracks) == 2
    for track in tracks:
        onp.testing.assert_allclose(track[0], track[-1], atol=1e-3)
    start = onp.array(truth.relative(T_REF + ORBIT["dt_peri"])[:2])
    onp.testing.assert_allclose(ax.lines[0].get_xydata()[0], start, atol=1e-3)
    # One n_sigma ellipse per epoch, centred on it and 2σ across.
    ellipses = ax.patches
    assert len(ellipses) == 3
    for ellipse, x, y, s in zip(ellipses, dra, ddec, sigma):
        assert ellipse.center == pytest.approx((x, y))
        assert ellipse.width == pytest.approx(2 * s, rel=1e-5)
        assert ellipse.height == pytest.approx(2 * s, rel=1e-5)
    plt.close(fig)


def test_thiele_innes_node_180_maps_to_the_twin_in_range():
    # Omega = 180 is outside [0, 180): the twin (0, omega + 180) is the same
    # sky orbit.
    mjd = T_REF + onp.linspace(-200.0, 500.0, 15)
    with jax.enable_x64(True):
        orbit = KeplerOrbit(1000, 0, 0.3, 60, 270, 180, 100, t_ref=T_REF)
        back = orbit.to_thiele_innes().to_kepler()
        assert float(back.Omega) == 0.0
        assert float(back.omega) == pytest.approx(90.0, abs=1e-9)
        assert float(back.inc) == pytest.approx(60.0, abs=1e-9)
        assert onp.allclose(
            onp.array(back.relative(mjd))[:2],
            onp.array(orbit.relative(mjd))[:2],
            atol=1e-9,
        )
        for Omega in (0.0, 1e-13, 90.0, 179.99999999, 180.0, 359.0):
            twin = (
                KeplerOrbit(1000, 0, 0.3, 60, 30, Omega, 100)
                .to_thiele_innes()
                .to_kepler()
            )
            assert 0.0 <= float(twin.Omega) < 180.0
            assert 0.0 <= float(twin.omega) < 360.0


@pytest.mark.parametrize("inc", [1e-4, 1e-3, 0.01, 0.1, 179.9, 179.99])
@pytest.mark.parametrize("ecc", [0.3, 1e-7])
def test_state_vector_round_trip_near_face_on(inc, ecc):
    from virgil.orbits import StateVectorOrbit

    mjd = T_REF + onp.linspace(-300.0, 900.0, 13)
    with jax.enable_x64(True):
        orbit = KeplerOrbit(
            1000.0, 100.0, ecc, inc, 30.0, 60.0, 100.0, t_ref=T_REF
        )
        back = StateVectorOrbit.from_kepler(orbit).to_kepler()
        assert float(back.inc) == pytest.approx(inc, rel=1e-9)
        assert float(back.Omega) == pytest.approx(60.0, abs=1e-9)
        assert onp.allclose(
            onp.array(back.relative(mjd)),
            onp.array(orbit.relative(mjd)),
            atol=1e-12 * 100.0,
        )
        if ecc > 1e-3:
            assert float(back.omega) == pytest.approx(30.0, abs=1e-9)


def test_orientation_priors_inclination_option_gives_the_haar_prior():
    from virgil.orbits import orientation_priors
    from virgil.priors import IsotropicInclination

    # Backward compatible: no inclination unless asked for.
    assert "inc" not in orientation_priors()
    priors = orientation_priors(False, prefix="orbit.", inclination=True)
    assert set(priors) == {"orbit.Omega", "orbit.varpi", "orbit.inc"}
    assert isinstance(priors["orbit.inc"], IsotropicInclination)
    # cos i uniform: a quarter of the mass is below i = 60 degrees.
    inc = onp.asarray(priors["orbit.inc"].sample(jax.random.key(0), (4000,)))
    assert onp.mean(inc < 60.0) == pytest.approx(0.25, abs=0.03)


@pytest.mark.parametrize("a_au, period_yr", [(100.0, 1000.0), (0.01, 0.001)])
def test_total_mass_and_distance_are_finite_in_float32(a_au, period_yr):
    from virgil.orbits import distance_pc, total_mass

    # a^3 / P^2 = 1 in au and Gaussian years: one solar mass (to 4e-5 for the
    # Julian year used here). SI-sized intermediates would overflow float32.
    gaussian_year = 365.256898
    with jax.enable_x64(False):
        f32 = np.float32
        orbit = _orbit(
            period=np.asarray(period_yr * gaussian_year, f32),
            a_mas=np.asarray(a_au * 1000.0, f32),
        )
        mass = total_mass(orbit, np.asarray(1.0, f32))
        assert mass.dtype == f32
        assert onp.isfinite(float(mass))
        assert float(mass) == pytest.approx(1.0, rel=1e-4)
        dist = distance_pc(orbit, mass)
        assert onp.isfinite(float(dist))
        assert float(dist) == pytest.approx(1.0, rel=1e-4)


def test_towards_primary_is_wrapped_to_zero_360():
    for Omega in (110.0, 330.0):
        frame = _orbit(Omega=Omega).frame(T_REF + onp.linspace(0.0, 400.0, 40))
        toward = onp.asarray(frame["towards_primary"])
        line = onp.asarray(frame["line_pa"])
        assert onp.all((toward >= 0.0) & (toward < 360.0))
        assert onp.allclose((toward - line) % 360.0, 180.0, atol=1e-3)


def test_unit_orbit_and_gradients_are_finite_at_parabolic_boundary():
    from virgil.orbits import _unit_orbit

    dt = np.array([0.0, 10.0, 200.0])
    x, y = _unit_orbit(dt, 400.0, 0.0, 1.0)
    assert np.all(np.isfinite(x)) and np.all(np.isfinite(y))
    grad_ecc = jax.grad(
        lambda e: np.sum(np.stack(_unit_orbit(dt, 400.0, 0.0, e)) ** 2)
    )(1.0)
    grad_dt = jax.grad(
        lambda t: np.sum(np.stack(_unit_orbit(t, 400.0, 0.0, 1.0)) ** 2)
    )(dt)
    assert np.isfinite(grad_ecc) and np.all(np.isfinite(grad_dt))


def test_from_jaxoplanet_negative_inclination_matches_jaxoplanet():
    """764#9: a body with i < 0 keeps jaxoplanet's sky and line-of-sight track."""
    from jaxoplanet.orbits import keplerian as K

    t = onp.linspace(0.0, 100.0, 7)
    with jax.enable_x64(True):
        for inc in (0.6, -0.6):
            body = K.OrbitalBody(
                K.Central(mass=1.0, radius=1.0),
                K.Body(
                    period=100.0,
                    time_peri=5.0,
                    eccentricity=0.3,
                    inclination=inc,
                    omega_peri=0.7,
                    asc_node=1.1,
                ),
            )
            x, y, z = body.relative_position(t)
            scale = 20.0 / body.semimajor
            dra, ddec, dz = KeplerOrbit.from_jaxoplanet(
                body, a_mas=20.0
            ).relative(t)
            expected = onp.array([y, x, -z]) * scale
            assert onp.allclose(
                onp.array([dra, ddec, dz]), expected, atol=1e-8
            )


def test_mjd_times_on_an_orbit_without_t_ref_warn():
    mjd = onp.array([60000.0, 60010.0])
    orbit = KeplerOrbit(100.0, 5.0, 0.1, 40.0, 30.0, 60.0, 10.0)
    positions = PositionData(
        mjd, onp.ones(2), onp.ones(2), onp.tile(onp.eye(2), (2, 1, 1))
    )
    rv = RVData(mjd, onp.zeros(2), onp.ones(2))
    for call in (
        lambda: orbit.relative_velocity(mjd),
        lambda: orbit.to_thiele_innes().sky(mjd),
        lambda: positions.model(orbit),
        lambda: rv.model(orbit, 0.5, 0.0, 100.0),
    ):
        with pytest.warns(UserWarning, match="t_ref = 0"):
            call()
