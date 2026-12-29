"""Several companions on nested Kepler orbits (HierarchicalOrbit)."""

import jax
import numpy as onp
import pytest
from scipy.integrate import solve_ivp

pytest.importorskip("jaxoplanet")

from virgil.orbits import (  # noqa: E402
    GaiaEpochAstrometry,
    HierarchicalOrbit,
    KeplerOrbit,
    PositionData,
    RVData,
)

T_REF = 60500.0
# G in au^3 / Msun / d^2, from the IAU 2015 nominal solar mass parameter
# (m^3 / s^2), the day (s) and the au (m).
G = 1.3271244e20 * 86400.0**2 / 149597870700.0**3

# Three massive companions, innermost first.
MASS_PRIMARY = 1.4
MASSES = onp.array([0.5, 0.2, 0.3])
SYSTEM = dict(
    primary_mass=MASS_PRIMARY,
    mass=MASSES,
    a_au=[0.8, 4.0, 19.0],
    dt_peri=[10.0, -200.0, 900.0],
    ecc=[0.1, 0.4, 0.25],
    inc=[50.0, 70.0, 130.0],
    omega=[30.0, 200.0, 310.0],
    Omega=[100.0, 20.0, 240.0],
    plx=25.0,
    t_ref=T_REF,
)
TIMES = T_REF + onp.linspace(-400.0, 900.0, 11)


def _positions(orbit, times=TIMES):
    return onp.array(orbit.relative(times))


def _scans():
    n = TIMES.size
    psi = onp.linspace(-160.0, 170.0, n)
    return GaiaEpochAstrometry(TIMES, onp.zeros(n), 0.1, psi, onp.ones(n))


@pytest.mark.parametrize("x64", [False, True], ids=["float32", "float64"])
def test_one_companion_is_a_two_body_orbit(x64):
    # Positions (mas) and periods (relative).
    atol, rtol = (1e-5, 1e-7) if x64 else (1e-3, 1e-6)
    mass, a_au, plx = 0.6, 2.5, 15.0
    elements = dict(dt_peri=40.0, ecc=0.35, inc=65.0, omega=75.0, Omega=140.0)
    f = mass / (MASS_PRIMARY + mass)
    period = 2 * onp.pi * onp.sqrt(a_au**3 / (G * (MASS_PRIMARY + mass)))
    free = (0.3, -0.2, 5.0, -4.0, plx)  # dra0, ddec0, pm_ra, pm_dec, plx
    with jax.enable_x64(x64):
        data = _scans()
        system = HierarchicalOrbit(
            MASS_PRIMARY, mass, a_au, **elements, plx=plx, t_ref=T_REF
        )
        kepler = KeplerOrbit(period, **elements, a_mas=a_au * plx, t_ref=T_REF)
        pair = _positions(kepler)

        # limit: rounding: a few eps of the dtype over one period formula
        onp.testing.assert_allclose(system.period, [period], rtol=rtol)
        # limit: science: 10 nas (1 uas in float32), below any astrometry
        onp.testing.assert_allclose(
            _positions(system.companion(0)), pair, atol=atol
        )
        # limit: science: as above
        onp.testing.assert_allclose(
            _positions(system.barycentre()), f * pair, atol=atol
        )
        positions = PositionData(TIMES, 0 * TIMES, 0 * TIMES, _identity())
        # limit: science: as above
        onp.testing.assert_allclose(
            positions.model(system.companion(0)),
            positions.model(kepler),
            atol=atol,
        )
        # Gaia: the photocentre of a two-body orbit moves as -(f - beta)
        # times the relative orbit; dark and luminous companions.
        for flux in (0.0, 0.25):
            # limit: science: as above
            onp.testing.assert_allclose(
                data.model(system.barycentre(flux), 1.0, *free),
                data.model(kepler, f - flux / (1.0 + flux), *free),
                atol=atol,
            )


def _identity():
    return onp.broadcast_to(onp.eye(2), (TIMES.size, 2, 2))


@pytest.mark.parametrize("x64", [False, True], ids=["float32", "float64"])
def test_positions_about_the_barycentre(x64):
    atol = 1e-9 if x64 else 1e-3  # mas
    flux = onp.array([0.3, 0.05, 0.1])
    with jax.enable_x64(x64):
        system = HierarchicalOrbit(**SYSTEM)
        companions = onp.array(
            [_positions(system.companion(k)) for k in range(3)]
        )
        centre = _positions(system.barycentre())
        lit = _positions(system.barycentre(flux))
        jacobi = [_positions(system.jacobi(k)) for k in range(3)]

    # Mass-weighted positions about the barycentre sum to zero.
    moments = MASS_PRIMARY * -centre + onp.einsum(
        "k,kxt->xt", MASSES, companions - centre
    )
    # limit: science: 1 pas (1 uas in float32), below any astrometry
    onp.testing.assert_allclose(moments, 0.0, atol=atol)
    # r_k runs from the barycentre of the bodies inside to companion k.
    for k in range(3):
        inside = onp.einsum("j,jxt->xt", MASSES[:k], companions[:k])
        inside = inside / (MASS_PRIMARY + MASSES[:k].sum())
        # limit: science: as above
        onp.testing.assert_allclose(
            companions[k] - inside, jacobi[k], atol=atol
        )
    # The light's centre is the flux-weighted mean, primary at the origin.
    light = onp.einsum("k,kxt->xt", flux, companions) / (1.0 + flux.sum())
    # limit: science: as above
    onp.testing.assert_allclose(lit, centre - light, atol=atol)


def _sky(inc, omega, Omega):
    """Columns: the periastron direction and the one 90 deg ahead of it in
    the orbit, as (East, North, away) unit vectors."""
    i, w, n = onp.deg2rad([inc, omega, Omega])
    # (along the node, ahead of it in the plane) -> the sky.
    plane = onp.array(
        [
            [onp.sin(n), onp.cos(i) * onp.cos(n)],
            [onp.cos(n), -onp.cos(i) * onp.sin(n)],
            [0.0, onp.sin(i)],
        ]
    )
    turn = onp.array([[onp.cos(w), -onp.sin(w)], [onp.sin(w), onp.cos(w)]])
    return plane @ turn


def _n_body(masses, a_au, ecc, inc, omega, Omega, days):
    """Positions (bodies, 3, times) in au of a primary (first mass) and its
    companions, all starting at periastron of their Jacobi orbits."""
    total = onp.cumsum(masses)
    state = onp.zeros((2, len(masses), 3))  # position, velocity
    centre = onp.zeros((2, 3))
    for k in range(1, len(masses)):
        a, e = a_au[k - 1], ecc[k - 1]
        basis = _sky(inc[k - 1], omega[k - 1], Omega[k - 1])
        speed = onp.sqrt(G * total[k] * (1 + e) / (a * (1 - e)))
        r = onp.array([a * (1 - e) * basis[:, 0], speed * basis[:, 1]])
        state[:, k] = centre + r
        centre = centre + masses[k] / total[k] * r
    state -= centre[:, None]

    def derivative(_, y):
        x, v = y.reshape(state.shape)
        separation = x[None, :, :] - x[:, None, :]
        distance = onp.linalg.norm(separation, axis=-1)
        onp.fill_diagonal(distance, onp.inf)
        acceleration = G * onp.einsum(
            "j,ijx->ix", masses, separation / distance[..., None] ** 3
        )
        return onp.concatenate([v.ravel(), acceleration.ravel()])

    solution = solve_ivp(
        derivative,
        (0.0, days[-1]),
        state.ravel(),
        t_eval=days,
        method="DOP853",
        rtol=1e-11,
        atol=1e-13,
    )
    x = solution.y.reshape(*state.shape, days.size)[0]
    return x


@pytest.mark.parametrize(
    "masses, a_au, days, tolerance",
    [
        # Tiny companions: mutual perturbations are of order m/M = 1e-7 per
        # radian, so under 1e-4 of each orbit over these 12 inner periods.
        ([1.0, 1e-7, 2e-7, 1e-7], [1.0, 2.6, 6.0], 4400.0, 1e-4),
        # A wide companion of a heavy pair, over a quarter of its period: the
        # enclosed mass and the inner barycentre set its motion. The terms
        # left out are of order (a1/a2)^2 = 1e-3; with M* + m_2 for the mass
        # the outer orbit would be wrong by tens of per cent.
        ([1.0, 0.8, 0.3], [1.0, 30.0], 10350.0, 1e-2),
    ],
    ids=["tiny", "wide"],
)
def test_orbits_match_an_n_body_integration(masses, a_au, days, tolerance):
    masses, a_au = onp.array(masses), onp.array(a_au)
    n = a_au.size
    ecc = onp.array([0.3, 0.2, 0.4])[:n]
    inc = onp.array([40.0, 75.0, 120.0])[:n]
    omega = onp.array([20.0, 250.0, 130.0])[:n]
    Omega = onp.array([80.0, 310.0, 15.0])[:n]
    times = onp.linspace(0.0, days, 40)
    plx = 10.0
    x = _n_body(masses, a_au, ecc, inc, omega, Omega, times)
    with jax.enable_x64(True):
        system = HierarchicalOrbit(
            masses[0],
            masses[1:],
            a_au,
            0.0,
            ecc,
            inc,
            omega,
            Omega,
            plx,
            T_REF,
        )
        for k in range(n):
            ours = _positions(system.companion(k), T_REF + times) / plx
            # limit: science: the neglected perturbations (cases above)
            onp.testing.assert_allclose(
                ours, x[k + 1] - x[0], rtol=0, atol=tolerance * a_au[k]
            )
        ours = _positions(system.barycentre(), T_REF + times) / plx
    reflex = onp.einsum("b,bxt->xt", masses, x) / masses.sum() - x[0]
    # limit: science: the neglected perturbations (cases above)
    onp.testing.assert_allclose(
        ours, reflex, rtol=0, atol=tolerance * onp.abs(reflex).max()
    )


def _central_differences(f, x, step=1e-6):
    """``df/dx`` for each element of ``x``, by central differences."""
    x = onp.asarray(x, float)
    slopes = onp.empty(x.shape)
    for i in onp.ndindex(x.shape):
        h = onp.zeros(x.shape)
        h[i] = step
        slopes[i] = (float(f(x + h)) - float(f(x - h))) / (2 * step)
    return slopes


def test_gradients_match_finite_differences():
    def loglike(values):
        flux = values.pop("flux")
        system = HierarchicalOrbit(**{**SYSTEM, **values})
        gaia = data.loglike(
            system.barycentre(flux), 1.0, 0.0, 0.0, 0.0, 0.0, values["plx"]
        )
        return gaia + positions.loglike(system.companion(1))

    elements = ("dt_peri", "ecc", "inc", "omega", "Omega")
    with jax.enable_x64(True):
        data = _scans()
        positions = PositionData(TIMES, 0 * TIMES, 0 * TIMES, _identity())
        values = {
            name: jax.numpy.asarray(SYSTEM[name], float)
            for name in ("primary_mass", "mass", "a_au", "plx", *elements)
        }
        values["flux"] = jax.numpy.asarray(0.1)
        jitted = jax.jit(lambda v: loglike(dict(v)))
        gradient = jax.jit(jax.grad(lambda v: loglike(dict(v))))(values)
        for name, value in gradient.items():
            numeric = _central_differences(
                lambda x: jitted({**values, name: x}), values[name]
            )
            assert onp.any(value != 0.0), name
            # limit: science: a sampler needs a few digits; a wrong factor
            # or sign changes a derivative by order unity
            onp.testing.assert_allclose(
                value, numeric, rtol=1e-4, err_msg=name
            )


@pytest.mark.parametrize(
    "changes, match",
    [
        (dict(a_au=[4.0, 0.8, 19.0]), "innermost first"),
        (dict(mass=[0.5, -0.2, 0.3]), "mass"),
        (dict(primary_mass=0.0), "primary_mass"),
        # A negative parallax would silently mirror every orbit.
        (dict(plx=-25.0), "HierarchicalOrbit: plx"),
    ],
)
def test_out_of_domain_systems_are_rejected(changes, match):
    with pytest.raises(ValueError, match=match):
        HierarchicalOrbit(**{**SYSTEM, **changes})


def test_negative_fluxes_and_radial_velocities_are_rejected():
    system = HierarchicalOrbit(**SYSTEM)
    with pytest.raises(ValueError, match="flux"):
        system.barycentre(-0.1)
    rv = RVData(TIMES, 0 * TIMES, 1.0)
    with pytest.raises(TypeError, match="HierarchicalOrbit"):
        rv.model(system.companion(0), 0.5, 0.0, 40.0)


@pytest.mark.parametrize("k", [0, 1])
def test_outer_orbits_do_not_reach_inner_companions(k):
    def east(mass, a_au):
        system = HierarchicalOrbit(**{**SYSTEM, "mass": mass, "a_au": a_au})
        return system.companion(k).relative(T_REF)[0]

    with jax.enable_x64(True):
        mass = jax.numpy.asarray(MASSES)
        # A proposal with no period for the outermost orbit.
        a_au = jax.numpy.array([0.8, 4.0, -19.0])
        value, gradients = jax.jit(jax.value_and_grad(east, (0, 1)))(
            mass, a_au
        )
    assert onp.isfinite(value)
    assert all(onp.all(onp.isfinite(g)) for g in gradients)
