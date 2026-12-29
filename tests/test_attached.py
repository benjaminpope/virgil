"""Time-dependent scenes: SourceModel.at, Attached, and OIData.model in time
(design/orbit_scene_joint_fitting.md R2, §5.2.7)."""

import equinox as eqx
import jax
import numpy as onp
import pytest

pytest.importorskip("jaxoplanet")

from virgil.likelihood import model_loglike  # noqa: E402
from virgil.models import (  # noqa: E402
    Attached,
    BinaryModelCartesian,
    ModulatedGaussianRim,
    OrbitalBinary,
    PointSource,
    Rotated,
    System,
    TruncatedCone,
)
from virgil.oidata import OIData, cp_indices  # noqa: E402
from virgil.orbits import HierarchicalOrbit, KeplerOrbit  # noqa: E402
from tests._shared import PAIRS, TRIANGLES  # noqa: E402

T_REF = 60500.0
ORBIT = KeplerOrbit(
    period=730.0,
    dt_peri=-100.0,
    ecc=0.3,
    inc=50.0,
    omega=60.0,
    Omega=120.0,
    a_mas=20.0,
    t_ref=T_REF,
)
STATIONS = onp.array([[0.0, 0.0], [60.0, 5.0], [25.0, 70.0], [-40.0, 45.0]])


def _epochs(mjds, wavel=2.2e-6):
    """VLTI-like data, one four-telescope frame per epoch, epoch-major."""
    delta = STATIONS[PAIRS[:, 1] - 1] - STATIONS[PAIRS[:, 0] - 1]
    i1, i2, i3 = cp_indices(PAIRS, TRIANGLES)
    n = len(PAIRS)
    rotate = onp.deg2rad(onp.arange(len(mjds)) * 25.0)  # Earth rotation
    u = onp.concatenate(
        [delta[:, 0] * onp.cos(a) - delta[:, 1] * onp.sin(a) for a in rotate]
    )
    v = onp.concatenate(
        [delta[:, 0] * onp.sin(a) + delta[:, 1] * onp.cos(a) for a in rotate]
    )
    return OIData(
        {
            "u": u,
            "v": v,
            "wavel": wavel,
            "vis": onp.ones(u.size),
            "d_vis": onp.full(u.size, 0.01),
            "phi": onp.zeros(len(i1) * len(mjds)),
            "d_phi": onp.full(len(i1) * len(mjds), 0.01),
            "i_cps1": onp.concatenate([i1 + k * n for k in range(len(mjds))]),
            "i_cps2": onp.concatenate([i2 + k * n for k in range(len(mjds))]),
            "i_cps3": onp.concatenate([i3 + k * n for k in range(len(mjds))]),
            "mjd": onp.repeat(mjds, n),
        }
    )


def test_static_scenes_are_not_time_dependent():
    scene = System(star=PointSource(), comp=PointSource(0.1, 10.0, 5.0))
    assert not scene.time_dependent
    assert scene.at(T_REF) is scene


def test_an_attached_companion_matches_static_binaries_epoch_by_epoch():
    mjds = T_REF + onp.array([0.0, 150.0, 400.0])
    data = _epochs(mjds)
    scene = System(
        primary=PointSource(), comp=Attached(PointSource(0.1), ORBIT)
    )
    assert scene.time_dependent
    with jax.enable_x64(True):
        moving = onp.asarray(data.model(scene))
        n_vis = data.vis.size
        vis, phi = [], []
        for part, mjd in zip(data.split_by_epoch(), mjds):
            dra, ddec, _ = ORBIT.relative(mjd)
            static = onp.asarray(
                part.model(BinaryModelCartesian(dra, ddec, 0.1))
            )
            vis.append(static[: part.vis.size])
            phi.append(static[part.vis.size :])
    # The data (u, v) were made in float32, so agreement is to float32.
    assert onp.allclose(moving[:n_vis], onp.concatenate(vis), atol=1e-6)
    assert onp.allclose(moving[n_vis:], onp.concatenate(phi), atol=1e-6)
    # The companion really moved: the epochs differ.
    assert not onp.allclose(phi[0], phi[1], atol=1e-3)


def test_float32_keeps_the_times_precise():
    # The orbit's t_ref is 30 years before the data's: only offsets are
    # ever handled in float32.
    far = KeplerOrbit(
        period=730.0,
        dt_peri=11000.0 - 100.0,
        ecc=0.3,
        inc=50.0,
        omega=60.0,
        Omega=120.0,
        a_mas=20.0,
        t_ref=T_REF - 11000.0,
    )
    data = _epochs(T_REF + onp.array([0.0, 150.0]))
    scene = System(primary=PointSource(), comp=Attached(PointSource(0.1), far))
    single = onp.asarray(data.model(scene))
    with jax.enable_x64(True):
        double = onp.asarray(data.model(scene))
    assert onp.allclose(single, double, atol=2e-4)


def test_a_disc_in_the_orbital_plane_brightens_towards_the_primary():
    # §5.2.7: bound to the frame, the rim's bright side faces the primary.
    disc = Attached(
        ModulatedGaussianRim(
            3.0, 1.0, 0.0, 0.0, az_amps=0.5, az_pas=0.0, flux=0.05
        ),
        ORBIT,
        bind={
            "pa": "node_pa",
            "inc": "apparent_inc",
            "az_pas": "towards_primary",
        },
    )
    npix, fov = 128, 8.0
    xs = (onp.arange(npix) - npix / 2 + 0.5) * fov / npix
    dra = (-xs)[None, :] * onp.ones((npix, 1))  # East left
    ddec = (-xs)[:, None] * onp.ones((1, npix))  # North up
    with jax.enable_x64(True):
        for dt in (0.0, 120.0, 240.0):
            at = disc.at(T_REF + dt)
            assert float(at.pa) == pytest.approx(120.0)
            assert float(at.inc) == pytest.approx(50.0)
            centred = eqx.tree_at(lambda c: (c.dra, c.ddec), at, (0.0, 0.0))
            image = onp.asarray(centred.render(npix, fov))
            bright = onp.degrees(
                onp.arctan2(onp.sum(image * dra), onp.sum(image * ddec))
            )
            want = float(ORBIT.frame(T_REF + dt)["towards_primary"])
            assert abs((bright - want + 180) % 360 - 180) < 2.0


@pytest.mark.parametrize("tilt", [30.0, -30.0])
def test_a_cone_bound_to_the_frame_brightens_towards_the_bound_angle(tilt):
    # The cone deprojects a bound sky angle into its rings' azimuth (not the
    # rim's cos(inc) mapping): the bright side lies towards the primary.
    cone = Attached(
        TruncatedCone(
            tip=0.0,
            alpha=40.0,
            s0=2.0,
            length=2.0,
            width=0.3,
            tilt=tilt,
            pa=0.0,
            az_amps=0.9,
            az_pas=0.0,
        ),
        ORBIT,
        bind={"pa": "line_pa", "az_pas": "towards_primary"},
    )
    npix, fov = 128, 24.0
    xs = (onp.arange(npix) - npix / 2 + 0.5) * fov / npix
    dra = (-xs)[None, :] * onp.ones((npix, 1))  # East left
    ddec = (-xs)[:, None] * onp.ones((1, npix))  # North up
    plain = Attached(
        TruncatedCone(
            tip=0.0, alpha=40.0, s0=2.0, length=2.0, width=0.3, tilt=tilt
        ),
        ORBIT,
        bind={"pa": "line_pa"},
    )
    with jax.enable_x64(True):
        for dt in (0.0, 200.0):
            centred = [
                eqx.tree_at(
                    lambda c: (c.dra, c.ddec), m.at(T_REF + dt), (0.0, 0.0)
                )
                for m in (cone, plain)
            ]
            excess = onp.asarray(centred[0].render(npix, fov)) - onp.asarray(
                centred[1].render(npix, fov)
            )
            bright = onp.degrees(
                onp.arctan2(onp.sum(excess * dra), onp.sum(excess * ddec))
            )
            want = float(ORBIT.frame(T_REF + dt)["towards_primary"])
            assert abs((bright - want + 180) % 360 - 180) < 3.0


def test_binding_the_azimuth_needs_a_modulation():
    with pytest.raises(ValueError, match="no azimuthal modulation"):
        Attached(
            TruncatedCone(tip=0.0, alpha=40.0, s0=2.0, length=2.0, width=0.3),
            ORBIT,
            bind={"az_pas": "towards_primary"},
        )
    with pytest.raises(ValueError, match="no attribute 'az_pas'"):
        Attached(PointSource(), ORBIT, bind={"az_pas": "towards_primary"})


def test_anchors_and_offsets():
    mjd = T_REF + 50.0
    dra, ddec, _ = (float(x) for x in ORBIT.relative(mjd))
    half = Attached(PointSource(), ORBIT, anchor=0.5).at(mjd)
    assert (float(half.dra), float(half.ddec)) == pytest.approx(
        (dra / 2, ddec / 2)
    )
    origin = Attached(PointSource(), ORBIT, anchor="primary").at(mjd)
    assert (float(origin.dra), float(origin.ddec)) == (0.0, 0.0)
    skewed = Attached(
        ModulatedGaussianRim(3.0, 1.0, 0.0, 0.0),
        ORBIT,
        bind={"pa": "line_pa"},
        offsets={"pa": 5.0},
    ).at(mjd)
    line_pa = float(ORBIT.frame(mjd)["line_pa"])
    assert float(skewed.pa) == pytest.approx(line_pa + 5.0, abs=1e-4)


def test_frame_line_pa_is_the_separation_pa_convention():
    """``frame()['line_pa']`` was left in (-180, 180], while
    ``separation_pa`` wraps to [0, 360): one convention now."""
    mjds = T_REF + onp.linspace(0.0, 730.0, 40)
    pas = onp.array([float(ORBIT.frame(m)["line_pa"]) for m in mjds])
    assert onp.all((pas >= 0.0) & (pas < 360.0))
    assert (pas > 180.0).any()  # the orbit does visit the western side
    for m, pa in zip(mjds, pas):
        assert float(ORBIT.separation_pa(m)[1]) == pytest.approx(pa, abs=1e-4)


def test_clear_errors():
    data = _epochs(T_REF + onp.array([0.0]))
    timeless = OIData({k: v for k, v in _dict(data).items() if k != "mjd"})
    scene = System(
        primary=PointSource(), comp=Attached(PointSource(0.1), ORBIT)
    )
    with pytest.raises(ValueError, match="no times"):
        timeless.model(scene)
    with pytest.raises(ValueError, match="changes with time"):
        Attached(PointSource(), ORBIT).model(1.0, 1.0, 1e-6)
    with pytest.raises(ValueError, match="no attribute"):
        Attached(PointSource(), ORBIT, bind={"pa": "line_pa"})
    with pytest.raises(ValueError, match="frame angle"):
        Attached(
            ModulatedGaussianRim(3.0, 1.0, 0.0, 0.0),
            ORBIT,
            bind={"pa": "sideways"},
        )


def _dict(data):
    i = [onp.asarray(x) for x in (data.i_cps1, data.i_cps2, data.i_cps3)]
    return {
        "u": onp.asarray(data.u),
        "v": onp.asarray(data.v),
        "wavel": onp.asarray(data.wavel),
        "vis": onp.ones(data.u.size),
        "d_vis": onp.full(data.u.size, 0.01),
        "phi": onp.zeros(i[0].size),
        "d_phi": onp.full(i[0].size, 0.01),
        "i_cps1": i[0],
        "i_cps2": i[1],
        "i_cps3": i[2],
        "mjd": data.mjd,
    }


def test_the_likelihood_is_differentiable_in_the_orbit():
    data = _epochs(T_REF + onp.array([0.0, 150.0, 400.0]))
    truth = System(
        primary=PointSource(), comp=Attached(PointSource(0.1), ORBIT)
    )
    data = data.with_model(truth)

    def loglike(period):
        orbit = eqx.tree_at(lambda o: o.period, ORBIT, period)
        scene = System(
            primary=PointSource(), comp=Attached(PointSource(0.1), orbit)
        )
        return model_loglike(scene, data)

    grad = jax.jit(jax.grad(loglike))(730.0)
    assert onp.isfinite(float(grad))
    assert float(jax.grad(loglike)(700.0)) > 0  # back towards the truth


@pytest.mark.parametrize("bind", [{"inc": "apparent_inc"}, {"pa": "line_pa"}])
def test_gradients_through_a_disc_with_angles_bound_per_sample(bind):
    # With JAX 0.11, a vmap over samples of a disc whose bound angles vary
    # per sample failed under grad (RuntimeProgramInputMismatch).
    data = _epochs(T_REF + onp.array([0.0, 100.0]))

    def loglike(inc):
        orbit = eqx.tree_at(lambda o: o.inc, ORBIT, inc)
        disc = Attached(
            ModulatedGaussianRim(
                4.0, 1.5, 30.0, 10.0, az_amps=0.5, az_pas=0.0, flux=0.02
            ),
            orbit,
            bind=bind,
        )
        return model_loglike(System(primary=PointSource(), disc=disc), data)

    assert onp.isfinite(float(jax.grad(loglike)(50.0)))


def test_attached_total_spectrum_is_its_components():
    attached = Attached(PointSource(0.1), ORBIT)
    assert onp.allclose(attached.total_spectrum(onp.array([2.0e-6])), 0.1)


INNER = KeplerOrbit(90.0, 20.0, 0.1, 70.0, 10.0, 40.0, 4.0, t_ref=T_REF)
TURN = 10.0  # degrees, North towards East


def _sum(d1, d2):
    return PointSource(0.1, *(d1 + d2))


def _turned(d1, d2):
    c, s = onp.cos(onp.deg2rad(TURN)), onp.sin(onp.deg2rad(TURN))
    x, y = d1
    return PointSource(0.1, *(onp.array([c * x + s * y, c * y - s * x]) + d2))


def _grouped(d1, d2):
    return System(
        a=PointSource(), b=PointSource(0.1, *d1), dra=d2[0], ddec=d2[1]
    )


# Each nested component, and the static one it equals given the two offsets.
NESTED = {
    "attached": (Attached(Attached(PointSource(0.1), INNER), ORBIT), _sum),
    "rotated": (
        Attached(Rotated(Attached(PointSource(0.1), INNER), TURN), ORBIT),
        _turned,
    ),
    "system": (
        Attached(
            System(a=PointSource(), b=Attached(PointSource(0.1), INNER)),
            ORBIT,
        ),
        _grouped,
    ),
    "binary": (Attached(OrbitalBinary(INNER, 0.1), ORBIT), _grouped),
}


def _static_scene(static, mjd):
    d1, d2 = (
        onp.array([float(x) for x in orbit.relative(mjd)[:2]])
        for orbit in (INNER, ORBIT)
    )
    return System(primary=PointSource(), comp=static(d1, d2))


# Closure phases (deg), visibilities and image pixels, per dtype.
ATOL = {False: 1e-3, True: 1e-6}
DTYPES = pytest.mark.parametrize(
    "x64", [False, True], ids=["float32", "float64"]
)


@DTYPES
@pytest.mark.parametrize("case", NESTED)
def test_nested_orbital_offsets_add(case, x64):
    component, static = NESTED[case]
    scene = System(primary=PointSource(), comp=component)
    mjds = T_REF + onp.array([0.0, 40.0, 400.0])
    assert scene.time_dependent
    with jax.enable_x64(x64):
        data = _epochs(mjds)
        moving = onp.asarray(data.model(scene))
        vis, phi = [], []
        for part, mjd in zip(data.split_by_epoch(), mjds):
            snapshot = scene.at(mjd)
            assert not snapshot.time_dependent
            flat = _static_scene(static, mjd)
            want = onp.asarray(part.model(flat))
            # limit: science: 1/10 of the best closure phase (0.01 deg) and
            # visibility (1e-3) precision; float64 far below both
            onp.testing.assert_allclose(
                part.model(snapshot), want, atol=ATOL[x64]
            )
            # limit: science: as above, in units of the total flux
            onp.testing.assert_allclose(
                snapshot.render(64, 64.0),
                flat.render(64, 64.0),
                atol=ATOL[x64],
            )
            vis.append(want[: part.vis.size])
            phi.append(want[part.vis.size :])
    # limit: science: as above
    onp.testing.assert_allclose(
        moving, onp.concatenate(vis + phi), atol=ATOL[x64]
    )


@DTYPES
@pytest.mark.parametrize("case", NESTED)
def test_bandwidth_smearing_follows_nested_offsets(case, x64):
    component, static = NESTED[case]
    scene = System(primary=PointSource(), comp=component)
    mjds = T_REF + onp.array([0.0, 40.0, 400.0])
    with jax.enable_x64(x64):
        data = _epochs(mjds)
        smeared = data.with_bandwidth(2.2e-6 / 20.0)
        moving = onp.asarray(smeared.model(scene))
        sharp = onp.asarray(data.model(scene))
        vis, phi = [], []
        for part, mjd in zip(smeared.split_by_epoch(), mjds):
            want = onp.asarray(part.model(_static_scene(static, mjd)))
            # limit: science: as in test_nested_orbital_offsets_add
            onp.testing.assert_allclose(
                part.model(scene.at(mjd)), want, atol=ATOL[x64]
            )
            vis.append(want[: part.vis.size])
            phi.append(want[part.vis.size :])
    # limit: science: as above
    onp.testing.assert_allclose(
        moving, onp.concatenate(vis + phi), atol=ATOL[x64]
    )
    # limit: science: smearing this wide is visible at the data's precision
    assert not onp.allclose(moving, sharp, atol=1e-3)


def test_gradients_through_nested_orbits():
    data = _epochs(T_REF + onp.array([0.0, 40.0, 400.0]))

    def scene(periods):
        inner, outer = (
            eqx.tree_at(lambda o: o.period, orbit, period)
            for orbit, period in zip((INNER, ORBIT), periods)
        )
        comp = Attached(Attached(PointSource(0.1), inner), outer)
        return System(primary=PointSource(), comp=comp)

    with jax.enable_x64(True):
        truth = jax.numpy.array([90.0, 730.0])
        data = data.with_model(scene(truth))
        loglike = jax.jit(lambda p: model_loglike(scene(p), data))
        point = 0.98 * truth
        grad = jax.jit(jax.grad(loglike))(point)
        step = 1e-5  # days
        numeric = [
            (loglike(point + h) - loglike(point - h)) / (2 * step)
            for h in step * onp.eye(2)
        ]
    assert onp.all(grad != 0.0)
    # limit: science: a sampler needs a few digits; a wrong factor or sign
    # changes a derivative by order unity
    onp.testing.assert_allclose(grad, numeric, rtol=1e-4)


@DTYPES
def test_companions_of_one_primary_as_attached_components(x64):
    system = HierarchicalOrbit(
        1.4,
        [0.5, 0.2],
        [0.1, 0.6],
        [2.0, -30.0],
        0.2,
        60.0,
        30.0,
        [100.0, 20.0],
        25.0,
        T_REF,
    )
    fluxes = [0.1, 0.05]
    scene = System(
        primary=PointSource(),
        b=Attached(PointSource(fluxes[0]), system.companion(0)),
        c=Attached(PointSource(fluxes[1]), system.companion(1)),
    )
    mjds = T_REF + onp.array([0.0, 40.0, 400.0])
    with jax.enable_x64(x64):
        data = _epochs(mjds)
        moving = onp.asarray(data.model(scene))
        vis, phi = [], []
        for part, mjd in zip(data.split_by_epoch(), mjds):
            positions = [
                [float(x) for x in system.companion(k).relative(mjd)[:2]]
                for k in (0, 1)
            ]
            static = System(
                primary=PointSource(),
                b=PointSource(fluxes[0], *positions[0]),
                c=PointSource(fluxes[1], *positions[1]),
            )
            want = onp.asarray(part.model(static))
            vis.append(want[: part.vis.size])
            phi.append(want[part.vis.size :])
            pair = OrbitalBinary(system.companion(1), 0.1).at(mjd)
            # limit: rounding: the same orbit solved twice, in one dtype
            assert (float(pair.dra), float(pair.ddec)) == pytest.approx(
                positions[1]
            )
    # limit: science: as in test_nested_orbital_offsets_add
    onp.testing.assert_allclose(
        moving, onp.concatenate(vis + phi), atol=ATOL[x64]
    )
