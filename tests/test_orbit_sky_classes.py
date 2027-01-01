"""ThieleInnesOrbit and StateVectorOrbit as the orbit of a scene."""

import jax
import jax.numpy as np
import numpy as onp
import pytest

from tests.test_epochs import _night
from virgil.epochs import Epochs
from virgil.models import Attached, OrbitalBinary, PointSource
from virgil.orbits import (
    KeplerOrbit,
    RVData,
    StateVectorOrbit,
    ThieleInnesOrbit,
)

T0 = 60000.0
MJD = T0 + onp.array([0.0, 13.0, 47.0, 88.0])


def _kepler():
    return KeplerOrbit(101.0, 7.0, 0.4, 55.0, 40.0, 70.0, 8.0, t_ref=T0)


def _thiele_innes(k):
    a, b, f, g = k.thiele_innes()[:4]
    return ThieleInnesOrbit(k.period, k.dt_peri, k.ecc, a, b, f, g, t_ref=T0)


@pytest.mark.parametrize("make", [_thiele_innes, StateVectorOrbit.from_kepler])
def test_the_binary_follows_the_kepler_orbit(make):
    with jax.enable_x64(True):
        k = _kepler()
        orbit = make(k)
        dra, ddec, dz = k.relative(MJD)
        for i, t in enumerate(MJD):
            b = OrbitalBinary(orbit, 0.1).at(t)
            onp.testing.assert_allclose(
                [b.dra, b.ddec], [dra[i], ddec[i]], rtol=1e-9
            )
        if isinstance(orbit, StateVectorOrbit):  # Thiele–Innes: dz arbitrary
            onp.testing.assert_allclose(
                orbit._relative(MJD - T0)[2], dz, rtol=1e-9
            )


def test_a_state_vector_binds_a_scene_part_to_its_frame():
    with jax.enable_x64(True):
        k = _kepler()
        got = Attached(PointSource(0.1), StateVectorOrbit.from_kepler(k))
        want = Attached(PointSource(0.1), k)
        a, b = got.at(MJD[1]), want.at(MJD[1])
        onp.testing.assert_allclose(
            [a.dra, a.ddec], [b.dra, b.ddec], rtol=1e-9
        )


def test_a_thiele_innes_orbit_refuses_radial_velocities():
    data = RVData(MJD, onp.zeros(4), onp.ones(4), t_ref=T0)
    with pytest.raises(TypeError, match="sign of the line-of-sight"):
        data.model(_thiele_innes(_kepler()), 0.5, 0.0, 100.0)


def test_a_thiele_innes_orbit_refuses_a_frame():
    with pytest.raises(TypeError, match="sign of the line-of-sight"):
        Attached(PointSource(0.1), _thiele_innes(_kepler()))


@pytest.mark.parametrize("make", [_thiele_innes, StateVectorOrbit.from_kepler])
def test_epoch_snapshots_follow_the_kepler_orbit(make):
    epochs = Epochs({"a": _night(T0), "b": _night(T0 + 30.0)})
    with jax.enable_x64(True):
        k = _kepler()
        got = epochs.snapshots(OrbitalBinary(make(k), 0.1))
        want = epochs.snapshots(OrbitalBinary(k, 0.1))
        for a, b in zip(got, want):
            onp.testing.assert_allclose(
                [a.dra, a.ddec], [b.dra, b.ddec], rtol=1e-9
            )


def _sky(orbit):
    binary = OrbitalBinary(orbit, 0.1).at(T0 + 13.0)
    return np.stack([binary.dra, binary.ddec])


def _thiele_innes_gradient(constants):
    def sky(v):
        return _sky(ThieleInnesOrbit(101.0, 7.0, 0.4, *v, t_ref=T0))

    return jax.jacrev(sky)(np.asarray(constants))


@pytest.mark.parametrize(
    "constants",
    [(8.0, -1.0, 1.0, 8.0), (8.0, 1.0, 1.0, -8.0), (8.0, 1e-6, 0.0, 8.0)],
    ids=["face-on", "retrograde", "nearly face-on"],
)
@pytest.mark.parametrize("x64", [True, False])
def test_a_face_on_thiele_innes_binary_has_a_gradient(constants, x64):
    with jax.enable_x64(True):
        k = KeplerOrbit(101.0, 7.0, 0.4, 0.0, 0.0, 0.0, 1.0, t_ref=T0)
        x, y = k._relative(13.0)[1::-1]  # the unit orbit's X and Y
    with jax.enable_x64(x64):
        got = _thiele_innes_gradient(constants)
    # ddec = A X + F Y and dra = B X + G Y
    want = [[0.0, x, 0.0, y], [x, 0.0, y, 0.0]]
    onp.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("ecc, inc", [(0.4, 0.0), (0.0, 55.0), (0.0, 0.0)])
def test_the_state_vector_gradient_holds_face_on_and_circular(ecc, inc):
    with jax.enable_x64(True):
        kepler = KeplerOrbit(101.0, 7.0, ecc, inc, 40.0, 70.0, 8.0, t_ref=T0)
        state = StateVectorOrbit.from_kepler(kepler)
        names = ("dra", "ddec", "vra", "vdec", "dz", "vz", "mu")
        x = onp.array([float(getattr(state, n)) for n in names])
        if inc == 0.0:
            x[4:6] = 0.0  # dz and vz exactly in the sky plane

        def sky(v):
            scene = OrbitalBinary(StateVectorOrbit(*v, t_ref=T0), 0.1)
            binary = scene.at(T0 + 13.0)
            return np.stack([binary.dra, binary.ddec])

        got = jax.jacfwd(sky)(x)
        onp.testing.assert_allclose(
            jax.jacrev(sky)(x), got, rtol=1e-9, atol=1e-12
        )
        for i in range(7):
            step = onp.zeros(7)
            step[i] = 1e-5 * max(abs(x[i]), 1.0)
            fd = (sky(x + step) - sky(x - step)) / (2 * step[i])
            onp.testing.assert_allclose(got[:, i], fd, rtol=1e-6, atol=1e-7)


def test_the_state_vector_orbit_follows_kepler_over_many_periods():
    with jax.enable_x64(True):
        kepler = KeplerOrbit(101.0, 7.0, 0.95, 55.0, 40.0, 70.0, 8.0, t_ref=T0)
        state = StateVectorOrbit.from_kepler(kepler)
        dt = np.linspace(-1000.0, 1000.0, 4001)
        onp.testing.assert_allclose(
            state._relative(dt), kepler._relative(dt), rtol=0, atol=1e-8
        )
