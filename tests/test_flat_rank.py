"""How many free parameters `error_scale` and `rescale_errors` count.

A common shift of all the sources changes no V² or closure phase, so freeing
every position adds one fewer pair of parameters than it names. The data's
stored (u, v) do not close exactly, which made that shift look faintly visible.
"""

import warnings

import equinox as eqx
import jax
import jax.numpy as np
import numpy as onp
import pytest

from virgil._precision import cast_tree
from virgil.coverage import VLTI_UTS, ami_grid_record, vlti_oidata
from virgil.detection import rescale_errors
from virgil.fields import GaussianField
from virgil.imaging import error_scale
from virgil.models import GaussianDisk, Image, PointSource, System
from virgil.oidata import OIData

from .test_noise_scale import LINE, _extras_data

ALL = ["env.flux", "env.dra", "env.ddec", "star.dra", "star.ddec"]
ONE = ALL[:3]  # the star's position fixed: the reference


def _disk(flux=0.3, sigma=1.3):
    return System(star=PointSource(), env=GaussianDisk(sigma, flux=flux))


def _image(flux=0.3):
    latent = 0.3 * jax.random.normal(jax.random.PRNGKey(0), (8, 8))
    env = Image(GaussianField(latent, 1.0, 2.0), 0.6, flux=flux)
    return System(star=PointSource(), env=env)


def _vlti(n=4, wavel=3.5e-6, hours=(-2.0, 0.0, 2.0)):
    return vlti_oidata(
        stations=VLTI_UTS[:n],
        hour_angles_h=hours,
        wavelengths_m=[wavel, 1.06 * wavel],
    )


def _count(function, model, data, priors):
    """``(n_flat, scales)`` of ``error_scale`` or ``rescale_errors``."""
    if function == "rescale_errors":
        _, s, report = rescale_errors(model, data, priors=priors, full=True)
    else:
        s, report = error_scale(
            model, data, priors=priors, by_observable=True, full=True
        )
    return report["n_flat"], {k: float(v) for k, v in s.items()}


def _assert_shift_not_counted(function, model, data):
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*miscounted")
        n, s = _count(function, model, data, ALL)
    n_one, one = _count(function, model, data, ONE)
    assert n == n_one == 3
    assert s == pytest.approx(one, rel=1e-6)


FUNCTIONS = {"rescale_errors": _disk, "error_scale": _image}


@pytest.mark.parametrize("function", FUNCTIONS)
@pytest.mark.parametrize(
    "geometry",
    [(3, 10e-6), (4, 1.25e-6), (4, 10e-6, (-3.0, -1.0, 1.0, 3.0))],
    ids=["3T-10um", "4T-1.25um", "4T-10um"],
)
def test_a_common_shift_is_not_a_parameter(function, geometry):
    model = FUNCTIONS[function]()
    data = _vlti(*geometry).with_model(model, key=jax.random.PRNGKey(3))
    _assert_shift_not_counted(function, model, data)


@pytest.mark.parametrize(
    "function, model",
    [
        ("rescale_errors", _disk(flux=0.002)),
        ("rescale_errors", _disk(sigma=0.08)),
        ("error_scale", _image(flux=0.002)),
    ],
    ids=["faint disk", "compact disk", "faint image"],
)
def test_a_faint_or_compact_source_does_not_amplify_the_noise(function, model):
    # Its columns are small, so no fixed cut separates the noise from them.
    data = _vlti(4, 10e-6).with_model(model, key=jax.random.PRNGKey(3))
    _assert_shift_not_counted(function, model, data)


def test_a_lone_point_source_has_no_position_to_fit():
    model = System(star=PointSource())
    data = _vlti().with_model(model, key=jax.random.PRNGKey(3))
    n, s = _count("rescale_errors", model, data, ["star.dra", "star.ddec"])
    assert n == 0
    assert s == pytest.approx(_count("rescale_errors", model, data, [])[1])


@pytest.mark.parametrize("function", FUNCTIONS)
def test_triangles_that_miss_closure_in_float64_are_closed_too(function):
    # As in some GRAVITY files, which miss by 1e-4.
    model = FUNCTIONS[function]()
    with jax.enable_x64(True):
        data = _vlti()
        miss = jax.random.normal(jax.random.PRNGKey(1), data.u.shape)
        data = eqx.tree_at(lambda d: d.u, data, data.u * (1 + 1e-4 * miss))
        data = data.with_model(model, key=jax.random.PRNGKey(3))
        _assert_shift_not_counted(function, model, data)


def _rounded_extras():
    """V², closure and differential phases, each sample rounded on its own."""
    data = _extras_data()
    scale = np.float32(1.0123457)
    return eqx.tree_at(
        lambda d: (d.u, d.v), data, (data.u * scale, data.v * scale)
    )


@pytest.mark.parametrize("function", FUNCTIONS)
def test_the_shift_is_not_counted_beside_differential_phases(function):
    model = FUNCTIONS[function]()
    data = _rounded_extras().with_model(model, key=jax.random.PRNGKey(3))
    data = data.with_continuum(lines=[LINE], order=1)
    _assert_shift_not_counted(function, model, data)


def test_the_shift_is_not_counted_over_two_datasets():
    model = _image()
    key = jax.random.PRNGKey(3)
    data = [
        _rounded_extras().with_model(model, key=key),
        _vlti(3, 1.65e-6).with_model(model, key=key),
    ]
    _assert_shift_not_counted("error_scale", model, data)


def _absolute_phases(model):
    """Complex visibilities: phases per baseline, which a shift does move."""
    data = _vlti()
    record = {k: getattr(data, k) for k in ("u", "v", "wavel", "vis", "d_vis")}
    record["phi"] = onp.zeros(data.u.size)
    record["d_phi"] = onp.full(data.u.size, 0.5)
    record["cp_flag"] = False
    return OIData(record).with_model(model, key=jax.random.PRNGKey(3))


@pytest.mark.parametrize("function", FUNCTIONS)
def test_a_shift_the_data_see_is_counted(function):
    model = FUNCTIONS[function]()
    n, _ = _count(function, model, _absolute_phases(model), ALL)
    assert n == 5


def test_a_shift_one_dataset_sees_is_counted():
    model = _image()
    closures = _vlti().with_model(model, key=jax.random.PRNGKey(4))
    data = [closures, _absolute_phases(model)]
    assert _count("error_scale", model, data, ALL)[0] == 5


def test_an_operator_over_phases_warns_only_when_barely_seen():
    # A DISCO operator has no triangles to close. Stored in float32 it sees a
    # shift faintly; in float64 the simulated one is exactly blind.
    model = _disk()
    data = OIData(ami_grid_record(pitch_m=0.5)).with_model(
        model, key=jax.random.PRNGKey(3)
    )
    data = cast_tree(data, "float32")
    with pytest.warns(UserWarning, match="miscounted"):
        _count("rescale_errors", model, data, ALL)
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*miscounted")
        # A companion fit: the star, fixed, is the reference.
        _count("rescale_errors", model, data, ONE)


def test_a_barely_constrained_combination_warns():
    from virgil._noise_scale import flat_basis

    with jax.enable_x64(True):
        a, b = jax.random.normal(jax.random.PRNGKey(0), (2, 30))
        columns = np.stack([a, a + 1e-7 * b], axis=1)
        with pytest.warns(UserWarning, match="miscounted"):
            basis = flat_basis(columns, 0.0, [], "error_scale")
        assert basis.shape[1] == 2
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            flat_basis(np.stack([a, a + 1e-5 * b], axis=1), 0.0, [], "f")


def test_closing_moves_only_data_with_closure_phases():
    from virgil._noise_scale import closed_triangles

    absolute = _absolute_phases(_disk())
    assert closed_triangles(absolute) is absolute
    with jax.enable_x64(True):
        data = _vlti()
        u = data.u.at[0].add(1e3)
        closed = closed_triangles(eqx.tree_at(lambda d: d.u, data, u))
        i1, i2, i3 = (
            onp.asarray(i) for i in (data.i_cps1, data.i_cps2, data.i_cps3)
        )
        miss = onp.abs(closed.u[i1] + closed.u[i2] - closed.u[i3]).max()
        assert miss < 1e-9 * onp.abs(closed.u).max()
        assert onp.abs(closed.u - u).max() <= 1e3
