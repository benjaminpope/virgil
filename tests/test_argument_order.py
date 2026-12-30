"""Argument order: the model comes before the data.

The likelihood functions still accept the 0.3 order and keyword names with
a ``FutureWarning``; every other function raises a ``TypeError``.
"""

import warnings
from functools import partial

import jax
import jax.numpy as np
import matplotlib

matplotlib.use("Agg")

import numpy as onp  # noqa: E402
import pytest  # noqa: E402

from virgil.coverage import nrm_oidata  # noqa: E402
from virgil.detection import (  # noqa: E402
    bootstrap_null,
    detection_statistics,
    gaussian_null,
    injection_recovery,
    rescale_errors,
)
from virgil.epochs import Epochs  # noqa: E402
from virgil.grid_fit import (  # noqa: E402
    laplace_flux_uncertainty_grid,
    likelihood_grid,
    linear_flux_grid,
    optimized_flux_grid,
)
from virgil.inference import laplace_cov, observed_information  # noqa: E402
from virgil.likelihood import (  # noqa: E402
    flux_scale_posterior,
    inflated_errors,
    joint_data,
    joint_errors,
    joint_loglike,
    joint_prediction,
    loglike,
    model_loglike,
    numpyro_model,
    posterior_predictive_summary,
    whitened_residuals,
)
from virgil.limits import absil_limits, injection_limits  # noqa: E402
from virgil.models import BinaryModelCartesian  # noqa: E402
from virgil.orbit_search import score_orbits  # noqa: E402
from virgil.pipeline import OrbitPipeline  # noqa: E402

ORDER = "now takes the model before the data"
MODEL = BinaryModelCartesian
DATA = nrm_oidata().with_model(
    BinaryModelCartesian(60.0, -40.0, 5e-3), key=jax.random.PRNGKey(0)
)


def _future(record):
    return [w for w in record if issubclass(w.category, FutureWarning)]


def _old_order(fn, *args, **kwargs):
    """Call ``fn`` and check it raised one order warning naming ``fn``."""
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        out = fn(*args, **kwargs)
    future = _future(record)
    assert len(future) == 1, [str(w.message) for w in future]
    message = str(future[0].message)
    assert ORDER in message and f"call {fn.__name__}(" in message
    assert "stops working in virgil 0.5" in message
    assert future[0].filename == __file__
    return out


def _new_order(fn, *args, **kwargs):
    """Call ``fn`` and check it raised no FutureWarning."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # optimizer notes
        warnings.simplefilter("error", FutureWarning)
        warnings.simplefilter("error", DeprecationWarning)
        return fn(*args, **kwargs)


def _assert_same(a, b):
    leaves_a, tree_a = jax.tree_util.tree_flatten(a)
    leaves_b, tree_b = jax.tree_util.tree_flatten(b)
    assert tree_a == tree_b
    for x, y in zip(leaves_a, leaves_b):
        onp.testing.assert_array_equal(onp.asarray(x), onp.asarray(y))


# --- Values-first and joint likelihoods (argument-order PR 3) -------------

PARAMS = ["dra", "ddec", "flux"]
VALUES = np.array([60.0, -40.0, 5e-3])
DATA2 = nrm_oidata(rotation_deg=30.0).with_model(
    BinaryModelCartesian(60.0, -40.0, 5e-3), key=jax.random.PRNGKey(1)
)
JOINT_PARAMS = {"dra": 60.0, "ddec": -40.0, "flux": 5e-3}


def _joint_model(params, index):
    return BinaryModelCartesian(params["dra"], params["ddec"], params["flux"])


@pytest.mark.parametrize(
    "fn",
    [loglike],
    ids=lambda f: f.__name__,
)
def test_values_first_functions_accept_the_old_order(fn):
    new = _new_order(fn, VALUES, PARAMS, MODEL, DATA)
    by_name = _new_order(
        fn, values=VALUES, params=PARAMS, model=MODEL, data=DATA
    )
    _assert_same(by_name, new)
    _assert_same(_old_order(fn, VALUES, PARAMS, DATA, MODEL), new)
    with pytest.warns(FutureWarning, match="data_obj=") as record:
        out = fn(VALUES, PARAMS, model=MODEL, data_obj=DATA)
    assert len(_future(record)) == 1
    _assert_same(out, new)


@pytest.mark.parametrize(
    "fn", [joint_prediction, joint_loglike], ids=lambda f: f.__name__
)
def test_joint_functions_take_the_model_first(fn):
    data = (DATA, DATA2)
    new = _new_order(fn, JOINT_PARAMS, _joint_model, data)
    _assert_same(_new_order(fn, JOINT_PARAMS, _joint_model, list(data)), new)
    _assert_same(_old_order(fn, JOINT_PARAMS, data, _joint_model), new)
    with pytest.warns(FutureWarning) as record:
        out = fn(JOINT_PARAMS, model_fn=_joint_model, observations=data)
    messages = [str(w.message) for w in _future(record)]
    assert len(messages) == 2
    assert any("model_fn=" in m for m in messages)
    assert any("observations=" in m for m in messages)
    _assert_same(out, new)


def test_loglike_old_order_under_jit_and_grad():
    new = _new_order(loglike, VALUES, PARAMS, MODEL, DATA)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        old = jax.jit(lambda v: loglike(v, PARAMS, DATA, MODEL))(VALUES)
        # argnums=0 is the values, whose position does not change.
        grad_old = jax.grad(loglike)(VALUES, PARAMS, DATA, MODEL)
    assert sum(ORDER in str(w.message) for w in _future(record)) == 2
    onp.testing.assert_allclose(old, new, rtol=1e-6)
    grad_new = _new_order(jax.grad(loglike), VALUES, PARAMS, MODEL, DATA)
    _assert_same(grad_old, grad_new)


@pytest.mark.parametrize(
    "fn",
    [whitened_residuals, model_loglike, flux_scale_posterior],
    ids=lambda f: f.__name__,
)
def test_model_first_functions_accept_their_old_names(fn):
    scene = BinaryModelCartesian(*VALUES)
    new = _new_order(fn, scene, DATA)
    _assert_same(_new_order(fn, model=scene, data=DATA), new)
    with pytest.warns(FutureWarning) as record:
        out = fn(model_object=scene, data_obj=DATA)
    messages = [str(w.message) for w in _future(record)]
    assert len(messages) == 2
    assert any("model_object=" in m for m in messages)
    assert any("data_obj=" in m for m in messages)
    _assert_same(out, new)
    with pytest.raises(TypeError, match="both data= and data_obj="):
        fn(scene, data=DATA, data_obj=DATA)


def test_numpyro_model_and_posterior_summary_accept_data_obj():
    import numpyro.distributions as dist

    priors = {"flux": dist.LogUniform(1e-4, 0.1)}
    template = BinaryModelCartesian(60.0, -40.0, 5e-3)
    with pytest.warns(FutureWarning, match="data_obj="):
        numpyro_model(template, priors, data_obj=DATA)
    samples = {"flux": np.array([4e-3, 5e-3, 6e-3])}
    new = _new_order(posterior_predictive_summary, samples, template, DATA)
    with pytest.warns(FutureWarning, match="data_obj="):
        old = posterior_predictive_summary(samples, template, data_obj=DATA)
    _assert_same(old, new)


def test_numpyro_model_accepts_the_old_regularisers_keyword():
    with pytest.warns(FutureWarning, match="regularisers="):
        numpyro_model(MODEL, {}, DATA, regularisers=())


def test_joint_helpers_accept_their_old_names():
    prediction = DATA.model(BinaryModelCartesian(*VALUES))
    with pytest.warns(FutureWarning, match="data_obj="):
        errors = inflated_errors(data_obj=DATA, prediction=prediction)
    _assert_same(errors, inflated_errors(DATA, prediction))
    with pytest.warns(FutureWarning, match="observations="):
        joint = joint_data(observations=[DATA])
    _assert_same(joint, joint_data([DATA]))
    with pytest.warns(FutureWarning, match="observations="):
        joint = joint_errors(observations=[DATA])
    _assert_same(joint, joint_errors([DATA]))


# --- Old positional calls of the functions whose shim is gone ------------

NULL = BinaryModelCartesian(0.0, 0.0, 0.0)
GRID = {
    "dra": np.array([40.0, 80.0]),
    "ddec": np.array([-60.0, -20.0]),
    "flux": np.array([1e-3, 1e-2]),
}
EPOCHS = Epochs({"a": DATA, "b": DATA}, times={"a": 0.0, "b": 1.0})
CHECKED = "model comes before the data"  # virgil's own check
NATIVE = "positional argument"  # Python's, for keyword-only parameters

OLD_CALLS = [
    (detection_statistics, (DATA, MODEL, GRID), CHECKED),
    (gaussian_null, (DATA, NULL), CHECKED),
    (rescale_errors, (DATA, NULL), CHECKED),
    (bootstrap_null, (DATA, NULL), CHECKED),
    (
        partial(injection_recovery, n_null=1),
        (DATA, NULL, MODEL, GRID, 0),
        CHECKED,
    ),
    (optimized_flux_grid, (DATA, MODEL, GRID), CHECKED),
    (linear_flux_grid, (DATA, MODEL, GRID), CHECKED),
    (laplace_flux_uncertainty_grid, (DATA, MODEL, GRID), CHECKED),
    (laplace_cov, (VALUES, PARAMS, DATA, MODEL), CHECKED),
    (observed_information, (VALUES, PARAMS, DATA, MODEL), CHECKED),
    (absil_limits, (DATA, MODEL, GRID, 3.0), CHECKED),
    (injection_limits, ([DATA, DATA], MODEL, GRID, 3.0), CHECKED),
    (score_orbits, (EPOCHS, MODEL, {}), "epochs must be an Epochs"),
    (likelihood_grid, (DATA, MODEL, GRID), NATIVE),
    (OrbitPipeline, (EPOCHS, "run"), NATIVE),
]


@pytest.mark.parametrize(
    "fn, args, message",
    OLD_CALLS,
    ids=[getattr(c[0], "func", c[0]).__name__ for c in OLD_CALLS],
)
def test_an_old_positional_call_raises(fn, args, message):
    with pytest.raises(TypeError, match=message):
        fn(*args)
