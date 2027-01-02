import dataclasses
import os
import subprocess
import sys
import warnings
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as np
import numpy as onp
import lineax as lx
import optimistix as optx
import numpyro
import numpyro.distributions as dist
import pytest

from virgil._precision import cast_tree, run_in
from virgil.coverage import ami_grid_record, nrm_oidata, vlti_oidata
from virgil.fitting import (
    _gn_diagonal,
    _gn_params_diagonal,
    _GradientStoppedLM,
    _hessian_diagonal,
    _lm_residuals,
    _box,
    _Objective,
    _scale_by_guarded_lbfgs,
    _shrunk_image,
    fit,
)
from virgil.imaging import (
    TSV,
    TV,
    Centroid,
    MaxEntropy,
    StarletL1,
    Laplacian,
    LogSum,
    image_priors,
    l_curve,
)
from virgil.likelihood import numpyro_model, whitened_residuals
from virgil.models import (
    BinaryModelCartesian,
    GaussianDisk,
    GaussianRing,
    Image,
    LinearImage,
    MultipoleDisk,
    PointSource,
    QuadraticLimbDarkenedDisk,
    System,
)
from virgil.oidata import OIData
from virgil.radio import CalibrationNuisance, ComplexVisData
from virgil.scenes import gaussian_blob

from ._compiles import count_compiles
from ._shared import vlti_night
from ._test_data import oidata

TRUTH = BinaryModelCartesian(150.0, -80.0, 0.02)
DATA = oidata.with_model(TRUTH, key=jax.random.PRNGKey(0))
PRIORS = {
    "dra": dist.Uniform(-400.0, 400.0),
    "ddec": dist.Uniform(-400.0, 400.0),
    "flux": dist.Uniform(0.0, 0.5),
}
START = BinaryModelCartesian(140.0, -70.0, 0.01)


def _image_fit(npix=16):
    """A star + Image scene's data, and a flat starting model with priors."""
    data = OIData(ami_grid_record(pitch_m=0.5))
    truth = System(
        star=PointSource(),
        env=Image.from_brightness(
            gaussian_blob(npix, 12.0, 25.0, dra=20.0), 12.0, flux=0.1
        ),
    )
    data = data.with_model(truth, key=jax.random.PRNGKey(1))
    start = System(
        star=PointSource(), env=Image(np.zeros((npix, npix)), 12.0, flux=0.1)
    )
    return start, image_priors(start), data


@pytest.mark.parametrize("method", ["lm", "lbfgs", "adam"])
def test_fit_recovers_a_binary(method):
    options = {"max_steps": 3000} if method == "adam" else {}
    result = fit(START, PRIORS, DATA, method=method, **options)
    assert abs(result.values["dra"] - 150.0) < 3.0
    assert abs(result.values["ddec"] + 80.0) < 3.0
    assert abs(result.values["flux"] - 0.02) < 2e-3
    assert result.info["chi2_red"] < 1.5
    assert result.info["converged"] in (True, None)


@pytest.mark.validates("virgil.fitting.fit", roots=["self-consistency"])
def test_optimizers_agree_on_a_binary():
    lm = fit(START, PRIORS, DATA, method="lm")
    lbfgs = fit(START, PRIORS, DATA, method="lbfgs")
    for path in PRIORS:
        assert np.allclose(lm.values[path], lbfgs.values[path], rtol=1e-4)


def test_a_function_model_needs_starting_values():
    def binary(dra, ddec, flux):
        return BinaryModelCartesian(dra, ddec, flux)

    with pytest.raises(ValueError, match="init"):
        fit(binary, PRIORS, DATA)
    init = {"dra": 140.0, "ddec": -70.0, "flux": 0.01}
    result = fit(binary, PRIORS, DATA, init=init)
    assert abs(result.values["dra"] - 150) < 3
    assert result.info["function_model"] is True
    assert fit(START, PRIORS, DATA).info["function_model"] is False


@pytest.mark.validates("virgil.fitting.fit", roots=["self-consistency"])
def test_float32_and_float64_fits_agree():
    x64 = fit(START, PRIORS, DATA, dtype="float64")
    x32 = fit(START, PRIORS, DATA, dtype="float32")
    ambient = np.float64 if jax.config.jax_enable_x64 else np.float32
    for path in PRIORS:
        assert x64.values[path].dtype == ambient  # cast back after the fit
        assert np.allclose(x32.values[path], x64.values[path], rtol=1e-3)
    # Both converge. With a fixed gtol = 1e-4, below what rounding lets the
    # float32 gradient reach, the float32 fit ran all 1000 LM steps (where
    # float64 takes 7).
    for result in (x64, x32):
        assert result.info["converged"] is True
        assert result.info["steps"] < 50


def test_lm_and_lbfgs_agree_on_a_tsv_image():
    start, priors, data = _image_fit()
    regularizers = [TSV(1e3, path="env", beam_mas=12.0)]
    # A tight tolerance, so that this tests the solution, not the stopping
    # rule (at the default tolerance their losses can differ by ~2%).
    options = {"gtol": 1e-7, "max_steps": 20_000}
    lm = fit(start, priors, data, regularizers, method="lm", **options)
    lbfgs = fit(start, priors, data, regularizers, method="lbfgs", **options)
    assert np.isclose(lm.info["loss"], lbfgs.info["loss"], rtol=2e-3)
    a, b = lm.model.env.brightness, lbfgs.model.env.brightness
    a, b = a - a.mean(), b - b.mean()
    assert np.sum(a * b) / np.sqrt(np.sum(a * a) * np.sum(b * b)) > 0.99


def test_bijections_keep_parameters_in_their_support():
    objective = _Objective(START, PRIORS, DATA)
    values = objective.constrain(objective.init())
    assert np.allclose(values["flux"], 0.01)
    assert np.allclose(values["dra"], 140.0)
    stretched = objective.constrain({p: np.asarray(50.0) for p in PRIORS})
    assert 0.0 < stretched["flux"] < 0.5
    assert -400.0 < stretched["dra"] < 400.0


@pytest.mark.parametrize(
    "flux_prior, flux_start",
    [
        (dist.Uniform(0.0, 0.5), 0.0),
        (dist.HalfNormal(0.1), 0.0),
        (dist.HalfNormal(0.1), -0.01),  # outside the support
    ],
)
def test_a_start_on_a_bound_is_nudged_inside_it(flux_prior, flux_start):
    priors = {**PRIORS, "flux": flux_prior}
    start = BinaryModelCartesian(400.0, -70.0, 0.01)
    objective = _Objective(start, priors, DATA)
    # dra is on its upper bound, flux on (or past) its lower one.
    z = objective.init({"dra": 400.0, "ddec": -70.0, "flux": flux_start})
    assert all(np.all(np.isfinite(v)) for v in z.values())
    values = objective.constrain(z)
    assert abs(values["dra"] - 400.0) < 0.1  # not the prior mean, 0
    assert 0.0 < values["flux"] < 1e-3
    assert np.isfinite(objective.loss(z))


def test_a_noise_start_on_a_bound_with_an_infinite_mean_is_nudged_inside():
    # HalfCauchy has no finite mean, so the mean is no fallback.
    objective = _Objective(
        START, PRIORS, DATA, noise={"vis_scale": dist.HalfCauchy(1.0)}
    )
    for start in (0.0, -1.0):  # on the bound, outside it
        z = objective.init({"noise.vis_scale": start})
        assert all(np.all(np.isfinite(v)) for v in z.values())
        scale = float(objective.constrain(z)["noise.vis_scale"])
        assert 0.0 < scale < 1e-3


def test_nudge_inside_finds_the_bounds_of_a_vector_prior():
    from virgil.fitting import _nudge_inside

    prior = dist.Uniform(0.0, 1.0).expand([3]).to_event(1)
    got = _nudge_inside(prior, np.array([0.0, 0.5, 1.0]))
    assert np.all(got > 0.0) and np.all(got < 1.0)
    assert float(got[1]) == 0.5


def test_a_non_finite_start_is_rejected_by_path():
    objective = _Objective(START, PRIORS, DATA)
    with pytest.raises(ValueError, match="ddec"):
        objective.init({"dra": 140.0, "ddec": float("nan"), "flux": 0.01})


def test_residuals_and_loss_are_consistent():
    objective = _Objective(START, PRIORS, DATA)
    z0 = objective.init()
    z1 = {k: v + 0.1 for k, v in z0.items()}
    half = [0.5 * np.sum(objective.residuals(z) ** 2) for z in (z0, z1)]
    loss = [objective.loss(z) for z in (z0, z1)]
    # Uniform priors are flat, so loss = 0.5 Σ r² + const.
    assert np.allclose(half[1] - half[0], loss[1] - loss[0], rtol=1e-4)


def test_normal_priors_are_least_squares_terms():
    priors = dict(PRIORS, dra=dist.Normal(150.0, 2.0))
    objective = _Objective(START, priors, DATA)
    r = objective.residuals(objective.init())
    assert r.size == DATA.n_residuals + 1
    assert np.isclose(r[-1], (140.0 - 150.0) / 2.0)


def test_non_least_squares_objectives_default_to_lbfgs():
    start, priors, data = _image_fit()
    regularizers = [TV(1.0, path="env", beam_mas=12.0)]
    objective = _Objective(start, priors, data, regularizers)
    with pytest.raises(TypeError, match="lbfgs"):
        objective.residuals(objective.init())
    result = fit(start, priors, data, regularizers, max_steps=50)
    assert result.info["method"] == "lbfgs"
    # Maximum entropy has a least-squares form, but LM is not its default.
    entropy = [MaxEntropy(1.0, path="env")]
    assert (
        fit(start, priors, data, entropy, max_steps=50).info["method"]
        == "lbfgs"
    )
    assert (
        fit(start, priors, data, entropy, method="lm", max_steps=50).info[
            "method"
        ]
        == "lm"
    )


# Its own test: every fit compiles its own loop, and together with the image fits
# above they passed the 30 s budget on slow runners.
def test_priors_decide_the_default_method():
    # A prior with no least-squares form (here a Beta flux) also falls back.
    beta = dict(PRIORS, flux=dist.Beta(1.0, 20.0))
    assert fit(START, beta, DATA).info["method"] == "lbfgs"
    # LogUniform is flat in log flux, the coordinate it is fitted in, so it
    # keeps LM (it used to fall back to L-BFGS).
    log_uniform = dict(PRIORS, flux=dist.LogUniform(1e-4, 0.5))
    assert fit(START, log_uniform, DATA).info["method"] == "lm"


def test_numpyro_model_accepts_prior_regularizers_only():
    start, _, data = _image_fit()
    pixels = dist.Normal(np.zeros((16, 16)), 3.0).to_event(2)
    priors = {"env.log_brightness": pixels}
    with pytest.raises(ValueError, match="TSV"):
        numpyro_model(
            start, priors, data, [TSV(1.0, path="env", beam_mas=12.0)]
        )
    model = numpyro_model(start, priors, data, [Centroid(10.0, path="env")])
    trace = numpyro.handlers.trace(
        numpyro.handlers.seed(model, jax.random.PRNGKey(0))
    ).get_trace()
    assert {"loglike", "regularizer_0"} <= set(trace)


def test_fit_rejects_bad_paths_flux_priors_and_methods():
    # zodiax raises ValueError (0.4.1) or KeyError (newer) for unknown paths.
    with pytest.raises((KeyError, ValueError), match="nonsense"):
        fit(TRUTH, {"nonsense": dist.Uniform(0.0, 1.0)}, DATA)
    with pytest.raises(ValueError, match="negative"):
        fit(TRUTH, {"flux": dist.Normal(0.0, 1.0)}, DATA)
    with pytest.raises(ValueError, match="method"):
        fit(START, PRIORS, DATA, method="newton")
    for bad in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="max_step_size"):
            fit(START, PRIORS, DATA, method="lbfgs", max_step_size=bad)


def test_precision_helpers():
    tree = {"a": np.ones(3), "b": np.ones(2, dtype=np.complex64), "n": 3}
    before = jax.config.jax_enable_x64
    with run_in("float64"):
        cast = cast_tree(tree, "float64")
        assert cast["a"].dtype == np.float64
        assert cast["b"].dtype == np.complex128
        assert cast["n"] == 3
    assert jax.config.jax_enable_x64 == before
    with pytest.raises(ValueError):
        with run_in("float16"):
            pass
    assert onp.asarray(cast_tree(tree, "float32")["a"]).dtype == onp.float32
    # nothing to convert, so nothing is copied
    single = {"a": np.ones(2, dtype=np.float32)}
    assert cast_tree(single, "float32")["a"] is single["a"]


# CI has no Apple GPU, so the second of two CPU devices stands in for one
_TWO_DEVICES = """
import io, logging
import jax, numpyro.distributions as dist
import jax.numpy as np
import numpy as onp
from virgil import _noise_scale, _precision, imaging, laplace_cov, radio_clean
from virgil._precision import cast_tree, run_in
from virgil.detection import rescale_errors
from virgil.fields import GaussianField
from virgil.fitting import fit
from virgil.imaging import log_evidence
from virgil.models import Image, PointSource, System
from virgil.radio_clean import clean
from tests import test_evidence, test_radio_clean
from tests.test_fitting import DATA, PRIORS, START, TRUTH

cpu, gpu = jax.devices()
_precision._lacks_float64 = lambda device: device == gpu


def on(tree, device):
    return all(x.devices() == {device} for x in jax.tree.leaves(tree))


with jax.enable_x64(True):
    data, start = cast_tree((DATA, START), "float64")
    priors = {
        k: dist.Uniform(np.asarray(p.low, float), np.asarray(p.high, float))
        for k, p in PRIORS.items()
    }
    x = np.arange(3.0)
    pinned = (
        jax.device_put(np.arange(3), cpu),
        jax.device_put(jax.random.key(0), cpu),
    )

with jax.default_device(gpu):
    try:
        with run_in("float64"), run_in("float64"), run_in("float32"):
            assert on(np.ones(3), cpu)
            raise KeyError
    except KeyError:
        pass
    assert jax.config.jax_default_device == gpu
    assert not jax.config.jax_enable_x64

    # a committed integer array would pull jitted code to its device
    y, n, key = cast_tree((x, *pinned), "float32")
    assert jax.jit(lambda a, b: a + b)(y, pinned[0]).devices() == {cpu}
    assert jax.jit(lambda a, b: a + b)(y, n).devices() == {gpu}
    assert on((y, n, key), gpu) and y.dtype == np.float32
    traced = jax.jit(lambda a: cast_tree((a, x), "float32"))(y)
    assert on(traced, gpu)

    log = io.StringIO()
    logging.getLogger("jax").addHandler(logging.StreamHandler(log))
    with jax.log_compiles(True):
        single = fit(start, priors, data, dtype="float32")
    lines = [x for x in log.getvalue().splitlines() if "Compiling" in x]
    # reading a float64 start compiles a copy and a conversion, on the CPU
    reads = ("jit(copy)", "jit(convert_element_type)")
    fitted = [x for x in lines if not any(r in x for r in reads)]
    assert fitted and not any("float64" in x for x in fitted)
    double = fit(start, priors, data)

# cast_tree to float64 outside run_in keeps the array off the limited device
with jax.enable_x64(True), jax.default_device(gpu):
    z = cast_tree(x, "float64")
    assert on(z, cpu) and z.dtype == np.float64

# data committed to the limited device, used from a CPU scope
committed = jax.device_put(DATA, gpu)
reference = fit(start, priors, data)
from_cpu = fit(start, priors, committed)
assert on((from_cpu.model, from_cpu.values), cpu)
for name, value in reference.values.items():
    assert from_cpu.values[name] == value, name
with jax.default_device("cpu"):
    back = cast_tree(jax.device_put(np.arange(3.0), gpu), "float32")
    assert on(back, cpu)

# values left on the limited device, and the noise estimator's own block
params, values = ["dra", "ddec", "flux"], [150.0, -80.0, 0.02]
seen, group_scales = [], _noise_scale._group_scales
_noise_scale._group_scales = lambda *args: (
    seen.append(jax.config.jax_default_device) or group_scales(*args)
)
with jax.default_device(gpu):
    left = jax.device_put(np.asarray(values), gpu)
    cov = laplace_cov(left, params, TRUTH, committed)
    rescale_errors(TRUTH, committed)
assert on(cov, gpu) and seen == [cpu]

# log_evidence and clean, again with the data left on the limited device
z = jax.random.normal(jax.random.key(1), (8, 8))
env = Image(GaussianField(z, 1.5, 2.0), 1.0, flux=0.4)
inputs = (
    System(star=PointSource(), env=env),
    test_evidence.DATA,
    test_radio_clean._data([(1.0, 48, 48)]),
)
flux = {"env.flux": dist.Uniform(0.0, 1.0)}


def images(scene, image_data, radio):
    return (
        log_evidence(scene, image_data),
        log_evidence(scene, image_data, priors=flux),
        clean(radio, 97, 40.0, niter=50).model,
    )


expected = images(*inputs)
jacobians, cleaning = [], []
singular, model_vis = imaging._singular_values, radio_clean._model_vis
imaging._singular_values = lambda jac: (
    jacobians.append(jac.devices()) or singular(jac)
)
radio_clean._model_vis = lambda *args: (
    cleaning.append((jax.config.jax_default_device, type(args[1])))
    or model_vis(*args)
)
with jax.default_device(gpu):
    found = images(*jax.device_put(inputs, gpu))
assert jacobians == [{cpu}]
assert cleaning and set(cleaning) == {(cpu, onp.ndarray)}
for a, b in zip(found, expected):
    assert np.allclose(np.asarray(a), np.asarray(b), rtol=1e-6)

for result in (single, double):
    assert on((result.model, result.values), gpu)
    assert result.values["dra"].dtype == np.float32
for name, value in reference.values.items():
    assert double.values[name] == value, name

# with no CPU backend, float32 work stays put and float64 says what to do
_precision._cpu_device = lambda: None
with jax.default_device(gpu):
    alone = fit(start, priors, jax.device_put(DATA, gpu), dtype="float32")
    assert on((alone.model, alone.values), gpu)
    try:
        with run_in("float64"):
            pass
    except RuntimeError as error:
        assert "JAX_PLATFORMS" in str(error)
    else:
        raise AssertionError("float64 ran without a CPU device")
"""


def test_float64_leaves_a_device_that_lacks_it():
    env = dict(
        os.environ,
        JAX_PLATFORMS="cpu",
        JAX_NUM_CPU_DEVICES="2",
        JAX_ENABLE_X64="0",
    )
    run = subprocess.run(
        [sys.executable, "-c", _TWO_DEVICES],
        cwd=Path(__file__).parents[1],
        env=env,
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stderr[-3000:]


def _gpu_steps(gpu):
    """virgil#921's paths on small data: ``laplace_samples`` in an ordinary GPU
    scope, then inputs committed to ``gpu``; returns ``newton_polish``'s result.
    """
    from tests import test_evidence
    from virgil.fields import GaussianField
    from virgil.imaging import (
        MaxEntropy,
        image_priors,
        kkt_report,
        laplace_samples,
        log_evidence,
        newton_polish,
    )
    from virgil.models import LinearImage

    data = test_evidence.DATA
    z = jax.random.normal(jax.random.key(1), (4, 4))
    env = Image(GaussianField(z, 1.5, 2.0), 1.0, flux=0.4)
    scene = System(star=PointSource(), env=env)
    pixels = LinearImage(
        np.full((4, 4), 0.25), 12.0, parametrization="sqrt", reference_flux=1.0
    )
    # a prior that holds an array, so leaving it on the GPU matters
    flux = {"env.flux": dist.HalfNormal(np.asarray(1.0))}
    priors = {**image_priors(scene), **flux}
    pixel_priors = image_priors(pixels)
    mem = [MaxEntropy(1.0)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # two steps do not converge
        latent = fit(scene, priors, data, max_steps=2)
        image = fit(
            pixels, pixel_priors, data, mem, method="lbfgsb", max_steps=2
        )

        def put(tree):
            return jax.device_put(tree, gpu)

        def left(r):
            return dataclasses.replace(
                r, model=put(r.model), values=put(r.values)
            )

        with jax.default_device(gpu):
            laplace_samples(scene, data, 2, jax.random.key(2), priors=flux)
            fit(put(scene), put(priors), put(data), max_steps=2)
            log_evidence(scene, data, priors=put(flux))
            kkt_report(left(latent), put(priors), put(data), level=1)
            polished = newton_polish(
                left(image), pixel_priors, put(data), mem, max_steps=1
            )
    return polished


# the second of two CPU devices stands in for one without float64
_COMMITTED = """
import logging
import jax
from virgil import _precision, fitting, imaging
from tests.test_fitting import _gpu_steps

cpu, gpu = jax.devices()
_precision._lacks_float64 = lambda device: device == gpu
compiled, placed = [], []


class Spy(logging.Handler):
    def emit(self, record):
        message = record.getMessage()
        if "Compiling" in message and _precision._active_device() == gpu:
            if "float64" in message:
                compiled.append(message[:200])


logging.getLogger("jax").addHandler(Spy())
logging.getLogger("jax").propagate = False


# a committed array shows in no value or dtype here, since this "GPU" has
# float64, so record the model that reaches the objective and each prior that
# is evaluated (priors the objective only holds are moved when it is cast)
def watch(tree):
    placed.extend(
        x.devices()
        for x in jax.tree_util.tree_leaves(tree)
        if isinstance(x, jax.Array)
        and not isinstance(x, jax.core.Tracer)
        and x.committed
    )


build, log_prior = fitting._Objective.__init__, imaging._log_prior


def spy_build(self, model, priors, *args, **kwargs):
    watch(model)
    build(self, model, priors, *args, **kwargs)


def spy_prior(prior, value):
    watch(prior)
    return log_prior(prior, value)


fitting._Objective.__init__, imaging._log_prior = spy_build, spy_prior
jax.config.update("jax_log_compiles", True)
polished = _gpu_steps(gpu)
assert not compiled, compiled[:3]
assert not any(gpu in x for x in placed)
# committed to the CPU, so the caller's next operation stays there
values = polished.values["pixels"]
assert values.committed and values.devices() == {cpu}
"""


def test_committed_inputs_stay_off_a_device_that_lacks_float64():
    env = {**os.environ, "JAX_PLATFORMS": "cpu", "JAX_NUM_CPU_DEVICES": "2"}
    run = subprocess.run(
        [sys.executable, "-c", _COMMITTED],
        cwd=Path(__file__).parents[1],
        env={**env, "JAX_ENABLE_X64": "0"},
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stderr[-3000:]


def test_committed_inputs_on_an_apple_gpu():
    try:
        mtl = jax.devices("mtl")[0]
    except RuntimeError:
        pytest.skip("no Apple GPU (jax-graft)")
    polished = _gpu_steps(mtl)
    with jax.default_device(mtl):
        polished.values["pixels"] * 2  # the caller's next operation


def test_fit_on_an_apple_gpu():
    try:
        mtl = jax.devices("mtl")[0]
    except RuntimeError:
        pytest.skip("no Apple GPU (jax-graft)")
    with jax.enable_x64(True):
        data = cast_tree(DATA, "float64")
    with jax.default_device(mtl):
        for dtype in ("float32", "float64"):
            result = fit(START, PRIORS, data, dtype=dtype)
            assert result.values["dra"].devices() == {mtl}
            assert abs(result.values["dra"] - 150.0) < 3.0


@pytest.mark.parametrize("where", ["float64", "committed"])
def test_float64_steps_on_an_apple_gpu(where):
    """Float64 inputs, or float32 ones left on the GPU, reach the CPU."""
    from tests import test_evidence, test_radio_clean
    from virgil.detection import rescale_errors
    from virgil.fields import GaussianField
    from virgil.imaging import log_evidence
    from virgil.inference import laplace_cov
    from virgil.models import Image, PointSource, System
    from virgil.radio_clean import clean

    try:
        mtl = jax.devices("mtl")[0]
    except RuntimeError:
        pytest.skip("no Apple GPU (jax-graft)")
    z = onp.random.default_rng(0).normal(size=(8, 8))
    env = Image(GaussianField(z, 1.5, 2.0), 1.0, flux=0.4)
    scene = System(star=PointSource(), env=env)
    radio = test_radio_clean._data([(1.0, 48, 48)])
    inputs = DATA, TRUTH, scene, test_evidence.DATA, radio

    def run(data, truth, scene, image_data, radio):
        params, values = ["dra", "ddec", "flux"], [150.0, -80.0, 0.02]
        flux = {"env.flux": dist.Uniform(0.0, 1.0)}
        return (
            laplace_cov(np.asarray(values), params, truth, data),
            rescale_errors(truth, data)[0].d_vis,
            log_evidence(scene, image_data),
            log_evidence(scene, image_data, priors=flux),
            clean(radio, 97, 40.0, niter=50).model,
        )

    expected = run(*inputs)
    if where == "float64":
        with jax.enable_x64(True):
            inputs = cast_tree(inputs, "float64")
    else:
        inputs = jax.device_put(inputs, mtl)
    with jax.default_device(mtl):
        found = run(*inputs)
    for a, b in zip(found, expected):
        a, b = onp.asarray(a), onp.asarray(b)
        assert onp.allclose(a, b, rtol=1e-3, atol=1e-3 * abs(b).max())


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_a_warm_start_still_converges(dtype):
    # Starting from the solution at a nearby weight, the gradient is small
    # from the outset; the fit must still move to the new solution rather
    # than stopping at once.
    start, priors, data = _image_fit()
    strong = fit(
        start, priors, data, [MaxEntropy(10.0, path="env")], dtype=dtype
    )
    weak = fit(
        start,
        priors,
        data,
        [MaxEntropy(1.0, path="env")],
        init=strong.values,
        dtype=dtype,
    )
    cold = fit(start, priors, data, [MaxEntropy(1.0, path="env")], dtype=dtype)
    assert weak.info["steps"] > 4  # stalled fits took 1-4 steps
    assert weak.info["loss"] <= cold.info["loss"] * (1 + 1e-2)
    # Both reach the minimum, not a stationary point with most pixels dark
    # (χ²_red ~ 3-6, at a loss that varied by 2x across platforms).
    assert weak.info["chi2_red"] < 1.5
    assert cold.info["chi2_red"] < 1.5


@pytest.mark.parametrize("method", ["lm", "lbfgs"])
def test_grad_norm_is_small_at_convergence_and_large_when_stopped(method):
    converged = fit(START, PRIORS, DATA, method=method)
    assert converged.info["converged"]
    # The convergence test compares the same norm with at most gtol (for
    # L-BFGS, at the point before the last step).
    assert 0.0 <= converged.info["grad_norm"] <= 1e-3
    with pytest.warns(RuntimeWarning):
        stopped = fit(START, PRIORS, DATA, method=method, max_steps=1)
    assert stopped.info["grad_norm"] > 10 * converged.info["grad_norm"]
    assert stopped.info["grad_norm"] > 1e-4


def test_adam_reports_a_grad_norm():
    result = fit(START, PRIORS, DATA, method="adam", max_steps=5)
    assert np.isfinite(result.info["grad_norm"])
    assert result.info["grad_norm"] > 0.0


def test_lbfgs_warning_says_it_hit_the_step_limit():
    with pytest.warns(RuntimeWarning, match="in 2 steps, the step limit"):
        fit(START, PRIORS, DATA, method="lbfgs", max_steps=2)


@pytest.mark.parametrize(
    "loss, gradient, moved, message",
    [
        (0.0, 1.0, False, "stopped after 7 of 100 steps, when a step no"),
        (0.0, float("nan"), False, "gradient was not finite"),
        (0.0, float("nan"), True, "gradient was not finite"),
        (float("nan"), 1.0, True, "loss or gradient was not finite"),
    ],
)
def test_lbfgs_warning_says_why_it_stopped_early(
    monkeypatch, loss, gradient, moved, message
):
    # L-BFGS also stops before max_steps, unconverged, when a step no
    # longer changes the parameters (out of precision) or the gradient is
    # NaN. Both used to warn "did not converge in N steps", which reads as
    # the step limit, and a NaN must not be blamed on precision.
    import virgil.fitting

    def stopped(problem, z0, *_):
        # The loop's carry, with the same gradient at both ends of the step.
        return (7, z0, {"grad": z0}, loss, gradient, moved, gradient), 1e-3

    monkeypatch.setattr(virgil.fitting, "_lbfgs_run", stopped)
    with pytest.warns(RuntimeWarning, match=message):
        result = fit(
            START, PRIORS, DATA, method="lbfgs", max_steps=100, dtype="float32"
        )
    assert result.info["converged"] is False
    stop = "stalled" if not moved and gradient == 1.0 else "non-finite"
    assert result.info["stop"] == stop


def test_chunked_lbfgs_takes_the_unchunked_path(monkeypatch):
    # With a time limit or a progress report, L-BFGS runs in chunks of
    # steps and carries its whole state across them, so it takes the same
    # path as one uninterrupted loop.
    import virgil.fitting

    plain = fit(START, PRIORS, DATA, method="lbfgs")
    monkeypatch.setattr(virgil.fitting, "_LBFGS_CHUNK", 3)
    reports = []
    chunked = fit(
        START,
        PRIORS,
        DATA,
        method="lbfgs",
        time_limit=1e6,
        progress=reports.append,
    )
    assert plain.info["converged"] and plain.info["stop"] is None
    assert chunked.info["converged"] and chunked.info["stop"] is None
    assert chunked.info["steps"] == plain.info["steps"] > 3
    for path in PRIORS:
        onp.testing.assert_allclose(
            chunked.values[path], plain.values[path], rtol=1e-6
        )
    # A report after every chunk that ended short of convergence, and one
    # on completion.
    steps = [r["steps"] for r in reports]
    assert steps == [*range(3, plain.info["steps"], 3), plain.info["steps"]]
    assert all(r["elapsed"] >= 0 and onp.isfinite(r["loss"]) for r in reports)


@pytest.mark.parametrize("problem", ["binary", "image"])
def test_chunked_lm_takes_the_unchunked_path(monkeypatch, problem):
    # LM carries its whole solver state (the damping included) across
    # chunks, so a progress report or time limit changes no result: the
    # binary converges on a dense QR solve, the image (256 pixels) stops at
    # its step limit on the CG one, with a gauge-fixed log-brightness. The
    # reference is optimistix's own loop, which ``_lm_loop`` mirrors, so a
    # change to that loop upstream fails here.
    import virgil.fitting

    lm, start_lm = virgil.fitting._lm, virgil.fitting._lm_start
    inputs, outputs, references = [], [], []

    def spy_start(*args):
        inputs.append(args)
        return start_lm(*args)

    def spy_lm(problem, z0, scale, max_steps, *rest):
        outputs.append(lm(problem, z0, scale, max_steps, *rest))
        _, _, _, masks, tolerance, linear_solver = inputs[-1]
        # Here, not after the fit, so that it runs in the fit's precision.
        solution = optx.least_squares(
            _lm_residuals,
            _GradientStoppedLM(tolerance, linear_solver),
            z0,
            args=(problem, scale, masks),
            max_steps=max_steps,
            throw=False,
        )
        z = virgil.fitting._recentre(problem, solution.value)
        references.append((z, int(solution.stats["num_steps"])))
        return outputs[-1]

    monkeypatch.setattr(virgil.fitting, "_lm_start", spy_start)
    monkeypatch.setattr(virgil.fitting, "_lm", spy_lm)
    if problem == "binary":
        args, options = (START, PRIORS, DATA), {}
    else:
        start, priors, data = _image_fit()
        regularizers = [TSV(1e3, path="env", beam_mas=12.0)]
        args, options = (start, priors, data, regularizers), {"max_steps": 12}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        plain = fit(*args, method="lm", **options)
        monkeypatch.setattr(virgil.fitting, "_LM_CHUNK", 5)
        reports = []
        chunked = fit(*args, method="lm", progress=reports.append, **options)
    assert plain.info["steps"] > 5
    for key in ("steps", "converged", "stop"):
        assert chunked.info[key] == plain.info[key]
    for path in plain.values:
        onp.testing.assert_array_equal(
            chunked.values[path], plain.values[path]
        )
    assert len(outputs) == len(references) == 2
    # A separately compiled kernel may round differently, hence the tolerance.
    for (z, count, *_), (expected, steps) in zip(outputs, references):
        assert count == steps
        for key in expected:
            onp.testing.assert_allclose(
                z[key], expected[key], rtol=1e-9, atol=1e-9
            )
    steps = [r["steps"] for r in reports]
    assert steps == [*range(5, plain.info["steps"], 5), plain.info["steps"]]


@pytest.mark.parametrize("method, chunk", [("lbfgs", 2), ("lm", 1)])
def test_a_fit_stops_at_its_time_limit(monkeypatch, method, chunk):
    # A start that runs for hours must not block the starts after it: the
    # optimizer stops after the first chunk past the time limit.
    import virgil.fitting

    monkeypatch.setattr(virgil.fitting, "_LBFGS_CHUNK", chunk)
    monkeypatch.setattr(virgil.fitting, "_LM_CHUNK", chunk)
    far = BinaryModelCartesian(100.0, -20.0, 0.05)
    with pytest.warns(RuntimeWarning, match="time_limit of 0.0 s"):
        result = fit(far, PRIORS, DATA, method=method, time_limit=0.0)
    assert result.info["converged"] is False
    assert result.info["stop"] == "time"
    assert result.info["steps"] == chunk


def test_bad_time_limits_are_rejected():
    with pytest.raises(ValueError, match="time_limit"):
        fit(START, PRIORS, DATA, time_limit=-1.0)


def test_bad_ftol_abs_is_rejected():
    for bad in (-1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="ftol_abs"):
            fit(START, PRIORS, DATA, method="adam", ftol_abs=bad)


def _adam(**kw):
    kw = {"max_steps": 40, "method": "adam"} | kw
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return fit(START, PRIORS, DATA, **kw)


@jax.enable_x64(True)
def test_adam_matches_plain_optax_adam(monkeypatch):
    import optax

    import virgil.fitting

    monkeypatch.setattr(virgil.fitting, "_ADAM_CHUNK", 7)  # several chunks
    problem = cast_tree(_Objective(START, PRIORS, (DATA,)), "float64")
    z = problem.init(None)
    scale = float(DATA.n_independent)
    optimizer, state = optax.adam(1e-2), optax.adam(1e-2).init(z)
    for _ in range(40):
        grad = jax.grad(lambda z: problem.loss(z) / scale)(z)
        updates, state = optimizer.update(grad, state, z)
        z = optax.apply_updates(z, updates)
    result = _adam()
    for path, value in problem.constrain(z).items():
        onp.testing.assert_allclose(result.values[path], value, rtol=1e-12)


def test_adam_loss_history_and_eps():
    result = _adam()
    history = result.info["loss_history"]
    assert history.shape == (result.info["steps"],) == (40,)
    assert "loss_history" not in fit(START, PRIORS, DATA, max_steps=3).info
    before_last = _adam(max_steps=39).info["loss"]
    assert history[-1] == pytest.approx(before_last, rel=1e-12)
    other = _adam(adam_eps=1.0)
    assert not onp.allclose(
        other.values["dra"], result.values["dra"], rtol=1e-6
    )


def test_adam_ftol_stops_at_the_first_plateau_step(monkeypatch):
    import virgil.fitting

    monkeypatch.setattr(virgil.fitting, "_ADAM_CHUNK", 7)
    full = _adam(max_steps=120).info["loss_history"]
    window = 10
    ts = onp.arange(2 * window - 1, len(full))
    ftol = float(onp.sort(onp.abs(full[ts] - full[ts - window]))[len(ts) // 2])
    hits = virgil.fitting._plateau(full, ts, window, ftol)
    t = int(ts[hits[0]])
    result = _adam(max_steps=120, ftol_abs=ftol, ftol_window=window)
    assert result.info["steps"] == t and t % 7 != 0  # mid-chunk
    assert result.info["converged"] is True and result.info["stop"] is None
    onp.testing.assert_array_equal(result.info["loss_history"], full[:t])
    stopped_at_t = _adam(max_steps=t)
    for path in PRIORS:
        onp.testing.assert_array_equal(
            result.values[path], stopped_at_t.values[path]
        )


def test_adam_stops_at_its_time_limit_and_reports_convergence(monkeypatch):
    import virgil.fitting

    monkeypatch.setattr(virgil.fitting, "_ADAM_CHUNK", 5)
    result = _adam(max_steps=50, time_limit=0.0)
    assert result.info["converged"] is False and result.info["stop"] == "time"
    assert result.info["steps"] == 5
    short = _adam(max_steps=3)
    assert short.info["converged"] is False and short.info["stop"] == "limit"
    loose = _adam(max_steps=3, gtol=1e30)
    assert loose.info["converged"] is True and loose.info["stop"] is None


def test_adam_ftol_with_a_time_limit(monkeypatch):
    import virgil.fitting

    monkeypatch.setattr(virgil.fitting, "_ADAM_CHUNK", 7)
    reports = []
    result = _adam(
        max_steps=120,
        ftol_abs=1e30,  # fires at the first step the window allows
        ftol_window=10,
        time_limit=1e6,
        progress=reports.append,
    )
    assert result.info["steps"] == 19 and result.info["converged"] is True
    assert result.info["stop"] is None
    assert reports[-1]["steps"] == 19  # the final report is at the stop
    # an expired budget stops first, at the end of the first chunk
    late = _adam(max_steps=120, ftol_abs=1e-30, ftol_window=10, time_limit=0.0)
    assert late.info["stop"] == "time" and late.info["steps"] == 7


def _stops(loss, window=100, tol=0.1):
    from virgil.fitting import _plateau

    t = onp.arange(2 * window - 1, len(loss))
    return t[_plateau(loss, t, window, tol)[:1]].tolist()


def test_the_window_test_ignores_oscillation_and_drift():
    t = onp.arange(2000.0)
    assert _stops(100 + 5 * onp.sin(2 * onp.pi * t / 100)) == []
    assert _stops(1e5 - t) == []  # drifting by 1 per step
    noise = 1e-3 * onp.random.default_rng(0).standard_normal(2000)
    assert _stops(100 + noise) == [199]
    assert _adam(max_steps=250, ftol_abs=None).info["steps"] == 250


@jax.enable_x64(True)
def test_adam_learning_rate_schedule():
    import optax

    constant = _adam(learning_rate=1e-2)
    decay = optax.exponential_decay(1e-2, 1, 0.8)
    scheduled = _adam(learning_rate=decay)
    assert not onp.allclose(
        scheduled.values["dra"], constant.values["dra"], rtol=1e-6
    )
    same = _adam(learning_rate=optax.constant_schedule(1e-2))
    onp.testing.assert_allclose(
        same.values["dra"], constant.values["dra"], rtol=1e-12
    )
    step = lambda r: abs(r.values["dra"] - START.dra)  # noqa: E731
    assert step(scheduled) < step(constant)


def test_poles_of_isotropic_priors_are_not_prior_bounds():
    # A face-on inclination is an end of the isotropic prior's flat
    # coordinate (its CDF), but a pole of the coordinates, not an edge of
    # the prior: at_bound must not flag it. A Uniform's edge is flagged.
    from types import SimpleNamespace

    from virgil.fitting import _at_bound
    from virgil.priors import IsotropicInclination, IsotropicLatitude

    problem = SimpleNamespace(
        priors={
            "inc": IsotropicInclination(),
            "lat": IsotropicLatitude(),
            "ecc": dist.Uniform(0.0, 0.9),
        },
        noise={},
        flat=True,
    )
    values = {
        "inc": np.asarray(0.5),
        "lat": np.asarray(0.5 * onp.pi - 1e-4),
        "ecc": 0.4,
    }
    assert _at_bound(problem, values) == ()
    assert _at_bound(problem, dict(values, ecc=0.8999)) == ("ecc",)
    # A truncated isotropic range has a genuine non-pole bound.
    capped = SimpleNamespace(
        priors={
            "inc": IsotropicInclination(0.0, 30.0),
            "lat": IsotropicLatitude(-0.5 * onp.pi, 1.0),
        },
        noise={},
        flat=True,
    )
    near_poles = {
        "inc": np.asarray(0.5),
        "lat": np.asarray(-0.5 * onp.pi + 1e-4),
    }
    assert _at_bound(capped, near_poles) == ()
    assert _at_bound(capped, dict(near_poles, inc=np.asarray(29.999))) == (
        "inc",
    )
    assert _at_bound(capped, dict(near_poles, lat=np.asarray(0.9999))) == (
        "lat",
    )


@pytest.mark.filterwarnings("ignore:fit.*did not converge")
def test_fits_report_parameters_at_a_prior_bound():
    # The data's flux is 0.02, above this prior's upper bound: the fit runs
    # into the bound, which info["at_bound"] reports.
    assert fit(START, PRIORS, DATA).info["at_bound"] == ()
    capped = dict(PRIORS, flux=dist.Uniform(0.0, 0.01))
    result = fit(START, capped, DATA, init={"flux": 0.005})
    assert result.info["at_bound"] == ("flux",)
    # The same in a flat coordinate (log flux for a LogUniform prior).
    capped = dict(PRIORS, flux=dist.LogUniform(1e-4, 0.01))
    result = fit(START, capped, DATA, init={"flux": 0.005})
    assert result.info["at_bound"] == ("flux",)


@pytest.mark.filterwarnings("ignore:fit.*did not converge")
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_a_cold_maxent_fit_does_not_collapse(dtype):
    # From a flat image, a weakly regularized fit once took a first
    # quasi-Newton step of ~10 in log-brightness, switching most pixels
    # off for good (their gradients vanish with their flux): it stopped on
    # a few bright pixels with χ² ≈ 1330, where a strongly regularized fit
    # reaches ≈ 245. A weaker penalty must fit the data at least as well.
    # (In float32 the line search runs out of precision near the minimum,
    # so that fit may stop unconverged.)
    start, priors, data = _image_fit()
    weak, strong = (
        fit(start, priors, data, [MaxEntropy(w, path="env")], dtype=dtype)
        for w in (1.0, 100.0)
    )
    assert weak.info["chi2"][0] <= strong.info["chi2"][0]
    b = weak.model.env.brightness
    assert np.mean(b > 1e-3 * np.max(b)) > 0.1  # collapsed fits: 2%


@pytest.mark.filterwarnings("ignore:fit.*did not converge")
@pytest.mark.parametrize("method", ["lm", "lbfgs", "adam"])
def test_repeated_fits_do_not_recompile(method):
    # The solvers are jitted once at module level, so a second fit of a
    # problem with the same structure (another start, regularizer weight
    # or dataset of the same size) reuses the compilation. When they were
    # defined inside each call, every fit recompiled, which took most of
    # its time.
    start, priors, data = _image_fit()
    # A short run: L-BFGS restarts a round that ends unconverged, and the
    # restart's first call is a separate compilation. Whether the second fit
    # needs one depends on the platform's numerics and on which tests ran
    # before in the worker, so a converged-length run made this test flaky.
    options = {"max_steps": 20} if method in ("adam", "lbfgs") else {}
    again = data.with_model(start, key=jax.random.PRNGKey(2))

    def fit_tsv(data, weight):
        regs = [TSV(weight, path="env", beam_mas=12.0)]
        return fit(start, priors, data, regs, method=method, **options)

    fit_tsv(data, 10.0)
    with count_compiles() as compiles:
        fit_tsv(again, 3.0)
    assert not compiles


@pytest.mark.parametrize(
    "method, options",
    [
        ("lm", [{"gtol": 1e-4}, {"gtol": 2e-4}, {"gtol": 3e-4}]),
        ("lbfgs", [{}, {"gtol": 2e-4}, {"max_step_size": 1.5}]),
        ("lbfgs", [{"max_steps": 100}, {"max_steps": 200}, {}]),
        ("lbfgs", [{"time_limit": t} for t in (100.0, 200.0, 300.0)]),
        ("adam", [{"learning_rate": r} for r in (1e-2, 2e-2, 3e-2)]),
    ],
)
def test_new_prior_bounds_and_options_do_not_recompile(method, options):
    # Python numbers in the priors (here a Uniform's lower bound) and in
    # fit's options were static in the jitted solvers, so each new value
    # recompiled the fit (~1.2 s each for a small model, ~4 s on a 64²
    # image). They are now traced arrays. (LM's and Adam's max_steps set a
    # loop's length and stay static.)
    def fit_with(low, extra):
        priors = dict(PRIORS, flux=dist.Uniform(low, 0.5))
        steps = {"max_steps": 50} if method == "adam" else {}
        return fit(START, priors, DATA, method=method, **steps, **extra)

    fit_with(0.0, options[0])
    with count_compiles() as compiles:
        fit_with(1e-4, options[1])
        fit_with(1e-3, options[2])
    assert not compiles


def test_fit_recovers_error_scales():
    # Noise twice the stated errors: the fitted scales should be near 2.
    data = oidata.with_model(TRUTH, key=jax.random.PRNGKey(3), noise_scale=2.0)
    noise = {
        "vis_scale": dist.Uniform(0.0, 10.0),
        "phi_scale": dist.Uniform(0.0, 10.0),
    }
    result = fit(START, PRIORS, data, noise=noise)
    assert result.info["method"] == "lbfgs"
    # The maximum-likelihood scale is the rms of the residuals at the truth,
    # whitened by the stated errors. There are only 15 independent closure
    # phases, so one draw scatters by ~20% about the injected 2: compare
    # with this draw's own rms rather than with 2.
    whitened = onp.asarray(whitened_residuals(TRUTH, data))
    n_vis = onp.size(data.vis)
    rms = {
        "vis_scale": onp.sqrt(onp.mean(whitened[:n_vis] ** 2)),
        # (the periodic penalty rows that follow the whitened closure
        # phases are not residuals to rescale)
        "phi_scale": onp.sqrt(
            onp.mean(whitened[n_vis : n_vis + data.cp_noise.size] ** 2)
        ),
    }
    for term, expected in rms.items():
        assert result.values[f"noise.{term}"] == pytest.approx(
            expected, rel=0.15
        )
    assert result.values["noise.vis_scale"] > 1.4  # 2x noise, well sampled
    # χ² is computed with the inflated errors.
    assert abs(result.info["chi2_red"] - 1.0) < 0.05
    assert abs(result.values["dra"] - 150.0) < 5.0


def test_fit_noise_per_dataset_and_validation():
    noise = [{"phi_error": dist.Uniform(0.0, 1.0)}, {}]
    result = fit(START, PRIORS, [DATA, DATA], noise=noise)
    assert set(result.values) == set(PRIORS) | {"noise[0].phi_error"}
    with pytest.raises(ValueError, match="2 datasets"):
        fit(START, PRIORS, [DATA, DATA], noise=[{}])
    with pytest.raises(ValueError, match="Unknown noise term"):
        fit(START, PRIORS, DATA, noise={"jitter": dist.Uniform(0.0, 1.0)})
    with pytest.raises(ValueError, match="non-negative"):
        fit(START, PRIORS, DATA, noise={"vis_scale": dist.Normal(1.0, 1.0)})
    with pytest.raises(TypeError, match="least-squares"):
        fit(
            START,
            PRIORS,
            DATA,
            method="lm",
            noise={"vis_scale": dist.Uniform(0.0, 5.0)},
        )


def test_numpyro_model_samples_noise_terms():
    noise = {"vis_scale": dist.Uniform(0.0, 5.0)}
    model = numpyro_model(START, PRIORS, DATA, noise=noise)
    trace = numpyro.handlers.trace(numpyro.handlers.seed(model, 0)).get_trace()
    assert "noise.vis_scale" in trace


def _binary_fn(dra, ddec, flux, **_):
    return BinaryModelCartesian(dra, ddec, flux)


def test_numpyro_model_tied_noise_terms_match_the_likelihood():
    # A noise term given as a function of the sampled values is recorded
    # as a deterministic site and enters the likelihood like a fitted one.
    from numpyro.infer.util import log_density

    from virgil.likelihood import model_loglike

    priors = {**PRIORS, "s": dist.LogUniform(0.5, 5.0)}
    noise = [
        {"vis_scale": lambda v: v["s"]},
        {"vis_scale": lambda v: 2.0 * v["s"]},
    ]
    model = numpyro_model(_binary_fn, priors, [DATA, DATA], noise=noise)
    values = {"dra": 150.0, "ddec": -80.0, "flux": 0.02, "s": 1.5}
    trace = numpyro.handlers.trace(
        numpyro.handlers.substitute(numpyro.handlers.seed(model, 0), values)
    ).get_trace()
    assert trace["noise[1].vis_scale"]["type"] == "deterministic"
    assert float(trace["noise[1].vis_scale"]["value"]) == pytest.approx(3.0)
    binary = BinaryModelCartesian(150.0, -80.0, 0.02)
    expected = (
        model_loglike(binary, DATA, vis_scale=1.5)
        + model_loglike(binary, DATA, vis_scale=3.0)
        + sum(priors[k].log_prob(values[k]) for k in priors)
    )
    got = log_density(model, (), {}, values)[0]
    assert float(got) == pytest.approx(float(expected), rel=1e-5)


def test_fit_with_hierarchical_error_scales():
    from virgil.priors import hierarchical_scales

    quiet = oidata.with_model(TRUTH, key=jax.random.PRNGKey(1))
    noisy = oidata.with_model(
        TRUTH, key=jax.random.PRNGKey(2), noise_scale=3.0
    )
    population, scales = hierarchical_scales("v2", 2)
    priors = {**PRIORS, **population}
    init = {
        "dra": 150.0,
        "ddec": -80.0,
        "flux": 0.02,
        "v2_median": 1.0,
        "v2_spread": 0.5,
        "v2_log": np.zeros(2),
    }
    with pytest.warns(UserWarning, match="centred hierarchical_scales"):
        result = fit(
            _binary_fn,
            priors,
            [quiet, noisy],
            noise=[{"vis_scale": s} for s in scales],
            init=init,
        )
    # Unpooled reference: an independent log-uniform scale per dataset.
    unpooled = fit(
        _binary_fn,
        PRIORS,
        [quiet, noisy],
        noise=[{"vis_scale": dist.LogUniform(0.1, 10.0)} for _ in range(2)],
        init={"dra": 150.0, "ddec": -80.0, "flux": 0.02},
    )

    def ratio(r):
        return float(
            r.values["noise[1].vis_scale"] / r.values["noise[0].vis_scale"]
        )

    assert ratio(unpooled) == pytest.approx(3.0, rel=0.25)
    # The two-member population shrinks the scales towards each other
    # (the ratio drops by 10-15% for these draws, which differ between
    # float32 and x64), but they stay clearly separated.
    assert 1.5 < ratio(result) <= ratio(unpooled) * (1 + 1e-3)
    assert abs(result.values["dra"] - 150.0) < 5.0
    # Centred hierarchical scales support gauss_newton_mass and
    # gauss_newton_diag under flat_coordinates=True, while method="lm" raises
    # NoLeastSquaresForm.
    from virgil.fitting import (
        NoLeastSquaresForm,
        gauss_newton_diag,
        gauss_newton_mass,
    )

    with pytest.raises(NoLeastSquaresForm):
        fit(
            _binary_fn,
            priors,
            [quiet, noisy],
            noise=[{"vis_scale": s} for s in scales],
            init=init,
            method="lm",
        )
    diag = gauss_newton_diag(
        _binary_fn,
        priors,
        [quiet, noisy],
        result.values,
        noise=[{"vis_scale": s} for s in scales],
    )
    assert all(onp.all(onp.asarray(v) > 0.0) for v in diag.values())
    mass = gauss_newton_mass(
        _binary_fn,
        priors,
        [quiet, noisy],
        result.values,
        noise=[{"vis_scale": s} for s in scales],
        flat_coordinates=True,
    )
    ((sites, cov),) = mass["inverse_mass_matrix"].items()
    assert {"v2_median", "v2_spread", "v2_log"} <= set(sites)
    eig = onp.linalg.eigvalsh(onp.asarray(cov))
    assert onp.all(onp.isfinite(eig)) and eig.min() > 0.0


@pytest.mark.parametrize("centred", [True, False])
def test_only_centred_hierarchical_scales_warn_about_the_funnel(centred):
    from virgil.fitting import _initial_point
    from virgil.priors import hierarchical_scales

    population, scales = hierarchical_scales("v2", 2, centred=centred)
    problem = _Objective(
        _binary_fn,
        {**PRIORS, **population},
        [DATA, DATA],
        noise=[{"vis_scale": s} for s in scales],
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _initial_point(
            problem,
            {
                "dra": 150.0,
                "ddec": -80.0,
                "flux": 0.02,
                "v2_median": 1.0,
                "v2_spread": 0.5,
                ("v2_log" if centred else "v2_z"): np.zeros(2),
            },
            "float32",
        )
    funnel = [w for w in caught if "Neal" in str(w.message)]
    assert bool(funnel) == centred


def test_numpyro_model_adds_each_population_density_once():
    from numpyro.infer.util import log_density

    from virgil.likelihood import model_loglike
    from virgil.priors import hierarchical_scales

    population, scales = hierarchical_scales("e", 2)
    priors = {**PRIORS, **population}
    # Member 0 scales both observables of dataset 0: its density counts once.
    noise = [
        {"vis_scale": scales[0], "phi_scale": scales[0]},
        {"vis_scale": scales[1]},
    ]
    model = numpyro_model(_binary_fn, priors, [DATA, DATA], noise=noise)
    log_s = np.log(np.array([1.5, 0.8]))
    values = {
        "dra": 150.0,
        "ddec": -80.0,
        "flux": 0.02,
        "e_median": 1.2,
        "e_spread": 0.3,
        "e_log": log_s,
    }
    binary = BinaryModelCartesian(150.0, -80.0, 0.02)
    expected = (
        model_loglike(binary, DATA, vis_scale=1.5, phi_scale=1.5)
        + model_loglike(binary, DATA, vis_scale=0.8)
        + sum(np.sum(priors[k].log_prob(values[k])) for k in priors)
        + np.sum(dist.Normal(np.log(1.2), 0.3).log_prob(log_s))
    )
    got = log_density(model, (), {}, values)[0]
    assert float(got) == pytest.approx(float(expected), rel=1e-5)


@pytest.mark.parametrize("method", ["lm", "lbfgs"])
def test_a_start_at_an_exact_optimum_is_converged(method):
    # Noise-free data and the true parameters: chi2 ~ 0, gradient ~ rounding
    # noise. A purely relative stopping test never passes here.
    # Built in float64, so that the data really are the model's output.
    with jax.enable_x64(True):
        truth = BinaryModelCartesian(4.97, -3.36, 0.05)
        clean = vlti_oidata(
            wavelengths_m=onp.linspace(1.5e-6, 2.4e-6, 6)
        ).with_model(truth)
        priors = {
            "dra": dist.Uniform(-60.0, 60.0),
            "ddec": dist.Uniform(-60.0, 60.0),
            "flux": dist.Uniform(0.0, 1.0),
        }
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = fit(truth, priors, clean, method=method)
    assert result.info["converged"] is True
    # L-BFGS tests the starting gradient before its first step, so an
    # optimal start must not be moved at all
    assert (
        result.info["steps"] == 0
        if method == "lbfgs"
        else result.info["steps"] <= 3
    )
    assert onp.max(result.info["chi2"]) < 1e-12


def _rim_problem():
    from virgil.coverage import vlti_oidata
    from virgil.models import ModulatedGaussianRim

    truth = System(
        star=PointSource(),
        rim=ModulatedGaussianRim(
            6.0,
            1.0,
            45.0,
            30.0,
            onp.array([0.5]),
            onp.array([120.0]),
            0.8,
        ),
    )
    data = vlti_oidata(wavelengths_m=onp.linspace(1.5e-6, 2.4e-6, 6))
    data = data.with_model(truth, key=jax.random.PRNGKey(3))
    return truth, truth.set("rim.diam", 5.5), data


_UNIFORM_FORMS = {
    "array": lambda lo, hi: dist.Uniform(onp.full(1, lo), onp.full(1, hi)),
    "expand": lambda lo, hi: dist.Uniform(lo, hi).expand([1]),
    "to_event": lambda lo, hi: dist.Uniform(lo, hi).expand([1]).to_event(1),
}


def _rim_priors(form):
    make = _UNIFORM_FORMS[form]
    return {
        "rim.diam": dist.Uniform(1.0, 20.0),
        "rim.flux": dist.Uniform(0.0, 5.0),
        "rim.az_amps": make(0.0, 1.0),
        "rim.az_pas": make(0.0, 360.0),
    }


@pytest.mark.parametrize("form", list(_UNIFORM_FORMS))
def test_wrapped_uniform_priors_default_to_lm(form):
    _, start, data = _rim_problem()
    result = fit(start, _rim_priors(form), data)
    assert result.info["method"] == "lm"


def test_expanded_priors_recover_the_rim():
    _, start, data = _rim_problem()
    result = fit(start, _rim_priors("expand"), data)
    assert result.info["method"] == "lm"
    assert onp.isclose(result.model.get("rim.diam"), 6.0, rtol=0.05)
    assert onp.allclose(result.model.get("rim.az_amps"), [0.5], atol=0.1)


@pytest.mark.parametrize("method", ["lm", "lbfgs"])
def test_a_converged_fit_reports_progress_at_least_once(method):
    # Converging inside the first chunk used to skip the report.
    reports = []
    result = fit(START, PRIORS, DATA, method=method, progress=reports.append)
    assert result.info["converged"]
    assert reports and reports[-1]["steps"] == result.info["steps"]
    assert onp.isfinite(reports[-1]["loss"])


def test_bound_fraction_reads_a_log_uniform_in_x_when_not_flat():
    from virgil.fitting import _bound_fraction

    prior = dist.LogUniform(1.0, 100.0)
    # flat: log x, so 10 is halfway; not flat: x, so 10 is 9/99 of the way
    assert _bound_fraction(prior, 10.0) == pytest.approx(0.5)
    assert _bound_fraction(prior, 10.0, flat=False) == pytest.approx(9 / 99)
    assert _bound_fraction(prior, 100.0, flat=False) == pytest.approx(1.0)


def test_lbfgs_restarts_reach_the_same_minimum(monkeypatch):
    """Short rounds restart L-BFGS often; the fit still converges to the
    same point, and the step count is the sum over the rounds."""
    from virgil import fitting

    whole = fit(START, PRIORS, DATA, method="lbfgs")
    assert whole.info["converged"] and whole.info["steps"] > 5
    monkeypatch.setattr(fitting, "_LBFGS_ROUND", 3)
    rounds = fit(START, PRIORS, DATA, method="lbfgs")
    assert rounds.info["converged"]
    assert rounds.info["steps"] > 3  # more than one round
    assert rounds.info["loss"] == pytest.approx(whole.info["loss"], abs=1e-4)
    # Stopped by the step limit, the total is the limit exactly.
    with pytest.warns(RuntimeWarning, match="step limit"):
        capped = fit(START, PRIORS, DATA, method="lbfgs", max_steps=7)
    assert capped.info["steps"] == 7 and capped.info["stop"] == "limit"
    # A small gain ends the restarts, not the fit: the rest of max_steps
    # runs as one round, and the stop is still the step limit.
    monkeypatch.setattr(fitting, "_RESTART_GAIN", float("inf"))
    with pytest.warns(RuntimeWarning, match="step limit"):
        last = fit(START, PRIORS, DATA, method="lbfgs", max_steps=7)
    assert last.info["steps"] == 7 and last.info["stop"] == "limit"


# --- The Gauss–Newton curvature (design/history/gauss_newton_plan.md, GN2) ---

NOISY = oidata.with_model(TRUTH, key=jax.random.PRNGKey(3), noise_scale=1.7)
SCALES = {
    "vis_scale": dist.LogUniform(0.1, 10.0),
    "phi_scale": dist.LogUniform(0.1, 10.0),
}


def _curvature(model, priors, data, values, noise=None, flat=False):
    """``(problem, z, J, P)`` of ``gauss_newton_mass``'s curvature, in float64."""
    with run_in("float64"):
        problem = cast_tree(
            _Objective(model, priors, data, noise=noise, flat=flat), "float64"
        )
        z = problem.init(cast_tree(dict(values), "float64"))
        flat_z, unravel = problem.ravel(z)
        jac = jax.jacfwd(lambda x: problem.curvature_rows(unravel(x)))(flat_z)
        return (
            problem,
            z,
            onp.asarray(jac),
            onp.asarray(problem.curvature_diag(z, True)),
        )


def _hessian_check(
    model, priors, data, values, noise=None, flat=False, matrix=False
):
    """``(sites, eigenvalues of F⁻¹H, mass)``: H is the exact Hessian of the
    numpyro potential in the coordinates of the mass matrix."""
    from numpyro.infer import init_to_value
    from numpyro.infer.util import initialize_model

    from virgil.fitting import gauss_newton_mass

    with run_in("float64"):
        mass = gauss_newton_mass(
            model, priors, data, values, noise=noise, flat_coordinates=flat
        )
        (sites,) = mass["dense_mass"]
        covariance = mass["inverse_mass_matrix"][sites]
        m, p, d, n = cast_tree((model, priors, data, noise), "float64")
        posterior = numpyro_model(m, p, d, noise=n, flat_coordinates=flat)
        info = initialize_model(
            jax.random.PRNGKey(1),
            posterior,
            init_strategy=init_to_value(
                values=cast_tree(dict(values), "float64")
            ),
        )
        z = info.param_info.z
        shapes = [z[k].shape for k in sites]
        sizes = [int(onp.prod(s)) for s in shapes]

        def potential(x):
            parts = np.split(x, onp.cumsum(sizes)[:-1])
            return info.potential_fn(
                {k: v.reshape(s) for k, v, s in zip(sites, parts, shapes)}
            )

        flat_z = np.concatenate([np.ravel(z[k]) for k in sites])
        hessian = onp.asarray(jax.hessian(potential)(flat_z))
    product = covariance @ hessian
    if matrix:
        return sites, product, mass
    return sites, onp.linalg.eigvals(product).real, mass


def _sigmoid(z):
    return 1.0 / (1.0 + onp.exp(-z))


def test_bounded_priors_give_the_curvature_of_their_transforms():
    # With flat coordinates a LogUniform is flat in the fitted coordinate, so
    # NUTS's potential is -log σ(1 - σ) and P = 2σ(1 - σ), as for a Uniform.
    priors = PRIORS | {"flux": dist.LogUniform(1e-3, 0.5)}
    values = {"dra": 150.0, "ddec": -80.0, "flux": 0.02}
    problem, z, _, p = _curvature(START, priors, DATA, values, flat=True)
    s = _sigmoid(onp.array([float(z[k]) for k in problem.paths]))
    onp.testing.assert_allclose(p, 2 * s * (1 - s), rtol=1e-10)
    # Without the Jacobian (fit's loss), flat priors add nothing.
    with run_in("float64"):
        none = problem.curvature_diag(z, False)
    onp.testing.assert_array_equal(onp.asarray(none), 0.0)


def test_log_uniform_under_numpyros_bijection_matches_the_potential():
    # Without flat coordinates, numpyro maps [a, b] by a + (b - a)σ(z), so
    # P = max(0, (log x)'' + 2σ(1 - σ)): compare with the Hessian of the
    # numpyro potential of the 1-D prior.
    from numpyro.infer import init_to_value
    from numpyro.infer.util import initialize_model

    low, high = 1e-3, 0.5
    prior = dist.LogUniform(low, high)
    for flux in (0.004, 0.02, 0.3):
        problem, z, _, p = _curvature(
            START, {"flux": prior}, (), {"flux": flux}, flat=False
        )

        def model():
            numpyro.sample("flux", prior)

        with run_in("float64"):
            info = initialize_model(
                jax.random.PRNGKey(0),
                model,
                init_strategy=init_to_value(values={"flux": flux}),
            )
            zz = info.param_info.z["flux"]
            potential = lambda v: info.potential_fn({"flux": v})
            hessian = float(jax.hessian(potential)(zz))
            log_x = lambda v: np.log(low + (high - low) * jax.nn.sigmoid(v))
            analytic = float(jax.grad(jax.grad(log_x))(zz))
            s = float(jax.nn.sigmoid(zz))
        assert float(z["flux"]) == pytest.approx(float(zz))
        assert hessian == pytest.approx(analytic + 2 * s * (1 - s), rel=1e-8)
        assert p[0] == pytest.approx(max(0.0, hessian), rel=1e-8)


def _v19_fixture():
    result = fit(START, PRIORS, NOISY, noise=SCALES, method="lbfgs")
    return result.values


def test_the_scale_block_is_the_fisher_information_and_decoupled():
    values = _v19_fixture()
    problem, z, jac, _ = _curvature(START, PRIORS, NOISY, values, SCALES)
    keys = problem.coordinate_keys[-2:]
    assert set(keys) == {"noise.vis_scale", "noise.phi_scale"}
    jtj = jac.T @ jac
    n_vis = onp.size(NOISY.vis)
    n_phi = NOISY.cp_noise.size  # the whitened closure phases
    counts = {"noise.vis_scale": n_vis, "noise.phi_scale": n_phi}
    expected = []
    with run_in("float64"):
        for site in keys:
            count = counts[site]
            bijection = problem.bijection(problem.noise[site][0])
            dln = float(jax.grad(lambda v: np.log(bijection(v)))(z[site]))
            expected.append(2 * count * dln**2)
    onp.testing.assert_allclose(
        jtj[-2:, -2:], onp.diag(expected), rtol=1e-6, atol=1e-9
    )
    # The errors do not move the mean, nor the parameters the errors.
    onp.testing.assert_allclose(jtj[:-2, -2:], 0.0, atol=1e-9)


@pytest.mark.parametrize("flat", [False, True])
@pytest.mark.integration
def test_the_v19_matrix_whitens_the_posterior(flat):
    values = _v19_fixture()
    sites, product, mass = _hessian_check(
        START, PRIORS, NOISY, values, SCALES, flat, matrix=True
    )
    eigenvalues = onp.linalg.eigvals(product).real
    assert set(sites) == {
        "dra",
        "ddec",
        "flux",
        "noise.vis_scale",
        "noise.phi_scale",
    }
    # Measured on this fixture (noise 1.7x the errors, 15 independent closure
    # phases): the two scales give 1.0000 and 1.0000, ln(flux) 0.998, and the
    # dra and ddec directions 0.666 and 1.329, the Σ r∇²r that F drops. The
    # plan's bound [0.8, 1.25] was for e8's cleaner data; this is the
    # measured one with margin.
    assert eigenvalues.min() > 0.6 and eigenvalues.max() < 1.4, eigenvalues
    # The two scales are the last two coordinates: their diagonal F⁻¹H block
    # is the identity, because the fit sits at the scales' conditional optimum
    # (χ²/s² = N), where the exact curvature of the potential in s is the
    # Fisher information 2N (d ln s / dz)². Test that block itself, not a
    # count of eigenvalues near 1.
    assert set(sites[-2:]) == {"noise.vis_scale", "noise.phi_scale"}
    onp.testing.assert_allclose(product[-2:, -2:], onp.eye(2), atol=1e-3)
    assert mass.condition < 1e4


def _gains_data():
    gains = oidata.with_gains(telescope=0.03, baseline=0.02)
    return gains.with_model(TRUTH, key=jax.random.PRNGKey(5))


@pytest.mark.integration
def test_gain_data_give_a_positive_definite_matrix_close_to_the_hessian():
    data = _gains_data()
    values = fit(START, PRIORS, data).values
    sites, eigenvalues, mass = _hessian_check(START, PRIORS, data, values)
    assert set(sites) == {"dra", "ddec", "flux"}
    assert eigenvalues.min() > 0.5 and eigenvalues.max() < 2.0, eigenvalues


@pytest.mark.integration
def test_fitted_gain_widths_and_scales_stay_positive_definite():
    # The gain width's curvature is a heuristic (a PSD one) rather than the
    # Fisher information: the matrix is a valid preconditioner but looser.
    data = _gains_data()
    noise = {
        "vis_scale": dist.LogUniform(0.1, 10.0),
        "vis_gain_baseline": dist.LogUniform(1e-3, 0.3),
    }
    values = fit(START, PRIORS, data, noise=noise).values
    _, eigenvalues, mass = _hessian_check(START, PRIORS, data, values, noise)
    assert onp.all(onp.isfinite(eigenvalues)) and eigenvalues.min() > 0
    assert eigenvalues.min() > GAIN_WIDTH_BOUNDS[0]
    assert eigenvalues.max() < GAIN_WIDTH_BOUNDS[1], eigenvalues
    # One direction is loose (vis_scale, whose curvature the gains swamp);
    # the other four (dra, ddec, flux, vis_gain_baseline) stay above 0.3.
    assert onp.sort(eigenvalues)[1] > 0.3, eigenvalues


# Measured: eig(F⁻¹H) = 0.0058, 0.996, 1.000, 1.011, 1.44. The three parameter
# directions are exact (0.996 to 1.011, as without the width) and the gain width
# is 1.44; the scale's F is 2 n_vis while its true curvature is swamped by the
# gains (the plan expected [0.3, 3]). The cost is efficiency in that one
# coordinate, not correctness.
GAIN_WIDTH_BOUNDS = (0.003, 3.0)


@pytest.mark.integration
def test_added_errors_couple_to_the_parameters():
    noise = {"vis_error_rel": dist.LogUniform(1e-4, 0.3)}
    values = fit(START, PRIORS, NOISY, noise=noise).values
    problem, _, jac, _ = _curvature(START, PRIORS, NOISY, values, noise)
    jtj = jac.T @ jac
    assert problem.coordinate_keys[-1] == "noise.vis_error_rel"
    assert onp.max(onp.abs(jtj[:-1, -1])) > 0.0
    assert onp.all(onp.linalg.eigvalsh(jtj) > -1e-9 * onp.max(jtj))
    _, eigenvalues, _ = _hessian_check(START, PRIORS, NOISY, values, noise)
    # Measured 0.755, 0.9996, 1.0003, 1.298.
    assert eigenvalues.min() > 0.6 and eigenvalues.max() < 1.5, eigenvalues


def _latent_sites(model):
    trace = numpyro.handlers.trace(numpyro.handlers.seed(model, 0)).get_trace()
    return {
        name: int(onp.size(site["value"]))
        for name, site in trace.items()
        if site["type"] == "sample" and not site.get("is_observed")
    }


def _check_sites(model, priors, data, values, noise, flat, expected):
    from virgil.fitting import gauss_newton_mass
    from virgil.likelihood import chain_init_params

    mass = gauss_newton_mass(
        model, priors, data, values, noise=noise, flat_coordinates=flat
    )
    (sites,) = mass["dense_mass"]
    posterior = numpyro_model(
        model, priors, data, noise=noise, flat_coordinates=flat
    )
    latent = _latent_sites(posterior)
    assert len(sites) == len(expected) and set(sites) == set(expected)
    assert set(sites) == set(latent)
    covariance = mass["inverse_mass_matrix"][sites]
    assert covariance.shape == (sum(latent.values()),) * 2
    chain_init_params(posterior, [values], mass=mass)  # raises on a mismatch
    return covariance


@pytest.mark.parametrize("flat", [False, True])
def test_the_mass_sites_are_the_numpyro_latent_sites(flat):
    values = {"dra": 150.0, "ddec": -80.0, "flux": 0.02}
    # Fitted scales of one dataset.
    _check_sites(
        START,
        PRIORS,
        NOISY,
        values | {"noise.vis_scale": 1.5, "noise.phi_scale": 1.2},
        SCALES,
        flat,
        ("dra", "ddec", "flux", "noise.vis_scale", "noise.phi_scale"),
    )
    # List-form noise: sites are indexed by dataset; an empty dict has none.
    noise = [
        {"vis_scale": dist.LogUniform(0.1, 10.0)},
        {"phi_scale": dist.LogUniform(0.1, 10.0)},
    ]
    _check_sites(
        START,
        PRIORS,
        [NOISY, NOISY],
        values | {"noise[0].vis_scale": 1.5, "noise[1].phi_scale": 1.2},
        noise,
        flat,
        ("dra", "ddec", "flux", "noise[0].vis_scale", "noise[1].phi_scale"),
    )
    # A tied term is a function of the parameters: no row, no site.
    tied = [
        {"vis_scale": lambda v: v["s"]},
        {"vis_scale": lambda v: 2.0 * v["s"]},
    ]
    priors = {**PRIORS, "s": dist.LogUniform(0.5, 5.0)}
    _check_sites(
        _binary_fn,
        priors,
        [NOISY, NOISY],
        values | {"s": 1.5},
        tied,
        flat,
        ("dra", "ddec", "flux", "s"),
    )


@pytest.mark.parametrize("flat", [False, True])
def test_an_angle_vector_with_noise_keeps_its_site_name(flat):
    from virgil.angles import AngleVector
    from virgil.models import BinaryModelAngular

    truth = BinaryModelAngular(150.0, 5.0, 0.05)
    # Noisy data: noiseless ones fit a scale to its lower bound.
    data = oidata.with_model(truth, key=jax.random.PRNGKey(2))
    template = BinaryModelAngular(150.0, 355.0, 0.05)
    priors = {"pa": AngleVector()}
    noise = {"vis_scale": dist.LogUniform(0.1, 10.0)}
    result = fit(template, priors, data, noise=noise)
    covariance = _check_sites(
        template,
        priors,
        data,
        result.values,
        noise,
        flat,
        ("pa_vec", "noise.vis_scale"),
    )
    assert covariance.shape == (3, 3)
    assert onp.all(onp.linalg.eigvalsh(covariance) > 0)


@pytest.mark.skipif(
    jax.config.jax_enable_x64,
    reason="the dtype is specific to float32; x64 is on globally",
)
def test_curvature_rows_are_finite_in_float32_with_gains_and_offsets():
    data = oidata.with_gains(
        telescope=0.03, baseline=0.02
    ).with_closure_offsets(baseline=0.02)
    noise = {
        "vis_scale": dist.LogUniform(0.1, 10.0),
        "vis_gain_baseline": dist.LogUniform(1e-3, 0.3),
        "phi_offset_baseline": dist.LogUniform(1e-3, 0.3),
    }
    problem = _Objective(START, PRIORS, data, noise=noise, flat=False)
    z = problem.init({"dra": 150.0, "ddec": -80.0, "flux": 0.02})
    assert set(problem.coordinate_keys[-3:]) == {f"noise.{k}" for k in noise}
    rows = problem.curvature_rows(z)
    assert rows.dtype == np.float32 and bool(np.all(np.isfinite(rows)))
    assert bool(np.all(np.isfinite(problem.curvature_diag(z, True))))


def test_a_nuts_chain_runs_with_the_v19_mass():
    from numpyro.infer import MCMC, NUTS, init_to_value

    from virgil.fitting import gauss_newton_mass

    values = _v19_fixture()
    mass = gauss_newton_mass(START, PRIORS, NOISY, values, noise=SCALES)
    kernel = NUTS(
        numpyro_model(START, PRIORS, NOISY, noise=SCALES),
        init_strategy=init_to_value(values=values),
        **mass,
    )
    mcmc = MCMC(kernel, num_warmup=30, num_samples=30, progress_bar=False)
    mcmc.run(jax.random.PRNGKey(0), extra_fields=("diverging", "num_steps"))
    extra = mcmc.get_extra_fields()
    assert int(extra["diverging"].sum()) == 0
    samples = mcmc.get_samples()
    assert set(samples) == set(PRIORS) | {"noise.vis_scale", "noise.phi_scale"}
    assert all(onp.all(onp.isfinite(onp.asarray(v))) for v in samples.values())


def test_a_prior_without_a_diagonal_curvature_raises():
    # A Dirichlet's curvature is not diagonal: the matrix would leave it
    # out, so the curvature refuses rather than mislead.
    from virgil.fitting import NoLeastSquaresForm

    priors = dict(PRIORS) | {"flux": dist.Dirichlet(np.ones(2))}
    problem = _Objective(START, priors, NOISY, flat=False)
    with pytest.raises(NoLeastSquaresForm, match="not diagonal"):
        problem._no_prior_curvature(priors["flux"], True)


def test_lm_compiles_one_kernel_whatever_the_step_bound(monkeypatch):
    # The step bound is traced, so the shorter last chunk of a chunked fit
    # (5 steps in chunks of 2), a different chunk size and a different
    # max_steps take no compile of their own.
    import virgil.fitting

    far = BinaryModelCartesian(100.0, -20.0, 0.05)
    options = {"method": "lm", "time_limit": 1e6}
    monkeypatch.setattr(virgil.fitting, "_LM_CHUNK", 2)
    with pytest.warns(RuntimeWarning, match="step limit"):
        five = fit(far, PRIORS, DATA, max_steps=5, **options)
    assert five.info["steps"] == 5 and five.info["stop"] == "limit"
    monkeypatch.setattr(virgil.fitting, "_LM_CHUNK", 3)
    with count_compiles() as compiles:
        with pytest.warns(RuntimeWarning, match="step limit"):
            four = fit(far, PRIORS, DATA, max_steps=4, **options)
        with pytest.warns(RuntimeWarning, match="step limit"):
            three = fit(far, PRIORS, DATA, max_steps=3, method="lm")
    assert (four.info["steps"], three.info["steps"]) == (4, 3)
    assert compiles == []


def _full_gradient_summary(problem, z, scale):
    """The loss, chi-squared and gradient norm, the way ``fit`` once reported them:
    by differentiating the whole model again at the result.
    """
    values = problem.constrain(z)
    residuals = problem.data_residuals(problem.build(z), values)
    residuals += [term(values) for term in problem.likelihoods]
    gradient = jax.grad(lambda z: problem.loss(z) / scale)(z)
    norm = max(float(np.max(np.abs(g))) for g in jax.tree.leaves(gradient))
    return (
        float(problem.loss(z)),
        [float(np.sum(r**2)) for r in residuals],
        norm,
    )


@pytest.mark.parametrize(
    "method, options",
    [
        ("lbfgs", {"max_steps": 6}),  # stopped, so the gradient is large
        ("lbfgs", {}),  # converged
        ("lbfgs", {"max_steps": 10, "round": 3}),  # restarted rounds
        ("lbfgs", {"progress": True}),  # chunked
        ("lm", {"max_steps": 2}),
        ("adam", {"max_steps": 5}),
    ],
)
def test_summary_matches_a_full_gradient_recomputation(
    monkeypatch, method, options
):
    # The reported loss, chi-squared and gradient norm come from a forward
    # pass and, for L-BFGS, the optimizer's state, with no second gradient of
    # the whole model. They must equal the gradient taken afresh at the result.
    import virgil.fitting

    options = dict(options)
    monkeypatch.setattr(
        virgil.fitting, "_LBFGS_ROUND", options.pop("round", 2000)
    )
    monkeypatch.setattr(virgil.fitting, "_LBFGS_CHUNK", 3)
    reports = []
    if "progress" in options:
        options["progress"] = reports.append
    seen = []
    summary = virgil.fitting._summary

    def spy(problem, z, scale, grad_norm=None):
        seen.append((problem, z, scale, grad_norm))
        return summary(problem, z, scale, grad_norm)

    monkeypatch.setattr(virgil.fitting, "_summary", spy)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        result = fit(START, PRIORS, DATA, method=method, **options)
    problem, z, scale, grad_norm = seen[-1]
    # Only L-BFGS has a gradient to hand.
    assert (grad_norm is not None) == (method == "lbfgs")
    with run_in("float64"):
        loss, chi2, norm = _full_gradient_summary(problem, z, scale)
    assert result.info["loss"] == pytest.approx(loss, rel=1e-9)
    assert result.info["chi2"] == pytest.approx(chi2, rel=1e-9)
    # Near convergence the norm is ~1e-7, where the line search's gradient and a
    # fresh one differ in the last digits of float64 on some platforms.
    assert result.info["grad_norm"] == pytest.approx(norm, rel=1e-4, abs=1e-10)
    if reports:
        # The progress report's gradient norm is the same state's, not a
        # step behind.
        assert reports[-1]["grad_norm"] == pytest.approx(
            result.info["grad_norm"]
        )


def _bfgs(pairs, g):
    """H g, with H the BFGS inverse Hessian of ``pairs`` from γI, γ from the
    newest pair (Nocedal & Wright 2006, eq. 7.19 and 7.20)."""
    s, y = pairs[-1]
    H = (s @ y) / (y @ y) * onp.eye(g.size)
    for s, y in pairs:
        rho = 1.0 / (y @ s)
        V = onp.eye(g.size) - rho * onp.outer(y, s)
        H = V.T @ H @ V + rho * onp.outer(s, s)
    return H @ g


# A memory of 2 has wrapped around by the time the bad pair arrives.
@pytest.mark.parametrize("memory", [2, 5])
@pytest.mark.parametrize("bad_y", [[-1.0, -0.5, 0.0], [0.0, 0.0, 0.0]])
def test_lbfgs_skips_a_pair_without_positive_curvature(bad_y, memory):
    with jax.enable_x64(True):
        optimizer = _scale_by_guarded_lbfgs(memory)
        x = onp.array([0.0, 0.0, 0.0])
        g = onp.array([-1.0, -2.0, 0.5])
        state = optimizer.init(np.asarray(x))
        pairs = []
        # Good, good, bad (y along -s, or none), good.
        for s, y in [
            ([0.3, 0.1, 0.0], [0.6, 0.1, 0.0]),
            ([0.1, 0.2, -0.1], [0.2, 0.5, -0.1]),
            ([0.2, 0.1, 0.0], bad_y),
            ([0.0, 0.1, 0.3], [0.1, 0.2, 0.4]),
        ]:
            _, state = optimizer.update(np.asarray(g), state, np.asarray(x))
            x, g = x + onp.array(s), g + onp.array(y)
            if onp.dot(s, y) > 0:
                pairs.append((onp.array(s), onp.array(y)))
            step, _ = optimizer.update(np.asarray(g), state, np.asarray(x))
            expected = _bfgs(pairs[-memory:], g)
            onp.testing.assert_allclose(step, expected, rtol=1e-10)


def test_lbfgs_with_only_a_bad_pair_steps_along_the_gradient():
    optimizer = _scale_by_guarded_lbfgs(5)
    x, g = np.zeros(2), np.array([3.0, 4.0])
    _, state = optimizer.update(g, optimizer.init(x), x)
    # y·s < 0: the direction is the first step's, g scaled to unit length.
    step, _ = optimizer.update(2.0 * g, state, x - 0.1 * g)
    onp.testing.assert_allclose(step, onp.array([0.6, 0.8]), rtol=1e-6)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_lbfgs_profiled_scale_from_a_poor_flux_start_does_not_crawl(seed):
    # 20 point sources, the total flux started ten times too low: the
    # profiled likelihood is concave there, so the first pair has y·s < 0.
    mas = onp.pi / 180 / 3600e3
    east, north = (
        a.ravel() * 40.0
        for a in onp.meshgrid(onp.arange(5) - 2.0, onp.arange(4) - 1.5)
    )
    rng = onp.random.default_rng(seed)
    u, v = rng.uniform(-4e6, 4e6, (2, 450))
    phase = onp.outer(u, east) + onp.outer(v, north)
    design = onp.exp(-2j * onp.pi * mas * phase)
    noise = rng.standard_normal(450) + 1j * rng.standard_normal(450)
    vis = design @ onp.full(20, 0.5) + 0.5 * noise
    data = ComplexVisData.from_arrays(u, v, vis, 4.0, onp.full(450, 230e9))
    nuisance = CalibrationNuisance(data, sigmas="profile", alpha=False)
    names = [f"ratio{i}" for i in range(1, 20)]

    def model(**p):
        fluxes = [1.0] + [p[name] for name in names]
        return System(
            **{
                f"s{i}": PointSource(flux=f, dra=e, ddec=n)
                for i, (f, e, n) in enumerate(zip(fluxes, east, north))
            }
        )

    result = fit(
        model,
        {**nuisance.priors(), **{r: dist.Uniform(0.0, 10.0) for r in names}},
        (),
        likelihoods=[data.term(lambda v: model(**v), nuisance, chi2="direct")],
        method="lbfgs",
        init={
            **nuisance.defaults(),
            "cal.flux": 1.0,
            **{r: 0.7 for r in names},
        },
    )
    assert result.info["converged"]
    # 20 fluxes, fewer than the memory holds: tens of steps. A tenth of one
    # restart round leaves room for platforms.
    assert result.info["steps"] < 200
    # Profiling the error scale leaves the fluxes' maximum likelihood at
    # linear least squares. 1e-3 is about a tenth of their standard error.
    ml = onp.linalg.lstsq(
        onp.vstack([design.real, design.imag]),
        onp.concatenate([vis.real, vis.imag]),
        rcond=None,
    )[0]
    ratios = onp.array([1.0] + [float(result.values[r]) for r in names])
    fluxes = float(result.values["cal.flux"]) * ratios / ratios.sum()
    onp.testing.assert_allclose(fluxes, ml, rtol=0, atol=1e-3)


def test_lbfgs_stop_test_judges_the_returned_point():
    data = nrm_oidata().with_model(
        BinaryModelCartesian(80.0, 40.0, 0.05), key=jax.random.PRNGKey(0)
    )
    priors = {
        "dra": dist.Uniform(-200.0, 200.0),
        "ddec": dist.Uniform(-200.0, 200.0),
        "flux": dist.LogUniform(1e-3, 1.0),
    }
    start = BinaryModelCartesian(70.0, 50.0, 0.02)
    # The starting gradient per datum is far above 0.1, so the tolerance is
    # gtol itself. No step here rises back above it, so a fit cut at any
    # step is converged just when the returned point is within it.
    for steps in range(1, 40):
        result = fit(start, priors, data, method="lbfgs", max_steps=steps)
        assert result.info["converged"] == (result.info["grad_norm"] <= 1e-4)
        if result.info["converged"]:
            return
    pytest.fail("the fit never converged")


def test_lm_rejects_a_step_that_raises_the_loss():
    # An ill-conditioned damped solve can return a step whose predicted
    # reduction is positive. optimistix then accepts any loss increase of
    # at most 1% of that prediction (here 4.5 against 0.5 at the start),
    # and a fit started beside the truth ran off to a prior bound.
    solver = _GradientStoppedLM(1e-4, lx.QR())
    y, evaluated_at = np.zeros(2), np.array([2.0, 0.0])
    now = optx.FunctionInfo.ResidualJac(
        np.array([1.0, 0.0]), lx.MatrixLinearOperator(1000.0 * np.eye(2))
    )
    worse = optx.FunctionInfo.ResidualJac(np.array([3.0, 0.0]), now.jac)
    better = optx.FunctionInfo.ResidualJac(np.array([0.5, 0.0]), now.jac)
    state = solver.search.init(y, now)

    def accepts(search, evaluated):
        out = search.step(
            np.array(False), y, evaluated_at, now, evaluated, state
        )
        return bool(out[1]), float(out[0])

    assert accepts(optx.ClassicalTrustRegion(), worse)[0]  # the premise
    assert accepts(solver.search, worse) == (False, 0.25)
    assert accepts(solver.search, better)[0]


def test_a_fit_near_the_truth_does_not_run_away_from_it():
    # Noise-free limb-darkened star and companion, started 5% off in the
    # star and 0.5 mas off in the companion. LM's first steps are large
    # (the data are exact, so chi2 is ~1e6 at the start), and before it
    # rejected steps that raise the loss, about half of such fits ended at
    # the prior bound (the companion's flux near 0, its offset at the
    # edge). The bad steps were intermittent and seen on macOS, so on Linux
    # this is a regression guard and the unit test above pins the rule.
    truth_values = {
        "star.diam": 6.0,
        "star.q1": 0.36,
        "star.q2": 0.29,
        "comp.flux": 0.03,
        "comp.dra": -14.0,
        "comp.ddec": 9.0,
    }
    start_values = {
        "star.diam": 5.7,
        "star.q1": 0.5,
        "star.q2": 0.5,
        "comp.flux": 0.022,
        "comp.dra": -13.5,
        "comp.ddec": 8.7,
    }
    priors = {
        "star.diam": dist.Uniform(0.0, 18.0),
        "star.q1": dist.Uniform(0.0, 1.0),
        "star.q2": dist.Uniform(0.0, 1.0),
        "comp.flux": dist.Uniform(0.0, 1.0),
        "comp.dra": dist.Uniform(-166.0, 166.0),
        "comp.ddec": dist.Uniform(-166.0, 166.0),
    }
    with jax.enable_x64(True):
        truth = System(
            star=QuadraticLimbDarkenedDisk(6.0, q1=0.36, q2=0.29),
            comp=PointSource(0.03, -14.0, 9.0),
        )
        data = vlti_oidata(
            hour_angles_h=onp.linspace(-3.0, 3.0, 7),
            wavelengths_m=onp.linspace(1.5e-6, 2.4e-6, 6),
            sigma_v2=0.01,
            sigma_cp_deg=0.5,
        ).with_model(truth)
        start = truth
        for path, value in start_values.items():
            start = start.set(path, value)
        problem = _Objective(start, priors, data, (), None, ())
        start_loss = float(problem.loss(problem.init()))
        result = fit(start, priors, data)
    assert result.info["loss"] <= start_loss
    assert result.info["chi2_red"] < 1.0
    assert not result.info["at_bound"]
    for path, value in truth_values.items():
        assert result.values[path] == pytest.approx(value, rel=1e-2)


def _tree(n, dtype):
    return {"x": jax.ShapeDtypeStruct((n,), dtype)}


@pytest.mark.parametrize(
    "n, dtype, expected",
    [
        (0, "float64", 100),  # nothing to store: no division by zero
        (1, "float64", 100),  # tiny problem: the full history
        (1681, "float64", 100),  # the 41² image
        (
            671_088,
            "float64",
            100,
        ),  # the largest float64 problem with the full history
        (671_089, "float64", 99),
        (1_000_000, "float64", 67),  # 10⁶ float64 pixels: 1 GiB of history
        (1_342_177, "float32", 100),  # float32 vectors are half the size
        (10**9, "float64", 5),  # never below 5 steps
    ],
)
def test_the_lbfgs_history_is_100_unless_it_would_pass_one_gibibyte(
    n, dtype, expected
):
    from virgil.fitting import _lbfgs_memory

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert _lbfgs_memory(None, _tree(n, dtype)) == expected
    assert bool(caught) == (expected < 100)
    assert _lbfgs_memory(7, _tree(n, dtype)) == 7  # explicit: as given, no cut
    assert _lbfgs_memory(500, _tree(n, dtype)) == 500


def test_the_lbfgs_history_is_sized_by_the_widest_leaf():
    from virgil.fitting import _lbfgs_memory

    narrow = {"a": jax.ShapeDtypeStruct((1_342_177,), "float32")}
    mixed = narrow | {"b": jax.ShapeDtypeStruct((1,), "float64")}
    assert _lbfgs_memory(None, narrow) == 100
    with pytest.warns(UserWarning, match="pass lbfgs_memory"):
        assert _lbfgs_memory(None, mixed) < 100


def test_fit_passes_the_resolved_lbfgs_memory_to_the_optimizer(monkeypatch):
    from virgil import fitting

    jax.clear_caches()  # the optimizer is built at trace time
    seen = []
    real = fitting._capped_lbfgs
    monkeypatch.setattr(
        fitting,
        "_capped_lbfgs",
        lambda step, memory, *rest: seen.append(memory)
        or real(step, memory, *rest),
    )
    fit(START, PRIORS, DATA, method="lbfgs", max_steps=5)
    fit(START, PRIORS, DATA, method="lbfgs", lbfgs_memory=7, max_steps=5)
    assert seen[0] == 100
    assert seen[-1] == 7


def test_post_step_none_and_identity_are_bit_identical():
    plain, same = _adam(), _adam(post_step=lambda z: z)
    for path, value in plain.values.items():
        assert same.values[path] == value
    assert (same.info["loss_history"] == plain.info["loss_history"]).all()
    assert (plain.info["post_step"], same.info["post_step"]) == (False, True)


def test_post_step_clip_holds_at_every_step():
    free = _adam(max_steps=40).values["dra"]
    assert free > START.dra  # the data pull dra up, so the clip binds
    top = _Objective(START, PRIORS, (DATA,)).init(None)["dra"]
    clip = lambda z: {**z, "dra": np.minimum(z["dra"], top)}  # noqa: E731
    for steps in (1, 5, 40):
        got = _adam(max_steps=steps, post_step=clip).values["dra"]
        assert got <= START.dra * (1 + 1e-5)
    assert got > START.dra * (1 - 1e-5)  # held at the clip, not below


def test_post_step_needs_plain_adam():
    for kw in ({"method": "lbfgs"}, {"method": "lm"}, {}):
        with pytest.raises(ValueError, match="post_step"):
            fit(START, PRIORS, DATA, post_step=lambda z: z, **kw)
    with pytest.raises(ValueError, match="post_step"):
        _adam(post_step=lambda z: z, precondition="diag")


def test_regularizers_raise_for_a_model_per_dataset():
    def two(dra, ddec, flux, **_):
        model = BinaryModelCartesian(dra, ddec, flux)
        return [model, model]

    init = {"dra": 55.0, "ddec": -35.0, "flux": 0.03}
    with pytest.raises(ValueError, match="one model per dataset"):
        fit(
            two,
            PRIORS,
            [DATA, DATA],
            init=init,
            regularizers=[TV(1.0, path="env", beam_mas=12.0)],
        )
    fit(two, PRIORS, [DATA, DATA], init=init, max_steps=1)  # none: fine


def test_numpyro_model_raises_for_a_model_per_dataset_with_regularizers():
    def two(dra, ddec, flux, **_):
        model = BinaryModelCartesian(dra, ddec, flux)
        return [model, model]

    model = numpyro_model(
        two, PRIORS, [DATA, DATA], [Centroid(10.0, path="env")]
    )
    with pytest.raises(ValueError, match="one model per dataset"):
        numpyro.handlers.trace(
            numpyro.handlers.seed(model, jax.random.PRNGKey(0))
        ).get_trace()


def test_lbfgs_keeps_the_last_finite_point_after_a_non_finite_update(
    monkeypatch,
):
    import optax

    import virgil.fitting as fitting

    real = fitting._capped_lbfgs

    def poisoned(*args):
        # The real optimizer, whose third update is NaN: a finite loss and
        # gradient at z, then a non-finite proposal.
        def init(params):
            return np.zeros((), int)

        def update(updates, count, params=None, **extra):
            bad = np.where(count >= 2, np.nan, 1.0)
            return jax.tree.map(lambda u: u * bad, updates), count + 1

        return optax.chain(
            real(*args), optax.GradientTransformation(init, update)
        )

    # The optimizer is built at trace time: a compiled fit left by an earlier
    # test (same shapes) would bypass the poisoned one. Clear before, and
    # after so no later test reuses the poisoned program.
    jax.clear_caches()
    monkeypatch.setattr(fitting, "_capped_lbfgs", poisoned)
    try:
        with pytest.warns(RuntimeWarning, match="not finite"):
            result = fit(START, PRIORS, DATA, method="lbfgs", max_steps=50)
    finally:
        jax.clear_caches()
    assert result.info["stop"] == "non-finite"
    assert result.info["steps"] == 3
    assert np.isfinite(result.info["grad_norm"])
    assert np.isfinite(result.info["loss"])
    assert all(np.isfinite(v) for v in result.values.values())


@pytest.mark.parametrize("method", ["lm", "lbfgs", "lbfgsb", "adam"])
def test_an_explicit_zero_max_steps_is_not_the_default(method):
    # max_steps=0 means no steps, not the method's default (R8).
    with pytest.warns(RuntimeWarning):
        result = fit(START, PRIORS, DATA, method=method, max_steps=0)
    # scipy's L-BFGS-B still counts its first iteration; the default is 20000.
    assert result.info["steps"] <= 1


# A fit that starts on a prior bound, with the likelihood rising steeply into the
# interior, must not report convergence: the bounded-to-unbounded map squashes
# the gradient there. A second parameter with a large gradient sets the
# tolerance (relative to the largest starting gradient), as in a pipeline.
_BOUND_ROWS = 20000


def _bound_fit(prior, start, truth_x=3.0, y_start=20.0, **options):
    def term(v):
        return np.concatenate(
            [
                (v["x"] - truth_x) / 10.0 * np.ones(_BOUND_ROWS),
                (v["y"] - 1.0) * np.ones(_BOUND_ROWS),
            ]
        )

    priors = {"x": prior, "y": dist.Uniform(-100.0, 100.0)}
    return fit(
        lambda **_: None,
        priors,
        (),
        init={"x": start, "y": y_start},
        likelihoods=[term],
        **options,
    )


@pytest.mark.parametrize("method", ["lm", "lbfgs"])
@pytest.mark.parametrize(
    "prior, start",
    [
        (dist.Uniform(0.0, 10.0), 0.0),
        (dist.LogUniform(1e-2, 10.0), 1.0003e-2),
    ],
    ids=["uniform", "loguniform"],
)
def test_a_stall_at_a_bound_is_not_converged(method, prior, start):
    with pytest.warns(RuntimeWarning, match="prior bound"):
        result = _bound_fit(prior, start, method=method)
    assert result.info["converged"] is False
    assert result.info["stop"] == "bound"
    assert result.info["bound_stall"] == ("x",)
    # Independent of the check: the fit is still next to the bound, and the
    # loss is lower at the truth, inside it (chi2 is (x - 3)^2 / 100 per row).
    assert float(result.values["x"]) < 0.1
    assert result.info["chi2_red"] > 0.01


@pytest.mark.parametrize("method", ["lm", "lbfgs"])
def test_a_parameter_at_a_bound_pushed_outward_is_converged(method):
    # The truth lies below the bound, so the loss rises inward: a genuine
    # constrained optimum (KKT), reported as converged and as at a bound.
    result = _bound_fit(
        dist.Uniform(0.0, 10.0), 0.5, truth_x=-3.0, method=method
    )
    assert result.info["converged"] is True
    assert result.info["bound_stall"] == ()
    assert result.info["at_bound"] == ("x",)
    # (LM approaches the bound through the sigmoid, so it can stop short of it.)
    assert float(result.values["x"]) < 0.05
    assert onp.isclose(float(result.values["y"]), 1.0, atol=1e-4)


@pytest.mark.parametrize("method", ["lm", "lbfgs"])
def test_an_interior_optimum_has_no_bound_stall(method):
    result = _bound_fit(dist.Uniform(0.0, 10.0), 5.0, method=method)
    assert result.info["converged"] is True
    assert result.info["bound_stall"] == ()
    assert onp.isclose(float(result.values["x"]), 3.0, atol=1e-4)


@pytest.mark.parametrize("truth_x", [0.005, 0.05, 0.3])
def test_an_optimum_near_a_bound_is_not_a_bound_stall(truth_x):
    # The optimum is 5e-4, 5e-3 and 3e-2 of the range from the end, so the
    # gradient in t of a converged L-BFGS fit can point inward by more than 4
    # tolerances there; only a site stuck at the end is a stall.
    result = _bound_fit(
        dist.Uniform(0.0, 10.0), 1.0, truth_x=truth_x, method="lbfgs"
    )
    assert result.info["converged"] is True
    assert result.info["bound_stall"] == ()
    assert onp.isclose(float(result.values["x"]), truth_x, atol=1e-3)


@pytest.mark.parametrize(
    "x, truth, flagged",
    [
        (0.005, 3.0, True),  # t = 5e-4, loss falling inward
        (0.005, -3.0, False),  # t = 5e-4, loss rising inward: a true optimum
        (0.5, 3.0, False),  # t = 0.05: not at an end, the z test governs
        (
            9.995,
            3.0,
            True,
        ),  # t = 1 - 5e-4, the loss rises with x: falling inward
        (
            9.995,
            12.0,
            False,
        ),  # t = 1 - 5e-4, the loss falls with x: a true optimum
    ],
)
def test_bound_stall_signs_and_band(x, truth, flagged):
    from virgil.fitting import _bound_stall

    rows = 100

    def term(
        v,
    ):  # per-point loss ((x - truth) / 10)^2 / 2: dL/dt = (x - truth) / 10
        return (v["x"] - truth) / 10.0 * np.ones(rows)

    with run_in("float64"):
        problem = cast_tree(
            _Objective(
                lambda **_: None,
                {"x": dist.Uniform(0.0, 10.0)},
                (),
                likelihoods=[term],
            ),
            "float64",
        )
        z = problem.init({"x": x})
        got = _bound_stall(problem, z, float(rows), 0.01)
    assert got == (("x",) if flagged else ())


def test_a_step_that_saturates_at_a_pole_is_not_converged():
    # From near edge-on LM steps to inc = 0, a pole of the isotropic prior,
    # where the slope is 0 and the data (inc = 35) still pull inward.
    from virgil.priors import IsotropicInclination

    priors = {"inc": IsotropicInclination(0.0, 90.0)}
    data = _disk_data(35.0, 1.0)
    result = fit(_flat_disk(0.0), priors, data, init={"inc": 88.0})
    assert not result.info["converged"]
    assert result.info["stop"] == "bound"
    assert result.info["bound_stall"] == ("inc",)


def test_a_face_on_optimum_at_the_pole_is_converged():
    # The data's inc is the pole itself: the gradient there points outward.
    from virgil.priors import IsotropicInclination

    priors = {"inc": IsotropicInclination(0.0, 90.0)}
    data = _disk_data(0.0, 1.0)
    result = fit(_flat_disk(30.0), priors, data, init={"inc": 30.0})
    assert result.info["converged"], result.info
    assert result.info["bound_stall"] == result.info["at_bound"] == ()


def test_a_boxed_start_is_not_moved_in_logit_units():
    prior = dist.Uniform(100.0, 200.0).expand([2]).to_event(1)
    objective = _Objective(lambda **_: None, {"x": prior}, (), boxed=True)
    z = objective.init({"x": np.array([150.0, np.inf])})
    assert z["x"][0] == 150.0 and 199.0 < z["x"][1] <= 200.0


@pytest.mark.parametrize("y_opt", [1e-4, 5e-4])
def test_a_saturated_neighbour_does_not_hide_an_optimum(y_opt):
    # x ends saturated at its bound; y's optimum, just inside its own, must be
    # judged at x's fitted value, not at where the bound check moves x.
    def term(v):
        x, y = v["x"], v["y"]
        return np.stack([x + 0.01, y - y_opt, x - y + y_opt]) / 1e-3

    result = fit(
        lambda **_: None,
        {"x": dist.Uniform(0.0, 1.0), "y": dist.Uniform(0.0, 1.0)},
        (),
        init={"x": 0.3, "y": 0.3},
        likelihoods=[term],
    )
    assert result.info["converged"], result.info


@pytest.mark.parametrize("method", ["lm", "lbfgs"])
def test_bound_stall_at_the_upper_end(method):
    # Truth above the range, x started at its top: the loss falls with x, so
    # the top is a true optimum; truth below it, the loss falls inward.
    outward = _bound_fit(
        dist.Uniform(0.0, 10.0), 10.0, truth_x=13.0, method=method
    )
    assert outward.info["converged"] is True
    assert outward.info["bound_stall"] == ()
    with pytest.warns(RuntimeWarning, match="prior bound"):
        inward = _bound_fit(
            dist.Uniform(0.0, 10.0), 10.0, truth_x=3.0, method=method
        )
    assert inward.info["stop"] == "bound" and inward.info["bound_stall"] == (
        "x",
    )


def test_a_stall_at_a_bound_is_not_converged_in_float32():
    # The tolerance is relative to the largest starting gradient (here y's);
    # with a small one the stall at x is still seen in float32.
    with pytest.warns(RuntimeWarning, match="prior bound"):
        result = _bound_fit(
            dist.Uniform(0.0, 10.0),
            0.0,
            y_start=2.0,
            method="lbfgs",
            dtype="float32",
        )
    assert result.info["converged"] is False
    assert result.info["stop"] == "bound"


def test_an_adam_fit_converged_by_gradient_is_checked_for_a_bound_stall():
    # Without ftol_abs Adam converges by its gradient test, which the bound
    # check then applies to.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        result = _bound_fit(dist.Uniform(0.0, 10.0), 0.0, method="adam")
    assert result.info["converged"] is True or result.info["stop"] == "bound"
    assert result.info["bound_stall"] in ((), ("x",))
    assert (result.info["stop"] == "bound") == (
        result.info["bound_stall"] == ("x",)
    )


@pytest.mark.parametrize("inc_max", [None, 90.0])
def test_a_fit_with_an_isotropic_inclination_prior_has_no_bound_stall(inc_max):
    from virgil.priors import IsotropicInclination

    prior = (
        IsotropicInclination()
        if inc_max is None
        else IsotropicInclination(0.0, inc_max)
    )

    def term(v):
        return (v["inc"] - 50.0) / 5.0 * np.ones(200)

    result = fit(
        lambda **_: None,
        {"inc": prior},
        (),
        init={"inc": 30.0},
        likelihoods=[term],
        method="lbfgs",
    )
    assert result.info["converged"] is True
    assert result.info["bound_stall"] == ()


def test_an_interior_optimum_started_nearby_is_not_a_bound_stall():
    result = _bound_fit(
        dist.Uniform(0.0, 10.0), 0.1, truth_x=0.2, method="lbfgs"
    )
    assert result.info["converged"] is True
    assert result.info["bound_stall"] == ()


# The stop rule (design D-I 1.5): an image regularizer's ``certify`` hook decides
# convergence, and an uncertified fit goes on in rounds. The hook here is scripted,
# so that the rule is tested apart from the certificate.
_VERDICTS = []  # one verdict per call of the hook; the last one repeats


def _verdict(certified, z_max=1.0):
    return {
        "certified": certified,
        "z_max": z_max,
        "guard": "passed",
        "z_tol": 0.1,
    }


class _Hook(eqx.Module):
    """A regularizer that adds nothing and reports the scripted verdicts."""

    def value(self, model):
        return 0.0

    def certify(self, problem, z):
        verdict = _VERDICTS.pop(0) if len(_VERDICTS) > 1 else _VERDICTS[0]
        return verdict and dict(verdict)


def _rounds(verdicts, **options):
    _VERDICTS[:] = verdicts
    options = {"method": "lbfgs", "gtol": 0.5, **options}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = fit(START, PRIORS, DATA, [_Hook()], **options)
    return result, [str(w.message) for w in caught]


def test_an_uncertified_fit_restarts_until_the_certificate_holds():
    result, warned = _rounds([_verdict(False), _verdict(True)])
    once, _ = _rounds([_verdict(True)])
    assert result.info["converged"] is True and result.info["stop"] is None
    assert result.info["certificate"]["rounds"] == 2
    assert result.info["loss"] < once.info["loss"]
    assert not warned


def test_a_fit_certified_after_its_first_round_is_returned_unchanged():
    once, _ = _rounds([_verdict(True)])
    plain, _ = _rounds([_verdict(True)], certify=False)
    for key in once.values:
        assert onp.array_equal(once.values[key], plain.values[key])
    assert once.info["loss"] == plain.info["loss"]
    assert once.info["steps"] == plain.info["steps"]


def test_certify_false_never_calls_the_hook(monkeypatch):
    calls = []
    monkeypatch.setattr(
        _Hook, "certify", lambda self, problem, z: calls.append(1)
    )
    result = fit(
        START, PRIORS, DATA, [_Hook()], method="lbfgs", gtol=0.5, certify=False
    )
    assert not calls and result.info["certificate"] is None


def test_rounds_that_gain_nothing_end_stalled():
    result, warned = _rounds([_verdict(False, 3.0)])
    assert result.info["converged"] is False
    assert result.info["stop"] == "stalled"
    assert result.info["certificate"]["certified"] is False
    assert "certificate failed" in warned[0] and "z_max = 3" in warned[0]


@pytest.mark.parametrize(
    "ends, certified",
    [((4.0, 0.0), True), ((3.0, 3.0), False), ((4.0, 4.0), False)],
)
def test_a_lifted_round_that_gains_nothing_yields_to_a_plain_restart(
    monkeypatch, ends, certified
):
    import virgil.fitting

    # the loss is x; a lifted round ending worse (4) or level (3) is followed
    # by a restart from the last point, and two such rounds end the fit
    monkeypatch.setattr(
        virgil.fitting, "_forward_summary", lambda problem, z: (z["x"],)
    )
    starts, outcomes = [], iter(ends)

    def solve(z, steps):
        starts.append(z["x"])
        return {"x": next(outcomes)}, 1, True, None, None

    def hook(asked, z):
        lift = lambda z, loss: {"x": z["x"] - 0.5}  # noqa: E731
        return {"certified": z["x"] <= 0, "lift": lift, "at": z["x"]}

    first = ({"x": 5.0}, {"x": 3.0}, 1, True, None, None)
    z, steps, converged, stop, _, verdict = virgil.fitting._certified(
        (None, None, hook), solve, first, (100, 1)
    )
    assert starts == [2.5, 3.0]
    assert converged is certified and stop == (
        None if certified else "stalled"
    )
    assert z["x"] == (0.0 if certified else 3.0)
    assert verdict["at"] == z["x"]  # the verdict is of the point returned
    assert (verdict["rounds"], verdict["lifts"], steps) == (3, 1, 3)


def test_a_cap_reached_uncertified_is_a_failure_that_names_the_cap():
    result, warned = _rounds([_verdict(False)], max_steps=4)
    assert result.info["converged"] is False and result.info["stop"] == "limit"
    assert "max_steps" in warned[0] and "certificate failed" in warned[0]


def test_a_cap_reached_at_a_certified_point_is_converged():
    capped, warned = _rounds([_verdict(True)], max_steps=2, gtol=1e-12)
    assert capped.info["converged"] is True and capped.info["stop"] is None
    assert not warned
    solver, _ = _rounds(
        [_verdict(True)], max_steps=2, gtol=1e-12, certify=False
    )
    assert solver.info["converged"] is False and solver.info["stop"] == "limit"


def test_a_time_limit_ends_the_rounds_uncertified(monkeypatch):
    monkeypatch.setattr("virgil.fitting._LBFGS_CHUNK", 2)
    result, warned = _rounds([_verdict(False)], time_limit=0.0)
    assert result.info["converged"] is False and result.info["stop"] == "time"
    assert result.info["certificate"]["rounds"] == 1
    assert "time_limit" in warned[0]


@pytest.mark.parametrize(
    "verdict", [None, {"certified": None, "reason": "no"}]
)
def test_a_certificate_that_cannot_say_leaves_the_solvers_verdict(verdict):
    result, _ = _rounds([verdict])
    plain, _ = _rounds([verdict], certify=False)
    assert result.info["converged"] is plain.info["converged"] is True
    assert result.info["steps"] == plain.info["steps"]
    assert result.info["certificate"] == verdict


def test_adams_verdict_comes_from_the_certificate():
    options = {"method": "adam", "max_steps": 3, "gtol": 1e-4}
    # three steps from the start leave Adam far from stationary
    solver, _ = _rounds([_verdict(False)], **options, certify=False)
    assert solver.info["converged"] is False
    assert _rounds([_verdict(True)], **options)[0].info["converged"] is True
    result, _ = _rounds([_verdict(False)], **options)
    assert result.info["converged"] is False and result.info["stop"] == "limit"


def test_progress_across_rounds_keeps_counting_and_changes_no_value():
    reports, script = [], [_verdict(False), _verdict(True)]
    bare, _ = _rounds(script)
    shown, _ = _rounds(
        script, progress=lambda report: reports.append(report["steps"])
    )
    steps = onp.asarray(reports)
    assert steps.size > 1 and onp.all(onp.diff(steps) >= 0)
    assert steps[-1] == shown.info["steps"] == bare.info["steps"]
    for key in bare.values:
        assert onp.array_equal(bare.values[key], shown.values[key])


# I5a: the eager maps of the certificate's diagonals, against analytic ones.
def _linear_rows(n, m):
    """A fixed ``m x n`` matrix ``A`` (float32) and its ``diag(AᵀA)``."""
    k = onp.arange(m * n, dtype=onp.float32).reshape(m, n)
    a = np.asarray(onp.sin(0.37 * k) + 0.1 * k / (m * n))
    return a, onp.asarray((a**2).sum(axis=0))


@pytest.mark.parametrize("n, m", [(19, 30), (32, 40), (19, 7)])
def test_eager_gn_diagonal_is_diag_AtA(n, m):
    # n not a multiple of the chunk (19), a multiple (32), and n > m (the rows loop)
    a, expected = _linear_rows(n, m)
    x = np.ones(n, np.float32)
    got = _gn_diagonal(lambda w: a @ w, x, None, eager=True)
    onp.testing.assert_allclose(got, expected, rtol=1e-5)
    probed = _gn_diagonal(
        lambda w: a @ w,
        x,
        16,
        jax.random.PRNGKey(0),
        onp.arange(3),
        eager=True,
    )
    onp.testing.assert_allclose(probed[:3], expected[:3], rtol=1e-5)


def test_eager_hessian_and_params_diagonals_are_analytic():
    n, m = 19, 30
    a, _ = _linear_rows(n, m)
    q = np.asarray(0.5 + onp.arange(n, dtype=onp.float32))
    x = np.ones(n, np.float32)
    quad = lambda w: 0.5 * np.sum(q * w**2)  # noqa: E731
    exact = _hessian_diagonal(quad, x, None, eager=True)
    onp.testing.assert_allclose(exact, q, rtol=1e-5)
    key = jax.random.PRNGKey(0)
    probed = _hessian_diagonal(quad, x, 16, key, onp.arange(2), eager=True)
    onp.testing.assert_allclose(
        probed, q, rtol=1e-5
    )  # v ⊙ Qv = q for diagonal Q
    h = np.asarray(1.0 + onp.arange(m, dtype=onp.float32))
    got = _gn_params_diagonal(
        lambda w: a @ w,
        lambda t: 0.5 * np.sum(h * t**2),
        x,
        None,
        eager=True,
    )
    onp.testing.assert_allclose(
        got,
        (onp.asarray(h)[:, None] * onp.asarray(a) ** 2).sum(axis=0),
        rtol=1e-5,
    )
    # a diagonal parameter map: u ⊙ JᵀHJu = h q² for every Rademacher u
    hd = np.asarray(1.0 + onp.arange(n, dtype=onp.float32))
    probed = _gn_params_diagonal(
        lambda w: q * w,
        lambda t: 0.5 * np.sum(hd * t**2),
        x,
        16,
        key,
        onp.arange(3),
        eager=True,
    )
    onp.testing.assert_allclose(probed, hd * q**2, rtol=1e-5)


def _flat_disk(inc):
    return MultipoleDisk(GaussianRing(100.0, 30.0), inc=inc, pa=30.0, n_r=24)


def _disk_data(inc, error_scale):
    """A flat disk's simulated data, with the errors scaled."""
    data = eqx.tree_at(
        lambda o: (o.d_vis, o.d_phi),
        oidata,
        (oidata.d_vis * error_scale, oidata.d_phi * error_scale),
    )
    return data.with_model(_flat_disk(inc), key=jax.random.PRNGKey(0))


def test_a_step_that_saturates_a_bound_is_not_converged():
    # On precise data LM's first steps saturate the bounded map, where the
    # slope is exactly 0, far from the optimum at inc = 55.
    from virgil.priors import IsotropicInclination

    priors = {"inc": IsotropicInclination(0.0, 85.0)}
    result = fit(_flat_disk(0.0), priors, _disk_data(55.0, 0.01))
    assert not result.info["converged"]
    assert result.info["stop"] == "bound"
    assert result.info["bound_stall"] == ("inc",)


@pytest.mark.parametrize("pole, high", [(0.0, 90.0), (180.0, 180.0)])
def test_a_fit_that_starts_at_a_pole_of_an_inclination_leaves_it(pole, high):
    from virgil.priors import IsotropicInclination

    result = fit(
        _flat_disk(0.0),
        {"inc": IsotropicInclination(0.0, high)},
        _disk_data(55.0, 10.0),
        init={"inc": pole},
    )
    inc = float(result.values["inc"])
    assert min(abs(inc - 55.0), abs(180.0 - inc - 55.0)) < 5.0, inc


def test_adams_loss_plateau_is_not_convergence_at_a_bound():
    # A start next to the bound at 0, where the loss barely changes, so
    # ``ftol_abs`` stops Adam there; the optimum is 42.5.
    target = np.linspace(40.0, 45.0, 20)
    result = fit(
        lambda **_: None,
        {"x": dist.Uniform(0.0, 100.0)},
        (),
        init={"x": 0.02},
        likelihoods=[lambda v: (v["x"] - target) / 2.0],
        method="adam",
        ftol_abs=1.0,
        learning_rate=1e-3,
        max_steps=3000,
    )
    assert float(result.values["x"]) < 1.0  # still stuck
    assert not result.info["converged"]
    assert result.info["stop"] == "bound"


@pytest.mark.parametrize(
    "site, dtype", [("dra", "float64"), ("noise.vis_scale", "float32")]
)
def test_a_start_one_rounding_step_inside_a_bound_can_start(site, dtype):
    # Its prior's cdf rounds to 1, so the start's coordinate was infinite.
    real = onp.float64 if dtype == "float64" else onp.float32
    init, priors, noise = START, PRIORS, None
    if site == "dra":
        priors = dict(PRIORS, dra=dist.Uniform(-1.0, 0.1))
        init = START.set("dra", onp.nextafter(real(0.1), real(0.0)))
        start = None
    else:
        noise = {"vis_scale": dist.LogUniform(1.0, 300.0)}
        start = {site: onp.nextafter(real(300.0), real(0.0))}
    result = fit(init, priors, DATA, init=start, noise=noise, dtype=dtype)
    assert onp.isfinite(result.info["loss"])


@pytest.mark.parametrize("x64", [False, True])
def test_a_nan_among_thousands_is_still_the_largest_gradient_entry(x64):
    """``jnp.max`` of 4096 or more values with a NaN is ``-inf`` on the CPU in
    jax 0.10.2 to 0.11.2, which would pass ``gradient <= tolerance``."""
    from virgil.fitting import _largest

    with jax.enable_x64(x64):
        nan = onp.zeros((64, 64))
        nan[3, 4] = onp.nan
        inf = onp.zeros((64, 64))
        inf[3, 4] = -onp.inf
        tree = {"a": np.asarray(inf), "b": np.ones(3)}
        assert onp.isnan(jax.jit(_largest)(np.asarray(nan)))
        assert onp.isnan(jax.jit(_largest)({"a": np.ones(3), "b": nan}))
        assert jax.jit(_largest)(tree) == onp.inf
        assert jax.jit(_largest)({"a": -2.0 * np.ones(5000)}) == 2.0


@pytest.mark.parametrize(
    "method, certify", [("lbfgs", True), ("lbfgs", False), ("lm", None)]
)
def test_a_nan_gradient_in_a_64x64_image_is_not_converged(method, certify):
    r = onp.random.default_rng(0).normal(size=(64, 64))

    def term(values):  # adds 0, but its gradient at x[3, 4] is NaN
        res = (values["x"] - r).ravel()
        return res.at[0].add(np.sqrt(0.0 * values["x"][3, 4]))

    kwargs = {} if method == "lm" else {"certify": certify}
    # L-BFGS says so; LM runs to its step limit, with its own warning.
    said = (
        pytest.warns(RuntimeWarning, match="not finite")
        if method == "lbfgs"
        else warnings.catch_warnings()
    )
    with jax.enable_x64(True), said:
        if method == "lm":
            warnings.simplefilter("ignore")
        result = fit(
            lambda **values: None,
            {"x": dist.Normal(np.zeros((64, 64)), 10.0)},
            (),
            likelihoods=[term],
            init={"x": np.zeros((64, 64))},
            method=method,
            max_steps=30,
            **kwargs,
        )
    assert not result.info["converged"], result.info
    if method == "lbfgs":
        assert result.info["stop"] == "non-finite", result.info


def _shrink_setup(scene=None):
    """8×8 pixels of a lopsided blob and its V² and closure phases."""
    n, scale = 8, 1.2
    yy, xx = onp.mgrid[:n, :n] - (n - 1) / 2
    blob = onp.exp(-((xx - 1) ** 2 + yy**2) / 2)
    blob = blob + 0.4 * onp.exp(-((xx + 1.5) ** 2 + (yy - 1) ** 2) / 1.5)
    blob = blob / blob.sum()
    truth = scene or Image.from_brightness(np.asarray(blob), scale)
    data = vlti_night(60000.0, frames=4).with_model(
        truth, key=jax.random.PRNGKey(1), noise_scale=1.0
    )
    return np.asarray(blob), scale, data


def _shrink_fit(model, data, regularizer, **kwargs):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = fit(
            model,
            image_priors(model),
            data,
            [regularizer],
            method="lbfgsb",
            max_steps=100,  # a shrinking fit is below a tenth by then
            certify=False,
            **kwargs,
        )
    told = [str(w.message) for w in caught if "shrunk" in str(w.message)]
    return result, told


@pytest.mark.parametrize(
    "regularizer",
    [TSV(1e3, beam_mas=2.4), TV(1e3, beam_mas=2.4), StarletL1(1e3)],
)
def test_a_lone_linear_image_shrunk_by_its_penalty_says_so(regularizer):
    # V² and closure phases leave the flux free, so the penalty shrinks it
    blob, scale, data = _shrink_setup()
    image = LinearImage(blob, scale)
    result, told = _shrink_fit(image, data, regularizer)
    # limit: science: the warning's own threshold, a tenth of reference_flux
    assert result.model.total_flux < 0.1 * image.reference_flux
    assert len(told) == 1 and "regularize_unit_sum=True" in told[0]


def test_a_shrink_that_the_options_or_a_star_prevent_is_not_reported():
    blob, scale, data = _shrink_setup()
    reg = TSV(1e3, beam_mas=2.4)
    unit = LinearImage(blob, scale, regularize_unit_sum=True)
    assert _shrink_fit(unit, data, reg)[1] == []

    # a star beside the image fixes the flux scale
    def scene():
        env = LinearImage(0.3 * blob, scale, reference_flux=0.3)
        return System(star=GaussianDisk(sigma=1.0), env=env)

    data = _shrink_setup(scene())[2]
    result, told = _shrink_fit(
        scene(), data, TSV(10.0, path="env", beam_mas=2.4)
    )
    # limit: science: the warning's threshold, a tenth of the 0.3 start
    assert told == [] and result.model.components["env"].total_flux > 0.03


def test_an_l_curve_of_shrunk_fits_says_so_once():
    blob, scale, data = _shrink_setup()
    image = LinearImage(blob, scale)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        l_curve(
            image,
            image_priors(image),
            data,
            TSV(1.0, beam_mas=2.4),
            [1e4, 1e3, 1e2],
            method="lbfgsb",
            max_steps=100,
            certify=False,
        )
    assert sum("shrunk" in str(w.message) for w in caught) == 1


def test_complex_visibilities_do_not_fix_the_flux_of_a_lone_image():
    # DISCO's image is normalized before the data see it: the flux shrinks
    n, scale, flux = 8, 30.0, 0.3
    yy, xx = onp.mgrid[:n, :n] - (n - 1) / 2
    blob = onp.exp(-(xx**2 + yy**2) / 2 / 2.3**2)
    pixels = np.asarray(flux * blob / blob.sum())
    record = ami_grid_record(pitch_m=1.0)
    with jax.enable_x64(True):
        data = OIData(record).with_model(
            LinearImage(pixels, scale),
            key=jax.random.PRNGKey(3),
            noise_scale=1.0,
        )
        start = LinearImage(pixels, scale)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = fit(
                start,
                image_priors(start),
                data,
                [TV(1e4, beam_mas=2 * scale)],
                method="lbfgsb",
                max_steps=1000,  # 0.03 of its start by then
                certify=False,
            )
    # limit: science: the warning's own threshold, a tenth of reference_flux
    assert result.model.total_flux < 0.1 * start.reference_flux
    assert sum("shrunk" in str(w.message) for w in caught) == 1


def test_the_shrink_test_needs_a_lone_penalized_image_below_a_tenth_of_its_flux():
    pixels = np.full((4, 4), 0.1)
    tsv = [TSV(1.0, beam_mas=1.0)]
    low = LinearImage(0.01 * pixels, 1.0, reference_flux=1.6)
    assert _shrunk_image(low, tsv)
    assert not _shrunk_image(LinearImage(pixels, 1.0, reference_flux=1.6), tsv)
    assert not _shrunk_image(low, [MaxEntropy(1.0)])
    unit = LinearImage(
        0.01 * pixels, 1.0, reference_flux=1.6, regularize_unit_sum=True
    )
    assert not _shrunk_image(unit, tsv)
    assert not _shrunk_image(System(star=PointSource(), env=low), tsv)
    assert not _shrunk_image(low, tsv, likelihoods=[object()])  # radio terms
    assert _shrunk_image(low, [Laplacian(1.0)])
    assert _shrunk_image(low, [LogSum(1.0)])
    assert _shrunk_image(System(env=low), tsv)  # a scene of images only


@pytest.mark.parametrize("method", ["lm", "lbfgs"])
def test_a_float32_fit_from_a_far_start_reaches_the_float64_answer(method):
    data = OIData(ami_grid_record(pitch_m=0.5))
    data = data.with_model(
        BinaryModelCartesian(150.0, -80.0, 0.0042), key=jax.random.PRNGKey(0)
    )
    priors = {"flux": dist.Uniform(0.0, 0.5)}
    start = BinaryModelCartesian(150.0, -80.0, 0.3)
    one, two = (
        fit(start, priors, data, method=method, dtype=dtype)
        for dtype in ("float32", "float64")
    )
    assert one.info["converged"]
    # limit: science: the error on this flux is 1.4e-4, ten times the limit
    assert abs(float(one.values["flux"] - two.values["flux"])) < 1.4e-5


def test_a_float32_restart_that_runs_out_of_steps_is_not_the_last(monkeypatch):
    # The first restart gains nothing but used all its steps, so one more
    # is tried; it gains, and two idle ones then end the fit.
    from virgil import fitting

    monkeypatch.setattr(
        fitting, "_forward_summary", lambda problem, z: (10.0 - z,)
    )
    rounds = iter([0.0, 1.0, 1.0, 1.0])

    def solve(z, room):
        return next(rounds), room, False, "limit", 0.0

    z, steps, converged, stop, _ = fitting._refit(
        None, solve, (0.0, 2, True, None, 0.0), 1000
    )
    assert (z, converged, stop) == (1.0, True, None)
    assert steps == 2 + 2 + 2 + 4 + 4


def test_a_function_model_returning_a_list_keeps_the_pixel_bound():
    def model(**p):
        return [LinearImage(p["pixels"], 0.8, reference_flux=1.0)] * 2

    pixels = onp.full((4, 4), 1 / 16)
    priors = {"pixels": dist.Uniform(-pixels, 16 * pixels).to_event(2)}
    problem = _Objective(model, priors, [DATA, DATA], (), boxed=True)
    lower, _ = _box(problem, problem.init({"pixels": pixels}))
    assert onp.all(onp.asarray(lower) == 0.0)
