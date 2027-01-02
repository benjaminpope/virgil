"""LinearImage(regularize_unit_sum=True): penalties on the unit-sum image."""

import jax
import jax.numpy as np
import numpy as onp
import pytest
from scipy.optimize import minimize

from virgil.coverage import ami_grid_record
from virgil.fitting import FitResult, _Objective, fit
from virgil.imaging import (
    TSV,
    TV,
    Z_TOL,
    MaxEntropy,
    image_priors,
    kkt_report,
)
from virgil.likelihood import whitened_residuals
from virgil.models import GaussianDisk, Image, LinearImage, System
from virgil.oidata import OIData

from tests._shared import tol, vlti_night

N, SCALE, BEAM = 16, 0.5, 3.0
yy, xx = onp.mgrid[:N, :N] - (N - 1) / 2
BLOB = np.asarray(
    onp.exp(-((xx - 2) ** 2 + yy**2) / 6)
    + 0.4 * onp.exp(-((xx + 3) ** 2 + (yy - 2) ** 2) / 3)
)
REGS = [TSV(1.0, beam_mas=BEAM), TV(1.0, beam_mas=BEAM)]


def _image(total, **kwargs):
    return LinearImage(total * BLOB / BLOB.sum(), SCALE, **kwargs)


@pytest.mark.parametrize("reg", REGS)
def test_penalty_is_the_softmax_one_at_any_total_flux(reg):
    softmax = reg.value(Image.from_brightness(BLOB, SCALE, floor=1e-12))
    for total in (0.01, 100.0):
        image = _image(total, reference_flux=1.0, regularize_unit_sum=True)
        assert reg.value(image) == pytest.approx(
            float(softmax), rel=tol(1e-9, 1e-4)
        )
    # The default is unchanged: the penalty follows the total flux.
    default = _image(2.0, reference_flux=1.0)
    assert onp.array_equal(default.regularized_pixels, default.fluxes)


@pytest.mark.parametrize("total", [0.0, -1.0])
def test_no_nan_at_a_total_that_is_not_positive(total):
    image = _image(1.0, reference_flux=0.5, regularize_unit_sum=True)
    pixels = total * BLOB / BLOB.sum()
    # Left as they are, not divided by the total or by reference_flux.
    assert onp.array_equal(
        image.set("pixels", pixels).regularized_pixels, pixels
    )
    value, grad = jax.value_and_grad(
        lambda x: REGS[1].value(image.set("pixels", x))
    )(pixels)
    assert onp.isfinite(value) and onp.all(onp.isfinite(grad))


def _data():
    return vlti_night(60000.0, frames=4).with_model(
        _image(1.0), key=jax.random.PRNGKey(101), noise_scale=1.0
    )


def _v2_first_fit(data, total, reg):
    start = LinearImage(
        np.full((N, N), total / N**2), SCALE, regularize_unit_sum=True
    )
    priors = image_priors(start)
    first = fit(
        start,
        priors,
        data.select(observables="vis"),
        [reg],
        method="lbfgsb",
        certify=False,
    )
    result = fit(first.model, priors, data, [reg], method="lbfgsb")
    assert result.info["certificate"]["certified"], result.info["certificate"]
    return result


def _fall(data, reg, result):
    """The loss at ``result``, and how far SciPy's L-BFGS-B, run apart from
    ``fit``, still lowers it."""

    def loss(x):
        image = LinearImage(
            x.reshape(N, N),
            SCALE,
            reference_flux=1.0,
            regularize_unit_sum=True,
        )
        residuals = whitened_residuals(image, data)
        return 0.5 * np.sum(residuals**2) + reg.value(image)

    with jax.enable_x64(True):
        step = jax.jit(jax.value_and_grad(loss))

        def objective(x):
            value, grad = step(np.asarray(x))
            return float(value), onp.asarray(grad, float)

        x = onp.array(result.model.fluxes, float).ravel()
        x /= x.sum()
        low = minimize(
            objective,
            x,
            jac=True,
            method="L-BFGS-B",
            bounds=[(0.0, None)] * x.size,
            options={"ftol": 0.0, "gtol": 1e-12, "maxiter": 2000},
        )
        value = objective(x)[0]
    return value, value - float(low.fun)


@pytest.mark.parametrize(
    "reg", [TSV(1.0, beam_mas=BEAM), TV(10.0, beam_mas=BEAM)]
)
def test_each_start_certifies_keeps_its_total_and_is_at_its_floor(reg):
    # There are several minima here, so the starts need not agree.
    data = _data()
    for total in (0.01, 100.0):
        result = _v2_first_fit(data, total, reg)
        # limit: numerical: the held total is rescaled in floating point.
        assert float(result.model.total_flux) == pytest.approx(total, rel=0.01)
        softmax = Image.from_brightness(
            result.model.brightness, SCALE, floor=1e-12
        )
        assert reg.value(result.model) == pytest.approx(
            float(reg.value(softmax)), rel=tol(1e-6, 1e-3)
        )
        value, fall = _fall(data, reg, result)
        # limit: numerical: the continuation lowers the objective fit reports.
        assert value == pytest.approx(float(result.info["loss"]), abs=0.01)
        # limit: science: 0.01 nat changes no inference from the image.
        assert fall < 0.01


def test_the_start_total_does_not_change_the_fit():
    # A penalty heavy enough for one minimum: eight starts of different shapes
    # and totals reached the same loss at this weight, and not at 1000.
    reg = TSV(1e4, beam_mas=BEAM)
    data = _data()
    losses = [
        float(_v2_first_fit(data, total, reg).info["loss"])
        for total in (0.01, 100.0)
    ]
    assert losses[0] == pytest.approx(losses[1], abs=0.1)


def test_the_total_stays_at_its_start_and_the_fit_does_not_stop_early():
    # Where the gradient shrinks as the total grows, a fit could pass the
    # solver's tolerance, and the certificate, a nat above its valley's floor.
    reg = TV(1.0, beam_mas=BEAM)
    data = vlti_night(60000.0, frames=4)
    data = data.with_model(
        _image(1.0), key=jax.random.PRNGKey(101), noise_scale=1.0
    )
    start = LinearImage(
        np.full((N, N), 0.01 / N**2), SCALE, regularize_unit_sum=True
    )
    priors = image_priors(start)
    kwargs = dict(method="lbfgsb")
    first = fit(
        start,
        priors,
        data.select(observables="vis"),
        [reg],
        certify=False,
        **kwargs,
    )
    result = fit(first.model, priors, data, [reg], **kwargs)
    again = fit(result.model, priors, data, [reg], gtol=1e-10, **kwargs)
    assert float(result.model.total_flux) == pytest.approx(0.01, rel=0.01)
    assert float(result.info["loss"] - again.info["loss"]) < 0.01


def test_a_stalled_round_that_kept_its_total_still_needs_to_gain(monkeypatch):
    """A creeping solver that never moves the total: the restart floor stops
    it, rather than restarting it to the step limit."""
    import scipy.optimize

    def creeping(fun, x0, **_):
        _, grad = fun(x0)
        step = grad - grad.mean()  # keeps the total
        return scipy.optimize.OptimizeResult(
            x=x0 - 1e-10 * step / abs(step).max(),
            nit=1,
            nfev=1,
            message="creeping",
        )

    monkeypatch.setattr(scipy.optimize, "minimize", creeping)
    data = _data()
    start = LinearImage(
        np.full((N, N), 1.0 / N**2), SCALE, regularize_unit_sum=True
    )
    with pytest.warns(RuntimeWarning, match="did not converge"):
        info = fit(
            start,
            image_priors(start),
            data,
            [TSV(1.0, beam_mas=BEAM)],
            method="lbfgsb",
            certify=False,
            max_steps=20,
        ).info
    assert info["stop"] == "stalled" and not info.get("restarts"), info


def test_a_round_cut_short_by_a_held_total_restarts_whatever_it_gains(
    monkeypatch,
):
    """Rescaling the total back ends a round early, above the gradient
    tolerance: the restart floor is for stalls, not for these."""
    import virgil.fitting as fitting

    monkeypatch.setattr(fitting, "_RESTART_GAIN", 1e9)
    with jax.enable_x64(False):
        data = vlti_night(60000.0, frames=4).with_model(
            _image(1.0), key=jax.random.PRNGKey(1), noise_scale=1.0
        )
        start = LinearImage(
            np.full((4, 4), 1e-3 / 16), 4 * SCALE, regularize_unit_sum=True
        )
        info = fit(
            start,
            image_priors(start),
            data,
            [TSV(100.0, beam_mas=BEAM)],
            method="lbfgsb",
            certify=False,
        ).info
    assert info["restarts"] and info["converged"], info


@pytest.mark.parametrize("reg", [*REGS, MaxEntropy(1.0)])
def test_unconverged_tv_and_tsv_softmax_fits_name_the_setting(reg):
    data = vlti_night(60000.0, frames=4)
    start = Image(np.zeros((N, N)), SCALE)
    with pytest.warns(RuntimeWarning, match="did not converge") as warned:
        fit(
            start,
            image_priors(start),
            data,
            [reg],
            method="lbfgsb",
            max_steps=1,
            certify=False,
        )
    said = " ".join(str(w.message) for w in warned)
    assert ("regularize_unit_sum=True" in said) == isinstance(reg, (TV, TSV))


def test_a_point_off_in_total_flux_beside_a_disc_is_not_certified():
    # a fixed resolved disc makes the total measurable, so the guard must look
    # along it: z alone passes a point a few nats up that valley
    n, scale, flux = 8, 30.0, 0.3
    yy, xx = onp.mgrid[:n, :n] - (n - 1) / 2

    def blob(width):
        b = onp.exp(-(xx**2 + yy**2) / 2 / width**2)
        return flux * np.asarray(b / b.sum())

    record = ami_grid_record(pitch_m=1.0)
    record["disco_sigma"] = onp.asarray(record["disco_sigma"]) / 5.0
    with jax.enable_x64(True):
        scene = System(
            star=GaussianDisk(sigma=2.0 * scale),
            env=LinearImage(
                blob(2.3),
                scale,
                reference_flux=flux,
                regularize_unit_sum=True,
            ),
        )
        data = OIData(record).with_model(
            scene, key=jax.random.PRNGKey(101), noise_scale=1.0
        )
        priors = {"env.pixels": image_priors(scene)["env.pixels"]}
        regs = [TSV(100.0, path="env", beam_mas=2 * scale)]
        best = fit(scene, priors, data, regs, method="lbfgsb", dtype="float64")
        assert best.info["certificate"]["certified"]

        objective = _Objective(scene, priors, data, regs, None, (), boxed=True)
        z = objective.init({"env.pixels": best.values["env.pixels"]})
        (key,) = z
        x0 = onp.asarray(z[key]).ravel()

        def loss(x):
            return objective.loss({key: x.reshape(n, n)})

        hessian = onp.asarray(jax.hessian(loss)(np.asarray(x0)))
        lit = onp.flatnonzero(x0 > 1e-9 * x0.max())
        step = onp.zeros(x0.size)
        step[lit] = onp.linalg.solve(
            hessian[onp.ix_(lit, lit)], onp.ones(lit.size)
        )  # the loss's softest way of changing the total
        step *= 1.5 / onp.sqrt(0.5 * step @ hessian @ step)
        x = onp.maximum(x0 + step, 0.0)
        pixels = np.asarray(x.reshape(n, n))
        up = FitResult(
            scene.set("env.pixels", pixels), {"env.pixels": pixels}, {}
        )
        report = kkt_report(up, priors, data, regs)
        rise = float(loss(np.asarray(x)) - loss(np.asarray(x0)))

    assert x.sum() > 1.05 * x0.sum() and rise > 1.0
    assert report["z_max"] <= Z_TOL and report["guard"] == "fired"
    assert not report["certified"] and not report["guard_convex"]


def test_a_unit_sum_fit_that_runs_out_of_precision_stops_as_stalled():
    """An unreachable ``gtol``: the line search runs out, and the fit says so
    after few restarts instead of restarting to the step limit."""
    with jax.enable_x64(True):  # float32 can reach a zero gradient here
        start = LinearImage(
            np.full((4, 4), 1.0 / 16), 4 * SCALE, regularize_unit_sum=True
        )
        with pytest.warns(RuntimeWarning, match="did not converge"):
            info = fit(
                start,
                image_priors(start),
                _data(),
                [TSV(100.0, beam_mas=BEAM)],
                method="lbfgsb",
                certify=False,
                gtol=0.0,
            ).info
    assert info["stop"] == "stalled" and info["nit"] < 500, info
