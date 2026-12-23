"""LinearImage(regularize_unit_sum=True): penalties on the unit-sum image."""

import jax
import jax.numpy as np
import numpy as onp
import pytest

from virgil.fitting import fit
from virgil.imaging import TSV, TV, image_priors
from virgil.models import Image, LinearImage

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
        assert reg.value(
            _image(total, regularize_unit_sum=True)
        ) == pytest.approx(float(softmax), rel=tol(1e-9, 1e-4))
    # The default is unchanged: the penalty follows the total flux.
    default = _image(2.0, reference_flux=1.0)
    assert onp.array_equal(default.regularized_pixels, default.fluxes)


@pytest.mark.parametrize("total", [0.0, -1.0])
def test_no_nan_at_a_total_that_is_not_positive(total):
    image = _image(1.0, regularize_unit_sum=True)
    value, grad = jax.value_and_grad(
        lambda x: REGS[1].value(image.set("pixels", x))
    )(total * BLOB / BLOB.sum())
    assert onp.isfinite(value) and onp.all(onp.isfinite(grad))


@pytest.mark.parametrize(
    "reg", [TSV(1.0, beam_mas=BEAM), TV(10.0, beam_mas=BEAM)]
)
def test_fits_certify_from_a_v2_first_start_whatever_the_total_flux(reg):
    data = vlti_night(60000.0, frames=4)
    data = data.with_model(
        _image(1.0), key=jax.random.PRNGKey(101), noise_scale=1.0
    )
    losses = []
    for total in (0.01, 100.0):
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
        assert result.info["certificate"]["certified"], result.info[
            "certificate"
        ]
        losses.append(float(result.info["loss"]))
    assert losses[0] == pytest.approx(losses[1], abs=0.1)
