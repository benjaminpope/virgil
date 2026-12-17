"""Component hooks `fit` reads in place of class checks (no user-visible change)."""

import jax
import numpy as onp
import numpyro.distributions as dist
import pytest

from tests.test_kkt_report import DATA, _problem
from virgil import fitting
from virgil.fields import GaussianField, MultipoleField
from virgil.fitting import _box, _Objective, fit
from virgil.models import (
    LinearImage,
    MultipoleKernel,
    PointSource,
    RadialGP,
    RadialGPFunction,
)

# The names `fit` warned about before the hooks, as one list for every class.
_OLD = {
    "sigma",
    "length_mas",
    "ell",
    "ell_r",
    "ell_theta",
    "length_r",
    "length_theta",
}


@pytest.fixture(autouse=True)
def _x64():
    with jax.enable_x64(True):
        yield


def test_fitting_imports_no_image_field_or_kernel_class():
    for name in (
        "Image",
        "LinearImage",
        "GaussianField",
        "MultipoleField",
        "MultipoleKernel",
        "RadialGP",
        "RadialGPFunction",
    ):
        assert not hasattr(fitting, name)


@pytest.mark.parametrize(
    "cls, names",
    [
        (GaussianField, {"sigma", "length_mas"}),
        (MultipoleField, {"sigma", "length_r", "length_theta"}),
        (MultipoleKernel, {"sigma", "ell_r", "ell_theta"}),
        (RadialGP, {"sigma", "ell"}),
        (RadialGPFunction, {"sigma", "ell"}),
    ],
)
def test_hyperparameters_are_the_old_names_the_class_has(cls, names):
    assert set(cls.hyperparameters) == names
    assert names == _OLD & set(cls.__dataclass_fields__)


def test_box_bounds_is_the_linear_pixel_bounds_only():
    image = LinearImage(onp.full((3, 3), 0.1), 1.0)
    lo, hi = image.box_bounds("pixels")
    assert (lo == 0).all() and onp.isinf(hi).all()
    assert image.box_bounds("other") is None
    assert fitting._box_bounds(PointSource(), "pixels") is None
    sqrt = LinearImage(onp.full((3, 3), 0.1), 1.0, parametrization="sqrt")
    assert fitting._box_bounds(sqrt, "pixels") is None


def test_unbounded_linear_pixels_need_lbfgsb():
    start, priors, data = _problem(6, 0.5)
    assert isinstance(priors["env.pixels"], dist.ImproperUniform)
    with pytest.raises(TypeError, match="must stay non-negative"):
        fit(start, priors, data, max_steps=2)


def test_the_lbfgsb_box_bounds_linear_pixels_at_zero():
    start, priors, data = _problem(6, 0.5)
    problem = _Objective(start, priors, data, boxed=True)
    lower, upper = _box(problem, problem.init({}))
    assert (lower == 0).all() and onp.isinf(upper).all()
