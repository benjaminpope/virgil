"""Component hooks `fit` reads in place of class checks (no user-visible change)."""

import jax
import numpy as onp
import numpyro.distributions as dist
import pytest

from tests.test_kkt_report import _problem
from tests.test_radial_gp import SMALL
from virgil import fitting
from virgil.fields import GaussianField, MultipoleField
from virgil.fitting import _box, _Objective, fit
from virgil.models import (
    GaussianRing,
    LinearImage,
    MultipoleDisk,
    MultipoleKernel,
    PointSource,
    RadialGP,
    RadialGPFunction,
    RadialSum,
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


def test_a_gp_inside_a_radial_sum_warns_when_its_hyperparameters_are_fitted():
    sum_ = RadialSum(
        inner=GaussianRing(2.0, 0.4),
        outer=RadialGP(0.5, 9.0, sigma=1.0, ell=2.0),
    )
    start = MultipoleDisk(sum_, n_r=12)
    priors = {
        "profile.outer.sigma": dist.Uniform(0.3, 3.0),
        "profile.outer.ell": dist.Uniform(1.0, 6.0),
    }
    with pytest.warns(UserWarning, match="biased at the MAP") as caught:
        _Objective(start, priors, SMALL)
    assert len([w for w in caught if "MAP" in str(w.message)]) == 2


def test_a_foreign_hyperparameters_or_box_bounds_attribute_is_ignored():
    class Odd:
        hyperparameters = 3.0
        box_bounds = None

    assert fitting._hyperparameters(Odd()) == ()
    assert fitting._box_bounds(Odd(), "pixels") is None
