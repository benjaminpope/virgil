"""Component hooks `fit` reads in place of class checks (no user-visible change)."""

import numpy as onp

from virgil import fitting
from virgil.fields import GaussianField, MultipoleField
from virgil.models import (
    LinearImage,
    MultipoleKernel,
    PointSource,
    RadialGP,
    RadialGPFunction,
)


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


def test_hyperparameters_name_existing_fields():
    for cls in (
        GaussianField,
        MultipoleField,
        MultipoleKernel,
        RadialGP,
        RadialGPFunction,
    ):
        assert "sigma" in cls.hyperparameters
        assert set(cls.hyperparameters) <= set(cls.__dataclass_fields__)


def test_box_bounds_is_the_linear_pixel_bounds_only():
    image = LinearImage(onp.full((3, 3), 0.1), 1.0)
    lo, hi = image.box_bounds("pixels")
    assert (lo == 0).all() and onp.isinf(hi).all()
    assert image.box_bounds("other") is None
    assert fitting._box_bounds(PointSource(), "pixels") is None
    sqrt = LinearImage(onp.full((3, 3), 0.1), 1.0, parametrization="sqrt")
    assert fitting._box_bounds(sqrt, "pixels") is None
