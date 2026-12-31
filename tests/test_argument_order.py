"""Argument order: the model comes before the data.

A call in the 0.3 order raises a ``TypeError``.
"""

from functools import partial

import jax
import jax.numpy as np
import matplotlib

matplotlib.use("Agg")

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
from virgil.imaging import starting_image  # noqa: E402
from virgil.likelihood import loglike  # noqa: E402
from virgil.limits import absil_limits, injection_limits  # noqa: E402
from virgil.models import BinaryModelCartesian  # noqa: E402
from virgil.orbit_search import score_orbits  # noqa: E402
from virgil.pipeline import OrbitPipeline  # noqa: E402

MODEL = BinaryModelCartesian
DATA = nrm_oidata().with_model(
    BinaryModelCartesian(60.0, -40.0, 5e-3), key=jax.random.PRNGKey(0)
)


PARAMS = ["dra", "ddec", "flux"]
VALUES = np.array([60.0, -40.0, 5e-3])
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
    (loglike, (VALUES, PARAMS, DATA, MODEL), CHECKED),
    (starting_image, (DATA, False), NATIVE),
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
