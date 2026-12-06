"""Machinery shared by the grid searches and the contrast limits (private).

Both [`virgil.grid_fit`][virgil.grid_fit] and
[`virgil.limits`][virgil.limits] import from here, so neither
depends on the other's internals.
"""

import warnings

import jax
import jax.numpy as np
import numpy as onp

from ._utils import concrete, is_flux_param, resolve_flux_param
from ._deprecate import CheckWarning, external_stacklevel


# Grid points are evaluated in batches of about batch_visibilities() model
# visibilities (at least MIN_BATCH_SIZE points), bounding memory; larger
# batches are faster on small data, especially on GPUs. The public
# functions take ``batch_size=`` to override it. Warm grid times stop
# improving at ~1e6 visibilities per batch on a CPU and ~1e7 on an A100.
# The accelerator value was calibrated on an A100: only "gpu" gets it, and
# any other platform (CPU, Apple Metal, unrecognized) gets the CPU value.
CPU_BATCH_VISIBILITIES = 2**20
ACCELERATOR_BATCH_VISIBILITIES = 2**23
MIN_BATCH_SIZE = 256


def batch_visibilities():
    """Model visibilities per batch: the accelerator value on ``"gpu"``, else the CPU value."""
    if jax.default_backend() == "gpu":
        return ACCELERATOR_BATCH_VISIBILITIES
    return CPU_BATCH_VISIBILITIES


def batch_size_or_default(batch_size, data):
    """Validate a ``batch_size`` argument, or choose one for ``data``.

    The default holds about ``batch_visibilities()`` model visibilities per
    batch, and at least ``MIN_BATCH_SIZE`` grid points.
    """
    if batch_size is None:
        n_vis = max(onp.size(data.u), onp.size(data.wavel), 1)
        return max(MIN_BATCH_SIZE, batch_visibilities() // n_vis)
    batch_size = int(batch_size)
    if batch_size < 1:
        raise ValueError(f"batch_size must be positive; got {batch_size}.")
    return batch_size


def map_points(fn, *xs, batch_size):
    """Apply ``fn`` to every row of ``xs``, ``batch_size`` rows at a time."""
    return jax.lax.map(lambda args: fn(*args), xs, batch_size=batch_size)


def check_flux_axes(grid, flux_param=None):
    """Reject grid axes that would give a flux parameter negative values.

    Axes whose name ends in ``flux`` are checked, as is the explicitly
    selected ``flux_param`` whatever its name.
    """
    for key, values in grid.items():
        if not (is_flux_param(key) or key == flux_param):
            continue
        values = concrete(values)
        if values is not None and onp.any(values < 0.0):
            raise ValueError(
                f"The grid axis {key!r} contains negative values, but fluxes "
                "must be non-negative."
            )


def resolve_grid_keys(grid, flux_param=None):
    """Return ``(params, coord_keys, flux_key)`` for a grid-fitting call."""
    params = tuple(grid.keys())
    check_flux_axes(grid, flux_param)
    flux_key = resolve_flux_param(params, flux_param)
    coord_keys = tuple(key for key in params if key != flux_key)
    if not coord_keys:
        raise ValueError(
            "grid needs at least one coordinate parameter besides "
            f"the flux {flux_key!r}."
        )
    return params, coord_keys, flux_key


def ordered_values(flux, coord_vals, params, coord_keys, flux_key):
    """Build parameter values in ``params`` order without traced dict objects."""
    flux_value = np.asarray(flux).reshape(-1)[0]
    coord_vals = np.asarray(coord_vals)
    return [
        flux_value
        if param == flux_key
        else coord_vals[coord_keys.index(param)]
        for param in params
    ]


def first_crossing(
    reached, log_start, log_low, log_high, max_steps, bisections, step=1.0
):
    """Bracket a crossing in log flux by fixed steps, then bisect it.

    ``reached(log_flux)`` says whether the target is reached at
    ``10**log_flux``. From ``log_start`` (inside ``[log_low, log_high]``,
    possibly infinite) the flux steps up by ``step`` decades while the
    target is not reached, or down while it is, for at most ``max_steps``,
    then the last step is bisected ``bisections`` times. A target reached
    only on an interval narrower than ``step`` can be missed.

    Returns ``(log_limit, crossed)``. Without a crossing ``log_limit`` is
    where the search stopped and ``crossed`` is False.
    """
    above = reached(log_start)
    direction = np.where(above, -step, step)
    edge = np.where(above, log_low, log_high)

    def keep_going(state):
        _, log_flux, same_side, n = state
        return same_side & (log_flux != edge) & (n < max_steps)

    def advance(state):
        _, log_flux, _, n = state
        new = np.clip(log_flux + direction, log_low, log_high)
        return log_flux, new, reached(new) == above, n + 1

    near, stop, same_side, _ = jax.lax.while_loop(
        keep_going, advance, (log_start, log_start, np.asarray(True), 0)
    )

    # `near` is on the starting side of the target and `far` on the other.
    def bisect(_, edges):
        near, far = edges
        mid = 0.5 * (near + far)
        same = reached(mid) == above
        return np.where(same, mid, near), np.where(same, far, mid)

    near, far = jax.lax.fori_loop(0, bisections, bisect, (near, stop))
    crossed = ~same_side
    return np.where(crossed, 0.5 * (near + far), stop), crossed


def coordinate_points(grid, coord_keys):
    """Flattened ``(n_points, n_coords)`` coordinate grid and its shape.

    The grid uses ``indexing="ij"``: axis ``k`` follows ``coord_keys[k]``,
    so for ``(dra, ddec)`` axis 0 is ``dra``.
    """
    coord_grids = np.meshgrid(
        *[np.asarray(grid[key]) for key in coord_keys],
        indexing="ij",
    )
    points = np.stack([g.reshape(-1) for g in coord_grids], axis=1)
    return points, coord_grids[0].shape


def warn_unconverged(success, caller):
    """Warn if an optimizer failed to converge at some grid positions."""
    failed = int(onp.sum(~onp.asarray(success, dtype=bool)))
    if failed:
        warnings.warn(
            CheckWarning(
                f"{caller}(): the optimizer did not converge at {failed} of "
                f"{onp.size(success)} grid positions "
                f"({failed / onp.size(success):.1%}); values there may be "
                "inaccurate.",
                check="convergence",
                failed=failed,
                total=int(onp.size(success)),
            ),
            # user -> public function -> here
            stacklevel=external_stacklevel(),
        )
