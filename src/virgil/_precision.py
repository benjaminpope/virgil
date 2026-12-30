"""Local numerical precision for fitting and sampling entry points.

virgil never enables float64 globally: entry points such as ``fit`` run
inside :func:`run_in` (a local ``jax.enable_x64``) after :func:`cast_tree`.
On a device without float64 (an Apple GPU), float64 work goes to the CPU.
"""

import contextlib
import functools
from collections.abc import Iterator

import jax
import jax.numpy as np
import numpy as onp

_DTYPES = {
    "float32": (np.float32, np.complex64),
    "float64": (np.float64, np.complex128),
}

# platforms with no float64 arithmetic (jax-graft's Apple GPU)
_NO_FLOAT64 = frozenset({"mtl"})


def _lacks_float64(device):
    return device.platform in _NO_FLOAT64


def _active_device():
    """The device that uncommitted arrays are computed on."""
    device = jax.config.jax_default_device
    if device is None:
        return jax.devices()[0]
    if isinstance(device, str):
        return jax.devices(device)[0]
    return device


def _cpu_device():
    """The first CPU device, or None if JAX_PLATFORMS leaves the CPU out."""
    try:
        return jax.local_devices(backend="cpu")[0]
    except RuntimeError:
        return None


def _cpu():
    device = _cpu_device()
    if device is None:
        raise RuntimeError(
            "float64 needs a CPU device, as the active device cannot do it: "
            "include cpu in JAX_PLATFORMS, e.g. JAX_PLATFORMS=cpu,mtl."
        )
    return device


def _check(dtype):
    if dtype not in _DTYPES:
        raise ValueError(
            f"dtype must be 'float32' or 'float64', not {dtype!r}."
        )


@contextlib.contextmanager
def off_limited_device():
    """Make the CPU the default device if the active one cannot do float64.

    For code that only reads float64 input, at the ambient precision;
    :func:`run_in` includes it. With no CPU device this does nothing, as
    float32 work can then stay where it is.
    """
    cpu = _cpu_device() if _lacks_float64(_active_device()) else None
    if cpu is not None:
        with jax.default_device(cpu):
            yield
    else:
        yield


@contextlib.contextmanager
def run_in(dtype):
    """Run the enclosed code with JAX's 64-bit mode on or off.

    ``dtype`` is ``"float64"`` or ``"float32"``; the setting is restored on
    exit. ``"float64"`` also makes the CPU the default device if the active
    one cannot do float64.
    """
    _check(dtype)
    double = dtype == "float64"
    if double and _lacks_float64(_active_device()):
        _cpu()  # raises if there is nowhere to put float64
    device = off_limited_device() if double else contextlib.nullcontext()
    with jax.enable_x64(double), device:
        yield


def uncommit_limited(tree):
    """Uncommit the arrays committed to a device without float64.

    A committed array of any dtype pulls computation to its device, whatever
    the default. Dtypes are kept; the copies follow the default device.
    """

    def move(leaf):
        if not (
            isinstance(leaf, jax.Array)
            and not isinstance(leaf, jax.core.Tracer)
            and leaf.committed
            and any(map(_lacks_float64, leaf.devices()))
        ):
            return leaf
        if jax.dtypes.issubdtype(leaf.dtype, jax.dtypes.prng_key):
            data = onp.asarray(jax.random.key_data(leaf))
            return jax.random.wrap_key_data(
                np.asarray(data), impl=jax.random.key_impl(leaf)
            )
        return np.asarray(onp.asarray(leaf))

    return jax.tree_util.tree_map(move, tree)


def commit_float64(tree):
    """Keep float64 results on the CPU if the active device cannot hold them.

    Uncommitted, they would follow that device in the caller's next operation.
    """
    if not _lacks_float64(_active_device()):
        return tree
    with jax.enable_x64(True):
        return cast_tree(tree, "float64")


def cast_tree(tree, dtype):
    """Cast every float and complex array in a pytree to ``dtype`` (complex to the matching type); leave the rest.

    If the active device or an array's own cannot do float64, concrete arrays
    are converted on the host and moved to where the enclosed code runs.
    """
    _check(dtype)
    real, cplx = _DTYPES[dtype]
    active = _active_device()
    limited = _lacks_float64(active)
    # float64 cannot live on a limited device, even outside run_in
    target = _cpu() if limited and dtype == "float64" else active

    def cast(leaf):
        if not isinstance(leaf, (jax.Array, onp.ndarray)):
            return leaf
        if np.issubdtype(leaf.dtype, np.complexfloating):
            kind = cplx
        elif np.issubdtype(leaf.dtype, np.floating):
            kind = real
        else:
            kind = None
        concrete_jax = isinstance(leaf, jax.Array) and not isinstance(
            leaf, jax.core.Tracer
        )
        move = not isinstance(leaf, jax.core.Tracer) and (
            limited
            or (concrete_jax and any(map(_lacks_float64, leaf.devices())))
        )
        if not move:
            return leaf if kind is None else np.asarray(leaf, dtype=kind)
        if kind is None:
            # a committed integer, boolean or key array would pull jitted
            # code to its own device; uncommitted ones follow the floats
            if concrete_jax and leaf.committed and leaf.devices() != {target}:
                return jax.device_put(leaf, target)
            return leaf
        # not np.asarray(leaf, kind): that converts on the device
        host = onp.asarray(leaf).astype(jax.dtypes.canonicalize_dtype(kind))
        if target == active:
            return np.asarray(host)  # uncommitted, as on the usual path
        return jax.device_put(host, target)

    return jax.tree_util.tree_map(cast, tree)


def in_float64(fn):
    """Run ``fn`` in float64 with every argument cast by :func:`cast_tree`.

    Non-array arguments and iterators pass through unchanged (``fn`` casts
    what it reads from an iterator).
    """

    def cast(arg):
        return arg if isinstance(arg, Iterator) else cast_tree(arg, "float64")

    @functools.wraps(fn)
    def wrapped(*args, **kwargs):
        with run_in("float64"):
            args = [cast(a) for a in args]
            kwargs = {k: cast(v) for k, v in kwargs.items()}
            return fn(*args, **kwargs)

    return wrapped
