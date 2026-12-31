"""Small private helpers for warnings and argument checks.

virgil 0.4 put the model before the data in every public function that takes
both; 0.5 removed the old spellings. ``require_model``
stops a call in the old order where it would otherwise run.
"""

import sys

#: Top-level packages whose frames a deprecation warning looks through.
_INTERNAL = (
    "virgil",
    "equinox",
    "functools",
    "jax",
    "jaxlib",
    "jaxtyping",
    "lineax",
    "numpyro",
    "optax",
    "optimistix",
)


def external_stacklevel():
    """The ``stacklevel`` of the first caller outside virgil and its wrappers.

    Meant for ``warnings.warn(..., stacklevel=external_stacklevel())`` in
    the function that warns, so the warning is attributed to user code
    even when equinox's method wrappers, ``functools``, jaxtyping, or the
    tracing of JAX, numpyro, optimistix, lineax or optax add frames
    between the two. Falls back to the outermost frame.
    """
    frame = sys._getframe(1)
    level = 1
    while frame is not None:
        top = frame.f_globals.get("__name__", "").partition(".")[0]
        if top not in _INTERNAL:
            return level
        frame = frame.f_back
        level += 1
    return level - 1


def _is_data(x):
    """Whether ``x`` is an ``OIData``, an ``Epochs`` or a non-empty sequence
    of ``OIData``."""
    from .epochs import Epochs  # lazy: keeps this module import-free
    from .oidata import OIData

    if isinstance(x, (OIData, Epochs)):
        return True
    return (
        isinstance(x, (list, tuple))
        and len(x) > 0
        and all(isinstance(d, OIData) for d in x)
    )


def require_model(model, call):
    """Raise ``TypeError`` if the argument in the model's place is data.

    For functions that once took the data first, so that such a call stops
    here rather than running with the two swapped.
    """
    if _is_data(model):
        raise TypeError(
            "Got data where the model goes: the model comes before the "
            f"data; call {call}."
        )


class CheckWarning(RuntimeWarning):
    """A warning that names the pipeline check it belongs to.

    The pipelines read ``check`` and ``counts`` instead of parsing the
    message, so rewording the message cannot change a verdict.

    Parameters
    ----------
    message : str
        The text shown to the user.
    check : str
        The check id: ``"convergence"``, ``"flux_axis_resolution"`` or
        ``"limits_clipped"``.
    **counts : float
        The numbers the check reports, such as ``failed`` and ``total``.
    """

    def __init__(self, message, *, check, **counts):
        super().__init__(message)
        self.check = check
        self.counts = counts
