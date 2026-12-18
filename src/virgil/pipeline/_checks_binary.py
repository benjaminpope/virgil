"""Binary-pipeline checks: detection, grid edge, residual normality, field of view."""

from __future__ import annotations

import math

from ._checks import (
    Check,
    _finite,
    format_sigma,
)


def detection(local_sigma, global_sigma, *, threshold=3.0, bound=False):
    """Significance of the best companion against a threshold.

    ``global_sigma`` is the significance of the grid maximum against
    simulated companion-free searches, which includes the look-elsewhere
    effect; ``local_sigma`` is that of a single position. A clear detection
    passes; one significant only locally warns; no detection warns too,
    since the fit and posterior stages then describe the highest noise peak.
    With ``bound`` the global value is a lower bound (no simulated null
    reached the peak) and is printed as ``≥``.
    """
    shown = ("≥" if bound else "") + format_sigma(global_sigma)
    value = [local_sigma, global_sigma]
    if _finite(global_sigma) and global_sigma >= threshold:
        return Check(
            "detection",
            "pass",
            value,
            threshold,
            f"Companion detected at {shown} against "
            f"simulated companion-free searches "
            f"({format_sigma(local_sigma)} local).",
        )
    if _finite(local_sigma) and local_sigma >= threshold:
        return Check(
            "detection",
            "warn",
            value,
            threshold,
            f"Marginal: {format_sigma(local_sigma)} local but "
            f"{shown} against simulated "
            "companion-free searches: noise alone often peaks this high "
            "somewhere on the grid.",
        )
    return Check(
        "detection",
        "warn",
        value,
        threshold,
        f"No companion above {threshold:g}σ "
        f"({format_sigma(local_sigma)} local): "
        "the fit and posterior describe the highest noise peak; quote the "
        "contrast limits instead.",
    )


def grid_edge(index, shape, names):
    """Whether the grid peak lies on an edge of the searched grid.

    Parameters
    ----------
    index : sequence of int
        Index of the peak along each axis.
    shape : sequence of int
        Length of each axis.
    names : sequence of str
        Axis names, for the message.
    """
    edges = [
        name
        for name, i, n in zip(names, index, shape)
        if n > 1 and int(i) in (0, int(n) - 1)
    ]
    if edges:
        return Check(
            "grid_edge",
            "warn",
            list(int(i) for i in index),
            None,
            f"The grid peak lies on the edge of the {', '.join(edges)} "
            "axis: the best companion may lie outside the searched grid.",
        )
    return Check(
        "grid_edge",
        "pass",
        list(int(i) for i in index),
        None,
        "The grid peak lies inside the searched grid.",
    )


def residual_normality(skew, excess_kurtosis, n, *, n_se=3.0):
    """Skew and excess kurtosis of the whitened residuals.

    Each is compared with ``n_se`` of its standard error under a normal
    distribution, √(6/n) and √(24/n).
    """
    if n < 8:
        return Check(
            "residual_normality",
            "pass",
            [skew, excess_kurtosis],
            None,
            "Too few residuals to test their normality.",
        )
    limits = [n_se * math.sqrt(6.0 / n), n_se * math.sqrt(24.0 / n)]
    bad = [
        name
        for name, value, limit in zip(
            ("skew", "kurtosis"), (skew, excess_kurtosis), limits
        )
        if not _finite(value) or abs(value) > limit
    ]
    if bad:
        return Check(
            "residual_normality",
            "warn",
            [skew, excess_kurtosis],
            limits,
            f"Whitened residuals are not normal (skew {skew:.2f}, excess "
            f"kurtosis {excess_kurtosis:.2f}): outliers or a missing model "
            "component.",
        )
    return Check(
        "residual_normality",
        "pass",
        [skew, excess_kurtosis],
        limits,
        f"Whitened residuals look normal (skew {skew:.2f}, excess kurtosis "
        f"{excess_kurtosis:.2f}).",
    )


def field_of_view(sep, resolution, fov):
    """Whether a companion lies inside the field and outside the core.

    Parameters
    ----------
    sep : float
        Separation (mas).
    resolution : float
        Resolution limit (mas), half of the finest λ/B of the samples.
    fov : float
        Field-of-view radius (mas), the coarsest λ/B of the samples.
    """
    if not all(map(_finite, (sep, resolution, fov))):
        return Check(
            "field_of_view",
            "warn",
            sep,
            [resolution, fov],
            "The separation, resolution limit or field of view is not "
            "finite, so the companion's position could not be checked.",
        )
    if sep < resolution:
        return Check(
            "field_of_view",
            "warn",
            sep,
            [resolution, fov],
            f"Separation {sep:.3g} mas is inside the resolution limit "
            f"({resolution:.3g} mas): separation and flux are degenerate.",
        )
    if sep > fov:
        return Check(
            "field_of_view",
            "warn",
            sep,
            [resolution, fov],
            f"Separation {sep:.3g} mas is outside the field of view "
            f"({fov:.3g} mas): the position may be an alias.",
        )
    return Check(
        "field_of_view",
        "pass",
        sep,
        [resolution, fov],
        f"Separation {sep:.3g} mas lies between the resolution limit and "
        "the field of view.",
    )
