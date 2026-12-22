"""Disk-pipeline checks: length scale, rings, edges, inclination, render consistency."""

from __future__ import annotations

import math

from ._checks import (
    Check,
    _finite,
)


# --- checks of DiskPipeline ---------------------------------------------------


def _upper_first(text):
    """``text`` with its first letter capitalized (``str.capitalize`` would
    lowercase the rest)."""
    return text[:1].upper() + text[1:]


def length_scale(
    evidences, ells, halffringe, *, nats=3.0, edge=None, extended=None
):
    """Whether the data measure the Gaussian-process length scale ℓ.

    Laplace evidences that differ by little across the ℓ grid mean ℓ is a
    prior choice, not a result.

    Parameters
    ----------
    evidences : sequence of float
        Laplace log evidence at each ℓ.
    ells : sequence of float
        The Matérn ℓ (mas) of each, in the same order.
    halffringe : float
        λ/2B of the longest baseline (mas).
    nats : float, optional
        Spread of the evidences (max − min) below which ℓ is not measured.
    edge : str or None, optional
        ``"low"`` or ``"high"`` when the best ℓ is still the smallest or
        largest of the grid after its one extension (the grid chose its edge).
    extended : str or None, optional
        The side the grid was extended on (``None`` if it was not).
    """
    z = [float(v) for v in evidences]
    if len(z) < 2 or not all(_finite(v) for v in z):
        return Check(
            "length_scale",
            "warn",
            None,
            nats,
            "The evidence of the length scale could not be computed at "
            "every ℓ of the grid.",
        )
    spread = max(z) - min(z)
    best = max(range(len(z)), key=z.__getitem__)
    # A Matérn length is not a feature width: quote the squared-exponential
    # equivalent ℓ/√3 of the ν = 3/2 length (it matches the curvature at zero lag).
    equivalent = float(ells[best]) / math.sqrt(3.0)
    where = (
        f"best ℓ = {float(ells[best]):.3g} mas, a squared-exponential "
        f"length of {equivalent:.3g} mas, {equivalent / halffringe:.2g}× "
        "the half-fringe"
    )
    if edge is not None:
        return Check(
            "length_scale",
            "warn",
            spread,
            nats,
            f"The best ℓ is the {edge}est of the grid"
            + (
                " even after the grid was extended once in that direction"
                if extended == edge
                else " and the grid could not be extended that way"
                if edge == "low"
                else ""
            )
            + f" ({where}): the grid chose its own edge, so ℓ is not "
            "measured. "
            + (
                "The floor ell_floor_halffringes stops a smaller ℓ (below "
                "a pixel a small ℓ gives beads with χ²/N far under 1): "
                "treat the data as not resolving the structure."
                if edge == "low"
                else "Widen ell_halffringes upward."
            ),
        )
    if spread < nats:
        return Check(
            "length_scale",
            "warn",
            spread,
            nats,
            f"The evidences across ℓ differ by only {spread:.2g} nats "
            f"({where}): the data do not measure ℓ, so it is a prior "
            "choice, and the profile's fine structure is the prior wherever "
            "the data are silent.",
        )
    return Check(
        "length_scale",
        "pass",
        spread,
        nats,
        f"The evidence prefers one length scale by {spread:.2g} nats "
        f"({where}).",
    )


def ring_count(n_best, rows, halffringe, *, nats=3.0, split=()):
    """Whether the data clearly prefer the chosen number of rings.

    Parameters
    ----------
    n_best : int
        The chosen number of rings.
    rows : sequence of dict
        One per fitted ring count: ``n``, ``bic``, ``log_evidence`` (None if
        not available) and ``widths`` (the rings' Gaussian σ, mas).
    halffringe : float
        λ/2B of the longest baseline (mas).
    nats : float, optional
        A neighbouring count is clearly worse when it loses by at least
        this many nats of log evidence and 2 × this many of BIC.
    split : sequence of int, optional
        Ring counts left out of ``rows`` because two of their rings are too
        close to tell apart, although their BIC is lower than that of
        ``n_best``.

    Notes
    -----
    A ring narrower than the half-fringe leaves almost no signature in the
    visibilities, so its width is not measured.
    """
    by_n = {r["n"]: r for r in rows}
    if n_best not in by_n:
        return Check(
            "ring_count",
            "warn",
            None,
            nats,
            f"The fit with {n_best} ring{'s' if n_best != 1 else ''} is not "
            "among the fitted ring counts, so the choice could not be "
            "checked.",
        )
    best = by_n[n_best]
    margins = {}
    for n in (n_best - 1, n_best + 1):
        if n not in by_n:
            continue
        other = by_n[n]
        gaps = [0.5 * (other["bic"] - best["bic"])]
        if _finite(best.get("log_evidence")) and _finite(
            other.get("log_evidence")
        ):
            gaps.append(best["log_evidence"] - other["log_evidence"])
        # A margin that is not finite (a BIC that failed) is not a clear one.
        margins[n] = min(gaps) if all(map(_finite, gaps)) else math.nan
    narrow = [
        i + 1
        for i, w in enumerate(best.get("widths", ()))
        if not _finite(w) or w < halffringe
    ]
    worst = min(margins.values(), default=None)
    if not all(map(_finite, margins.values())):
        worst = None
    problems = []
    unclear = [n for n, m in margins.items() if not _finite(m) or m < nats]
    if unclear:
        problems.append(
            "the data do not clearly prefer "
            f"{n_best} to {' or '.join(str(n) for n in unclear)} "
            f"ring{'s' if unclear[-1] != 1 else ''} "
            f"(margin {', '.join(f'{margins[n]:.2g}' for n in unclear)} "
            "nats)"
        )
    if split:
        problems.append(
            f"{' and '.join(str(n) for n in split)} rings fit better by BIC "
            "but with two rings too close to tell apart: a Gaussian ring "
            "is too simple a profile here"
        )
    if narrow:
        problems.append(
            f"ring {', '.join(str(i) for i in narrow)} is narrower than "
            "the half-fringe, so its width is not resolved"
        )
    if problems:
        return Check(
            "ring_count",
            "warn",
            worst,
            nats,
            f"With {n_best} ring{'s' if n_best != 1 else ''}: "
            + "; ".join(problems)
            + ".",
        )
    return Check(
        "ring_count",
        "pass",
        worst,
        nats,
        f"{n_best} ring{'s' if n_best != 1 else ''} preferred over its "
        f"neighbours by at least {worst if worst is not None else 0:.2g} "
        "nats, and every ring is resolved in width.",
    )


def inner_edge(
    fraction, correlation, halffringe, *, max_fraction=0.1, max_correlation=0.9
):
    """Light that the profile puts in an unresolved core at its inner edge.

    Such light trades against the star's flux, which the data cannot tell
    apart. ``fraction`` is the fraction of the disk's light within one
    half-fringe of the inner edge; ``correlation`` is the Laplace
    correlation between the disk's flux and the light in the innermost
    nodes.
    """
    if not _finite(fraction):
        return Check(
            "inner_edge",
            "warn",
            fraction,
            max_fraction,
            "The light near the inner edge could not be computed.",
        )
    corr = float(correlation) if _finite(correlation) else None
    reasons = []
    if fraction > max_fraction:
        reasons.append(
            f"{100 * fraction:.2g} per cent of the disk's light lies within "
            f"one half-fringe ({halffringe:.3g} mas) of the inner edge"
        )
    if corr is not None and abs(corr) > max_correlation:
        reasons.append(
            f"the light there is correlated with the disk flux "
            f"(|ρ| = {abs(corr):.2f})"
        )
    shown = "n/a" if corr is None else f"{corr:.2f}"
    if reasons:
        return Check(
            "inner_edge",
            "warn",
            fraction,
            [max_fraction, max_correlation],
            _upper_first("; ".join(reasons))
            + ": an unresolved core trades against the star's flux; "
            "refit with a larger inner radius to test it.",
        )
    return Check(
        "inner_edge",
        "pass",
        fraction,
        [max_fraction, max_correlation],
        f"{100 * fraction:.2g} per cent of the light is within one "
        f"half-fringe of the inner edge (correlation with the flux {shown}).",
    )


def outer_edge(fraction, halffringe, *, warn=0.01):
    """Light within one half-fringe of the outer edge of the model.

    A proxy for light beyond the edge that the model cannot place; the
    remedy is a larger outer radius.
    """
    if not _finite(fraction):
        return Check(
            "outer_edge",
            "warn",
            fraction,
            warn,
            "The light near the outer edge could not be computed.",
        )
    if fraction > warn:
        return Check(
            "outer_edge",
            "warn",
            fraction,
            warn,
            f"{100 * fraction:.2g} per cent of the model's light lies "
            f"within one half-fringe ({halffringe:.3g} mas) of its outer "
            "edge: light beyond it cannot be placed. Refit with a larger "
            "r_out_mas.",
        )
    return Check(
        "outer_edge",
        "pass",
        fraction,
        warn,
        f"{100 * fraction:.2g} per cent of the light is within one "
        "half-fringe of the outer edge.",
    )


def inclination(inc, pa_sd, n_minima, *, minimum=15.0, max_pa_sd=45.0):
    """Whether inclination and position angle are well determined.

    Near face-on the position angle is undefined; it is then not quoted
    with an uncertainty. A geometry grid with another comparable minimum
    means the geometry is multimodal.

    Parameters
    ----------
    inc : float
        Inclination (degrees).
    pa_sd : float or None
        Laplace standard deviation of the position angle (degrees).
    n_minima : int
        Comparable minima of the geometry grid, the best included.
    minimum : float, optional
        Inclination (degrees) below which the position angle is
        unconstrained.
    max_pa_sd : float, optional
        Standard deviation (degrees) of the position angle above which it
        is unconstrained.
    """
    reasons = []
    if not _finite(inc) or inc < minimum:
        shown = "unknown" if inc is None else f"{float(inc):.3g}°"
        reasons.append(
            f"the inclination is {shown}, below {minimum:g}°, so the "
            "position angle is unconstrained and is reported without an "
            "uncertainty"
        )
    elif pa_sd is not None and (not _finite(pa_sd) or pa_sd > max_pa_sd):
        reasons.append(
            "the position angle's Laplace standard deviation is "
            f"{float(pa_sd):.3g}°, so it is unconstrained"
        )
    if n_minima is not None and n_minima > 1:
        reasons.append(
            f"the geometry grid has {n_minima} comparable minima, so the "
            "inclination and position angle are multimodal"
        )
    if reasons:
        return Check(
            "inclination",
            "warn",
            inc,
            minimum,
            _upper_first("; ".join(reasons)) + ".",
        )
    return Check(
        "inclination",
        "pass",
        inc,
        minimum,
        f"Inclination {float(inc):.3g}° with a single minimum of the "
        "geometry grid.",
    )


def absorbed_companion(
    delta_chi2, delta_chi2_raised, degree, *, threshold=25.0
):
    """A compact companion that the disk may have absorbed.

    ``delta_chi2`` is the improvement in χ² from adding a point source to
    the best model, at the best position of a grid search on the residuals.
    A significant point source remaining means the model does not hold it.
    If a refit at harmonic ``degree`` + 1 removes it (``delta_chi2_raised``)
    the source is ambiguous: it may be disk asymmetry that the current degree
    cannot represent, or a disk of the higher degree may be flexible enough
    to absorb a real compact source. Either is ``None`` when it was not
    computed.
    """
    if delta_chi2 is None or not _finite(delta_chi2):
        return Check(
            "absorbed_companion",
            "pass",
            None,
            threshold,
            "The residuals were not searched for a point source.",
        )
    if delta_chi2 < threshold:
        return Check(
            "absorbed_companion",
            "pass",
            delta_chi2,
            threshold,
            f"No significant point source remains in the residuals "
            f"(Δχ² = {delta_chi2:.3g}).",
        )
    removed = (
        delta_chi2_raised is not None
        and _finite(delta_chi2_raised)
        and delta_chi2_raised < threshold
    )
    detail = (
        f" Raising the harmonic degree from {degree} to {degree + 1} removes "
        f"it (Δχ² = {delta_chi2_raised:.3g}): it may be asymmetry of the "
        f"disk rather than a companion, or a disk of degree {degree + 1} can "
        "absorb a compact source."
        if removed
        else ""
    )
    return Check(
        "absorbed_companion",
        "warn",
        delta_chi2,
        threshold,
        f"A point source remains in the residuals (Δχ² = {delta_chi2:.3g})"
        f".{detail}",
    )


def render_consistency(
    chi2_model, chi2_render, *, tolerance=0.1, floor=0.02, skipped=None
):
    """Whether the rendered image fits the data as well as the model does.

    A rendered image needs more quadrature nodes than the fit, so it can
    fit worse than the model it was drawn from.

    Parameters
    ----------
    chi2_model, chi2_render : float
        χ²/N of the model and of its rendered image (same data and scene).
    tolerance : float, optional
        Allowed relative difference (default 0.1).
    floor : float, optional
        Allowed absolute difference, in χ²/N (default 0.02).
    skipped : str, optional
        Why the check was not run, for the message.
    """
    if not (_finite(chi2_model) and _finite(chi2_render)):
        return Check(
            "render_consistency",
            "warn",
            None,
            tolerance,
            "The rendered image's χ² could not be computed."
            if skipped is None
            else f"The rendered image was not checked: {skipped}",
        )
    gap = abs(chi2_render - chi2_model)
    # Allowed gap is relative plus a floor, so a near-zero chi-squared passes.
    ok = gap <= tolerance * chi2_model + floor
    return Check(
        "render_consistency",
        "pass" if ok else "warn",
        float(chi2_render / chi2_model) if chi2_model > 0 else None,
        tolerance,
        (
            f"On the reference channel with the disk's colour removed, on "
            f"the rescaled errors if any (not the summary's χ²/N): χ²/N is "
            f"{chi2_model:.3g} for the model and {chi2_render:.3g} for its "
            "rendered image"
            + (
                "."
                if ok
                else ": the image is not the model the fit found. Refit "
                "with a larger n_r (suggest_n_r sizes the nodes for the "
                "visibilities, not for pixels)."
            )
        ),
    )


def structure_unconstrained(
    spread, correlation, *, nats=3.0, minimum=0.8, halffringe=None
):
    """Whether the data constrain the structure at all.

    Flat evidences across the length-scale grid say only that ℓ is not
    measured (see ``length_scale``); flat evidences *and* unstable radial
    profiles say the image is the prior's.

    Parameters
    ----------
    spread : float
        Spread (max − min) of the Laplace evidences across ℓ (nats).
    correlation : float or None
        Smallest Pearson correlation between the radial profiles of the
        fits at the grid's lengths.
    nats : float, optional
        Spread below which the evidences are flat.
    minimum : float, optional
        Correlation below which the profiles are unstable.
    """
    if not (_finite(spread) and _finite(correlation)):
        return Check(
            "structure_unconstrained",
            "pass",
            None,
            minimum,
            "Stability of the structure across ℓ was not assessed.",
        )
    flat = spread < nats
    unstable = correlation < minimum
    if flat and unstable:
        return Check(
            "structure_unconstrained",
            "warn",
            float(correlation),
            minimum,
            f"The evidences across ℓ differ by {spread:.2g} nats and the "
            f"radial profiles correlate only {correlation:.2g} between "
            "them: the data do not constrain the structure, so the image "
            "is mostly the prior. Do not read its features; compare "
            "another strategy before trusting any.",
        )
    return Check(
        "structure_unconstrained",
        "pass",
        float(correlation),
        minimum,
        f"The radial profile is stable across ℓ (smallest correlation "
        f"{correlation:.2g}) or the evidence separates the lengths.",
    )
