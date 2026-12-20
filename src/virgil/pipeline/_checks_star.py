"""Star-pipeline checks: resolution regime, multimodality, model gain, prior constraint."""

from __future__ import annotations

import math

from .._utils import mas2rad
from ._checks import (
    RIVAL_DELTA_CHI2,
    Check,
    _finite,
)

# θB/λ of the first zero of a uniform disk's visibility, j_{1,1} / π.
FIRST_NULL = 1.2196699


def resolution_regime(
    diam_mas, freq_max, *, unresolved=0.15, first_null=FIRST_NULL
):
    """Whether the baselines reach the first null of the visibility.

    A uniform disk of angular diameter θ has its first null at
    θB/λ = 1.22 (more for a limb-darkened star), so the
    fraction ``x = θ f_max / first_null`` of the way there, with ``f_max`` the
    longest spatial frequency B/λ, says what the data can measure.

    Parameters
    ----------
    diam_mas : float
        Fitted angular diameter (mas).
    freq_max : float
        Longest spatial frequency B/λ in the data (cycles per radian).
    unresolved : float, optional
        Fraction of the first null below which the star is unresolved and
        its diameter is an upper limit.
    first_null : float, optional
        θB/λ of the first null of the fitted model's visibility; the
        uniform-disk value by default.
    """
    ratio = float(diam_mas) * float(mas2rad) * float(freq_max)
    ratio /= float(first_null)
    if not _finite(ratio):
        return Check(
            "resolution", "fail", ratio, 1.0, "The resolution is not finite."
        )
    if ratio < unresolved:
        status, meaning = (
            "fail",
            "the star is unresolved and its diameter is an upper limit",
        )
    elif ratio < 1.0:
        status, meaning = (
            "warn",
            "the baselines stop short of the first null, so the diameter "
            "is measured but limb darkening is degenerate with it",
        )
    else:
        status, meaning = (
            "pass",
            "the baselines reach the first null, so the diameter is "
            "well measured and limb darkening can be constrained",
        )
    return Check(
        "resolution",
        status,
        ratio,
        1.0,
        f"The longest baseline reaches {ratio:.3g} of the first null: "
        f"{meaning}.",
    )


def bic_penalty(n_extra, n):
    """The BIC penalty ``n_extra ln N`` of ``n_extra`` extra parameters fitted
    to ``n`` independent observables."""
    return n_extra * math.log(max(int(n), 2))


def multimodal(lobes, *, threshold=RIVAL_DELTA_CHI2):
    """Whether another lobe of the diameter fits nearly as well as the best.

    Parameters
    ----------
    lobes : list[dict]
        The per-lobe table of the preferred model: each row has
        ``diam_mas``, ``diam_bounds_mas`` and ``delta_chi2``, the lobe's
        −2 log L above the best lobe's (zero for the best lobe; on the
        quoted errors, its Δχ²).
    threshold : float, optional
        The Δ(−2 log L) of the next-best lobe above which the best lobe is
        unambiguous.
    """
    rows = sorted(lobes, key=lambda r: r["delta_chi2"])
    if len(rows) < 2:
        return Check(
            "multimodal",
            "pass",
            None,
            threshold,
            "Only one diameter lobe was found.",
        )
    best, other = rows[0], rows[1]
    gap = float(other["delta_chi2"])
    if gap > threshold:
        return Check(
            "multimodal",
            "pass",
            gap,
            threshold,
            f"The best lobe ({best['diam_mas']:.4g} mas) beats the next "
            f"({other['diam_mas']:.4g} mas) by Δχ² = {gap:.3g}.",
        )
    return Check(
        "multimodal",
        "warn",
        gap,
        threshold,
        f"Another lobe fits nearly as well: {other['diam_mas']:.4g} mas "
        f"against the best {best['diam_mas']:.4g} mas, Δχ² = {gap:.3g} < "
        f"{threshold:g}. The posterior is bounded to the best lobe; the "
        "alias is not excluded by the data.",
    )


def model_gain(
    name,
    m2loglike_simple,
    m2loglike_complex,
    n,
    *,
    n_extra,
    simple,
    complex_,
    unidentified=False,
):
    """Whether a richer model improves the fit by more than its BIC penalty.

    The gain is the drop in −2 log L from the simpler to the richer model
    (their Δχ² on quoted errors).

    Parameters
    ----------
    name : str
        Check name.
    m2loglike_simple, m2loglike_complex : float
        −2 log L of the simpler and richer model, each at its own fitted
        error scales if any.
    n : int
        Number of independent observables.
    n_extra : int
        Extra parameters of the richer model.
    simple, complex_ : str
        Their names, for the message.
    unidentified : bool
        The simpler model's diameter is on the lower edge of the diameter
        range: the comparison is not valid and the simpler model is kept,
        with a warning. A richer model that fits worse than the simpler one
        it contains fails: a fit did not converge.
    """
    gain = float(m2loglike_simple) - float(m2loglike_complex)
    penalty = bic_penalty(n_extra, n)
    if not _finite(gain):
        return Check(
            name, "fail", gain, penalty, "The −2 log L gain is not finite."
        )
    # The richer model contains the simpler: a fit did not converge.
    if gain < -1.0:
        status = "fail"
        message = (
            f"The {complex_} model fits worse than the {simple} model it "
            f"contains (Δ(−2 log L) = {gain:.3g}): a fit did not converge."
        )
    elif unidentified:
        status = "warn"
        message = (
            f"Δ(−2 log L) = {gain:.3g} for {n_extra} extra parameters, but "
            f"the {simple} diameter is at the lower edge of its range, so the "
            f"{complex_} shape is unidentified and the {simple} model is kept."
        )
    elif gain > penalty:
        status = "pass"
        message = (
            f"Δ(−2 log L) = {gain:.3g} for {n_extra} extra parameters "
            f"exceeds the BIC penalty {penalty:.3g}: the {complex_} model "
            "is preferred."
        )
    else:
        status = "pass"
        message = (
            f"Δ(−2 log L) = {gain:.3g} for {n_extra} extra parameters does "
            f"not exceed the BIC penalty {penalty:.3g}: the {simple} model "
            "is adequate."
        )
    return Check(name, status, gain, penalty, message)


# σ_posterior/σ_prior at or above which a parameter is set by its prior.
PRIOR_DOMINATES = 0.8


def prior_constrained(name, ratios, *, warn=PRIOR_DOMINATES):
    """Whether parameters are constrained by the data or by their priors.

    Parameters
    ----------
    name : str
        Check name.
    ratios : dict[str, float]
        For each parameter, the posterior standard deviation divided by the
        standard deviation of its prior.
    warn : float, optional
        Ratio at or above which the prior dominates.
    """
    bad = [k for k, v in ratios.items() if not _finite(v) or v >= warn]
    worst = max(ratios.values(), default=0.0)
    listing = ", ".join(f"{k} {v:.2f}" for k, v in ratios.items())
    if bad:
        return Check(
            name,
            "warn",
            worst,
            warn,
            f"The posterior is as wide as the prior for {', '.join(bad)} "
            f"(σ_posterior/σ_prior: {listing}): the data do not constrain "
            "them.",
        )
    return Check(
        name,
        "pass",
        worst,
        warn,
        f"The data constrain every parameter (σ_posterior/σ_prior: "
        f"{listing}).",
    )
