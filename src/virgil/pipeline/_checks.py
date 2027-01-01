"""Deterministic quality checks for pipeline results.

Every check is a pure function of plain numbers that returns a
[`Check`][virgil.pipeline.Check]: the same inputs always give the same
status and message. Thresholds are keyword arguments with the defaults
used by the pipelines, so the tests can reach every branch.

Status meanings:

* ``"pass"``: nothing to report.
* ``"warn"``: the result is usable but needs a human look.
* ``"fail"``: the result should not be used as it stands.
"""

from __future__ import annotations

import dataclasses
import math

STATUSES = ("pass", "warn", "fail")


@dataclasses.dataclass(frozen=True)
class Check:
    """One quality check of a pipeline run.

    Attributes
    ----------
    name : str
        Stable identifier, e.g. ``"chi2_companion"``.
    status : {"pass", "warn", "fail"}
        Outcome.
    value : float, list or None
        The quantity tested.
    threshold : float, list or None
        The threshold it was compared with.
    message : str
        One templated sentence saying what the outcome means.
    """

    name: str
    status: str
    value: object
    threshold: object
    message: str

    def __post_init__(self):
        if self.status not in STATUSES:
            raise ValueError(
                f"status must be one of {STATUSES}; got {self.status!r}."
            )

    def to_dict(self):
        """The check as a JSON-ready dict."""
        return {
            "name": self.name,
            "status": self.status,
            "value": _jsonable(self.value),
            "threshold": _jsonable(self.threshold),
            "message": self.message,
        }

    @classmethod
    def from_dict(cls, record):
        """Rebuild a check from :meth:`to_dict`."""
        return cls(**{f.name: record[f.name] for f in dataclasses.fields(cls)})


def _jsonable(value):
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    value = float(value)
    return value if math.isfinite(value) else None


def _finite(value):
    return value is not None and math.isfinite(float(value))


def format_sigma(value):
    """``value`` as ``"3.21σ"``, or ``"n/a"`` if it is missing or not finite."""
    return f"{float(value):.2f}σ" if _finite(value) else "n/a"


# Tail levels of the χ² test behind the N-aware thresholds (conventions).
# They are false-alarm rates for data that follow the quoted errors: a
# warning on one run in a thousand (a 3σ-class one-sided tail) and a failure
# on one in a million (a 5σ-class tail; the Gaussian 5σ tail is 2.9e-7).
CHI2_WARN_TAIL = 1e-3


CHI2_FAIL_TAIL = 1e-6


def chi2_limits(n, tail, n_params=0):
    """The χ²/N bounds ``(lower, upper)`` that a best fit of ``n_params``
    parameters to ``n`` data leaves with probability ``tail`` at each end,
    for a correct model and errors.

    The best-fit χ² follows χ²(N − p), so the bounds are its quantiles
    divided by N, the N of the reported χ²/N. At large N both tend to 1
    (the spread is √(2/N)).
    """
    from scipy import stats

    dof = float(n) - n_params
    return (
        float(stats.chi2.ppf(tail, dof) / n),
        float(stats.chi2.isf(tail, dof) / n),
    )


def _chi2_bounds(n, warn, fail, n_params=None):
    """``(low_warn, high_warn, high_fail)`` of χ²/N.

    Without ``n``: ``1/warn``, ``warn`` and ``fail``. With ``n``, the high
    limits are the wider of that fixed convention and the χ²(N − p) tail
    bound at ``CHI2_WARN_TAIL`` / ``CHI2_FAIL_TAIL``, with p = ``n_params``
    (0 if unknown, which is conservative: the tail is then too high, so
    fewer alarms). The low limit widens to the lower tail bound only when
    ``n_params`` is given: with p unknown the true degrees of freedom are
    below N and the lower tail would alarm more often than stated. Few
    degrees of freedom scatter widely, so the tail bounds are the wider
    and avoid false alarms; at large N they close on 1, where a few per
    cent of error misestimate is not actionable, so the fixed convention
    (errors wrong by a factor √2) stays as the floor.
    """
    low_warn = 1.0 / warn
    if n is not None and n - (n_params or 0) > 0:
        p = n_params or 0
        if n_params is not None:
            low_warn = min(low_warn, chi2_limits(n, CHI2_WARN_TAIL, p)[0])
        warn = max(warn, chi2_limits(n, CHI2_WARN_TAIL, p)[1])
        fail = max(fail, chi2_limits(n, CHI2_FAIL_TAIL, p)[1])
    return low_warn, warn, fail


def chi2_reduced(
    name, chi2_red, *, label, warn=2.0, fail=5.0, n=None, n_params=None
):
    """χ²/N on the quoted errors, even when error scales are fitted.

    Parameters
    ----------
    name : str
        Check name.
    chi2_red : float
        χ² per independent observable, on the errors as quoted.
    label : str
        What was fitted, e.g. ``"the best-fit binary"``.
    warn, fail : float, optional
        χ²/N above ``warn`` warns; above ``fail`` fails.
    n : int, optional
        The number of independent observables. Given, the thresholds widen
        to the χ²(N) tail bounds at ``CHI2_WARN_TAIL`` and
        ``CHI2_FAIL_TAIL`` where those exceed ``warn`` and ``fail``.
    n_params : int, optional
        The fitted parameters, so that the best-fit χ² has N − p degrees
        of freedom. Without it the high limits use N (conservative) and
        the "errors likely overestimated" limit stays at ``1/warn``.
    """
    if not _finite(chi2_red):
        return Check(
            name, "fail", chi2_red, warn, f"χ²/N of {label} is not finite."
        )
    low_warn, warn, fail = _chi2_bounds(n, warn, fail, n_params)
    if chi2_red > fail:
        status, meaning = (
            "fail",
            "the model does not describe the data, or the errors are "
            "much too small",
        )
    elif chi2_red > warn:
        status, meaning = "warn", "errors likely underestimated"
    elif chi2_red < low_warn:
        status, meaning = "warn", "errors likely overestimated"
    else:
        status, meaning = "pass", "consistent with the quoted errors"
    return Check(
        name,
        status,
        chi2_red,
        warn,
        f"χ²/N = {chi2_red:.3g} for {label} on quoted errors: {meaning}.",
    )


def error_scale(
    scales,
    *,
    warn=2.0,
    fail=5.0,
    kind="fitted",
    n=None,
    n_params=None,
    converged=True,
):
    """Error-scale factors ``s``: fitted (``error_scale="fit"``) or estimated
    once by MacKay's rule (``"rescale"``, ``kind="estimated"``).

    A factor much greater than 1 means the quoted errors are too small or
    the model is wrong; rescaling then makes χ² ≈ 1 by construction, so the
    raw χ²/N on quoted errors is the number to quote.

    ``n`` (an int, or a mapping from scale name to its number of
    observables) makes the limits N-aware as in ``chi2_reduced``: ``s`` is
    √(χ²/N), so its limits are the square roots of the χ²/N ones. Each scale is judged
    against its own limits and the worst status is reported; ``n_params`` is as there.
    With ``converged=False`` the scales are placeholders (1), and it warns.
    """
    values = [float(s) for s in scales.values()]
    worst = max(values, default=1.0) if all(map(_finite, values)) else math.nan
    names = ", ".join(f"{k} = {float(v):.3g}" for k, v in scales.items())
    if _finite(worst):
        # Each scale against its own N-aware limits; report the worst status
        # (ties: the largest s relative to its fail limit).
        rank, pick = (-1, 0.0), None
        for k, v in scales.items():
            nk = n.get(k) if isinstance(n, dict) else n
            w, f = warn, fail
            if nk:
                _, w2, f2 = _chi2_bounds(nk, warn**2, fail**2, n_params)
                w, f = math.sqrt(w2), math.sqrt(f2)
            level = 2 if v > f else 1 if v > w else 0
            if (level, v / f) > rank:
                rank, pick = (level, v / f), (float(v), w, f)
        if pick is not None:
            worst, warn, fail = pick
    if not _finite(worst):
        status = "fail"
        meaning = "an error scale is not finite"
    elif worst > fail:
        status = "fail"
        meaning = "the fit failed to describe the data on its quoted errors"
    elif worst > warn:
        status = "warn"
        meaning = "the quoted errors are too small or the model is wrong"
    elif not converged:
        status = "warn"
        meaning = (
            "the estimate did not converge, so the errors are left as quoted"
        )
    else:
        status, meaning = "pass", "close to the quoted errors"
    return Check(
        "error_scale",
        status,
        worst,
        warn,
        f"{kind.capitalize()} error scales {names}: {meaning}.",
    )


def prior_bound(fractions, *, warn=0.05):
    """Posterior mass piled up at a prior bound.

    Parameters
    ----------
    fractions : dict[str, float]
        For each bounded parameter, the fraction of posterior samples
        within 1% of the prior range of either bound.
    warn : float, optional
        Fraction above which to warn.
    """
    piled = [k for k, f in fractions.items() if not _finite(f) or f > warn]
    worst = max(fractions.values(), default=0.0)
    if not all(map(_finite, fractions.values())):
        worst = math.nan
    if piled:
        return Check(
            "prior_bound",
            "warn",
            worst,
            warn,
            f"Posterior mass piles up at a prior bound for "
            f"{', '.join(piled)}: widen the prior or check the model.",
        )
    return Check(
        "prior_bound",
        "pass",
        worst,
        warn,
        "No posterior mass piles up at a prior bound.",
    )


def r_hat(value, *, ess=None, warn=1.01, fail=1.05, min_ess=400.0):
    """Largest split R-hat over the sampled parameters.

    A low R-hat from too few effective samples is chance, so a pass becomes a
    warning when ``ess`` (the smallest bulk ESS) is below ``min_ess``: 100 per
    chain for the default four chains, as for the ``ess`` check.

    Source: Vehtari et al. 2021.
    """
    if not _finite(value):
        return Check("r_hat", "fail", value, warn, "R-hat is not finite.")
    if value > fail:
        status, meaning = "fail", "the chains have not converged"
    elif value > warn:
        status, meaning = "warn", "run longer chains to be sure"
    else:
        status, meaning = "pass", "the chains agree"
    if status == "pass" and _finite(ess) and ess < min_ess:
        status, meaning = "warn", "too few effective samples to trust it"
    return Check(
        "r_hat", status, value, warn, f"Largest R-hat {value:.4f}: {meaning}."
    )


def ess(value, *, warn=400.0, fail=100.0):
    """Smallest bulk effective sample size over the sampled parameters."""
    if not _finite(value):
        return Check("ess", "fail", value, warn, "ESS is not finite.")
    if value < fail:
        status, meaning = "fail", "too few independent samples"
    elif value < warn:
        status, meaning = "warn", "quantiles in the tails are noisy"
    else:
        status, meaning = "pass", "enough independent samples"
    return Check(
        "ess",
        status,
        value,
        warn,
        f"Smallest bulk ESS {value:.0f}: {meaning}.",
    )


def divergences(fraction, *, walls=None, warn=0.0, fail=0.01, exposed=0.05):
    """Fraction of divergent NUTS transitions.

    ``walls`` is the posterior's wall probe (``{"radius_sd", "n",
    "exposed"}``, see ``StarPipeline``). A failure is never downgraded. If at
    least ``exposed`` of the steps of a few posterior standard deviations hit a
    hard wall of the likelihood (a closure-phase flip, which costs thousands
    in χ²), the message names NUTS rejecting trajectories at the wall as a
    probable cause; the check still fails. The threshold only guards the
    diagnosis: with about 40 probe steps, 0.05 is two hits, not a stray one.
    """
    if not _finite(fraction):
        return Check(
            "divergences",
            "fail",
            fraction,
            fail,
            "The fraction of divergent transitions is not finite.",
        )
    if fraction > fail:
        status, meaning = "fail", "the posterior is not reliable"
    elif fraction > warn:
        status, meaning = "warn", "inspect where they occur"
    else:
        status, meaning = "pass", "none"
    if status == "fail" and walls and walls.get("exposed", 0.0) >= exposed:
        meaning += (
            f"; {100 * walls['exposed']:.2g} per cent of steps of "
            f"{walls['radius_sd']:g} posterior standard deviations hit a "
            "hard wall of the likelihood (a closure-phase sign flip), where "
            "NUTS rejects trajectories: a probable cause, not an excuse"
        )
    return Check(
        "divergences",
        status,
        fraction,
        fail,
        f"Divergent transitions: {100 * fraction:.2g} per cent: {meaning}.",
    )


# Δ(−2 log L) within which another diameter lobe counts as a rival.
RIVAL_DELTA_CHI2 = 25.0


def worst_status(checks):
    """The worst status among ``checks`` (``"pass"`` if there are none)."""
    rank = {status: i for i, status in enumerate(STATUSES)}
    return max((c.status for c in checks), key=rank.get, default="pass")


# --- checks from the warnings raised inside stages ----------------------------

# Warnings of these categories are recorded but raise no check: they say
# something about the software environment, not about the result.
# The match is by suffix: libraries subclass these, such as pyparsing's
# ``PyparsingDeprecationWarning``.
_BENIGN_CATEGORIES = (
    "DeprecationWarning",
    "ImportWarning",
    "ResourceWarning",
)


def _counts(records, key):
    """The ``counts[key]`` of each record that carries it, as floats."""
    return [
        float(r["counts"][key])
        for r in records
        if key in (r.get("counts") or {})
    ]


def convergence(records):
    """Optimizer non-convergence reported by the grid functions.

    Parameters
    ----------
    records : list of dict
        The recorded ``convergence`` warnings, each with ``counts`` holding
        ``failed`` (N) and ``total`` (M) grid positions. The one with the
        worst fraction N/M is reported; grids of different sizes can
        appear.

    A warning, except a failure when the optimizer failed at every position
    of a grid (N = M): no value of that grid is a fit.
    """
    worst, total = 0.0, 0.0
    for record in records:
        counts = record.get("counts") or {}
        n, m = float(counts.get("failed", 0)), float(counts.get("total", 0))
        if m and (not total or n / m > worst / total):
            worst, total = n, m
    if not total:
        return Check(
            "convergence",
            "warn",
            None,
            None,
            "The optimizer did not converge at some grid positions; values "
            "there may be inaccurate.",
        )
    return Check(
        "convergence",
        "fail" if worst >= total else "warn",
        worst / total,
        0.0,
        f"The optimizer did not converge at {worst:.0f} of {total:.0f} grid "
        f"positions ({100 * worst / total:.2g} per cent): values there may "
        "be inaccurate.",
    )


def flux_axis_resolution(records, *, minimum=2.0):
    """The flux axis does not resolve the likelihood peak."""
    steps = _counts(records, "steps")
    value = min(steps) if steps else None
    detail = f" ({value:.2g} steps across its FWHM)" if steps else ""
    return Check(
        "flux_axis_resolution",
        "warn",
        value,
        minimum,
        f"The flux axis does not resolve the likelihood peak{detail}: "
        "log_bayes_factor may be inaccurate; use a finer flux axis (n_flux).",
    )


def unconverged(*flags):
    """A ``converged`` failure if any fit of the chosen model reported
    ``converged=False``; no check otherwise."""
    if all(flag is not False for flag in flags):
        return []
    message = (
        "The fit of the chosen model did not converge: its numbers may be "
        "inaccurate."
    )
    return [Check("converged", "fail", None, None, message)]


def limits_clipped(records):
    """Contrast limits clipped to the flux bounds."""
    counts = _counts(records, "clipped")
    value = max(counts) if counts else None
    which = f"{value:.0f} limits" if counts else "Some limits"
    return Check(
        "limits_clipped",
        "warn",
        value,
        0,
        f"{which} fell outside the flux bounds and were clipped to the "
        "nearer bound: those limits are not the true limits; widen "
        "flux_range.",
    )


def stage_warnings(records):
    """Warnings no other rule recognizes, summarized in one check."""
    shown = "; ".join(r["message"] for r in records[:3])
    more = f" (and {len(records) - 3} more)" if len(records) > 3 else ""
    return Check(
        "stage_warnings",
        "warn",
        len(records),
        0,
        f"{len(records)} warning(s) were raised inside the stages: "
        f"{shown}{more}. See the 'warnings' list of summary.json.",
    )


_RULES = {
    "convergence": convergence,
    "flux_axis_resolution": flux_axis_resolution,
    "limits_clipped": limits_clipped,
}


def stage_warning_checks(warning_records):
    """Checks for the warnings recorded inside the stages.

    A record whose ``check`` is ``convergence``, ``flux_axis_resolution``
    or ``limits_clipped`` (a `virgil._deprecate.CheckWarning`) goes to that
    check, which reads its ``counts``. Any other warning, except
    deprecation notices, goes to one ``stage_warnings`` check; nothing is
    matched on the message text. No warnings give no checks.

    Parameters
    ----------
    warning_records : list of dict
        Each with ``stage``, ``category`` and ``message``, and for a
        `CheckWarning` also ``check`` and ``counts``.
    """
    grouped, other = {}, []
    for record in warning_records:
        rule = record.get("check")
        if rule in _RULES:
            grouped.setdefault(rule, []).append(record)
        elif not record["category"].endswith(_BENIGN_CATEGORIES):
            other.append(record)
    checks = [
        fn(grouped[name]) for name, fn in _RULES.items() if name in grouped
    ]
    if other:
        checks.append(stage_warnings(other))
    return checks


def at_bound(names, *, start=False, seed=()):
    """Fitted parameters within 0.1% of a prior bound.

    A prior capped too tight pins a parameter silently: the fit is then the
    prior's edge, not a measurement. Passes with none.

    Parameters
    ----------
    names : sequence of str
        The fitted parameters at a bound (``fit``'s ``at_bound``).
    start : bool, optional
        Report the bound as the start of NUTS (the ``start_at_bound`` check,
        added by the posterior stage only when there are some): the
        posterior then starts just inside the bound and is prior-dominated.
    seed : sequence of str, optional
        Parameters of a seed fit (the disk's single-ring geometry fit) at a
        bound, reported as ``geometry.<name>`` with their own message.
    """
    names, seed = list(names), list(seed)
    listing = ", ".join(names)
    if seed and not start:
        note = (
            "The single-ring geometry fit, which seeds the inclination and "
            f"position angle, sits at a prior bound for {', '.join(seed)}: "
            "its value there is the bound, not a measurement, and an active "
            "bound is held fixed for the other widths. A radius on the "
            "r_in hole is light inside the resolution limit, which the seed "
            "ring cannot resolve; it is not a reason to lower r_in."
        )
        best = (
            f" The best fit also sits at a prior bound for {listing}: widen "
            "the prior before reading the value."
            if names
            else ""
        )
        return Check(
            "at_bound",
            "warn",
            names + [f"geometry.{k}" for k in seed],
            None,
            note + best,
        )
    if start:
        return Check(
            "start_at_bound",
            "warn",
            names,
            None,
            f"The best fit sits at a prior bound for {listing}, so the data "
            "do not constrain it there (a non-detection?): NUTS starts just "
            "inside the bound and that posterior is prior-dominated.",
        )
    if not names:
        return Check(
            "at_bound",
            "pass",
            [],
            None,
            "No fitted parameter sits at a prior bound.",
        )
    return Check(
        "at_bound",
        "warn",
        names,
        None,
        f"The best fit sits at a prior bound for {listing}: the data do not "
        "constrain it there, or the prior is too tight. Widen the prior "
        "before reading the value.",
    )
