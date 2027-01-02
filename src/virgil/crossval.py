"""K-fold cross-validation of a hyperparameter, generic over the data.

!!! warning "Provisional"
    May change in any 0.4.x release without a deprecation cycle.

The unit of work is [`cv_task`][virgil.crossval.cv_task]: fit with one
hyperparameter setting on the training points of one fold, then score the
held-out points. It returns a small JSON-friendly record, so the (setting,
fold) pairs can run in one process
([`cross_validate`][virgil.crossval.cross_validate]) or as separate cluster
array tasks whose records [`aggregate`][virgil.crossval.aggregate] (or
[`aggregate_files`][virgil.crossval.aggregate_files]) combines.

**The data protocol.** The data enter only through ``make_term(mask)``, which
returns a likelihood term for [`fit`][virgil.fitting.fit]'s ``likelihoods``
using the points where the boolean ``mask`` (length ``N``) is true and
ignoring the rest, *without changing array shapes*, so that fits for
different masks share one compilation. The term is called on the fitted
values and returns whitened residuals: ``m`` consecutive blocks of ``N``
point residuals (``m = 2`` for the real and imaginary parts of a visibility,
``m = 1`` for a real datum), zero at masked points. If it has
``has_log_norm`` true, ``log_norm(values)`` is the normalization that ``fit``
adds to ½χ², of the unmasked points only.
[`ComplexVisData.term`][virgil.radio.ComplexVisData.term] satisfies this; so
can a term for any other data.

**The score** of a fold is the negative log likelihood of its held-out
points under the training fit, up to constants::

    ½ Σ r² + log_norm

summed over the held-out points, at the fitted values including the fitted
error scales; a term that profiles σ uses the training fold's ŝ
(``make_term(mask, sigma=ŝ)``). The record also holds the raw χ² (``Σ r²``
with every error scale set to 1, if ``unit_scale`` is given) and, if
``groups`` are given, the same sums per group.
"""

import contextlib
import inspect
import json
import math
import warnings
from numbers import Real

import equinox as eqx
import jax
import numpy as onp

from ._geometry import set_ft_defaults
from ._precision import run_in
from .fitting import _float32_warned_once, fit

__all__ = [
    "aggregate",
    "aggregate_files",
    "cross_validate",
    "cv_task",
    "fold_masks",
    "load_records",
    "save_record",
]

__provisional__ = ("*",)


def fold_masks(fold, k):
    """Training and held-out masks of fold ``k``: ``fold != k`` and ``fold == k``.

    ``fold`` is the integer fold of every point (e.g. from
    [`dartboard_folds`][virgil.radio.dartboard_folds]). The masks are disjoint
    and together cover all points. Raises if fold ``k`` is empty.
    """
    fold = onp.asarray(fold)
    test = fold == k
    if not test.any():
        raise ValueError(f"fold {k} has no points.")
    return ~test, test


@contextlib.contextmanager
def _ft(settings):
    """Run with these ``set_ft_defaults`` settings, restoring the old ones."""
    if not settings:
        yield
        return
    old = set_ft_defaults(**settings)
    try:
        yield
    finally:
        set_ft_defaults(**old)


@eqx.filter_jit
def _evaluate(term, values, ft_key):
    """Residuals and log normalization of a term.

    ``ft_key`` is static, so the cache is keyed by the precision settings,
    which are read at trace time.
    """
    log_norm = (
        term.log_norm(values) if getattr(term, "has_log_norm", False) else 0.0
    )
    return term(values), log_norm


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (onp.generic, onp.ndarray, jax.Array)):
        return _jsonable(onp.asarray(x).tolist())
    return x


def _sums(residual, n, labels, ids):
    """Σ r² per group label from a residual vector of ``m`` blocks of ``n``."""
    r2 = onp.asarray(residual, dtype=onp.float64) ** 2
    per_point = r2.reshape(-1, n).sum(axis=0)
    return onp.bincount(ids, weights=per_point, minlength=len(labels))


def _with_sigma(make_term, sigma):
    """``make_term`` at fixed error scales ``sigma`` (a term of a profiled σ)."""
    try:
        inspect.signature(make_term).bind(None, sigma=sigma)
    except TypeError:
        raise ValueError(
            "the term profiles σ (sigmas='profile'), so make_term must accept "
            "make_term(mask, sigma=...): the held-out fold is scored at the "
            "training fold's ŝ, which cv_task passes as `sigma`."
        ) from None
    return lambda mask: make_term(mask, sigma=sigma)


def cv_task(
    setting,
    k,
    fold,
    *,
    fit_kwargs,
    make_term,
    init=None,
    groups=None,
    unit_scale=None,
    fit_ft=None,
    score_ft=None,
    dtype="float64",
    fit_options=None,
):
    """Fit on the training points of fold ``k`` and score the held-out points.

    Parameters
    ----------
    setting : float or JSON-friendly
        The hyperparameter value (e.g. a regularization weight λ).
    k : int
        The held-out fold label (a value in ``fold``).
    fold : (N,) int array
        The fold label of every point, e.g. from
        [`dartboard_folds`][virgil.radio.dartboard_folds]; the caller loops over
        folds and settings.
    fit_kwargs : callable
        ``fit_kwargs(setting)`` returns the mask-independent arguments of
        [`fit`][virgil.fitting.fit] (``model``, ``priors``, ``data=()``,
        ``regularizers=...``). Vary the setting through array leaves (a
        regularizer's weight, a prior's scale), not static structure, so
        every setting reuses one compilation.
    make_term : callable
        ``make_term(mask)``: the likelihood term of the points where ``mask``
        is true (fitted on the training mask, scored on the held-out one);
        pass ``data=()`` in ``fit_kwargs``, or the held-out points leak into
        the fit. Same function for every task. A term that profiles σ is also
        called as ``make_term(mask, sigma=ŝ_train)``.
    init : dict, optional
        Starting values for the fit, the same for every task.
    groups : (N,) int array, optional
        A label per point (uv annulus, spectral window): the record breaks the
        held-out sums down by group. Not with antenna gains, which the points
        of a fold share.
    unit_scale : callable, optional
        ``unit_scale(values)`` returns the fitted values with every error
        scale set to 1, for the raw χ²; ``chi2`` is ``None`` without it. A
        term that profiles σ ignores it: its ``chi2`` is always filled, at
        ``sigma=1``.
    fit_ft, score_ft : dict, optional
        [`set_ft_defaults`][virgil._geometry.set_ft_defaults] settings in force
        while fitting and scoring (``chi2="auto"`` terms stay direct unless you
        set ``toeplitz_min_points``). Keep them the same in every task of a
        process: they are read when a function is first traced.
    dtype : {"float64", "float32"}, optional
        Precision of the fit and the scoring.
    fit_options : dict, optional
        Further arguments of ``fit`` (``method``, ``max_steps``, ...).

    Raises
    ------
    ValueError
        If the term profiles σ (``sigmas="profile"``, no fixed ``sigma``) and
        ``make_term`` does not accept a ``sigma`` keyword. (A ddid with no
        training rows is scored at s = 1.)

    Returns
    -------
    dict
        JSON-friendly record: ``setting``, ``fold``, ``score`` (−ln L of the
        held-out points; antenna gains are solved anew on them, under their
        priors), ``chi2`` (raw, s = 1, of the data rows), ``n_test``, ``n_train``,
        ``loss``, ``converged``, ``steps``, ``stop``, ``sigma_train`` (the training
        fold's ŝ, for a profiled term; else ``None``), and with ``groups``
        ``group_labels``, ``group_score``, ``group_chi2``, ``group_n``.
    """
    fold = onp.asarray(fold)
    n = fold.size
    train, test = fold_masks(fold, k)
    options = dict(fit_options or {})
    # deliberate: fits stay direct under chi2="auto" (a precompute per fold)
    with _ft({"toeplitz_min_points": float("inf"), **(fit_ft or {})}):
        train_term = make_term(train)
        # antenna gains add one prior row per solved amplitude and phase
        gain_index = getattr(train_term, "gain_index", None)
        n_prior = 0 if gain_index is None else 2 * math.prod(gain_index)
        if n_prior and groups is not None:
            raise ValueError("groups are not defined with antenna gains.")
        profiled = (
            getattr(getattr(train_term, "nuisance", None), "sigmas", None)
            == "profile"
            and getattr(train_term, "sigma_fixed", None) is None
        )
        if profiled:  # fail before the long fit, not after it
            _with_sigma(make_term, None)
        result = fit(
            **fit_kwargs(setting),
            likelihoods=[train_term],
            init=init,
            dtype=dtype,
            **options,
        )
    values = result.values
    sigma_train = None
    if profiled:
        # Score the held-out fold at the training fold's ŝ, never its own.
        sigma_train = onp.asarray(train_term.sigma_hat(values))
        make_fold = _with_sigma(make_term, sigma_train)
        make_raw = _with_sigma(make_term, onp.ones_like(sigma_train))
    else:
        make_fold = make_raw = make_term
    ft_key = tuple(sorted((score_ft or {}).items()))

    def evaluate(term, vals):
        with run_in(dtype):
            residual, log_norm = _evaluate(term, vals, ft_key)
        return onp.asarray(residual), float(log_norm)

    with _ft(score_ft):
        held_out = make_fold(test)
        if profiled and getattr(held_out, "sigma_fixed", None) is None:
            raise ValueError(
                "make_term(mask, sigma=...) returned a term that still "
                "profiles σ: it must fix the error scales at `sigma`."
            )
        residual, log_norm = evaluate(held_out, values)
        n_data = residual.size - n_prior
        if n_data % n:
            raise ValueError(
                f"the term returned {n_data} data residuals for {n} "
                "points; they must be whole blocks of N."
            )
        r2 = float(onp.sum(residual.astype(onp.float64) ** 2))
        raw = None
        if profiled:
            raw_residual, _ = evaluate(make_raw(test), values)
            raw_residual = raw_residual[:n_data]
            raw = float(onp.sum(raw_residual.astype(onp.float64) ** 2))
        elif unit_scale is not None:
            raw_residual, _ = evaluate(held_out, unit_scale(values))
            raw_residual = raw_residual[:n_data]
            raw = float(onp.sum(raw_residual.astype(onp.float64) ** 2))
        record = {
            "setting": _jsonable(setting),
            "fold": int(k),
            "score": 0.5 * r2 + log_norm,
            "chi2": raw,
            "sigma_train": None
            if sigma_train is None
            else _jsonable(sigma_train),
            "n_test": int(test.sum()),
            "n_train": int(train.sum()),
            "loss": float(result.info["loss"]),
            "converged": result.info["converged"],
            "steps": int(result.info["steps"]),
            "stop": result.info["stop"],
        }
        if groups is not None:
            groups = onp.asarray(groups)
            labels, ids = onp.unique(groups[test], return_inverse=True)
            # A group's normalization is that of the term on its points only.
            group_norm = onp.zeros(len(labels))
            if getattr(held_out, "has_log_norm", False):
                for i, label in enumerate(labels):
                    _, group_norm[i] = evaluate(
                        make_fold(test & (groups == label)), values
                    )
            # Points outside the held-out fold have zero residual.
            residual_test = residual.reshape(-1, n)[:, test]
            sums = _sums(residual_test, test.sum(), labels, ids)
            raw_sums = [None] * len(labels)
            if raw is not None:
                raw_sums = _sums(
                    raw_residual.reshape(-1, n)[:, test],
                    test.sum(),
                    labels,
                    ids,
                )
            record.update(
                group_labels=_jsonable(labels),
                group_score=_jsonable(0.5 * sums + group_norm),
                group_chi2=_jsonable(raw_sums),
                group_n=_jsonable(onp.bincount(ids, minlength=len(labels))),
            )
    return record


def cross_validate(settings, n_folds, fold, **task_kwargs):
    """Run every (setting, fold) in this process and aggregate the records.

    ``task_kwargs`` are those of [`cv_task`][virgil.crossval.cv_task] after
    ``setting``, ``k`` and ``fold``. ``init`` may also be a function of the
    setting. ``aggregate`` options (``larger_is_simpler``) go in a
    ``aggregate_options`` dict.

    Returns
    -------
    dict
        [`aggregate`][virgil.crossval.aggregate]'s summary, with the records
        under ``"records"``.
    """
    options = task_kwargs.pop("aggregate_options", {})
    init = task_kwargs.pop("init", None)
    with _float32_warned_once():
        records = [
            cv_task(
                s,
                k,
                fold,
                init=init(s) if callable(init) else init,
                **task_kwargs,
            )
            for s in settings
            for k in range(n_folds)
        ]
    return {**aggregate(records, **options), "records": records}


def save_record(record, path):
    """Write one task's record as JSON."""
    with open(path, "w") as f:
        json.dump(record, f)


def load_records(paths):
    """Read records from JSON files holding a record or a list of them."""
    records = []
    for path in paths:
        with open(path) as f:
            loaded = json.load(f)
        records.extend(loaded if isinstance(loaded, list) else [loaded])
    return records


def aggregate_files(paths, **options):
    """[`aggregate`][virgil.crossval.aggregate] the records in JSON files."""
    return aggregate(load_records(paths), **options)


def aggregate(records, larger_is_simpler=True):
    """Combine the records of every (setting, fold) into the CV curve.

    Parameters
    ----------
    records : sequence of dict
        Records of [`cv_task`][virgil.crossval.cv_task] covering each
        (setting, fold) pair exactly once.
    larger_is_simpler : bool, optional
        Whether a larger setting is the more regularized (the default, for a
        penalty weight λ), for the one-standard-error choice.

    Returns
    -------
    dict
        ``settings`` (sorted when all numbers, else in order of appearance),
        ``folds``; ``fold_scores`` of shape ``(n_settings, n_folds)``;
        ``score`` (the sum over folds), ``mean`` and ``sd`` (over folds, ``ddof
        = 1``), ``se`` (``sd/√n_folds``); ``chi2``, the raw χ² summed over folds
        (NaN for a setting missing it in any fold, ``None`` if absent
        altogether); ``best`` (index of the smallest mean; a setting whose mean is NaN ranks
        last, with a warning),
        ``one_se`` (index of the most regularized setting whose fold-by-fold
        score differences from the best have a mean within one standard error
        of zero; folds of different sizes cancel in the differences, not in
        ``se``). Settings with an unconverged fit are skipped, and ``best`` is
        returned if none is left, converged or not. A converged setting that
        fails badly in one fold has a large standard error and so can still be
        chosen. ``edge`` is true if either is the first or
        last of a numeric grid; and, with groups, ``groups`` (labels) and
        ``group_score``, ``group_chi2`` and ``group_n`` of shape
        ``(n_settings, n_groups)`` summed over folds, with ``group_best``,
        the index of each group's smallest score (-1 for a group whose
        scores are all NaN). A group's curve can differ
        from the total: it shows which part of the data prefers which setting.
        Without a numeric grid, ``one_se`` and ``edge`` are ``None``.
        ``n_unconverged`` is the number of records whose fit has ``converged``
        false; a record whose ``converged`` is missing or ``None`` counts as
        converged. They stay in every score, and a warning names the first ten.

    Raises
    ------
    ValueError
        If there are no records, records are missing or duplicated, or every
        setting has a NaN score.
    """
    records = list(records)
    if not records:
        raise ValueError("no records.")
    keys = {}
    for r in records:
        keys.setdefault(json.dumps(r["setting"]), r["setting"])
    settings = list(keys.values())
    numeric = all(
        isinstance(s, Real) and not isinstance(s, bool) for s in settings
    )
    if numeric:
        settings.sort()
    folds = sorted({r["fold"] for r in records})
    index = {json.dumps(s): i for i, s in enumerate(settings)}
    find = {f: j for j, f in enumerate(folds)}
    # Sums run in a fixed order, so the result does not depend on file order.
    records.sort(key=lambda r: (index[json.dumps(r["setting"])], r["fold"]))
    shape = (len(settings), len(folds))
    scores = onp.full(shape, onp.nan)
    chi2 = onp.full(shape, onp.nan)
    seen = set()
    unconverged = []
    ok = onp.ones(len(settings), dtype=bool)  # every fold converged
    for r in records:
        i, j = index[json.dumps(r["setting"])], find[r["fold"]]
        converged = r.get("converged")  # absent from older saved records
        if converged is not None and not converged:
            unconverged.append((r["setting"], r["fold"]))
            ok[i] = False
        if (i, j) in seen:
            raise ValueError(
                f"duplicate record for setting {r['setting']!r}, fold "
                f"{r['fold']}."
            )
        seen.add((i, j))
        scores[i, j] = r["score"]
        chi2[i, j] = onp.nan if r["chi2"] is None else r["chi2"]
    if len(seen) != scores.size:
        missing = [
            (settings[i], folds[j])
            for i in range(shape[0])
            for j in range(shape[1])
            if (i, j) not in seen
        ]
        raise ValueError(f"missing (setting, fold) records: {missing}.")
    mean = scores.mean(axis=1)
    sd = (
        scores.std(axis=1, ddof=1)
        if len(folds) > 1
        else onp.full(len(settings), onp.nan)
    )
    se = sd / math.sqrt(len(folds))
    bad = onp.isnan(mean)
    if bad.all():
        raise ValueError("every setting has a NaN score.")
    if bad.any():
        warnings.warn(
            f"NaN scores for settings {[settings[i] for i in onp.flatnonzero(bad)]}"
            "; ranked last.",
            stacklevel=2,
        )
    if unconverged:
        shown = ", ".join(f"({s!r}, {f})" for s, f in unconverged[:10])
        more = len(unconverged) - 10
        warnings.warn(
            f"{len(unconverged)} of {len(records)} fits did not converge "
            f"(setting, fold): {shown}{f' and {more} more' if more > 0 else ''}"
            "; their scores are averaged in unchanged and may be badly wrong. "
            "To fix, refit those folds from a different start (``init``), or "
            "with more steps if they hit the limit.",
            stacklevel=2,
        )
    best = int(onp.nanargmin(mean))
    out = {
        "settings": settings,
        "folds": folds,
        "fold_scores": scores,
        "score": scores.sum(axis=1),
        "mean": mean,
        "sd": sd,
        "se": se,
        "chi2": None if onp.isnan(chi2).all() else chi2.sum(axis=1),
        "best": best,
        "one_se": None,
        "edge": None,
        "n_unconverged": len(unconverged),
    }
    if numeric:
        # Paired by fold: what every setting shares in a fold (its size, its
        # hard points) cancels.
        with onp.errstate(invalid="ignore"):  # inf - inf
            diff = scores - scores[best]
            tol = (
                diff.std(axis=1, ddof=1) / math.sqrt(len(folds))
                if len(folds) > 1
                else 0.0  # one fold: no standard error
            )
            near = diff.mean(axis=1) <= tol
        near[best] = True
        within = onp.flatnonzero(near & ok)
        if not within.size:
            within = onp.array([best])
        # settings is sorted: the most regularized is an end of ``within``.
        one_se = int(within[-1] if larger_is_simpler else within[0])
        out["one_se"] = one_se
        last = len(settings) - 1
        out["edge"] = bool({best, one_se} & {0, last})
    if "group_labels" in records[0]:
        out.update(_group_curves(records, index, find, shape[0]))
    return out


# deliberate: sums the per-fold group scores into per-setting, per-group tables and picks each group's best setting
def _group_curves(records, index, find, n_settings):
    labels = sorted({g for r in records for g in r["group_labels"]})
    col = {g: i for i, g in enumerate(labels)}
    score = onp.zeros((n_settings, len(labels)))
    chi2 = onp.zeros((n_settings, len(labels)))
    count = onp.zeros((n_settings, len(labels)), dtype=int)
    has_chi2 = any(
        c is not None for r in records for c in r["group_chi2"] or ()
    )
    for r in records:
        i = index[json.dumps(r["setting"])]
        for g, s, c, m in zip(
            r["group_labels"],
            r["group_score"],
            r["group_chi2"] or [None] * len(r["group_labels"]),
            r["group_n"],
        ):
            score[i, col[g]] += s
            chi2[i, col[g]] += onp.nan if c is None else c
            count[i, col[g]] += m
    return {
        "groups": labels,
        "group_score": score,
        "group_chi2": chi2 if has_chi2 else None,
        "group_n": count,
        "group_best": onp.where(
            onp.isnan(score).all(axis=0),
            -1,
            onp.argmin(onp.where(onp.isnan(score), onp.inf, score), axis=0),
        ),
    }
