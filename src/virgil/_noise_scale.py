"""The structure of the noise-scale model: noise groups and the white problem.

Each dataset's covariance is ``Σ_g s_g² W_g`` (the *white part*, in noise
groups g) plus Gaussian nuisance components with stated widths, which never
scale. This module holds the groups (`NoiseGroups`) and splits a model's
residuals into the white residual and the nuisance columns (`white_problem`).
"""

import warnings
from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as np
import numpy as onp
from scipy import sparse
from scipy.sparse.linalg import lsqr

from ._linear import arrow_problem, arrow_solve, arrow_split
from ._deprecate import external_stacklevel
from ._precision import cast_tree, run_in
from .likelihood import _prediction_and_errors, whitened_residuals
from ._residuals import layout, white_blocks
from .observables import FluxSpectrum


class NoiseGroups(NamedTuple):
    """Noise groups over the data rows of a white residual vector.

    ``labels`` name the groups (never positions), ``rows[g]`` are group g's
    indices into the data rows (periodic-penalty rows are not data rows), and
    ``n[g]`` is its number of independent data. A group is a union of whole
    correlation units. They partition ``range(total)``.
    """

    labels: tuple
    rows: tuple
    n: tuple

    @property
    def total(self):
        """The number of data rows."""
        return int(sum(len(r) for r in self.rows))

    def check(self):
        """Raise a RuntimeError unless the groups partition the data rows
        and have unique labels."""
        if not len(self.labels) == len(self.rows) == len(self.n):
            raise RuntimeError("The noise groups' labels, rows and n differ.")
        if len(set(self.labels)) != len(self.labels):
            raise RuntimeError(f"Duplicate noise group labels {self.labels}.")
        rows = (
            onp.concatenate([onp.asarray(r, int) for r in self.rows])
            if self.rows
            else onp.zeros(0, int)
        )
        if not onp.array_equal(onp.sort(rows), onp.arange(rows.size)):
            raise RuntimeError(
                "The noise groups do not partition the data rows: "
                f"{rows.size} indices, {onp.unique(rows).size} distinct."
            )
        return self

    @classmethod
    def pooled(cls, groups):
        """One `NoiseGroups` over the concatenated data rows of several
        datasets: groups of the same label are joined."""
        merged, start = {}, 0
        for g in groups:
            g.check()
            for label, rows, n in zip(g.labels, g.rows, g.n, strict=True):
                rows_, n_ = merged.setdefault(label, ([], 0))
                rows_.append(onp.asarray(rows, int) + start)
                merged[label] = (rows_, n_ + n)
            start += g.total
        return cls(
            tuple(merged),
            tuple(onp.concatenate(r) for r, _ in merged.values()),
            tuple(n for _, n in merged.values()),
        ).check()


class WhiteProblem(NamedTuple):
    """``x`` is the white residual on the data rows at ``s = 1``. ``nuisance``
    maps a name to the `ArrowProblem` of a Gaussian component: ``"gains"``
    (which may span groups; its ``x`` covers the gain rows), ``"phi"`` (closure
    offsets) or an extras kind (a `FluxSpectrum` or `DifferentialPhase`).
    ``rows`` maps each name to its indices into ``x`` (``x[rows[k]]`` is
    ``nuisance[k].x``). ``groups`` is ``data.noise_groups("kind")``.
    """

    x: jax.Array
    nuisance: dict
    rows: dict
    groups: NoiseGroups


def white_problem(model, data, **noise):
    """Split ``model``'s residuals on one ``OIData`` into the white part and
    the Gaussian nuisance columns, as `NoiseGroups` and `ArrowProblem`s.

    ``**noise`` are the error terms of
    [`whitened_residuals`][virgil.likelihood.whitened_residuals].
    """
    prediction, errors, values, gain_terms, offset_terms = (
        _prediction_and_errors(model, data, noise)
    )
    problems = {}

    def whiten_extra(name, block, prediction, values, errors):
        flux = isinstance(block, FluxSpectrum)
        if block.data().size and (
            flux
            or getattr(block, "prior_width", None) is not None
            or getattr(block, "modes", None) is not None
            or getattr(block, "scale_sd", None) is not None
        ):
            args = (
                (prediction, values, errors) if flux else (prediction, values)
            )
            problem = block.marginal_problem(*args)
            problems[name] = (block.kind, problem)
            return problem.x, errors
        return block.whiten(prediction, values, errors)

    blocks, found = white_blocks(
        data,
        prediction,
        values,
        errors,
        gain_terms,
        offset_terms,
        whiten_extra,
    )
    parts, where, start = [], {}, 0
    for name, block in blocks.items():
        parts.append(block.x)
        where[name] = onp.arange(start, start + block.x.shape[0])
        start += block.x.shape[0]

    nuisance = {key: arrow_problem(*n[1:]) for key, n in found.items()}
    rows = {
        key: onp.concatenate([where[name] for name in n.members])
        for key, n in found.items()
    }
    for name, (kind, problem) in problems.items():
        key = f"{kind}#{name[6:-1]}" if kind in nuisance else kind
        nuisance[key], rows[key] = problem, where[name]
    x, groups = np.concatenate(parts), data.noise_groups("kind")
    if x.shape[0] != groups.total:
        raise RuntimeError(
            f"The white residual has {x.shape[0]} rows, but the noise groups "
            f"cover {groups.total}."
        )
    return WhiteProblem(x, nuisance, rows, groups)


_EM_TOL, _NEWTON_TOL = 1e-3, 1e-13


def group_scales(problem, groups=None, dense=None, flat=None, prior=None):
    """Noise scale ŝ_g of each group of a `WhiteProblem`.

    Solves ``β_g r2_g(β) + γ_g(β) = N_g``, ``β_g = 1/s_g²``, with the
    nuisance and flat coefficients re-solved at each β (REML for several
    variance components). EM steps, then Newton steps in ln β.
    Source: Harville (1977), [references](../references.md#harville1977);
    Patterson & Thompson (1971), [references](../references.md#patterson1971);
    MacKay (1992), [references](../references.md#mackay1992).

    The latents ``dense`` stay at the MAP they were fitted at, as in MacKay's
    update, so one call is not the evidence maximum (it can be 2-45% off):
    refit at ŝ and call again until ŝ settles. Do not apply the scales when
    ``converged`` is False.

    Parameters
    ----------
    problem : WhiteProblem
        The white residual, its Gaussian nuisance columns and the groups.
    groups : NoiseGroups, optional
        Default ``problem.groups``.
    dense : array-like, optional
        ``(n, n_z)`` whitened Jacobian of Gaussian-prior latents at their MAP.
    flat : array-like, optional
        ``(n, p)`` whitened columns of the flat (unpriored) parameters.
    prior : array-like, optional
        ``(m, n_z)`` Jacobian of the probabilistic regularizers of the
        latents: their prior precision is ``I + priorᵀprior``.

    Returns
    -------
    dict
        ``chi2_total`` and ``n_total`` (raw, at the quoted errors), ``groups``
        (per label ``chi2``, ``n``, ``gamma``, ``n_minus_gamma``, ``s``,
        ``s_se``), ``n_flat``, ``converged``, ``iterations``, ``residual``.
        A group's ``chi2`` is ``r2_g`` at s = 1 (nuisances and flat columns
        fitted out), so it need not sum to ``chi2_total``. ``s_se =
        s/√(2(N−γ))`` ignores the β-dependence of γ and the coupling between
        groups, so it is too small when nuisances or flat columns take much
        of a group (0.8-1.0 of the exact value).
        A group whose ``n_minus_gamma`` falls under 1 during the solve is held
        at ``s = 1`` (``s_se`` NaN), with a warning giving that value; its
        reported ``gamma`` and ``n_minus_gamma`` are those at ``s = 1``, which
        can be well over 1.
    """
    groups = (problem.groups if groups is None else groups).check()
    with run_in("float64"):
        args = cast_tree((problem, dense, flat, prior), "float64")
        return _group_scales(args[0], groups, *args[1:])


def _orthogonal(problem):
    """``problem`` with each block's columns rotated to be orthogonal
    (``Ũ Ũᵀ`` unchanged), so that very wide, collinear columns do not swamp
    ``s² I`` in the Gram sums."""
    n_row, n_mode = problem.local.shape[1:]
    if n_row == 0 or n_mode < 2:
        return problem
    u, sv, _ = np.linalg.svd(problem.local, full_matrices=False)
    return arrow_problem(
        problem.x, problem.rows, u * sv[:, None, :], problem.spanning
    )


# Cuts on the singular values of the unit flat columns, relative to the
# largest: below ``_FLAT_CUT`` a direction is not counted, and below ``_WEAK``
# a counted one is reported as unsafe. Closing triangles removes the rounding
# noise. A phase operator has none to close: on the simulated AMI record in
# float32 the unseen shift of a 1.3 mas disk stayed below 4e-4.
# ``_WEAK_OPERATOR`` is an empirical limit, not a bound: a 0.3 mas disk
# reaches 4e-3, with no warning.
_FLAT_CUT, _WEAK, _WEAK_OPERATOR = 1e-9, 1e-6, 1e-3


def _unit_svd(columns, floor):
    """Left singular vectors and values of the unit ``columns``.

    A column of norm at most ``floor`` is rounding noise, not a parameter. The
    others are normalized, so that one in small units (per metre) does not
    decide, through the relative cut on the singular values, which of the rest
    survive.
    """
    norms = np.linalg.norm(columns, axis=0)
    keep = onp.asarray(norms > floor)
    if not keep.any():
        return columns[:, :0], onp.zeros(0)
    unit = columns[:, keep] / norms[keep]
    u, sv, _ = np.linalg.svd(unit, full_matrices=False)
    return u, onp.asarray(sv)


def _flat_basis(columns, floor):
    """Orthonormal basis of the span of ``columns``, whatever their units."""
    u, sv = _unit_svd(columns, floor)
    return u[:, sv > _FLAT_CUT * sv[0]] if sv.size else u


def closed_triangles(data):
    """``data`` with (u, v) moved to the nearest values that close.

    Stored coordinates close around a triangle only to their precision, so a
    common shift of the sources, which closure phases cannot see, looks faintly
    visible. For the Jacobian of the flat columns only: the model, residuals
    and other columns keep the stored coordinates. Data without closure phases
    are returned as they are.
    Source: virgil's own step (design/noise_scale_register.md).
    """
    if not data.cp_flag or data.i_cps1 is None:
        return data
    legs = [onp.asarray(i) for i in (data.i_cps1, data.i_cps2, data.i_cps3)]
    n = legs[0].size
    sign = onp.repeat([1.0, 1.0, -1.0], n)
    index = (onp.tile(onp.arange(n), 3), onp.concatenate(legs))
    closure = sparse.csr_matrix((sign, index), shape=(n, data.u.size))

    def close(x):
        x = onp.asarray(x, float)
        # LSQR from zero gives the least-norm correction.
        fix = lsqr(closure, closure @ x, atol=1e-15, btol=1e-15)[0]
        return np.asarray(x - fix, dtype=data.u.dtype)

    return eqx.tree_at(
        lambda d: (d.u, d.v), data, (close(data.u), close(data.v))
    )


def flat_basis(columns, floor, datasets, caller, size=None):
    """`_flat_basis` of the free parameters' columns, computed on
    `closed_triangles` data, warning where the count may still be wrong.

    ``size`` (n,) divides the rows, and so the rounding noise in them, while
    the columns are counted: scaling rows does not change the rank, and one
    steep row (a phase at a visibility null) then hides no column.
    """
    if size is not None:
        columns = columns / size[:, None]
    u, sv = _unit_svd(columns, floor)
    counted = sv > _FLAT_CUT * sv[0] if sv.size else sv > 0
    operator = any(d.phi_mat is not None for d in datasets)
    weak = _WEAK_OPERATOR if operator else _WEAK
    if onp.any(counted & (sv < weak * sv[:1])):
        warnings.warn(
            f"{caller}: the data may barely see some combination of the free "
            "parameters, such as a common shift of all the sources, so the "
            "scale may be miscounted. Fix one component's position, or "
            "another degenerate parameter.",
            stacklevel=external_stacklevel(),
        )
    u = u[:, counted]
    return u if size is None else np.linalg.qr(u * size[:, None])[0]


def warn_flipped_phases(model, data, scale, caller, reference):
    """Warn if the closure phases are far from ``model``, as when 180° out.

    Correlated closure phases add periodic-penalty rows after their
    independent combinations. The noise groups leave these out, and the
    independent rows see only the sine of the phase error, so the noise scale
    ``scale`` cannot show a flip. ``model`` and ``data`` are float64.
    """
    if layout(data)[1].penalty is None:
        return
    # deliberate: at error σ a phase 180° out adds 4/σ² to the penalty rows
    # and a good one about 3σ²/4, so 2 per phase tells them apart for σ up to
    # about 1 rad. σ is the larger of the quoted and rescaled errors: errors
    # quoted too small are what ŝ measures, not a flip, while ŝ < 1 also comes
    # from sin Δ saturating at large σ. Closure-offset widths are stated, so
    # they are not scaled, and count here even with ``scale_penalty=False``.
    with run_in("float64"):
        scaled = data.with_error_scale({"phi": max(scale, 1.0)})
        start, stop = layout(scaled)[1].penalty
        n_phi = stop - start
        rows = whitened_residuals(model, scaled)[start:stop]
        offsets = scaled.phase_offsets
        if offsets is not None and not offsets.scale_penalty:
            sigma = scaled.d_phi
            rows = rows * sigma / np.hypot(sigma, offsets.marginal_std())
        left_out = float(np.sum(rows**2))
    if left_out > 2 * n_phi:
        warnings.warn(
            f"{caller}(): closure phases are far from {reference}, which the "
            f"noise scales do not count (penalty χ² = {left_out:.3g} for "
            f"{n_phi} phases at the larger of the quoted and rescaled errors). "
            "Check for phases 180 degrees out; a very strong signal can also "
            "do this.",
            stacklevel=external_stacklevel(),
        )


def _group_scales(problem, groups, dense, flat, prior):
    x = np.asarray(problem.x, float)
    n, k = x.shape[0], len(groups.labels)
    if groups.total != n:
        raise RuntimeError(
            f"The white residual has {n} rows, but the noise groups cover "
            f"{groups.total}."
        )
    n_g = onp.asarray(groups.n, float)
    gidx = onp.empty(n, int)
    for g, rows in enumerate(groups.rows):
        gidx[onp.asarray(rows, int)] = g
    splits = [
        (onp.asarray(problem.rows[key], int), p)
        for key, p in problem.nuisance.items()
        if p.x.shape[0]
    ]
    splits = [(r, arrow_split(_orthogonal(p), gidx[r], k)) for r, p in splits]
    zero = np.zeros((n, 0))
    dense = zero if dense is None else np.asarray(dense, float)
    n_z = dense.shape[1]
    flat = np.asarray(zero if flat is None else flat, float)
    if flat.size:
        # A column is invisible if a unit step of its parameter moves the
        # residual by under 1e-12 of an error bar.
        flat = _flat_basis(flat, 1e-12 * n**0.5)
    else:
        flat = flat.reshape(n, 0)
    if prior is not None:
        prior = np.asarray(prior, float)
        if prior.ndim != 2 or prior.shape[1] != n_z:
            raise ValueError(
                f"prior must have shape (m, {n_z}), got {prior.shape}."
            )
        root = np.linalg.cholesky(np.eye(n_z) + prior.T @ prior)
        dense = np.linalg.solve(root, dense.T).T
    if n_z:
        # Orthogonal columns, clear of the flat ones: the same γ and r2, and
        # one very large column (closure phases at a visibility null) cannot
        # make the Gram matrix indefinite by rounding. Cholesky does not mind
        # the columns' sizes, only the angles between them.
        for _ in range(2):  # the second pass removes the first's rounding
            dense = dense - flat @ (flat.T @ dense)
        u, sv, _ = np.linalg.svd(dense, full_matrices=False)
        dense = u * sv
        n_z = dense.shape[1]
    cols = np.concatenate([dense, flat], axis=1)
    pi = np.diag((np.arange(cols.shape[1]) < n_z).astype(float))
    v = np.concatenate([x[:, None], cols], axis=1)

    def solve(beta):
        """``(r2, γ, χ²_total)`` at ``β`` (nuisances, flat re-solved)."""
        b = np.asarray(beta[gidx])
        gv = v
        lev = np.zeros(k)
        for rows, split in splits:
            r, lv = arrow_solve(split, np.asarray(beta), v[rows])
            gv, lev = gv.at[rows].set(r), lev + lv
        gx, gc = gv[:, 0], gv[:, 1:]
        chi2 = float(x @ (b * gx))
        if not cols.shape[1]:
            return (
                onp.bincount(gidx, onp.asarray(gx) ** 2, k),
                onp.asarray(lev),
                chi2,
            )
        s = pi + cols.T @ (b[:, None] * gc)
        s = 0.5 * (s + s.T)
        chol = np.linalg.cholesky(s)
        if flat.shape[1]:
            sf = s[n_z:, n_z:]
            delta = np.linalg.solve(sf, flat.T @ (b * gx))
            gx = gx - gc[:, n_z:] @ delta
        w = np.linalg.solve(chol, gc.T).T
        lev = lev + beta * onp.bincount(gidx, onp.asarray(w**2).sum(1), k)
        return (
            onp.bincount(gidx, onp.asarray(gx) ** 2, k),
            onp.asarray(lev),
            chi2,
        )

    r2_1, gam_1, chi2_raw = solve(onp.ones(k))
    for g, label in enumerate(groups.labels):
        if not onp.isfinite(r2_1[g]) or r2_1[g] <= 0:
            raise ValueError(
                f"Noise group {label!r} has r2 = {r2_1[g]} at s = 1: "
                "no scale can be estimated."
            )

    # groups whose scale the data do not determine: held at 1
    fixed = onp.zeros(k, bool)

    def state(beta):
        r2, gam = solve(beta)[:2]
        dof = n_g - gam
        if onp.any(dof[~fixed] <= 0):
            bad = groups.labels[
                int(onp.argmin(onp.where(fixed, onp.inf, dof)))
            ]
            raise ValueError(
                f"Noise group {bad!r} has no degrees of freedom left "
                "(N - gamma <= 0)."
            )
        h = onp.where(fixed, 0.0, beta * r2 + gam - n_g)
        return r2, gam, h, onp.max(onp.abs(h) / onp.where(fixed, 1.0, dof))

    def em(beta, r2, gam):
        return onp.where(fixed, 1.0, n_g / (r2 + gam / beta))

    def attempt(beta):
        """``state(beta)``, or None where it is singular or not finite."""
        try:
            out = state(beta)
        except (ValueError, onp.linalg.LinAlgError):
            return None
        return out if onp.isfinite(out[3]) else None

    def estimate():
        beta = onp.where(fixed, 1.0, n_g / r2_1)
        r2, gam, h, res = state(beta)
        n_em = n_newton = 0
        stuck = False  # an EM step failed too: the maximum is at s = 0
        while res > _EM_TOL and n_em < 1000 and not stuck:
            trial = em(beta, r2, gam)
            new = attempt(trial)
            stuck = new is None
            if not stuck:
                beta, (r2, gam, h, res), n_em = trial, new, n_em + 1
        eps = 1e-6
        while res > _NEWTON_TOL and n_newton < 50 and not stuck:
            n_newton += 1
            new = None
            try:
                jac = onp.empty((k, k))
                for j in range(k):
                    up, dn = beta.copy(), beta.copy()
                    up[j] *= onp.exp(eps)
                    dn[j] *= onp.exp(-eps)
                    jac[:, j] = (state(up)[2] - state(dn)[2]) / (2 * eps)
                jac[fixed], jac[:, fixed] = 0.0, 0.0
                jac[fixed, fixed] = 1.0
                trial = beta * onp.exp(onp.linalg.solve(jac, -h))
                new = attempt(trial)
            except (ValueError, onp.linalg.LinAlgError):
                pass
            if new is None or not new[3] < res:
                # Newton failed or raised max|h|: take an EM step instead
                trial = em(beta, r2, gam)
                new = attempt(trial)
                if new is None:
                    break
            beta, (r2, gam, h, res) = trial, new
        return beta, r2, gam, res, n_em + n_newton

    beta, r2, gam, res, iterations = estimate()
    # s² = r2 / (N − γ): under one effective degree of freedom there is less
    # than one datum's worth of information on the scale.
    while onp.any(low := ~fixed & (n_g - gam < 1.0)):
        for g in onp.flatnonzero(low):
            warnings.warn(
                f"Noise group {groups.labels[g]!r} has under one effective "
                f"degree of freedom (N - gamma = {n_g[g] - gam[g]:.2g}), so "
                "the data do not determine its error scale: 1 is used, and "
                "its errors stay as quoted.",
                stacklevel=external_stacklevel(),
            )
        fixed |= low
        beta, r2, gam, res, iterations = estimate()
    converged = bool(res <= _NEWTON_TOL)
    if not converged:
        warnings.warn(
            f"Noise scales did not converge (residual {res:.2e} after "
            f"{iterations} EM and Newton steps).",
            stacklevel=3,
        )
    s = 1.0 / onp.sqrt(beta)
    dof = n_g - gam
    if not (onp.all(onp.isfinite(s)) and onp.all(s > 0)):
        bad = [lab for lab, v in zip(groups.labels, s) if not v > 0]
        raise ValueError(f"Non-positive or non-finite noise scale in {bad}.")
    report = {
        "chi2_total": chi2_raw,
        "n_total": int(sum(groups.n)),
        "groups": {
            label: {
                "chi2": float(r2_1[g]),
                "n": int(groups.n[g]),
                "gamma": float(gam[g]),
                "n_minus_gamma": float(dof[g]),
                "s": float(s[g]),
                "s_se": float(
                    "nan" if fixed[g] else s[g] / onp.sqrt(2 * dof[g])
                ),
            }
            for g, label in enumerate(groups.labels)
        },
        "n_flat": int(flat.shape[1]),
        "converged": converged,
        "iterations": iterations,
        "residual": float(res),
    }
    if onp.any(s > 2):
        warnings.warn(
            f"Noise scale s = {onp.max(s):.2f} > 2 (raw chi2/N = "
            f"{chi2_raw / report['n_total']:.3g}): that means a failed model "
            "or calibration problem, not a noise fix.",
            stacklevel=3,
        )
    return report
