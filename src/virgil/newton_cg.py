"""Truncated Newton-CG for entropy-regularized positive-image fits.

Minimizes ``J(f) = data(f) + (w/F) Σ [f ln(f/q) − f + q]`` over a positive
image ``f`` (``n`` pixels, total flux ``F``, entropy weight ``w``, prior
level ``q``, default ``F/n``). The data term is a JAX objective with its
gradient and Hessian-vector product, so no Hessian is ever formed.

Each step solves the Newton system in the scaled variables (``X =
diag √f``, step ``df = 2Xδ``): matrix ``4 X H_d X + (4w/F) I`` and right side ``−2 X g``, by
preconditioned CG on the device (one ``lax.while_loop``), with the
preconditioner ``1/(4 f_i H_ii + 4w/F)``. The CG tolerance follows the
Eisenstat–Walker forcing term, loose early and tight late, floored at
``cg_tol``. The step is cut back to stay inside the positive orthant
(fraction to boundary 0.9) and by Armijo backtracking.

Two optional speed-ups, both with the same optimum:

- ``line_search="quadratic"``: for a data term quadratic in ``f`` with the
  nuisances fixed, ``data(f + α d)`` and its gradient follow from one product
  ``H_d d``, so backtracking costs no value-and-gradient call; an exact
  refresh every ``refresh`` accepted steps removes drift.
- ``cg_precision="float32"``: the Hessian-vector products inside CG run in
  float32 (the optional ``hvp_lowprec``), while the CG iterate, the residual and the outer
  loop stay float64.

[`newton_certificate`][virgil.newton_cg.newton_certificate] gives the
gradient inf-norm and the Newton decrement ``½ gᵀH⁻¹g`` of an iterate.

Example (a quadratic data term ``½ fᵀTf − rᵀf`` with a dense ``T``):

```python
import jax.numpy as np
from virgil.newton_cg import newton_cg

T = np.asarray(T_matrix)          # symmetric positive semi-definite
r = np.asarray(rhs)
vg = lambda f: (0.5 * f @ T @ f - r @ f, T @ f - r)
res = newton_cg(vg, lambda v: T @ v, np.full(r.size, 1.0), weight=0.1, flux=r.size, hessian_diag=np.diag(T), dtol=1e-12)
res.f, res.decrement, res.reason
```

!!! warning "Provisional"
    May change in any 0.4.x release without a deprecation cycle.

Source: [Eisenstat & Walker (1996)](../references.md#eisenstatwalker1996);
the scaled system and the entropy follow the maximum-entropy imaging of
[Skilling & Bryan (1984)](../references.md#skillingbryan1984).
"""

from __future__ import annotations

import dataclasses
import time
from collections.abc import Callable

import jax
import jax.numpy as np
import numpy as onp
from jax import lax
from scipy.special import xlogy

__provisional__ = ("*",)

__all__ = [
    "ForcingTerm",
    "NewtonCGResult",
    "cg_solve_scaled",
    "newton_cg",
    "newton_certificate",
]

_TINY = 1e-300


@dataclasses.dataclass
class NewtonCGResult:
    """Outcome of [`newton_cg`][virgil.newton_cg.newton_cg].

    ``f``: the final image. ``reason``: ``"converged"`` (decrement ``< dtol`` or gradient inf-norm ``< gtol``),
    ``"max_steps"``, ``"budget"`` (wall-clock budget spent), or ``"stalled"`` (the line search failed twice in a row).
    ``value``: ``J(f)``. ``grad_inf``: ``max |∇J|``. ``decrement``: ``½ ∇Jᵀ H⁻¹ ∇J`` of the last Newton system (at the last accepted iterate
    unless ``reason == "converged"``, when it is the one that triggered the stop). ``steps``, ``hvps`` (CG iterations plus line-search products), ``value_grads``
    (data value-and-gradient calls), ``wall`` (seconds, excluding compilation), ``trace`` (per accepted step: ``(step, wall, value)``).
    """

    f: onp.ndarray
    reason: str
    value: float
    grad_inf: float
    decrement: float
    steps: int
    hvps: int
    value_grads: int
    wall: float
    trace: list


class ForcingTerm:
    """The inexact-Newton forcing term ``η_k``: the CG tolerance of step ``k``, relative to ``‖b_k‖`` with ``b = −2 X g``.

    ``"fixed"``: ``η_k = floor``. ``"ew"``: Eisenstat & Walker (1996), choice 2, ``η_k = γ (‖b_k‖/‖b_{k−1}‖)^α`` with ``γ = 0.9``,
    ``α = 2``, their safeguard (``η`` may not fall faster than ``γ η_{k−1}^α`` while that exceeds 0.1), clipped to ``[floor, eta_max = 0.5]``, ``η_0 = eta_max``.
    """

    def __init__(
        self,
        mode: str = "ew",
        floor: float = 1e-3,
        eta_max: float = 0.5,
        gamma: float = 0.9,
        alpha: float = 2.0,
    ):
        if mode not in ("fixed", "ew"):
            raise ValueError(
                f"cg_forcing must be 'fixed' or 'ew', not {mode!r}"
            )
        self.mode, self.floor, self.eta_max, self.gamma, self.alpha = (
            mode,
            float(floor),
            max(float(eta_max), float(floor)),
            gamma,
            alpha,
        )
        self.eta, self.prev = self.eta_max, None

    def next(self, bnorm: float) -> float:
        if self.mode == "fixed":
            return self.floor
        if self.prev is not None and self.prev > 0:
            eta = self.gamma * (bnorm / self.prev) ** self.alpha
            safe = self.gamma * self.eta**self.alpha
            if safe > 0.1:
                eta = max(eta, safe)
            self.eta = float(onp.clip(eta, self.floor, self.eta_max))
        self.prev = bnorm
        return self.eta


def cg_solve_scaled(
    hvp: Callable,
    f,
    g,
    *,
    weight: float,
    flux: float,
    rtol: float,
    maxit: int,
    hessian_diag=None,
    hvp_lowprec: Callable | None = None,
) -> tuple[onp.ndarray, int, float, bool]:
    """Solve the scaled Newton system at ``f`` by device CG: ``(delta, iterations, relative residual, converged)``; the step is ``df = 2 √f δ``.

    The system is ``(4 X H X + (4w/F) I) δ = −2 X g`` with ``X = diag √f``, ``H v = hvp(v)``. Preconditioned CG stops at ``‖r‖ < rtol ‖b‖``; a
    non-positive curvature ``pᵀAp`` is a failure (``converged`` False). With ``hvp_lowprec`` the products run in float32 and ``δ``, ``r``, ``p`` stay float64.
    A convenience wrapper that compiles on each call; [`newton_cg`][virgil.newton_cg.newton_cg] compiles once.
    """
    solver = _make_solver(hvp, hvp_lowprec)
    f, g = np.asarray(f, float), np.asarray(g, float)
    diag = (
        np.zeros_like(f)
        if hessian_diag is None
        else np.asarray(hessian_diag, float)
    )
    x, k, rel, ok = solver(
        f, g, diag, float(rtol), int(maxit), float(4.0 * weight / flux)
    )
    return onp.asarray(x, float), int(k), float(rel), bool(ok)


def _make_solver(hvp: Callable, hvp_lowprec: Callable | None):
    """The jitted CG ``solve(f, g, diag, rtol, maxit, shift) -> (x, iterations, relative residual, ok)``."""

    if hvp_lowprec is None:
        matmul = hvp
    else:

        def matmul(v):
            return hvp_lowprec(v.astype(np.float32)).astype(v.dtype)

    def solve(f, g, diag, rtol, maxit, shift):
        X = np.sqrt(np.maximum(f, 0.0))
        b = -2.0 * X * g
        dg = 4.0 * f * diag + shift
        nb = np.linalg.norm(b)
        z0 = b / dg
        init = (
            np.zeros_like(b),
            b,
            z0,
            np.vdot(b, z0),
            np.int32(0),
            np.array(False),
            np.array(False),
        )

        def cond(c):
            _, _, _, _, k, bad, done = c
            return (k < maxit) & ~bad & ~done & (nb > 0)

        def body(c):
            x, r, p, rz, k, bad, done = c
            Ap = 4.0 * X * matmul(X * p) + shift * p
            den = np.vdot(p, Ap)
            bad = den <= 0
            a = np.where(bad, 0.0, rz / np.where(bad, 1.0, den))
            x = x + a * p
            r = r - a * Ap
            done = (np.linalg.norm(r) < rtol * nb) & ~bad
            z = r / dg
            rzn = np.vdot(r, z)
            p = z + (rzn / rz) * p
            return (x, r, p, rzn, k + 1, bad, done)

        x, r, _, _, k, _, done = lax.while_loop(cond, body, init)
        rel = np.where(
            nb > 0, np.linalg.norm(r) / np.where(nb > 0, nb, 1.0), 0.0
        )
        return x, k, rel, done | (nb == 0)

    return jax.jit(solve)


def _entropy(f, a, q):
    return a * float(onp.sum(xlogy(f, f / q) - f + q))


def _entropy_grad(f, a, q):
    return a * onp.log(onp.maximum(f, _TINY) / q)


def _boundary_step(f, df, frac=0.9):
    neg = df < 0
    if not neg.any():
        return 1.0
    return float(min(1.0, frac * onp.min(f[neg] / -df[neg])))


def _require_x64():
    if not jax.config.jax_enable_x64:
        raise RuntimeError(
            "newton_cg needs float64: set jax.config.update('jax_enable_x64', True) (virgil does this on import)"
        )


def newton_certificate(
    value_and_grad: Callable,
    hvp: Callable,
    f,
    *,
    weight: float,
    flux: float,
    rtol: float = 1e-3,
    maxit: int = 1500,
    hessian_diag=None,
) -> dict:
    """Stationarity measures of ``f``: ``grad_inf`` (``max |∇J|``), ``decrement`` (``½ ∇Jᵀ H⁻¹ ∇J``, by device CG to ``rtol``) and ``converged``
    (CG reached ``rtol``; a decrement from an unconverged solve is not trustworthy). ``H`` is the Hessian of ``J``, data plus ``(w/F)/f`` on the diagonal."""
    _require_x64()
    f = onp.asarray(f, float)
    d, gd = jax.jit(value_and_grad)(np.asarray(f))
    g = onp.asarray(gd, float) + _entropy_grad(f, weight / flux, flux / f.size)
    delta, _, rel, ok = cg_solve_scaled(
        hvp,
        f,
        g,
        weight=weight,
        flux=flux,
        rtol=rtol,
        maxit=maxit,
        hessian_diag=hessian_diag,
    )
    b = -2.0 * onp.sqrt(onp.maximum(f, 0.0)) * g
    return dict(
        grad_inf=float(onp.max(onp.abs(g))),
        decrement=0.5 * float(b @ delta),
        converged=ok,
        rel_residual=rel,
    )


def newton_cg(
    value_and_grad: Callable,
    hvp: Callable,
    f0,
    *,
    weight: float,
    flux: float,
    prior_level: float | None = None,
    hessian_diag=None,
    hvp_lowprec: Callable | None = None,
    cg_tol: float = 1e-3,
    cg_forcing: str = "ew",
    cg_maxit: int = 300,
    cg_precision: str = "float64",
    line_search: str = "exact",
    refresh: int = 5,
    max_steps: int = 100,
    dtol: float | None = None,
    gtol: float | None = None,
    time_budget_s: float | None = None,
    callback: Callable | None = None,
) -> NewtonCGResult:
    """Minimize ``data(f) + (w/F) Σ [f ln(f/q) − f + q]`` over ``f > 0`` by truncated Newton-CG.

    Args:
        value_and_grad: ``f -> (data value, data gradient)``, a JAX function of a float64 vector (jitted here).
        hvp: ``v -> H_d v``, the data Hessian applied to ``v`` (a JAX function; nuisances closed over). Must be linear in ``v`` and symmetric positive semi-definite.
        f0: positive starting image (flat at ``F/n`` is the usual start).
        weight, flux: entropy weight ``w`` and total flux ``F`` (the entropy is ``(w/F) Σ …``).
        prior_level: entropy prior ``q`` (default ``F / n``).
        hessian_diag: diagonal of ``H_d`` for the preconditioner (default zero: the entropy shift alone).
        hvp_lowprec: float32 version of ``hvp``, used inside CG when ``cg_precision="float32"``.
        cg_tol: floor of the CG relative-residual tolerance (the last steps are solved at least this tightly).
        cg_forcing: ``"ew"`` (Eisenstat–Walker) or ``"fixed"`` (always ``cg_tol``).
        cg_maxit: CG iteration cap per step.
        cg_precision: ``"float64"`` or ``"float32"`` (needs ``hvp_lowprec``; accumulation stays float64).
        line_search: ``"exact"`` (one ``value_and_grad`` call per trial step) or ``"quadratic"`` (data term quadratic in ``f``: one ``hvp`` per step,
            exact ``value_and_grad`` refresh every ``refresh`` accepted steps; wrong for a data term that is not quadratic).
        max_steps: Newton-step cap. dtol: stop when the step's decrement ``−½ g·df`` is below it. gtol: stop when ``max |∇J|`` is below it.
        time_budget_s: stop between steps once this many seconds have elapsed (compilation excluded).
        callback: ``callback(step, f, value)`` after each accepted step.

    Returns:
        A [`NewtonCGResult`][virgil.newton_cg.NewtonCGResult].
    """
    _require_x64()
    if line_search not in ("exact", "quadratic"):
        raise ValueError(
            f"line_search must be 'exact' or 'quadratic', not {line_search!r}"
        )
    if cg_precision not in ("float64", "float32"):
        raise ValueError(
            f"cg_precision must be 'float64' or 'float32', not {cg_precision!r}"
        )
    if cg_precision == "float32" and hvp_lowprec is None:
        raise ValueError("cg_precision='float32' needs hvp_lowprec")
    f = onp.array(f0, float)
    n = f.size
    a = weight / flux
    q = flux / n if prior_level is None else float(prior_level)
    vg = jax.jit(value_and_grad)
    hv = jax.jit(hvp)
    diag = (
        np.zeros(n)
        if hessian_diag is None
        else np.asarray(hessian_diag, float)
    )
    solver = _make_solver(
        hvp, hvp_lowprec if cg_precision == "float32" else None
    )
    shift = float(4.0 * weight / flux)
    # compile outside the clock: a zero-iteration solve, a gradient call and a product
    fj = np.asarray(f)
    jax.block_until_ready(solver(fj, fj, diag, 1.0, 0, shift))
    jax.block_until_ready(vg(fj))
    if line_search == "quadratic":
        jax.block_until_ready(hv(fj))

    counts = dict(hvps=0, vgs=0)

    def data_vg(x):
        d, gd = vg(np.asarray(x))
        counts["vgs"] += 1
        return float(d), onp.asarray(gd, float)

    t0 = time.perf_counter()
    d, gd = data_vg(f)
    J = d + _entropy(f, a, q)
    forcing = ForcingTerm(cg_forcing, floor=cg_tol)
    trace: list = []
    steps, strikes, accepted, eta = 0, 0, 0, None
    reason, decrement = "max_steps", float("nan")
    while True:
        g = gd + _entropy_grad(f, a, q)
        gmax = float(onp.max(onp.abs(g)))
        if gtol is not None and gmax < gtol:
            reason = "converged"
            break
        if steps >= max_steps:
            break
        if (
            time_budget_s is not None
            and time.perf_counter() - t0 > time_budget_s
        ):
            reason = "budget"
            break
        X = onp.sqrt(onp.maximum(f, 0.0))
        if (
            eta is None or strikes == 0
        ):  # a retry after a failed line search solves at the floor and does not advance the history
            eta = forcing.next(float(onp.linalg.norm(2.0 * X * g)))
        else:
            eta = forcing.floor
        x, k, _, _ = solver(
            np.asarray(f),
            np.asarray(g),
            diag,
            float(eta),
            int(cg_maxit),
            shift,
        )
        counts["hvps"] += int(k)
        df = 2.0 * X * onp.asarray(x, float)
        if (
            g @ df >= 0
        ):  # not a descent direction (CG failed on its first step): steepest entropy-metric step
            df = (
                -f
                * g
                / onp.maximum(onp.max(onp.abs(f * g)), _TINY)
                * onp.min(f)
            )
        decrement = -0.5 * float(g @ df)
        if dtol is not None and decrement < dtol:
            reason = "converged"
            break
        alpha = _boundary_step(f, df)
        gdf = float(g @ df)
        if line_search == "quadratic":
            Td = onp.asarray(hv(np.asarray(df)), float)
            counts["hvps"] += 1
            curv = float(df @ Td)
            gd_df = float(gd @ df)
        ok = False
        for _ in range(40):
            fn = f + alpha * df
            if line_search == "quadratic":
                dn = d + alpha * gd_df + 0.5 * alpha * alpha * curv
                Jn = dn + _entropy(fn, a, q)
            else:
                dn, gdn = data_vg(fn)
                Jn = dn + _entropy(fn, a, q)
            if Jn <= J + 1e-4 * alpha * gdf + 1e-14 * abs(
                J
            ):  # the last term: J's own rounding near the optimum
                ok = True
                break
            alpha *= 0.5
        if not ok:
            strikes += 1
            if strikes >= 2:
                reason = "stalled"
                break
            continue
        strikes = 0
        if line_search == "quadratic":
            accepted += 1
            if accepted % max(int(refresh), 1) == 0:
                dn, gdn = data_vg(fn)
                Jn = dn + _entropy(fn, a, q)
            else:
                gdn = gd + alpha * Td
        f, d, gd, J = fn, dn, gdn, Jn
        steps += 1
        trace.append((steps, time.perf_counter() - t0, J))
        if callback is not None:
            callback(steps, f, J)
    wall = time.perf_counter() - t0
    d, gd = data_vg(
        f
    )  # exact value and gradient of the returned iterate (outside the wall clock)
    J = d + _entropy(f, a, q)
    gmax = float(onp.max(onp.abs(gd + _entropy_grad(f, a, q))))
    return NewtonCGResult(
        f=f,
        reason=reason,
        value=J,
        grad_inf=gmax,
        decrement=decrement,
        steps=steps,
        hvps=counts["hvps"],
        value_grads=counts["vgs"],
        wall=wall,
        trace=trace,
    )
