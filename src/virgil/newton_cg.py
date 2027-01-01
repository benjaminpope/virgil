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

With ``cg_device`` (experimental) the CG solve and the line search's products
move to a device such as an Apple GPU, in float32; see `newton_cg`.

[`newton_certificate`][virgil.newton_cg.newton_certificate] gives the
gradient inf-norm and the Newton decrement ``½ gᵀH⁻¹g``, with an upper bound,
of an iterate.

Example (a quadratic data term ``½ fᵀTf − rᵀf`` with a dense ``T``):

```python
import jax
import jax.numpy as np
from virgil.newton_cg import newton_cg

with jax.enable_x64(True):         # build the data in float64
    T = np.asarray(T_matrix)       # symmetric positive semi-definite
    r = np.asarray(rhs)
vg = lambda f: (0.5 * f @ T @ f - r @ f, T @ f - r)
res = newton_cg(vg, lambda v: T @ v, np.full(r.size, 1.0), weight=0.1, flux=r.size, hessian_diag=np.diag(T), dtol=1e-12)
res.f, res.decrement, res.reason
```

Refits with new nuisances reuse one compiled program: give the callables a second ``context`` argument,
``vg = lambda f, ctx: ...``, and pass ``context=ctx`` (a traced pytree of fixed shape); a new closure per call recompiles.
``res.forcing_state``, passed back as ``forcing_state``, continues the forcing history.

!!! warning "Provisional"
    May change in any 0.4.x release without a deprecation cycle.

Source: the entropy and scaled system follow [Skilling & Bryan (1984)](../references.md#skillingbryan1984);
the forcing term is after [Eisenstat & Walker (1996)](../references.md#eisenstatwalker1996).
"""

from __future__ import annotations

import contextlib
import dataclasses
import time
import warnings
from collections.abc import Callable

import jax
import jax.numpy as np
import numpy as onp
from jax import lax
from scipy.special import xlogy

from ._precision import cast_tree, in_float64, run_in

__provisional__ = ("*",)

__all__ = [
    "ForcingTerm",
    "NewtonCGResult",
    "cg_solve_scaled",
    "newton_cg",
    "newton_certificate",
    "decrement_bounds",
]

_TINY = 1e-300
# positivity="log": the most a pixel shrinks in one step. An overshoot to nearly
# zero is slow to undo, because growth is linear.
_LOG_SHRINK = float(onp.log(100.0))


@dataclasses.dataclass
class NewtonCGResult:
    """Outcome of [`newton_cg`][virgil.newton_cg.newton_cg].

    ``f``: the final image. ``reason``: ``"converged"`` (decrement ``< dtol`` with ``max_i ½ g_i² / (w/(F q) + H_ii) < dtol`` (unit-free), or gradient inf-norm ``< gtol``),
    ``"max_steps"``, ``"budget"`` (wall-clock budget spent), or ``"stalled"`` (the line search failed twice in a row).
    ``value``: ``J(f)``. ``grad_inf``: ``max |∇J|``. ``decrement``: ``½ ∇Jᵀ H⁻¹ ∇J`` of the last Newton system (at the last accepted iterate
    unless ``reason == "converged"``, when it is the one that triggered the stop). ``steps``, ``hvps`` (CG iterations plus line-search products), ``value_grads``
    (data value-and-gradient calls), ``wall`` (seconds, excluding compilation), ``trace`` (per accepted step: ``(step, wall, value)``), ``forcing_state`` (the Eisenstat–Walker state ``(eta, prev)``; pass it as ``forcing_state`` to a later call to continue the forcing history).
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
    forcing_state: tuple | None = None


class ForcingTerm:
    """The inexact-Newton forcing term: the CG tolerance ``η_k`` of Newton step ``k``.

    ``"fixed"`` gives ``floor``. ``"ew"`` follows Eisenstat & Walker's choice 2, ``η_k = γ (‖b_k‖/‖b_{k−1}‖)^α``, with their safeguard, clipped to
    ``[floor, eta_max]``, ``η_0 = eta_max``. They define it on the residual of one fixed nonlinear map; here ``b_k = −2 X_k g_k`` changes metric
    each step, so this is an adaptation (the floor keeps it safe).

    Parameters
    ----------
    mode : {"ew", "fixed"}
        Forcing rule.
    floor, eta_max : float
        Bounds on ``η``.
    gamma, alpha : float
        Eisenstat–Walker constants (0.9 and 2).
    state : tuple, optional
        ``(eta, prev)`` from [`state`][virgil.newton_cg.ForcingTerm.state] of an earlier run, to continue its history.

    Raises
    ------
    ValueError
        If ``mode`` is not ``"ew"`` or ``"fixed"``.

    Source: after [Eisenstat & Walker (1996)](../references.md#eisenstatwalker1996).
    """

    def __init__(
        self,
        mode: str = "ew",
        floor: float = 1e-3,
        eta_max: float = 0.5,
        gamma: float = 0.9,
        alpha: float = 2.0,
        state: tuple | None = None,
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
        if state is not None:
            self.eta = float(onp.clip(state[0], self.floor, self.eta_max))
            self.prev = state[1]

    def state(self) -> tuple:
        return (self.eta, self.prev)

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


@in_float64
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
    context=None,
) -> tuple[onp.ndarray, int, float, bool]:
    """Solve the scaled Newton system at ``f`` by device CG; the step is ``df = 2 √f δ``.

    The system is ``(4 X H X + (4w/F) I) δ = −2 X g``, ``X = diag √f``, ``H v = hvp(v)``. A non-positive curvature stops CG with ``converged`` False.
    Runs in float64; the compiled kernel is cached on the callables' identity (see `newton_cg`).

    Parameters
    ----------
    hvp : callable
        ``v -> H_d v``, the data Hessian product (JAX).
    f, g : array-like
        Image and the full gradient of ``J`` (data plus entropy).
    weight, flux : float
        Entropy weight ``w`` and total flux ``F``.
    rtol, maxit : float, int
        Relative-residual tolerance and iteration cap.
    hessian_diag : array-like, optional
        Diagonal of ``H_d`` for the preconditioner (default zero).
    hvp_lowprec : callable, optional
        float32 ``hvp`` used in place of ``hvp``.
    context : pytree, optional
        Traced data passed as ``hvp(v, context)`` (and ``hvp_lowprec``, which receives a float32 copy of the context).

    Returns
    -------
    tuple
        ``(delta, iterations, relative residual, converged)``.
    """
    solver = _kernels(None, hvp, hvp_lowprec, context is not None)[1]
    f, g = np.asarray(f, float), np.asarray(g, float)
    diag = _diag_like(hessian_diag, f)
    x, k, rel, ok = solver(
        f,
        g,
        diag,
        float(rtol),
        int(maxit),
        float(4.0 * weight / flux),
        context,
    )
    return onp.asarray(x, float), int(k), float(rel), bool(ok)


_KERNEL_CACHE: dict = {}
_KERNEL_CACHE_MAX = 12  # two problems alternating with cg_device (6 each)


def _cached(key, build, has_ctx):
    """``build()``, memoized (LRU) on ``key`` only with a context: a closure may read state that changes between calls.

    An unhashable callable in ``key`` skips the cache.
    """
    if not has_ctx:
        return build()
    try:
        hash(key)  # an empty dict's pop skips hashing
        hit = _KERNEL_CACHE.pop(key)
    except KeyError:
        hit = build()
        if len(_KERNEL_CACHE) >= _KERNEL_CACHE_MAX:
            _KERNEL_CACHE.pop(next(iter(_KERNEL_CACHE)))
    except TypeError:
        return build()
    _KERNEL_CACHE[key] = hit
    return hit


def _kernels(
    vg, hvp, hvp_lowprec, has_ctx, warm=None, need_hv=False, need_solve=True
):
    """The jitted ``(value_and_grad, solve, hvp)`` kernels, each ``None`` if not asked for (``vg is None``, ``need_hv``, ``need_solve`` False).

    With a traced ``context`` each kernel is cached on its callables (the last 12, kept alive), so repeated calls with the same objects reuse
    one compiled program; the CG solver is shared by ``newton_cg``, ``newton_certificate`` and ``cg_solve_scaled``.
    ``warm = (f, diag, shift, ctx)`` runs each kernel once, so compilation falls outside a caller's clock.
    """
    jit = lambda fn: lambda: jax.jit(lambda x, c: _with_ctx(fn, has_ctx)(x, c))  # noqa: E731
    vgj = None if vg is None else _cached(("vg", vg), jit(vg), has_ctx)
    hvj = _cached(("hv", hvp), jit(hvp), has_ctx) if need_hv else None
    solver = None
    if need_solve:
        solver = _cached(
            ("solve", hvp, hvp_lowprec),
            lambda: _make_solver(hvp, hvp_lowprec, has_ctx),
            has_ctx,
        )
    if warm is not None:
        f, diag, shift, ctx = warm
        calls = [(solver, (f, f, diag, 1.0, 0, shift, ctx))] if solver else []
        calls += [(k, (f, ctx)) for k in (vgj, hvj) if k is not None]
        leaves, tree = jax.tree_util.tree_flatten((f, diag, ctx))
        sig = (
            tree,
            tuple(
                (onp.shape(x), str(getattr(x, "dtype", type(x))))
                for x in leaves
            ),
        )
        _cached(  # once per kernel set and input signature
            ("warm", vg, hvp, hvp_lowprec, need_hv, need_solve, sig),
            lambda: jax.block_until_ready([k(*args) for k, args in calls]),
            has_ctx,
        )
    return vgj, solver, hvj


@contextlib.contextmanager
def _on(device):
    """Run in float32 on ``device``."""
    with run_in("float32"), jax.default_device(device):
        yield


@dataclasses.dataclass(frozen=True)
class _Scaled:
    """``hvp`` for pixels in units of the flux ``s``: ``(v, (context, s)) -> s H_d (s v)``; hashable, for `_cached`."""

    hvp: Callable

    def __call__(self, v, ctx_s):
        ctx, s = ctx_s
        return s * self.hvp(s * v, ctx)


def _fits_float32(tree):
    """False if a leaf of ``tree`` overflows float32, or its largest value is too small to keep float32 precision."""
    info = onp.finfo(onp.float32)
    hi, lo = float(info.max), float(info.tiny) / float(info.eps)
    for x in jax.tree_util.tree_leaves(tree):
        x = onp.asarray(x)
        if onp.issubdtype(x.dtype, onp.inexact):
            x = onp.abs(x[onp.isfinite(x)])
            top = float(x.max()) if x.size else 0.0
            if top > hi or 0 < top < lo:
                return False
    return True


def _device_kernels(hvp, device, warm, flux, need_hv):
    """``(solve, hvp)`` run in float32 on ``device``, called like those of `_kernels`; they return float64 NumPy."""
    # in units of the flux s: f/s, s g, s² diag, s shift and s² H_d give CG's solution δ/√s
    s = float(flux)
    scaled = _Scaled(hvp)
    copied = [None, None]  # the context and its copy on the device
    warned = [False]

    def put(tree):
        return jax.device_put(cast_tree(tree, "float32"), device)

    def on_device(ctx):  # copied again only if relinearize replaces it
        if ctx is not copied[0]:
            copied[:] = ctx, put((ctx, onp.float64(s)))
        return copied[1]

    f, diag, shift, ctx = warm
    with _on(device):
        warm = put((onp.asarray(f) / s, onp.asarray(diag) * s * s))
        warm = (*warm, float(shift) * s, on_device(ctx))
        _, solver, hv = _kernels(None, scaled, None, True, warm, need_hv)

    def solve(f, g, diag, rtol, maxit, shift, ctx):
        f, g, diag = (onp.asarray(a, float) for a in (f, g, diag))
        # CG is linear in g: solve at unit scale, so float32 neither under- nor overflows
        scale = max(float(onp.max(onp.abs(g))) * s, _TINY)
        with _on(device):
            args = put((f / s, g * s / scale, diag * s * s))
            x, k, rel, ok = solver(
                *args, rtol, maxit, float(shift) * s, on_device(ctx)
            )
            x, k, ok = onp.asarray(x, float), int(k), bool(ok)
        x = x * scale * onp.sqrt(s)
        # float32 flushes a very faint pixel to zero: take its diagonal step
        precond = onp.maximum(4.0 * f * onp.maximum(diag, 0.0) + shift, _TINY)
        x = onp.where(f < 1e-30 * s, -2.0 * onp.sqrt(f) * g / precond, x)
        finite = onp.all(onp.isfinite(x))
        if not finite:
            x, ok = onp.zeros_like(x), False
        # without a descent step, _direction falls back to the gradient
        failed = not finite or g @ (onp.sqrt(f) * x) >= 0 and onp.any(g)
        if failed and not warned[0]:
            warned[0] = True
            warnings.warn(
                "cg_device: the float32 solve failed; its products may leave "
                "float32's range (scale the data near 1, or drop cg_device)",
                stacklevel=4,
            )
        return x, k, rel, ok

    def product(v, ctx):
        v = onp.asarray(v)
        scale = max(float(onp.linalg.norm(v)), _TINY)
        with _on(device):
            out = onp.asarray(hv(put(v / scale), on_device(ctx)), float)
        out = out * (scale / s) / s
        # an infinite product could pass the line search; NaN never does
        return (
            out if onp.all(onp.isfinite(out)) else onp.full_like(out, onp.nan)
        )

    return solve, product


def _with_ctx(fn, has_ctx):
    """``fn(x, ctx)``; without a context the callable takes ``x`` alone."""
    return fn if has_ctx else (lambda x, ctx: fn(x))


def _make_solver(hvp: Callable, hvp_lowprec: Callable | None, has_ctx=False):
    """The jitted CG ``solve(f, g, diag, rtol, maxit, shift, ctx) -> (x, iterations, relative residual, ok)``."""
    hvp = _with_ctx(hvp, has_ctx)
    if hvp_lowprec is not None:
        hvp_lowprec = _with_ctx(hvp_lowprec, has_ctx)

    def solve(f, g, diag, rtol, maxit, shift, ctx):
        if hvp_lowprec is None:

            def matmul(v):
                return hvp(v, ctx)

        else:
            ctx_lo = cast_tree(
                ctx, "float32"
            )  # once per solve, outside the CG loop

            def matmul(
                v,
            ):  # hvp_lowprec is linear: scale v to unit norm so float32 neither underflows nor overflows
                sc = np.linalg.norm(v)
                u = np.where(sc > 0, v / np.where(sc > 0, sc, 1.0), 0.0)
                return (
                    hvp_lowprec(u.astype(np.float32), ctx_lo).astype(v.dtype)
                    * sc
                )

        X = np.sqrt(np.maximum(f, 0.0))
        b = -2.0 * X * g
        dg = np.maximum(4.0 * f * np.maximum(diag, 0.0) + shift, _TINY)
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
    f = onp.maximum(
        f, _TINY
    )  # clamped like _entropy_grad: value and gradient agree
    return a * float(onp.sum(xlogy(f, f / q) - f + q))


def _entropy_grad(f, a, q):
    return a * onp.log(onp.maximum(f, _TINY) / q)


def _boundary_step(f, df, frac=0.9):
    neg = df < 0
    if not neg.any():
        return 1.0
    return float(min(1.0, frac * onp.min(f[neg] / -df[neg])))


def _direction(solver, f, g, diag, eta, maxit, shift, ctx=None):
    """The Newton step ``df = 2 √f δ``, the CG iterations used and whether CG converged.

    If ``df`` is not a descent direction (CG failed at its first step) it is the steepest entropy-metric step instead, and ``ok`` is False.
    """
    x, k, _, ok = solver(
        np.asarray(f), np.asarray(g), diag, float(eta), int(maxit), shift, ctx
    )
    df = 2.0 * onp.sqrt(onp.maximum(f, 0.0)) * onp.asarray(x, float)
    if g @ df >= 0:
        df, ok = -f * g / onp.maximum(onp.max(onp.abs(g)), _TINY), False
    return df, int(k), bool(ok)


def _check_inputs(f, weight, flux):
    """The flat float64 image, after requiring ``f > 0``, ``weight > 0`` and ``flux > 0``."""
    f = onp.array(f, float).ravel()
    if not (onp.all(f > 0) and weight > 0 and flux > 0):
        raise ValueError("need f > 0 everywhere, weight > 0 and flux > 0")
    return f


def _diag_like(h, f):
    """``hessian_diag`` as an array shaped like ``f``: ``None`` is zero, a scalar is broadcast, an image is reshaped."""
    h = np.asarray(0.0 if h is None else h, float)
    return np.broadcast_to(h, f.shape) if h.ndim == 0 else h.reshape(f.shape)


def _gap(g, a, q, diag):
    """``max_i ½ g_i² / (a/q + H_ii)``: the largest per-pixel decrement, which unlike the Newton decrement sees faint pixels (unit-free).

    A negative ``H_ii`` counts as 0, so that it cannot turn a pixel's term negative.
    """
    return float(
        onp.max(0.5 * g * g / (a / q + onp.maximum(onp.asarray(diag), 0.0)))
    )


def _bounds(f, g, x, hx, shift):
    """``(lower, upper)`` of the decrement from ``x`` and ``hx = H_d √f x``."""
    hx = onp.asarray(hx)
    if hx.dtype != onp.float64:
        raise TypeError(f"the bound needs a float64 product, not {hx.dtype}.")
    X = onp.sqrt(f)
    q = -2.0 * X * g
    r = q - (4.0 * X * hx + shift * x)  # the true residual, not CG's
    lower = 0.5 * float(onp.vdot(q, x) + onp.vdot(x, r))
    return lower, lower + 0.5 * float(onp.vdot(r, r)) / shift


@in_float64
def decrement_bounds(
    hvp: Callable, f, g, x, *, weight: float, flux: float
) -> tuple[float, float]:
    """Lower and upper bounds on the Newton decrement ``½ gᵀH⁻¹g`` from any ``x``.

    ``H = H_d + (w/F)/f``. With ``M = 4 X H_d X + (4w/F) I``, ``X = diag √f``,
    ``q = −2 X g`` and the true residual ``r = q − M x``,
    ``qᵀM⁻¹q = (2qᵀx − xᵀMx) + rᵀM⁻¹r`` and ``M ⪰ (4w/F) I``. ``x`` is the
    scaled step of `cg_solve_scaled`, at any stage. ``H_d`` must be positive
    semi-definite and ``hvp`` float64.

    Source: [Boyd & Vandenberghe (2004)](../references.md#boyd2004), §9.5.1;
    [Golub & Meurant (1997)](../references.md#golubmeurant1997).
    """
    f, g, x = (onp.asarray(a, float) for a in (f, g, x))
    hx = hvp(np.asarray(onp.sqrt(f) * x))
    return _bounds(f, g, x, hx, 4.0 * weight / flux)


def _armijo(J, gdf, alpha, trial):
    """Armijo backtracking from ``alpha``: ``(alpha, J_new, payload)`` of the first ``trial(alpha) -> (J_new, payload)`` with sufficient decrease, or ``None``.

    Strict Armijo, except that when the predicted decrease is itself at the rounding level of ``J`` the test allows that rounding.
    """
    eps = 4.0 * onp.finfo(float).eps * abs(J)
    for _ in range(40):
        Jn, payload = trial(alpha)
        slack = eps if -alpha * gdf < 1e3 * eps else 0.0
        if Jn <= J + 1e-4 * alpha * gdf + slack:
            return alpha, Jn, payload
        alpha *= 0.5
    return None


@in_float64
def newton_certificate(
    value_and_grad: Callable,
    hvp: Callable,
    f,
    *,
    weight: float,
    flux: float,
    prior_level: float | None = None,
    rtol: float = 1e-3,
    maxit: int = 1500,
    hessian_diag=None,
    context=None,
    dtol: float,
) -> dict:
    """Stationarity measures of an iterate ``f``: gradient inf-norm and Newton decrement.

    ``decrement`` is ``½ ∇Jᵀ H⁻¹ ∇J`` by device CG to ``rtol``; ``H`` is the Hessian of ``J`` (data plus ``(w/F)/f`` on the diagonal). ``converged``
    needs CG at ``rtol``, ``decrement < dtol`` and its upper bound ``decrement_upper < dtol`` (see `decrement_bounds`; these see correlated errors) and ``max_i ½ g_i² / (w/(F q) + max(H_ii, 0)) < dtol`` (which sees
    faint pixels). The bound can be far above the decrement: tighten ``rtol`` if it alone fails. Without ``hessian_diag``, ``H_ii`` is found by one product per pixel that needs it, which may be thousands on a large image. Runs in float64.

    Parameters
    ----------
    value_and_grad, hvp : callable
        As for [`newton_cg`][virgil.newton_cg.newton_cg].
    f : array-like
        The image to certify.
    weight, flux : float
        Entropy weight and total flux.
    prior_level : float or array, optional
        Entropy prior ``q`` (default ``F / n``); use the value the fit used.
    rtol, maxit : float, int
        CG tolerance and iteration cap.
    hessian_diag : array-like, optional
        Diagonal of ``H_d``: the preconditioner and the curvature in the per-pixel test; a scalar, a flat array or an image.
    context : pytree, optional
        Traced data passed as the second argument of ``value_and_grad`` and ``hvp``; this and ``cg_solve_scaled`` cache their kernels only with a context.
    dtol : float
        Threshold of both tests, in nats (required).

    Returns
    -------
    dict
        ``grad_inf``, ``decrement``, ``decrement_upper``, ``converged`` and ``rel_residual``.

    Raises
    ------
    TypeError
        If ``hvp`` returns float32: the bound needs float64.
    """
    f = _check_inputs(f, weight, flux)
    vg, _, hv = _kernels(
        value_and_grad, hvp, None, context is not None, need_hv=True
    )
    d, gd = vg(np.asarray(f), context)
    a, q = weight / flux, flux / f.size if prior_level is None else prior_level
    g = onp.asarray(gd, float) + _entropy_grad(f, a, q)
    delta, _, rel, ok = cg_solve_scaled(
        hvp,
        f,
        g,
        weight=weight,
        flux=flux,
        rtol=rtol,
        maxit=maxit,
        hessian_diag=hessian_diag,
        context=context,
    )
    b = -2.0 * onp.sqrt(onp.maximum(f, 0.0)) * g
    decrement = 0.5 * float(b @ delta)
    # CG can leave the decrement far below its true value: bound it from above
    upper = decrement_bounds(
        lambda v: hv(v, context), f, g, delta, weight=weight, flux=flux
    )[1]
    converged = bool(ok) and decrement < dtol and upper < dtol
    if converged:
        diag = onp.array(_diag_like(hessian_diag, f), float)
        if hessian_diag is None:  # only where the entropy alone does not pass
            unit = onp.zeros(f.size)
            for j in onp.flatnonzero(0.5 * g * g * q / a >= dtol):
                unit[j] = 1.0
                diag[j] = onp.asarray(hv(np.asarray(unit), context))[j]
                unit[j] = 0.0
        converged = _gap(g, a, q, diag) < dtol
    return dict(
        grad_inf=float(onp.max(onp.abs(g))),
        decrement=decrement,
        decrement_upper=upper,
        converged=converged,
        rel_residual=rel,
    )


@in_float64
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
    cg_device: jax.Device | None = None,
    line_search: str = "exact",
    refresh: int = 5,
    max_steps: int = 100,
    dtol: float | None = None,
    gtol: float | None = None,
    time_budget_s: float | None = None,
    callback: Callable | None = None,
    context=None,
    forcing_state: tuple | None = None,
    stop: Callable | None = None,
    relinearize: bool = False,
    positivity: str = "boundary",
) -> NewtonCGResult:
    """Minimize ``data(f) + (w/F) Σ [f ln(f/q) − f + q]`` over ``f > 0`` by truncated Newton-CG.

    Runs in float64 (a local ``jax.enable_x64`` context).

    Kernels are cached on the callables' identity: for refits with new nuisances, pass ``context`` (below) instead of a new closure.

    Parameters
    ----------
    value_and_grad : callable
        ``f -> (data value, data gradient)``, or ``(f, context) -> ...`` with ``context``; a JAX function (jitted here).
    hvp : callable
        ``v -> H_d v`` (``(v, context) -> H_d v`` with ``context``), the data Hessian product (a JAX function, linear in ``v``, symmetric positive semi-definite).
    f0 : array-like
        Positive starting image (flattened; the result is a flat vector).
    weight, flux : float
        Entropy weight ``w`` and total flux ``F``.
    prior_level : float or array, optional
        Entropy prior ``q`` (default ``F / n``).
    hessian_diag : array-like, optional
        Diagonal of ``H_d`` for the preconditioner (default zero: the entropy shift alone).
    hvp_lowprec : callable, optional
        float32 ``hvp`` for inside CG when ``cg_precision="float32"``.
    cg_tol, cg_forcing, cg_maxit : float, str, int
        CG tolerance floor, forcing (``"ew"`` or ``"fixed"``) and iteration cap per step.
    cg_precision : {"float64", "float32"}
        Precision of the CG products (accumulation stays float64).
    cg_device : jax.Device, optional
        Experimental: with ``cg_precision="float32"`` and a ``context`` (or ``relinearize``), run CG and the line search's products in
        float32 on this device (e.g. an Apple GPU), using ``hvp_lowprec``, or else ``hvp``. ``value_and_grad`` stays float64, and
        ``"converged"`` rests on a float64 gradient (with ``dtol``, on a float64 bound of the decrement). If the context or flux does
        not fit in float32, this warns and runs in float64 without the device. Products can still leave float32's range (a very small
        error squared, say), so scale the data near 1; a failed device solve warns once. A stored dense matrix at 128 pixels may be
        slower than the CPU option (seen with an earlier version, not re-timed). Tested on one Apple GPU.
        Worth trying for images about 128 pixels across with around 1e5 visibilities; use ``cg_precision="float32"`` alone for small ones.
    line_search, refresh : {"exact", "quadratic"}, int
        ``"quadratic"`` costs one ``hvp`` per step and refreshes with ``value_and_grad`` every ``refresh`` accepted steps; valid only for a data
        term quadratic in ``f``.
    max_steps, dtol, gtol : int, float, float
        Step cap; stop (optional) when a converged step's decrement ``−½ g·df``, and its float64 upper bound from the CG residual (`decrement_bounds`, one more ``hvp``), are below ``dtol`` and ``max_i ½ g_i² / (w/(F q) + H_ii) < dtol`` (the decrement alone is blind to faint pixels), or ``max |∇J|`` is below ``gtol``.
    time_budget_s, callback : float, callable, optional
        Stop between steps after this many seconds (compilation excluded); ``callback(step, f, value)`` after each accepted step.
    context : pytree, optional
        Traced data given to ``value_and_grad``, ``hvp`` and ``hvp_lowprec`` as a second argument (fixed shapes and dtypes reuse the compiled kernels; only with a context are kernels cached, on callable identity, so the callables must not read changing global state). ``hvp_lowprec`` gets a float32 copy of the context.
    forcing_state : tuple, optional
        The ``forcing_state`` of an earlier result, to continue its Eisenstat–Walker history instead of restarting at ``eta_max`` (default: restart). Experimental: the residual ratio then spans two objectives (new nuisances), so it is a heuristic, safe through the ``[floor, eta_max]`` clip.
    stop : callable, optional
        ``stop(f, g, upper) -> bool`` at each iterate, with the gradient ``g`` and the upper bound of `decrement_bounds` for its Newton
        system (one more ``hvp`` per step for ``"exact"``, or with ``positivity="log"``); ``True`` ends the run as ``"converged"``.
    relinearize : bool, optional
        For a Hessian that depends on the image (Gauss–Newton of nonlinear data): the callables' context is the current iterate, so they are
        ``value_and_grad(f, f)`` and ``hvp(v, f)``; ``context`` must be ``None``, and ``line_search`` ``"exact"`` (the data are not quadratic).
    positivity : {"boundary", "log"}, optional
        How ``f > 0`` is kept. ``"boundary"`` cuts the whole step back to 0.9 of
        the way to the first zero, so one dim pixel shortens every step.
        ``"log"`` moves each shrinking pixel in ``ln f``, ``f exp(α df/f)``,
        at most 100-fold a step: exact within that for a pixel that only the
        entropy holds (one more ``hvp`` per trial step with ``"quadratic"``).

    Returns
    -------
    NewtonCGResult
        Final image, stop reason, value, certificate quantities and counters.

    Raises
    ------
    ValueError
        For an unknown ``line_search``, ``cg_precision`` or ``positivity``, ``cg_precision="float32"`` without ``hvp_lowprec`` or ``cg_device``, ``cg_device`` with ``cg_precision="float64"``, ``relinearize`` with ``line_search="quadratic"``, or ``f0 <= 0``, ``weight <= 0`` or ``flux <= 0``.
    TypeError
        With ``dtol`` or ``stop``, if ``hvp`` returns float32: the bound needs float64.
    """
    if line_search not in ("exact", "quadratic"):
        raise ValueError(f"bad line_search {line_search!r}")
    if cg_precision not in ("float64", "float32"):
        raise ValueError(f"bad cg_precision {cg_precision!r}")
    if positivity not in ("boundary", "log"):
        raise ValueError(f"bad positivity {positivity!r}")
    if cg_device is not None and cg_precision != "float32":
        raise ValueError("cg_device needs cg_precision='float32'")
    if cg_device is not None and context is None and not relinearize:
        raise ValueError("cg_device needs its data in context")
    if cg_precision == "float32" and hvp_lowprec is None and cg_device is None:
        raise ValueError("cg_precision='float32' needs hvp_lowprec")
    if relinearize and line_search == "quadratic":
        # its extrapolated gradient could pass a test on an unfinished image
        raise ValueError(
            "relinearize=True is for data that are not quadratic: "
            "use line_search='exact'"
        )
    f = _check_inputs(f0, weight, flux)
    n = f.size
    a = weight / flux
    q = flux / n if prior_level is None else onp.asarray(prior_level, float)
    if relinearize:
        if context is not None:
            raise ValueError("relinearize=True takes no context")
        context = np.asarray(f)
    diag = _diag_like(hessian_diag, f)
    shift = 4.0 * a
    if cg_device is not None and not _fits_float32((context, flux)):
        warnings.warn(
            "cg_device: the context or flux does not fit in float32; "
            "running CG in float64 without it",
            stacklevel=3,
        )
        cg_device = hvp_lowprec = None
        cg_precision = "float64"
    warm = (np.asarray(f), diag, shift, context)
    lowprec = hvp_lowprec if cg_precision == "float32" else None
    quadratic = line_search == "quadratic"
    vg, solver, exact = _kernels(  # compiled here, outside the clock
        value_and_grad,
        hvp,
        None if cg_device is not None else lowprec,
        context is not None,
        warm,
        quadratic or stop is not None or cg_device is not None or bool(dtol),
        cg_device is None,  # the device brings its own solver
    )
    hv = exact
    if cg_device is not None:
        low = hvp if lowprec is None else lowprec
        solver, product = _device_kernels(
            low, cg_device, warm, flux, quadratic
        )
        hv = product if quadratic else exact
    counts = dict(hvps=0, vgs=0)

    def data_vg(x):
        d, gd = vg(np.asarray(x), context)
        counts["vgs"] += 1
        return float(d), onp.asarray(gd, float)

    t0 = time.perf_counter()
    d, gd = data_vg(f)
    J = d + _entropy(f, a, q)
    forcing = ForcingTerm(cg_forcing, floor=cg_tol, state=forcing_state)
    trace: list = []
    steps, strikes, accepted, eta, fstate = 0, 0, 0, None, forcing.state()
    reason, decrement = "max_steps", float("nan")
    stale = False  # gd carries float32 products: re-evaluate before it decides
    certify = False  # this pass solves at the floor, to judge a loose solve

    def refresh_gradient():
        nonlocal d, gd, J, stale
        d, gd = data_vg(f)
        J = d + _entropy(f, a, q)
        stale = False

    while True:
        if relinearize:
            context = np.asarray(f)
        g = gd + _entropy_grad(f, a, q)
        gmax = float(onp.max(onp.abs(g)))
        if gtol is not None and gmax < gtol:
            if stale:
                refresh_gradient()
                continue
            reason = "converged"
            break
        if steps >= max_steps and stop is None:
            break
        if (
            time_budget_s is not None
            and time.perf_counter() - t0 > time_budget_s
        ):
            reason = "budget"
            break
        # a retry after a failed line search solves at the floor and does not advance the history
        fresh = eta is None or strikes == 0
        eta = (
            forcing.next(float(onp.linalg.norm(2 * onp.sqrt(f) * g)))
            if fresh and not certify
            else forcing.floor
        )
        df, k, ok = _direction(
            solver, f, g, diag, eta, cg_maxit, shift, context
        )
        counts["hvps"] += k
        decrement = -0.5 * float(g @ df)
        # CG gives the decrement from below: certify only a converged solve at the floor that the bound confirms;
        # faint pixels barely move it (share ~ f g²), so it also needs a small unit-free gradient
        near = dtol and decrement < dtol and _gap(g, a, q, diag) < dtol
        sure = ok and eta <= forcing.floor
        if near and stale:
            refresh_gradient()
            continue
        if near and (sure or cg_device is not None):
            # one float64 product bounds the decrement: CG, at its floor or on a device, can leave it far below
            Hx = 0.5 * onp.asarray(exact(np.asarray(df), context))
            counts["hvps"] += 1
            x = 0.5 * df / onp.sqrt(f)
            sure = ok and _bounds(f, g, x, Hx, shift)[1] < dtol
        if near and sure:
            reason = "converged"
            break
        # at rounding level "ew" never tightens by itself: ask for the floor
        certify = bool(near) and eta > forcing.floor
        if certify:
            continue
        gdf = float(g @ df)
        # "log" steps leave the line df, so `trial` makes its own product
        if stop is not None or (quadratic and positivity != "log"):
            product = exact if stop is not None else hv  # `stop` needs float64
            Td = onp.asarray(product(np.asarray(df), context))
            counts["hvps"] += 1
            curv, gd_df = float(df @ Td), float(gd @ df)
        if stop is not None:  # df = 2 √f x, so H_d √f x = H_d df / 2
            x = 0.5 * df / onp.sqrt(f)
            if stop(f, g, _bounds(f, g, x, 0.5 * Td, shift)[1]):
                if stale:
                    refresh_gradient()
                    continue
                reason = "converged"
                break
            if steps >= max_steps:
                break

        def trial(al):
            fn = f + al * df
            if positivity == "log":  # same slope g·df at al = 0
                log_step = al * onp.minimum(df, 0.0) / f
                down = f * onp.exp(onp.maximum(log_step, -_LOG_SHRINK))
                fn = onp.maximum(onp.where(df < 0, down, fn), _TINY)
            if line_search == "exact":
                dn, gdn = data_vg(fn)
            elif positivity == "log":  # not along df: one more product
                step = fn - f
                Hs = onp.asarray(hv(np.asarray(step), context))
                counts["hvps"] += 1
                dn, gdn = d + float((gd + 0.5 * Hs) @ step), gd + Hs
            else:
                dn = d + al * gd_df + 0.5 * al * al * curv
                gdn = gd + al * Td
            return dn + _entropy(fn, a, q), (fn, dn, gdn)

        first = 1.0 if positivity == "log" else _boundary_step(f, df)
        found = _armijo(J, gdf, first, trial)
        if found is None:
            if stale:  # perhaps the drift's fault: not a strike
                refresh_gradient()
                continue
            strikes += 1
            if strikes >= 2:
                reason = "stalled"
                break
            continue
        alpha, Jn, (fn, dn, gdn) = found
        strikes, fstate = 0, forcing.state()
        if line_search == "quadratic":
            accepted += 1
            if accepted % max(int(refresh), 1) == 0:
                dn, gdn = data_vg(fn)
                Jn = dn + _entropy(fn, a, q)
                stale = False
            else:
                stale = hv is not exact
        f, d, gd, J = fn, dn, gdn, Jn
        steps += 1
        trace.append((steps, time.perf_counter() - t0, J))
        if callback is not None:
            callback(steps, f, J)
    wall = time.perf_counter() - t0
    d, gd = data_vg(f)  # exact, outside the wall clock
    gmax = float(onp.max(onp.abs(gd + _entropy_grad(f, a, q))))
    return NewtonCGResult(
        f=f,
        reason=reason,
        value=d + _entropy(f, a, q),
        grad_inf=gmax,
        decrement=decrement,
        steps=steps,
        hvps=counts["hvps"],
        value_grads=counts["vgs"],
        wall=wall,
        trace=trace,
        forcing_state=fstate,
    )
