"""Tests for virgil.newton_cg against a host-numpy reference of the virgil-validation solver (alma_optim 2500710)."""

import contextlib
import warnings

import jax
import jax.numpy as np
import numpy as onp
import pytest
from scipy.special import xlogy

from virgil.newton_cg import (
    _gap,
    ForcingTerm,
    _armijo,
    _boundary_step,
    _direction,
    _make_solver,
    cg_solve_scaled,
    decrement_bounds,
    newton_cg,
    newton_certificate,
)


@pytest.fixture(autouse=True)
def _float64():
    with jax.enable_x64(True):
        yield


N, W = 48, 0.5


def _problem(seed=0):
    rng = onp.random.default_rng(seed)
    A = rng.normal(size=(30, N)) / onp.sqrt(N)
    f_true = onp.exp(rng.normal(size=N)) * (rng.random(N) > 0.3)
    f_true += 1e-3
    y = A @ f_true + 0.01 * rng.normal(size=30)
    T = A.T @ A
    r = A.T @ y
    return T, r, float(f_true.sum())


def _ref_cg(matvec, b, pre, rtol, maxit):
    x, r = onp.zeros_like(b), b.copy()
    z = pre(r)
    p, rz, nb = z.copy(), float(r @ z), onp.linalg.norm(b)
    for k in range(1, maxit + 1):
        Ap = matvec(p)
        den = float(p @ Ap)
        if den <= 0:
            return x, k
        a = rz / den
        x += a * p
        r -= a * Ap
        if onp.linalg.norm(r) < rtol * nb:
            return x, k
        z = pre(r)
        rzn = float(r @ z)
        p = z + rzn / rz * p
        rz = rzn
    return x, maxit


class _RefForcing:
    """Eisenstat-Walker choice 2 written out independently of virgil.newton_cg.ForcingTerm."""

    def __init__(self, mode, floor):
        self.mode, self.floor, self.eta, self.prev = mode, floor, 0.5, None

    def next(self, bnorm):
        if self.mode == "fixed":
            return self.floor
        if self.prev is not None:
            eta = 0.9 * (bnorm / self.prev) ** 2
            if 0.9 * self.eta**2 > 0.1:
                eta = max(eta, 0.9 * self.eta**2)
            self.eta = min(max(eta, self.floor), 0.5)
        self.prev = bnorm
        return self.eta


def _ref_newton(T, r, flux, steps, floor=1e-3, forcing="ew", maxit=300):
    """The vv loop: scaled system, fraction to boundary, Armijo, ForcingTerm. Returns the iterates."""
    q, a = flux / N, W / flux
    ent = lambda f: a * onp.sum(xlogy(f, f / q) - f + q)  # noqa: E731
    J = lambda f: 0.5 * f @ T @ f - r @ f + ent(f)  # noqa: E731
    grad = lambda f: T @ f - r + a * onp.log(f / q)  # noqa: E731
    f = onp.full(N, q)
    ft = _RefForcing(forcing, floor)
    out = []
    for _ in range(steps):
        g = grad(f)
        X = onp.sqrt(f)
        shift = 4 * W / flux
        diag = 4 * f * onp.diag(T) + shift
        eta = ft.next(float(onp.linalg.norm(2 * X * g)))
        delta, _ = _ref_cg(
            lambda v: 4 * X * (T @ (X * v)) + shift * v,
            -2 * X * g,
            lambda z: z / diag,
            eta,
            maxit,
        )
        df = 2 * X * delta
        neg = df < 0
        alpha = (
            min(1.0, 0.9 * onp.min(f[neg] / -df[neg])) if neg.any() else 1.0
        )
        for _ in range(40):
            if J(f + alpha * df) <= J(f) + 1e-4 * alpha * (
                g @ df
            ) + 1e-14 * abs(J(f)):
                break
            alpha *= 0.5
        f = f + alpha * df
        out.append(f.copy())
    return out


def _run(T, r, flux, **kw):
    Tj, rj = np.asarray(T), np.asarray(r)
    vg = lambda f: (0.5 * f @ Tj @ f - rj @ f, Tj @ f - rj)  # noqa: E731
    args = dict(weight=W, flux=flux, hessian_diag=np.diag(Tj), max_steps=12)
    args.update(kw)
    return (
        newton_cg(vg, lambda v: Tj @ v, onp.full(N, flux / N), **args),
        vg,
        Tj,
    )


def _rel(a, b):
    return float(onp.sqrt(onp.mean((a - b) ** 2)) / onp.max(onp.abs(b)))


@pytest.mark.parametrize("forcing", ["ew", "fixed"])
def test_matches_vv_reference_iterates(forcing):
    T, r, flux = _problem()
    floor = 1e-3 if forcing == "ew" else 1e-8
    ref = _ref_newton(T, r, flux, 6, floor=floor, forcing=forcing)
    got = []
    res, _, _ = _run(
        T,
        r,
        flux,
        max_steps=6,
        cg_forcing=forcing,
        cg_tol=floor,
        callback=lambda k, f, J: got.append(f.copy()),
    )
    assert len(got) == len(ref)
    for g, e in zip(got, ref):
        assert _rel(g, e) < 1e-6


def test_device_cg_matches_reference_cg():
    T, r, flux = _problem(1)
    f = onp.exp(onp.random.default_rng(2).normal(size=N)) + 0.1
    g = onp.random.default_rng(3).normal(size=N)
    X = onp.sqrt(f)
    shift = 4 * W / flux
    diag = 4 * f * onp.diag(T) + shift
    b = -2 * X * g
    x_ref, k_ref = _ref_cg(
        lambda v: 4 * X * (T @ (X * v)) + shift * v,
        b,
        lambda z: z / diag,
        1e-8,
        300,
    )
    Tj = np.asarray(T)
    x, k, rel, ok = cg_solve_scaled(
        lambda v: Tj @ v,
        f,
        g,
        weight=W,
        flux=flux,
        rtol=1e-8,
        maxit=300,
        hessian_diag=onp.diag(T),
    )
    # Rounding alone moves the count: the NumPy reference takes 79 to 85
    # iterations over 300 reorderings of the 48 unknowns, answers within 7e-9.
    assert ok and rel < 1e-8 and abs(k - k_ref) <= 6
    assert _rel(x, x_ref) < 1e-6


def test_converges_and_certificate():
    T, r, flux = _problem()
    res, vg, Tj = _run(T, r, flux, max_steps=60, dtol=1e-13)
    assert res.reason == "converged"
    cert = newton_certificate(
        vg,
        lambda v: Tj @ v,
        res.f,
        weight=W,
        flux=flux,
        rtol=1e-10,
        hessian_diag=np.diag(Tj),
        dtol=1e-8,
    )
    assert (
        cert["converged"]
        and cert["decrement"] < 1e-10
        and cert["grad_inf"] < 1e-6
    )
    assert res.grad_inf < 1e-6


def test_quadratic_line_search_same_optimum():
    T, r, flux = _problem()
    base, _, _ = _run(T, r, flux, max_steps=60, dtol=1e-13)
    quad, _, _ = _run(
        T,
        r,
        flux,
        max_steps=60,
        dtol=1e-13,
        line_search="quadratic",
        refresh=3,
    )
    assert quad.reason == "converged"
    assert _rel(quad.f, base.f) < 1e-6
    assert quad.value_grads < base.value_grads


def test_float32_cg_same_optimum():
    T, r, flux = _problem()
    T32 = np.asarray(T, np.float32)
    base, _, _ = _run(T, r, flux, max_steps=60, dtol=1e-12)
    low, _, _ = _run(
        T,
        r,
        flux,
        max_steps=60,
        dtol=1e-12,
        cg_precision="float32",
        hvp_lowprec=lambda v: T32 @ v,
        line_search="quadratic",
    )
    assert low.reason == "converged"
    assert _rel(low.f, base.f) < 1e-6


def test_hessian_free_matvec():
    """The Hessian is never formed: a matrix-free circulant T from FFTs, checked against the dense solve."""
    shape = (8, 8)
    n = 64
    rng = onp.random.default_rng(5)
    spec = rng.random((8, 5)) + 0.1  # rfft2 half-spectrum, positive
    Tm = lambda v: np.fft.irfft2(
        np.fft.rfft2(v.reshape(shape)) * spec, s=shape
    ).ravel()  # noqa: E731
    Td = onp.stack(
        [onp.asarray(Tm(np.asarray(e))) for e in onp.eye(n)], axis=1
    )
    rr = Td @ (onp.exp(rng.normal(size=n)) * 0.1) + 0.01 * rng.normal(size=n)
    rj = np.asarray(rr)
    vg = lambda f: (0.5 * f @ Tm(f) - rj @ f, Tm(f) - rj)  # noqa: E731
    flux = float(rr.sum()) + 1.0
    res = newton_cg(
        vg,
        Tm,
        onp.full(n, flux / n),
        weight=W,
        flux=flux,
        max_steps=80,
        dtol=1e-13,
    )
    ref = newton_cg(
        lambda f: (
            0.5 * f @ np.asarray(Td) @ f - rj @ f,
            np.asarray(Td) @ f - rj,
        ),
        lambda v: np.asarray(Td) @ v,
        onp.full(n, flux / n),
        weight=W,
        flux=flux,
        max_steps=80,
        dtol=1e-13,
    )
    assert res.reason == "converged"
    assert _rel(res.f, ref.f) < 1e-6


def test_option_errors():
    T, r, flux = _problem()
    with pytest.raises(ValueError):
        _run(T, r, flux, cg_precision="float32")
    with pytest.raises(ValueError):
        _run(T, r, flux, line_search="nope")
    with pytest.raises(ValueError):
        ForcingTerm("bad")


def test_boundary_step_and_armijo_helpers():
    f = onp.array([1.0, 2.0])
    assert _boundary_step(f, onp.array([-2.0, 1.0])) == pytest.approx(0.45)
    assert _boundary_step(f, onp.array([1.0, 1.0])) == 1.0
    # J(a) = (a - 0.3)^2 from J(0) = 0.09, slope -0.6: a = 1 fails, 0.5 passes
    got = _armijo(0.09, -0.6, 1.0, lambda a: ((a - 0.3) ** 2, a))
    assert got[0] == 0.5 and got[2] == 0.5
    assert _armijo(0.0, 1.0, 1.0, lambda a: (a + 1.0, a)) is None


def test_direction_is_descent_and_falls_back():
    T, r, flux = _problem()
    Tj = np.asarray(T)
    solver = _make_solver(lambda v: Tj @ v, None)
    f = onp.full(N, flux / N)
    g = T @ f - r + (W / flux) * onp.log(f / (flux / N))
    shift = 4 * W / flux
    df, k, ok = _direction(solver, f, g, np.diag(Tj), 1e-3, 300, shift)
    assert k > 0 and ok and g @ df < 0
    df0, k0, ok0 = _direction(
        solver, f, g, np.diag(Tj), 1e-3, 0, shift
    )  # no CG iterations: x = 0, the fallback
    assert k0 == 0 and not ok0 and g @ df0 < 0


def test_forcing_term_formula_by_hand():
    ft = ForcingTerm("ew", floor=1e-3)
    assert ft.next(8.0) == 0.5  # eta_0 = eta_max
    # ratio 0.5: 0.9 * 0.25 = 0.225; safeguard 0.9 * 0.5**2 = 0.225 > 0.1, so max(0.225, 0.225)
    assert ft.next(4.0) == pytest.approx(0.225)
    # ratio 0.1: 0.9 * 0.01 = 0.009; safeguard 0.9 * 0.225**2 = 0.0455 < 0.1, not applied
    assert ft.next(0.4) == pytest.approx(0.009)
    # ratio 0.01: 0.9e-4 clipped up to the floor
    assert ft.next(0.004) == 1e-3
    # a growing norm: ratio 100 gives 9000, clipped to eta_max
    assert ft.next(0.4) == 0.5
    assert ForcingTerm("fixed", floor=2e-3).next(5.0) == 2e-3


def test_certificate_honours_prior_level():
    T, r, flux = _problem()
    q = 0.3 * flux / N
    res, vg, Tj = _run(T, r, flux, max_steps=80, dtol=1e-13, prior_level=q)
    kw = dict(weight=W, flux=flux, rtol=1e-10, hessian_diag=np.diag(Tj))
    good = newton_certificate(
        vg, lambda v: Tj @ v, res.f, prior_level=q, **kw, dtol=1e-8
    )
    bad = newton_certificate(vg, lambda v: Tj @ v, res.f, **kw, dtol=1e-8)
    assert good["grad_inf"] < 1e-6 and good["decrement"] < 1e-10
    assert bad["grad_inf"] > 1e-3


def test_float32_products_are_used():
    T, r, flux = _problem()
    T32 = np.asarray(T, np.float32)
    seen = []

    def low(v):
        seen.append(v.dtype)
        return T32 @ v

    res, _, _ = _run(
        T, r, flux, max_steps=3, cg_precision="float32", hvp_lowprec=low
    )
    assert seen and all(d == np.float32 for d in seen)
    assert res.f.dtype == onp.float64
    # a deliberately different (still PSD) product changes the CG solution
    f = onp.full(N, flux / N)
    g = onp.random.default_rng(4).normal(size=N)
    kw = dict(
        weight=W, flux=flux, rtol=1e-8, maxit=300, hessian_diag=onp.diag(T)
    )
    x_hi = cg_solve_scaled(lambda v: np.asarray(T) @ v, f, g, **kw)[0]
    x_lo = cg_solve_scaled(
        lambda v: np.asarray(T) @ v,
        f,
        g,
        hvp_lowprec=lambda v: 2.0 * np.asarray(T, np.float32) @ v,
        **kw,
    )[0]
    assert _rel(x_lo, x_hi) > 1e-3


def test_certificate_matches_dense_formula_off_optimum():
    T, r, flux = _problem()
    q = 0.5 * flux / N
    f = onp.exp(onp.random.default_rng(7).normal(size=N)) * flux / N
    Tj, rj = np.asarray(T), np.asarray(r)
    vg = lambda x: (0.5 * x @ Tj @ x - rj @ x, Tj @ x - rj)  # noqa: E731
    cert = newton_certificate(
        vg,
        lambda v: Tj @ v,
        f,
        weight=W,
        flux=flux,
        prior_level=q,
        rtol=1e-11,
        hessian_diag=np.diag(Tj),
        dtol=1e-8,
    )
    g = T @ f - r + (W / flux) * onp.log(f / q)
    H = T + onp.diag((W / flux) / f)
    assert cert["decrement"] == pytest.approx(
        0.5 * g @ onp.linalg.solve(H, g), rel=1e-8
    )
    assert cert["grad_inf"] == pytest.approx(onp.max(onp.abs(g)), rel=1e-12)


def test_input_validation():
    T, r, flux = _problem()
    with pytest.raises(ValueError):
        newton_cg(
            lambda f: (0.0 * f.sum(), 0.0 * f),
            lambda v: v,
            onp.zeros(N),
            weight=W,
            flux=flux,
        )
    with pytest.raises(ValueError):
        _run(T, r, flux, weight=-1.0)


def _ctx_problem():
    """Quadratic data term ``½ fᵀTf − rᵀf`` taking ``T`` and ``r`` as the traced context, with a trace counter."""
    traces = dict(vg=0, hvp=0)

    def vg(f, ctx):
        traces["vg"] += 1
        T, r = ctx
        return 0.5 * f @ T @ f - r @ f, T @ f - r

    def hvp(v, ctx):
        traces["hvp"] += 1
        return ctx[0] @ v

    return vg, hvp, traces


def test_context_reuses_one_compiled_program():
    vg, hvp, traces = _ctx_problem()
    results = []
    for seed in range(4):  # nuisance values change; shapes do not
        T, r, flux = _problem(seed)
        ctx = (np.asarray(T), np.asarray(r))
        res = newton_cg(
            vg,
            hvp,
            onp.full(N, flux / N),
            weight=W,
            flux=flux,
            hessian_diag=onp.diag(T),
            dtol=1e-12,
            max_steps=60,
            context=ctx,
        )
        # the same fit through the closure path (a fresh closure per call, as before)
        Tj, rj = ctx
        ref = newton_cg(
            lambda f: (0.5 * f @ Tj @ f - rj @ f, Tj @ f - rj),
            lambda v: Tj @ v,
            onp.full(N, flux / N),
            weight=W,
            flux=flux,
            hessian_diag=onp.diag(T),
            dtol=1e-12,
            max_steps=60,
        )
        results.append((res, ref))
    assert traces["vg"] == 1, traces
    assert traces["hvp"] <= 2, traces  # one CG trace, one standalone hvp trace
    for res, ref in results:
        assert res.reason == ref.reason
        assert res.steps == ref.steps
        onp.testing.assert_allclose(res.f, ref.f, rtol=1e-12)


def test_context_certificate_and_cg_solve():
    vg, hvp, traces = _ctx_problem()
    for seed in range(3):
        T, r, flux = _problem(seed)
        ctx = (np.asarray(T), np.asarray(r))
        f = onp.full(N, flux / N)
        cert = newton_certificate(
            vg, hvp, f, weight=W, flux=flux, context=ctx, dtol=1e-8
        )
        Tj, rj = ctx
        ref = newton_certificate(
            lambda x: (0.5 * x @ Tj @ x - rj @ x, Tj @ x - rj),
            lambda v: Tj @ v,
            f,
            weight=W,
            flux=flux,
            dtol=1e-8,
        )
        assert cert["decrement"] == pytest.approx(ref["decrement"], rel=1e-10)
    assert traces["vg"] == 1, traces


def test_forcing_state_warm_start():
    """A restored state gives the Eisenstat-Walker formula from ``prev``; a cold start gives ``eta_max``."""
    prev, eta_prev, bnorm = 2.0, 0.4, 1.0
    cold, warm = ForcingTerm(), ForcingTerm(state=(eta_prev, prev))
    assert cold.next(bnorm) == cold.eta_max
    eta = 0.9 * (bnorm / prev) ** 2
    safe = 0.9 * eta_prev**2
    expect = onp.clip(max(eta, safe) if safe > 0.1 else eta, 1e-3, 0.5)
    assert warm.next(bnorm) == pytest.approx(expect)
    assert expect != cold.eta_max
    T, r, flux = _problem()
    Tj, rj = np.asarray(T), np.asarray(r)
    res = newton_cg(
        lambda f: (0.5 * f @ Tj @ f - rj @ f, Tj @ f - rj),
        lambda v: Tj @ v,
        onp.full(N, flux / N),
        weight=W,
        flux=flux,
        max_steps=2,
    )
    assert res.forcing_state[1] is not None and res.forcing_state[0] <= 0.5


def test_closure_path_is_not_cached():
    """Mutating state read by a bound method between calls changes the answer."""

    class Model:
        def __init__(self, T, r):
            self.T, self.r = T, r

        def vg(self, f):
            return 0.5 * f @ self.T @ f - self.r @ f, self.T @ f - self.r

        def hvp(self, v):
            return self.T @ v

    T, r, flux = _problem()
    m = Model(np.asarray(T), np.asarray(r))
    kw = dict(weight=W, flux=flux, max_steps=12)
    f0 = onp.full(N, flux / N)
    first = newton_cg(m.vg, m.hvp, f0, **kw)
    m.r = 0.5 * m.r
    second = newton_cg(m.vg, m.hvp, f0, **kw)
    assert _rel(first.f, second.f) > 1e-3


def test_forcing_state_continues_a_run():
    """Three steps then one with the saved state equals four steps in one call."""
    T, r, flux = _problem()
    Tj, rj = np.asarray(T), np.asarray(r)
    vg = lambda f: (0.5 * f @ Tj @ f - rj @ f, Tj @ f - rj)  # noqa: E731
    hv = lambda v: Tj @ v  # noqa: E731
    kw = dict(weight=W, flux=flux, hessian_diag=onp.diag(T))
    f0 = onp.full(N, flux / N)
    full = newton_cg(vg, hv, f0, max_steps=4, **kw)
    a = newton_cg(vg, hv, f0, max_steps=3, **kw)
    warm = newton_cg(
        vg, hv, a.f, max_steps=1, forcing_state=a.forcing_state, **kw
    )
    onp.testing.assert_allclose(warm.f, full.f, rtol=1e-13)
    assert a.hvps + warm.hvps == full.hvps


def test_context_cg_solve_and_certificate_share_kernels():
    """``cg_solve_scaled`` and ``newton_certificate`` at a generic ``f``/``prior_level`` agree with the closure path, sharing one CG solver."""
    vg, hvp, traces = _ctx_problem()
    for seed in range(3):
        T, r, flux = _problem(seed)
        ctx = (np.asarray(T), np.asarray(r))
        f = onp.exp(onp.random.default_rng(seed).normal(size=N)) * flux / N
        q = 0.7 * flux / N
        kw = dict(weight=W, flux=flux, prior_level=q)
        cert = newton_certificate(vg, hvp, f, context=ctx, **kw, dtol=1e-8)
        Tj, rj = ctx
        ref = newton_certificate(
            lambda x: (0.5 * x @ Tj @ x - rj @ x, Tj @ x - rj),
            lambda v: Tj @ v,
            f,
            **kw,
            dtol=1e-8,
        )
        assert cert["decrement"] == pytest.approx(ref["decrement"], rel=1e-10)
        g = onp.asarray(Tj @ f - rj) + (W / flux) * onp.log(f / q)
        d1 = cg_solve_scaled(
            hvp, f, g, weight=W, flux=flux, rtol=1e-8, maxit=200, context=ctx
        )[0]
        d2 = cg_solve_scaled(
            lambda v: Tj @ v, f, g, weight=W, flux=flux, rtol=1e-8, maxit=200
        )[0]
        onp.testing.assert_allclose(d1, d2, rtol=1e-10)
    # one CG trace shared by both entry points, one for the certificate's bound
    assert traces["hvp"] == 2, traces


def test_unhashable_callable_skips_the_cache():
    class Obj:
        __hash__ = None  # unhashable, like an array-bearing dataclass

        def __call__(self, f, ctx):
            return 0.5 * f @ ctx[0] @ f - ctx[1] @ f, ctx[0] @ f - ctx[1]

    class Hv(Obj):
        def __call__(self, v, ctx):
            return ctx[0] @ v

    T, r, flux = _problem()
    res = newton_cg(
        Obj(),
        Hv(),
        onp.full(N, flux / N),
        weight=W,
        flux=flux,
        context=(np.asarray(T), np.asarray(r)),
        max_steps=3,
    )
    assert res.steps > 0


def test_context_float32_inner_products_and_warmup_once():
    """``hvp_lowprec`` gets float32 ``v`` and context; the kernels warm once per signature."""
    seen = []
    traces = dict(vg=0)

    def vg(f, ctx):
        traces["vg"] += 1
        return 0.5 * f @ ctx[0] @ f - ctx[1] @ f, ctx[0] @ f - ctx[1]

    def lo(v, ctx):
        seen.append((v.dtype, ctx[0].dtype))
        return ctx[0] @ v

    def hvp(v, ctx):
        return ctx[0] @ v

    for seed in range(2):
        T, r, flux = _problem(seed)
        res = newton_cg(
            vg,
            hvp,
            onp.full(N, flux / N),
            weight=W,
            flux=flux,
            hvp_lowprec=lo,
            cg_precision="float32",
            context=(np.asarray(T), np.asarray(r)),
            max_steps=4,
        )
        assert res.steps > 0
    assert seen and all(d == (np.float32, np.float32) for d in seen)
    assert traces["vg"] == 1, traces


def test_faint_pixel_is_not_reported_converged():
    """A pixel at 1e-200 barely moves the decrement; `dtol` alone must not certify the run."""
    T, r, flux = _problem()
    f0 = onp.full(N, flux / N)
    f0[0] = 1e-200
    Tj, rj = np.asarray(T), np.asarray(r)
    vg = lambda f: (0.5 * f @ Tj @ f - rj @ f, Tj @ f - rj)  # noqa: E731
    res = newton_cg(
        vg,
        lambda v: Tj @ v,
        f0,
        weight=W,
        flux=flux,
        hessian_diag=np.diag(Tj),
        max_steps=60,
        dtol=1e-13,
    )
    assert res.reason in ("stalled", "max_steps")
    # a healthy start still converges
    assert _run(T, r, flux, max_steps=60, dtol=1e-13)[0].reason == "converged"


@pytest.mark.parametrize("positivity", ["boundary", "log"])
@pytest.mark.parametrize("tiny", [1e-200, 1e-60])
def test_faint_pixels_never_give_a_false_converged(tiny, positivity):
    """ "converged" means the optimum, faint pixels or not, under either step rule."""
    T, r, flux = _problem()
    best = _run(T, r, flux, max_steps=60, dtol=1e-13)[0]
    Tj, rj = np.asarray(T), np.asarray(r)
    f0 = onp.array(best.f)
    f0[onp.argsort(best.f)[-3:]] = tiny  # the three brightest
    res = newton_cg(
        lambda f: (0.5 * f @ Tj @ f - rj @ f, Tj @ f - rj),
        lambda v: Tj @ v,
        f0,
        weight=W,
        flux=flux,
        hessian_diag=np.diag(Tj),
        max_steps=60,
        dtol=1e-13,
        positivity=positivity,
    )
    # limit: rounding, J is about 20 nats
    assert res.reason != "converged" or res.value - best.value < 1e-9


def test_hessian_diag_may_be_an_image():
    """A 2-D diagonal is flattened like `f0`, in the solver and the direction."""
    T, r, flux = _problem()
    Tj = np.asarray(T)
    d2 = np.diag(Tj).reshape(6, 8)
    vg = lambda f: (  # noqa: E731
        0.5 * f.ravel() @ Tj @ f.ravel() - r @ f.ravel(),
        (Tj @ f.ravel() - r).reshape(f.shape),
    )
    f0 = onp.full((6, 8), flux / N)
    kw = dict(weight=W, flux=flux, max_steps=12)
    a = newton_cg(
        vg,
        lambda v: (Tj @ v.ravel()).reshape(v.shape),
        f0,
        hessian_diag=d2,
        **kw,
    )
    flat = _run(T, r, flux)[0]
    assert onp.allclose(a.f.ravel(), flat.f, rtol=1e-8)


@pytest.mark.parametrize("c", [1e-5, 1e7, 1e9])
def test_dtol_stop_is_flux_unit_free(c):
    """Rescaling the image f -> c f (chi2 fixed) must not change the stop: healthy converges, faint pixel does not."""
    T, r, flux = _problem()
    Tc, rc, fc = T / c**2, r / c, flux * c
    assert _run(Tc, rc, fc, max_steps=60, dtol=1e-13)[0].reason == "converged"
    Tj, rj = np.asarray(Tc), np.asarray(rc)
    vg = lambda f: (0.5 * f @ Tj @ f - rj @ f, Tj @ f - rj)  # noqa: E731
    f0 = onp.full(N, fc / N)
    f0[0] = 1e-200
    res = newton_cg(
        vg,
        lambda v: Tj @ v,
        f0,
        weight=W,
        flux=fc,
        hessian_diag=np.diag(Tj),
        max_steps=60,
        dtol=1e-13,
    )
    assert res.reason in ("stalled", "max_steps")


def test_2d_hessian_diag_in_certificate_and_cg_solve():
    """`newton_certificate` and `cg_solve_scaled` accept an image-shaped diagonal like the flat one."""
    T, r, flux = _problem()
    Tj, rj = np.asarray(T), np.asarray(r)
    d = np.diag(Tj)
    vg = lambda f: (0.5 * f @ Tj @ f - rj @ f, Tj @ f - rj)  # noqa: E731
    hv = lambda v: Tj @ v  # noqa: E731
    f = onp.full(N, flux / N)
    kw = dict(weight=W, flux=flux)
    c1 = newton_certificate(vg, hv, f, hessian_diag=d, **kw, dtol=1e-8)
    c2 = newton_certificate(
        vg, hv, f, hessian_diag=d.reshape(6, 8), **kw, dtol=1e-8
    )
    assert onp.isclose(c1["decrement"], c2["decrement"], rtol=1e-10)
    g = onp.asarray(vg(f)[1])
    s1 = cg_solve_scaled(hv, f, g, rtol=1e-8, maxit=200, hessian_diag=d, **kw)
    s2 = cg_solve_scaled(
        lambda v: (Tj @ v.ravel()).reshape(6, 8),
        f.reshape(6, 8),
        g.reshape(6, 8),
        rtol=1e-8,
        maxit=200,
        hessian_diag=d.reshape(6, 8),
        **kw,
    )
    assert onp.allclose(s1[0], onp.ravel(s2[0]), rtol=1e-8)


def test_high_snr_fit_with_bright_pixels_converges():
    """The gate sees the data curvature: a strong, nearly noiseless data term still stops on `dtol` (entropy curvature alone never does)."""
    rng = onp.random.default_rng(3)
    A = rng.normal(size=(40, N)) / onp.sqrt(N) * 30.0
    ft = onp.exp(rng.normal(size=N) * 0.3) + 0.5
    y = A @ ft + 1e-6 * rng.normal(size=40)
    res, _, _ = _run(
        A.T @ A,
        A.T @ y,
        float(ft.sum()),
        max_steps=30,
        dtol=1e-13,
        weight=1e-8,
    )
    assert res.reason == "converged" and res.steps <= 10


def test_gap_value_and_certificate_threshold():
    """Pins `_gap` by hand and the size of the certificate threshold (neither loosened nor tightened)."""
    assert onp.isclose(
        _gap(onp.array([2.0, 1.0]), 0.5, 2.0, onp.array([0.0, 3.0])),
        0.5 * 4.0 / 0.25,
    )
    T, r, flux = _problem()
    res, vg, Tj = _run(T, r, flux, max_steps=60, dtol=1e-13)
    f = res.f.copy()
    f[0] *= 1.0 + 1e-3  # gradient ~1e-3, so the per-pixel gap is ~2e-6
    kw = dict(weight=W, flux=flux, rtol=1e-10, hessian_diag=np.diag(Tj))
    assert newton_certificate(vg, lambda v: Tj @ v, f, dtol=1e-3, **kw)[
        "converged"
    ]
    assert not newton_certificate(vg, lambda v: Tj @ v, f, dtol=1e-12, **kw)[
        "converged"
    ]


def test_certificate_is_not_converged_with_a_faint_pixel():
    """At a start with a 1e-200 pixel the Newton decrement is ~0 but the iterate is far from the optimum."""
    T, r, flux = _problem()
    Tj, rj = np.asarray(T), np.asarray(r)
    vg = lambda f: (0.5 * f @ Tj @ f - rj @ f, Tj @ f - rj)  # noqa: E731
    f = onp.full(N, flux / N)
    f[0] = 1e-200
    c = newton_certificate(
        vg,
        lambda v: Tj @ v,
        f,
        weight=W,
        flux=flux,
        rtol=1e-10,
        hessian_diag=np.diag(Tj),
        dtol=1e-8,
    )
    assert not c["converged"]


def test_scalar_hessian_diag_everywhere():
    """A scalar `hessian_diag` is accepted by `newton_cg`, `newton_certificate` and `cg_solve_scaled`."""
    T, r, flux = _problem()
    Tj, rj = np.asarray(T), np.asarray(r)
    vg = lambda f: (0.5 * f @ Tj @ f - rj @ f, Tj @ f - rj)  # noqa: E731
    hv = lambda v: Tj @ v  # noqa: E731
    f = onp.full(N, flux / N)
    kw = dict(weight=W, flux=flux)
    assert newton_cg(vg, hv, f, hessian_diag=1.0, max_steps=3, **kw).steps == 3
    assert "decrement" in newton_certificate(
        vg, hv, f, hessian_diag=1.0, **kw, dtol=1e-8
    )
    g = onp.asarray(vg(f)[1])
    assert cg_solve_scaled(
        hv, f, g, rtol=1e-6, maxit=100, hessian_diag=1.0, **kw
    )[3]


def _system(seed=0):
    """A random positive image, its full gradient, a data Hessian and the
    exact decrement ``½ gᵀH⁻¹g`` of ``H = T + (W/F)/f``, solved densely."""
    T, r, flux = _problem(seed)
    f = onp.random.default_rng(seed + 100).uniform(0.2, 2.0, N) * flux / N
    g = T @ f - r + W / flux * onp.log(f * N / flux)
    H = T + onp.diag(W / flux / f)
    return T, f, g, flux, 0.5 * float(g @ onp.linalg.solve(H, g))


@pytest.mark.parametrize("seed", [0, 1])
def test_decrement_bounds_bracket_the_dense_value_at_every_cg_iterate(seed):
    T, f, g, flux, exact = _system(seed)
    hv = lambda v: np.asarray(T) @ v  # noqa: E731
    kw = dict(weight=W, flux=flux)
    for k in (1, 2, 4, 8, 16, 2 * N):
        x = cg_solve_scaled(hv, f, g, rtol=0.0, maxit=k, **kw)[0]
        lower, upper = decrement_bounds(hv, f, g, x, **kw)
        # limit: rounding: n eps cond(M) ~ 48 * 2e-16 * 1e3 = 1e-11 relative
        assert lower <= exact * (1 + 1e-10)
        assert upper >= exact * (1 - 1e-10)
    # limit: rounding: as above, with CG converged the two bounds meet
    assert lower == pytest.approx(exact, rel=1e-9)
    assert upper == pytest.approx(exact, rel=1e-9)


def test_decrement_bounds_refuse_a_float32_product():
    T, f, g, flux, _ = _system()
    low = lambda v: (np.asarray(T) @ v).astype(np.float32)  # noqa: E731
    with pytest.raises(TypeError, match="float64"):
        decrement_bounds(low, f, g, 0.0 * f, weight=W, flux=flux)


def _soft_mode(dtol):
    """A uniform gradient along the one direction the data do not see, at
    ``f = q`` uniform: the decrement is ``10 dtol`` while every pixel's own
    term, which includes the large data curvature, is far below ``dtol``."""
    flux, a = float(N), W / N
    K = 1e4 * a
    T = K * (onp.eye(N) - onp.full((N, N), 1.0 / N))
    f = onp.full(N, flux / N)
    c = onp.sqrt(2 * 10 * dtol * a / N)  # ½ c² N / a = 10 dtol
    r = T @ f - c
    return np.asarray(T), np.asarray(r), f, flux


def test_certificate_needs_the_decrement_itself_below_dtol():
    dtol = 1e-3
    T, r, f, flux = _soft_mode(dtol)
    vg = lambda x: (0.5 * x @ T @ x - r @ x, T @ x - r)  # noqa: E731
    out = newton_certificate(
        vg,
        lambda v: T @ v,
        f,
        weight=W,
        flux=flux,
        rtol=1e-10,
        hessian_diag=np.diag(T),
        dtol=dtol,
    )
    # limit: rounding: two CG steps on two eigenvalues
    assert out["decrement"] == pytest.approx(10 * dtol, rel=1e-8)
    assert not out["converged"]


@pytest.mark.parametrize("diag", [True, False])
def test_gap_threshold_is_dtol_itself(diag):
    """A faint pixel barely moves the decrement; its own term
    ``½ g²/(a/q + H_ii)`` is 3 dtol, so a gate ten times looser would certify
    it. Without ``hessian_diag`` the certificate finds ``H_ii`` itself."""
    dtol, flux, a = 1e-6, float(N), W / N
    f = onp.full(N, flux / N)
    f[0] = 1e-30
    T = np.eye(N) * 4 * a
    g = onp.zeros(N)
    g[0] = onp.sqrt(2 * 3 * dtol * (a + 4 * a))
    r = T @ f - g + a * onp.log(f * N / flux)
    vg = lambda x: (0.5 * x @ T @ x - r @ x, T @ x - r)  # noqa: E731
    hv = lambda v: T @ v  # noqa: E731
    kw = dict(weight=W, flux=flux)
    cert = dict(kw, rtol=1e-10, hessian_diag=np.diag(T) if diag else None)
    out = newton_certificate(vg, hv, f, dtol=dtol, **cert)
    # limit: science: the decrement must be negligible beside dtol
    assert out["decrement"] < 1e-3 * dtol and not out["converged"]
    assert newton_certificate(vg, hv, f, dtol=4 * dtol, **cert)["converged"]

    run = dict(kw, hessian_diag=np.diag(T), cg_forcing="fixed", max_steps=1)
    assert newton_cg(vg, hv, f, dtol=dtol, **run).steps == 1
    loose = newton_cg(vg, hv, f, dtol=4 * dtol, **run)
    assert loose.steps == 0 and loose.reason == "converged"


def test_gap_counts_a_negative_curvature_as_zero():
    """``H_ii < -a/q`` must not turn a pixel's term negative (and hide it)."""
    g, diag = onp.array([2.0]), onp.array([-3.0])
    # limit: rounding: one division
    assert _gap(g, 0.5, 2.0, diag) == pytest.approx(0.5 * 4.0 / 0.25)


@pytest.mark.parametrize("line_search", ["exact", "quadratic"])
def test_log_positivity_lands_on_the_entropy_optimum_in_one_step(line_search):
    """With data linear in ``f`` the optimum is ``q exp(−c/a)``; a Newton step
    taken in ``ln f`` is that, exactly, down to the 100-fold shrink that one
    step is allowed. The boundary cut cannot reach it."""
    flux = float(N)
    a = W / flux
    c = a * onp.linspace(1.0, 20.0, N)
    cj = np.asarray(c)
    vg = lambda f: (cj @ f, cj)  # noqa: E731
    kw = dict(weight=W, flux=flux, max_steps=1, line_search=line_search)
    res = newton_cg(vg, lambda v: 0 * v, onp.ones(N), positivity="log", **kw)
    want = onp.maximum(onp.exp(-c / a), 0.01)
    # limit: rounding: one exp of a number of order 20
    onp.testing.assert_allclose(res.f, want, rtol=1e-12)
    cut = newton_cg(vg, lambda v: 0 * v, onp.ones(N), **kw)
    # limit: science: one cut step stops a nat or more short of the optimum
    assert cut.value > res.value + 1.0


@pytest.mark.parametrize("line_search", ["exact", "quadratic"])
def test_stop_ends_on_a_true_upper_bound_of_the_decrement(line_search):
    T, r, flux = _problem()
    Tj, rj = np.asarray(T), np.asarray(r)
    vg = lambda f: (0.5 * f @ Tj @ f - rj @ f, Tj @ f - rj)  # noqa: E731
    seen = []

    def stop(f, g, upper):
        seen.append(upper)
        return upper <= 1e-6

    res = newton_cg(
        vg,
        lambda v: Tj @ v,
        onp.full(N, flux / N),
        weight=W,
        flux=flux,
        hessian_diag=np.diag(Tj),
        positivity="log",
        line_search=line_search,
        stop=stop,
        max_steps=200,
    )
    f = res.f
    g = T @ f - r + W / flux * onp.log(f * N / flux)
    H = T + onp.diag(W / flux / f)
    # limit: science: the threshold this test's stop asks for
    assert res.reason == "converged" and seen[-1] <= 1e-6
    # limit: rounding: the bound is rigorous, so only float64 error remains
    assert 0.5 * g @ onp.linalg.solve(H, g) <= seen[-1] * (1 + 1e-8)


def test_relinearize_passes_the_iterate_to_the_hessian():
    """Data ``Σ exp(Af) − yᵀAf`` (convex, not quadratic): the Hessian product
    needs the current ``f``. The run ends at a zero gradient, in fewer steps
    than with the Hessian left at its start."""
    rng = onp.random.default_rng(4)
    A = rng.uniform(0.0, 1.0, (30, N)) / N
    y = onp.exp(A @ rng.uniform(0.5, 2.0, N))
    Aj, yj = np.asarray(A), np.asarray(y)

    def vg(f, at):
        m = np.exp(Aj @ f)
        return np.sum(m) - yj @ (Aj @ f), Aj.T @ (m - yj)

    def hvp(v, at):
        return Aj.T @ (np.exp(Aj @ at) * (Aj @ v))

    def frozen(v, at):
        return hvp(v, np.ones(N))

    res, stale = (
        newton_cg(
            vg,
            product,
            onp.full(N, 1.0),
            weight=W,
            flux=float(N),
            relinearize=True,
            positivity="log",
            gtol=1e-9,
            max_steps=50,
        )
        for product in (hvp, frozen)
    )
    f = res.f
    g = A.T @ (onp.exp(A @ f) - y) + W / N * onp.log(f)
    assert res.reason == "converged" and res.steps < stale.steps
    # limit: rounding: the gtol asked of newton_cg
    assert onp.max(onp.abs(g)) < 1e-9


def _on_device(device, line_search, hvp_lowprec=None, seed=0, **kw):
    """A ``cg_device`` run of `_problem` with its data in the context, and the float64 ``T`` and ``r``."""
    T, r, flux = _problem(seed)
    vg, hvp, _ = _ctx_problem()
    res = newton_cg(
        vg,
        hvp,
        onp.full(N, flux / N),
        weight=W,
        flux=flux,
        hessian_diag=onp.diag(T),
        context=(np.asarray(T), np.asarray(r)),
        cg_precision="float32",
        cg_device=device,
        line_search=line_search,
        hvp_lowprec=hvp_lowprec,
        max_steps=60,
        **kw,
    )
    return res, T, r, flux


@pytest.mark.parametrize("line_search", ["exact", "quadratic"])
def test_cg_device_runs_float32_and_reaches_the_float64_optimum(line_search):
    """The CPU stands in for the device; its kernels compile once."""
    seen = []

    def lo(v, ctx):
        seen.append((v.dtype, ctx[0].dtype))
        return ctx[0] @ v

    cpu = jax.devices("cpu")[0]
    for _ in range(2):
        res, T, r, flux = _on_device(cpu, line_search, lo, dtol=1e-12)
    traced = len(seen)
    base, _, _ = _run(T, r, flux, max_steps=60, dtol=1e-12)
    assert res.reason == "converged"
    assert seen and all(d == (np.float32, np.float32) for d in seen)
    assert traced <= 2  # one CG trace and one product trace over both runs
    # limit: science: pixels equal to 1e-6 of the peak, far below any noise
    assert _rel(res.f, base.f) < 1e-6


@pytest.mark.parametrize("test", ["gtol", "dtol", "stop"])
def test_cg_device_converges_only_on_a_float64_gradient(test):
    """A device product 1% wrong, and no refresh, drifts the updated gradient; "converged" must hold for the true one."""
    tol = dict(gtol=1e-6, dtol=1e-12, stop=1e-12)[test]
    seen = []

    def stop(f, g, upper):
        seen.append(g)
        return upper < tol

    res, T, r, flux = _on_device(
        jax.devices("cpu")[0],
        "quadratic",
        lambda v, ctx: 1.01 * (ctx[0] @ v),
        refresh=1000,
        # "stop" takes float64 products along df: "log" adds a device one
        positivity="log" if test == "stop" else "boundary",
        **{test: stop if test == "stop" else tol},
    )
    f = res.f
    g = T @ f - r + W / flux * onp.log(f * N / flux)
    H = T + onp.diag(W / flux / f)
    decrement = 0.5 * g @ onp.linalg.solve(H, g)
    assert res.reason == "converged"
    if test == "gtol":
        # limit: science: the gtol asked of newton_cg
        assert onp.max(onp.abs(g)) < tol
    else:
        # limit: science: the dtol asked of newton_cg
        assert decrement < tol
    if test == "dtol":
        # limit: science: the reported decrement is that of the true gradient,
        # to the 1e-3 relative residual of CG
        assert res.decrement == pytest.approx(decrement, rel=1e-2)
    if test == "stop":
        # limit: rounding: the gradient that ended the run is float64
        onp.testing.assert_allclose(seen[-1], g, rtol=0, atol=1e-12)


@pytest.mark.parametrize("line_search", ["exact", "quadratic"])
@pytest.mark.parametrize("bad", [np.nan, -np.inf])
def test_cg_device_non_finite_products_never_converge(line_search, bad):
    with pytest.warns(UserWarning, match="float32 solve failed") as caught:
        res, T, r, flux = _on_device(
            jax.devices("cpu")[0],
            line_search,
            lambda v, ctx: bad * v,
            dtol=1e9,  # any finite solve would pass
        )
    assert len(caught) == 1  # once, not once per step
    assert res.reason in ("max_steps", "stalled")
    assert onp.isfinite(res.f).all() and onp.isfinite(res.value)
    if line_search == "exact":
        assert res.steps > 0  # the steepest-descent fallback
    else:
        assert res.steps == 0  # no non-finite product passes the line search


@pytest.mark.parametrize(
    "unit, fits", [(1e-18, True), (1e-20, False), (1e20, False)]
)
def test_cg_device_in_other_flux_units(unit, fits):
    """Flux units put 1/unit² in the context: CG runs in units of the flux, or in float64 (warned) if the context does not fit float32."""
    T, r, flux = _problem()
    vg, hvp, _ = _ctx_problem()

    def run(**kw):
        return newton_cg(
            vg,
            hvp,
            onp.full(N, unit * flux / N),
            weight=W,
            flux=unit * flux,
            hessian_diag=onp.diag(T) / unit**2,
            context=(np.asarray(T / unit**2), np.asarray(r / unit)),
            line_search="quadratic",
            dtol=1e-12,
            max_steps=60,
            **kw,
        )

    base = run()
    with (
        contextlib.nullcontext()
        if fits
        else pytest.warns(UserWarning, match="float32")
    ):
        res = run(cg_precision="float32", cg_device=jax.devices("cpu")[0])
    assert base.reason == res.reason == "converged"
    # limit: science: pixels equal to 1e-6 of the peak, far below any noise
    assert _rel(res.f, base.f) < 1e-6


def test_cg_device_grows_a_pixel_below_float32():
    """A pixel at 1e-60 flushes to zero in float32; it must still grow, as in float64."""
    T, r, flux = _problem()
    vg, hvp, _ = _ctx_problem()
    f0 = onp.full(N, flux / N)
    f0[0] = 1e-60

    def run(**kw):
        return newton_cg(
            vg,
            hvp,
            f0,
            weight=W,
            flux=flux,
            hessian_diag=onp.diag(T),
            context=(np.asarray(T), np.asarray(r)),
            positivity="log",
            dtol=1e-12,
            max_steps=100,
            **kw,
        )

    base = run()
    res = run(cg_precision="float32", cg_device=jax.devices("cpu")[0])
    assert base.reason == res.reason == "converged"
    # limit: science: pixels equal to 1e-6 of the peak, far below any noise
    assert _rel(res.f, base.f) < 1e-6


@pytest.mark.parametrize("test", ["dtol", "stop"])
def test_cg_device_step_too_small_is_not_certified(test):
    """A device whose products are far too stiff returns a tiny step and decrement; the float64 bound refuses them."""
    T, r, flux = _problem()
    best = _run(T, r, flux, max_steps=60, dtol=1e-12)[0].f
    H = T + onp.diag(W / flux / best)
    # off the optimum along the softest direction: small in every pixel
    soft = onp.linalg.eigh(H)[1][:, 0]
    f0 = best + 0.5 * onp.min(best / onp.abs(soft)) * soft
    g = T @ f0 - r + W / flux * onp.log(f0 * N / flux)
    decrement = 0.5 * g @ onp.linalg.solve(T + onp.diag(W / flux / f0), g)
    gap = onp.max(0.5 * g * g / (W / flux * N / flux + onp.diag(T)))
    dtol = float(onp.sqrt(gap * decrement))
    assert gap < dtol < decrement  # the per-pixel test alone would pass
    vg, hvp, _ = _ctx_problem()
    res = newton_cg(
        vg,
        hvp,
        f0,
        weight=W,
        flux=flux,
        hessian_diag=onp.diag(T),
        context=(np.asarray(T), np.asarray(r)),
        cg_precision="float32",
        cg_device=jax.devices("cpu")[0],
        hvp_lowprec=lambda v, ctx: ctx[0] @ v + 1e3 * v,
        cg_forcing="fixed",
        max_steps=1,
        **(
            dict(dtol=dtol)
            if test == "dtol"
            else dict(
                stop=lambda f, g, upper: upper < dtol,
                line_search="quadratic",
            )
        ),
    )
    assert res.reason == "max_steps"
    # the device's decrement alone would have certified: a float64 product refused it
    assert res.decrement < dtol


def test_cg_device_stale_gradient_is_refreshed_before_a_strike(monkeypatch):
    """Two failed line searches in a row, the first on an updated gradient, cost one strike, not two."""
    import virgil.newton_cg as module

    calls, search = [], module._armijo

    def flaky(*args):
        calls.append(None)
        return None if len(calls) in (2, 3) else search(*args)

    monkeypatch.setattr(module, "_armijo", flaky)
    res, *_ = _on_device(jax.devices("cpu")[0], "quadratic", dtol=1e-12)
    assert res.reason == "converged"


@pytest.mark.parametrize("unit", [1e-25, 1e25])
def test_cg_device_solves_at_unit_scale(unit):
    """An objective in other units: without rescaling the gradient, CG's squared norms leave float32."""
    T, r, flux = _problem()
    vg, hvp, _ = _ctx_problem()

    def run(k, **kw):
        return newton_cg(
            vg,
            hvp,
            onp.full(N, flux / N),
            weight=W * k,
            flux=flux,
            hessian_diag=k * onp.diag(T),
            context=(np.asarray(k * T), np.asarray(k * r)),
            dtol=k * 1e-12,
            max_steps=60,
            **kw,
        )

    with warnings.catch_warnings():
        warnings.simplefilter("error")  # a healthy device run warns of nothing
        res = run(
            unit, cg_precision="float32", cg_device=jax.devices("cpu")[0]
        )
    assert res.reason == "converged"
    # limit: science: pixels equal to 1e-6 of the peak, far below any noise
    assert _rel(res.f, run(1.0).f) < 1e-6


def test_cg_device_two_alternating_problems_compile_once():
    """Both problems' kernels stay cached: later rounds trace nothing new."""
    problems = [_ctx_problem(), _ctx_problem()]
    T, r, flux = _problem()

    def round_():
        for vg, hvp, _ in problems:
            newton_cg(
                vg,
                hvp,
                onp.full(N, flux / N),
                weight=W,
                flux=flux,
                hessian_diag=onp.diag(T),
                context=(np.asarray(T), np.asarray(r)),
                cg_precision="float32",
                cg_device=jax.devices("cpu")[0],
                line_search="quadratic",
                max_steps=3,
            )
        return [dict(traces) for _, _, traces in problems]

    first = round_()
    round_()
    assert round_() == first


def test_cg_device_needs_float32_and_context():
    T, r, flux = _problem()
    cpu = jax.devices("cpu")[0]
    with pytest.raises(ValueError, match="float32"):
        _run(T, r, flux, cg_device=cpu)
    with pytest.raises(ValueError, match="context"):
        _run(T, r, flux, cg_device=cpu, cg_precision="float32")


@pytest.mark.parametrize("line_search", ["exact", "quadratic"])
def test_cg_device_on_an_apple_gpu(line_search):
    try:
        mtl = jax.devices("mtl")[0]
    except RuntimeError:
        pytest.skip("no Apple GPU (jax-graft)")
    res, T, r, flux = _on_device(mtl, line_search, dtol=1e-12)
    base, _, _ = _run(T, r, flux, max_steps=60, dtol=1e-12)
    assert res.reason == "converged"
    # limit: science: pixels equal to 1e-6 of the peak, far below any noise
    assert _rel(res.f, base.f) < 1e-6


def _dense_optimum(T, r, flux):
    """The optimum of `_problem` by damped Newton with dense solves, in NumPy,
    with its gradient function."""
    q, a = flux / N, W / flux
    grad = lambda f: T @ f - r + a * onp.log(f / q)  # noqa: E731
    f = onp.full(N, q)
    for _ in range(60):
        df = -onp.linalg.solve(T + onp.diag(a / f), grad(f))
        f = f + _boundary_step(f, df) * df
    return f, grad


def test_dtol_certifies_a_finished_image():
    """At the optimum the residual is rounding noise, so "ew" alone stays loose."""
    T, r, flux = _problem()
    f, grad = _dense_optimum(T, r, flux)
    g = grad(f)
    # limit: rounding: the image is finished, to float64
    assert onp.max(onp.abs(g)) < 1e-10
    Tj, rj = np.asarray(T), np.asarray(r)
    vg = lambda x: (0.5 * x @ Tj @ x - rj @ x, Tj @ x - rj)  # noqa: E731
    res = newton_cg(
        vg,
        lambda v: Tj @ v,
        f,
        weight=W,
        flux=flux,
        hessian_diag=np.diag(Tj),
        dtol=1e-12,
        max_steps=10,
    )
    assert res.reason == "converged" and res.steps == 0


def test_relinearize_refuses_the_quadratic_line_search():
    vg = lambda f, at: (0.5 * f @ f, f)  # noqa: E731
    with pytest.raises(ValueError, match="line_search='exact'"):
        newton_cg(
            vg,
            lambda v, at: v,
            onp.full(N, 1.0),
            weight=W,
            flux=float(N),
            relinearize=True,
            line_search="quadratic",
        )


def test_log_quadratic_step_makes_one_line_search_product():
    """One full step: the CG iterations of "exact", plus the trial's product."""
    T, r, flux = _problem()
    kw = dict(max_steps=1, positivity="log", cg_forcing="fixed")
    exact = _run(T, r, flux, **kw)[0]
    quad = _run(T, r, flux, line_search="quadratic", **kw)[0]
    assert quad.hvps == exact.hvps + 1


def test_dtol_does_not_certify_on_the_loose_solve():
    """Just off the optimum the first, loose solve puts the decrement below
    ``dtol`` although it is above: the solve at the floor must be the judge."""
    T, r, flux = _problem()
    opt, grad = _dense_optimum(T, r, flux)
    a, q = W / flux, flux / N
    f = opt * (1 + 1e-3 * onp.random.default_rng(0).normal(size=N))
    g = grad(f)
    decrement = (
        lambda x: 0.5
        * grad(x)
        @ onp.linalg.solve(  # noqa: E731
            T + onp.diag(a / x), grad(x)
        )
    )
    dtol = 0.9 * decrement(f)
    Tj, rj = np.asarray(T), np.asarray(r)
    hv = lambda v: Tj @ v  # noqa: E731
    kw = dict(weight=W, flux=flux, hessian_diag=np.diag(Tj))
    delta = cg_solve_scaled(hv, f, g, rtol=0.5, maxit=300, **kw)[0]
    # limit: science: both tests pass on the loose solve, not on the true value
    assert -g @ (onp.sqrt(f) * delta) < dtol < decrement(f)
    assert _gap(g, a, q, onp.diag(T)) < dtol
    vg = lambda x: (0.5 * x @ Tj @ x - rj @ x, Tj @ x - rj)  # noqa: E731
    res = newton_cg(vg, hv, f, dtol=dtol, max_steps=10, **kw)
    assert res.reason == "converged" and res.steps > 0
    # limit: science: the dtol asked of newton_cg
    assert decrement(res.f) < dtol


def _stiff_and_soft():
    """A stiff and a soft mode, condition number 1e8: CG meets its floor after
    one iteration, having barely seen the soft mode, which holds nearly all of
    the decrement."""
    n, a, stiff = 24, 1e-2, 1e6
    u = onp.full(n, 1 / onp.sqrt(n))  # soft: only the entropy holds it
    v = onp.tile([1.0, -1.0], n // 2) / onp.sqrt(n)
    H = stiff * (onp.eye(n) - onp.outer(u, u))
    g0 = v + 5e-4 * u
    Hj, gj = np.asarray(H), np.asarray(g0)
    vg = lambda f: (
        0.5 * (f - 1) @ Hj @ (f - 1) + gj @ (f - 1),
        Hj @ (f - 1) + gj,
    )  # noqa: E731
    decrement = (
        lambda f: 0.5
        * (  # noqa: E731
            g := H @ (f - 1) + g0 + a * onp.log(f)
        )
        @ onp.linalg.solve(H + onp.diag(a / f), g)
    )
    dtol = 3e-6
    # limit: science: the first step's stiff part alone would pass, the whole does not
    assert 0.5 / stiff < dtol < decrement(onp.ones(n))
    return n, a, H, Hj, vg, decrement, dtol


def test_certificate_is_not_converged_on_a_badly_conditioned_underestimate():
    n, a, H, Hj, vg, decrement, dtol = _stiff_and_soft()
    out = newton_certificate(
        vg,
        lambda x: Hj @ x,
        onp.ones(n),
        weight=a * n,
        flux=float(n),
        hessian_diag=onp.diag(H),
        dtol=dtol,
    )
    # limit: science: CG's decrement passes the dtol that the dense one fails
    assert out["decrement"] < dtol < decrement(onp.ones(n))
    assert not out["converged"]
    # limit: rounding: the bound holds, up to n eps cond
    assert out["decrement_upper"] >= decrement(onp.ones(n)) * (1 - 1e-6)


def test_dtol_is_not_certified_on_a_badly_conditioned_underestimate():
    n, a, H, Hj, vg, decrement, dtol = _stiff_and_soft()
    res = newton_cg(
        vg,
        lambda x: Hj @ x,
        onp.ones(n),
        weight=a * n,
        flux=float(n),
        hessian_diag=onp.diag(H),
        dtol=dtol,
        max_steps=20,
    )
    assert res.reason == "converged" and res.steps > 0
    # limit: science: the dtol asked of newton_cg
    assert decrement(res.f) < dtol
