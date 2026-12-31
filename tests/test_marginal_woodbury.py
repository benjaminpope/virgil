"""The Woodbury scale marginal of gains and offsets against its oracles.

The oracle is the rank-one whitening that the surface used before
(``_whiten_with_log_norm`` at each scale, kept as ``_whiten_at``) and the
dense covariance ``GainModes.covariance``; values, gradients and Hessians are
compared to a fine quadrature of the oracle with no window or centring.
"""

import equinox as eqx
import jax
import jax.numpy as np
import numpy as onp
import pytest

from virgil._linear import (
    arrow_at,
    arrow_problem,
    whiten_blocks,
    whiten_cholesky,
)
from virgil._marginal import gauss_legendre
from virgil._precision import cast_tree, run_in
from virgil.aliases import _N_SITES
from virgil.coverage import VLTI_UTS, vlti_oidata
from virgil.epochs import _Surface, _table_floats, _N_NODES
from virgil._residuals import gain_jacobian as _gain_jacobian
from virgil.likelihood import _prediction_and_errors
from virgil.likelihood import _whiten_with_log_norm
from virgil.models import BinaryModelCartesian
from virgil.observables import VisibilityAmplitude

TRUTH = BinaryModelCartesian(dra=6.0, ddec=-4.0, flux=0.3)
S_MAX = 10.0
CASES = ["gains_offsets", "gains_only", "extra", "von_mises", "no_modes"]


def _night(case, seed=0):
    """Three nights' worth of frames with gains (two spanning modes, which
    join every frame), closure offsets, a V² amplitude extra block or
    uncorrelated closure phases (three telescopes), by ``case``."""
    stations = VLTI_UTS[:3] if case == "von_mises" else VLTI_UTS
    data = vlti_oidata(
        stations=stations,
        hour_angles_h=(-1.0, 0.0, 1.0),
        wavelengths_m=onp.linspace(2.0e-6, 2.4e-6, 3),
        sigma_v2=0.03,
        sigma_cp_deg=3.0,
    ).with_model(TRUTH, jax.random.PRNGKey(seed), noise_scale=2.0)
    n = int(onp.asarray(data.vis).size)
    modes = onp.random.default_rng(1).normal(size=(2, n))
    if case == "no_modes":  # no spanning columns
        modes = None
    data = data.with_gains(
        telescope=0.05, baseline=0.03, chromatic=0.01, modes=modes
    )
    if case != "von_mises" and case != "gains_only":
        data = data.with_closure_offsets(triangle=0.01)
    if case == "extra":
        block = VisibilityAmplitude(
            np.full(n, 0.6), np.full(n, 0.05), onp.arange(n, dtype=onp.int32)
        )
        data = eqx.tree_at(lambda d: d.extras, data, (block,))
    return data


def _plain_chi2(surface, data, model, log_s):
    """Each block's χ² at ``log_s`` with gains and offsets off: the whitened
    sum of squares before the marginal's correction is subtracted."""
    prediction, errors, values, _, _ = _prediction_and_errors(model, data, {})
    # ``_whiten_with_log_norm`` marginalizes whatever the data carry, so the
    # gains and offsets are removed from the data itself
    data = eqx.tree_at(
        lambda d: (d.gains, d.phase_offsets),
        data,
        (None, None),
        is_leaf=lambda x: x is None,
    )
    sizes = onp.asarray(surface.sizes)
    index = {n: k for k, n in enumerate(surface.names)}
    labels = ["vis", "phi"] + [f"extra[{k}]" for k in range(len(sizes) - 2)]
    block_of = onp.array([index.get(n, 0) for n in labels])
    scale = onp.repeat(onp.exp(onp.asarray(log_s))[block_of], sizes)
    w = _whiten_with_log_norm(
        data, prediction, values, errors * scale, None, None
    )[0]
    w = onp.asarray(w)
    return onp.array(
        [onp.sum(w[a:b] ** 2) for _, a, b, _, _ in surface.blocks]
    )


def _whiten_at(surface, data, model):
    """The oracle ``at(log_s)``: each block's χ² and gains/offsets log
    normalizer by whitening the data with the errors times ``exp(log_s)``
    through the rank-one scans (the surface's former path)."""
    prediction, errors, values, gain_terms, offset_terms = (
        _prediction_and_errors(model, data, {})
    )
    sizes = onp.asarray(surface.sizes)
    index = {n: k for k, n in enumerate(surface.names)}
    labels = ["vis", "phi"] + [f"extra[{k}]" for k in range(len(sizes) - 2)]
    block_of = onp.array([index.get(n, 0) for n in labels])

    def at(log_s):
        scale = np.repeat(
            np.exp(log_s[block_of]),
            sizes,
            total_repeat_length=int(sizes.sum()),
        )
        w, _, norm = _whiten_with_log_norm(
            data,
            prediction,
            values,
            errors * scale,
            gain_terms,
            offset_terms,
            split_norm=True,
        )
        gains_block = "vis"
        if data.gains is not None and data.gains.n_vis != int(sizes[0]):
            gains_block = next(
                f"extra[{k}]"
                for k, b in enumerate(data.extras)
                if b.gain_legs() and onp.size(b.data())
            )
        own = np.stack(
            [
                norm[0]
                if name == gains_block
                else norm[1]
                if name == "phi"
                else np.zeros((), norm.dtype)
                for name in surface.names
            ]
        )
        return surface.block_chi2(w), own

    return at


def _oracle_score(surface, data, model, dof, n=400):
    """log ∫ exp(log f) over ln s of each block, by an ``n``-node rule over
    the whole bounded range (no window), from the rank-one whitening."""
    at = _whiten_at(surface, data, model)
    bound, low = float(onp.log(surface.s_max)), surface._low
    x, w = gauss_legendre(n, np.asarray(0.0).dtype)
    t = 0.5 * (bound + low) + 0.5 * (bound - low) * x
    log_w = np.log(w) + np.log(0.5 * (bound - low))
    nb = len(surface.blocks)
    # blocks are independent: the integral of block k needs only its own t
    total = 0.0
    for k in range(nb):
        c, o = jax.vmap(lambda ti, k=k: _at_block(at, nb, k, ti))(t)
        log_f = surface._log_f(k, t, c, o, data)
        total = total + jax.nn.logsumexp(dof[k] * log_f + log_w)
    return total + surface.floor * nb * onp.log(2.0)


def _at_block(at, nb, k, t):
    chi2, own = at(np.zeros(nb).at[k].set(t))
    return chi2[k], own[k]


def _kappa(data, model, s2_min):
    """The condition number of ``s² I + ŨᵀŨ`` at the smallest scale."""
    prediction, errors, _, gain_terms, _ = _prediction_and_errors(
        model, data, {}
    )
    n_vis = int(onp.asarray(data.vis).size)
    e = errors[:n_vis]
    jac = _gain_jacobian(data, prediction[:n_vis]) / e
    gains = data.gains
    uut = gains.covariance(
        np.zeros(n_vis), jac * e, gains.widths_for(gain_terms)
    )
    top = float(np.linalg.eigvalsh(uut / e[:, None] / e[None, :])[-1])
    return (top + s2_min) / s2_min


def _log_s(surface, seed):
    rng = onp.random.default_rng(seed)
    return np.asarray(rng.uniform(-1.5, 1.5, len(surface.blocks)))


@pytest.mark.parametrize("case", CASES)
def test_chi2_and_normalizer_match_the_rank_one_whitening(case):
    with run_in("float64"):
        data = _night(case)
        surface = _Surface(data, S_MAX)
        args = _prediction_and_errors(TRUTH, data, {})
        at = surface._at(*args, data)
        old = _whiten_at(surface, data, TRUTH)
        for seed in range(3):
            log_s = _log_s(surface, seed)
            chi2, own = at(log_s)
            chi2_old, own_old = old(log_s)
            tol = 1e-9 * float(np.max(chi2_old))
            assert onp.allclose(chi2, chi2_old, rtol=1e-9, atol=tol)
            assert onp.allclose(own, own_old, rtol=1e-9, atol=1e-9)


def test_visibility_block_matches_the_dense_covariance():
    """χ² and ½ log det of ``s² D + U Uᵀ`` from ``GainModes.covariance``."""
    with run_in("float64"):
        data = _night("gains_offsets")
        surface = _Surface(data, S_MAX)
        prediction, errors, values, gain_terms, _ = _prediction_and_errors(
            TRUTH, data, {}
        )
        n = int(onp.asarray(data.vis).size)
        at = surface._at(prediction, errors, values, gain_terms, {}, data)
        gains = data.gains
        jac = _gain_jacobian(data, prediction[:n])
        r = onp.asarray(prediction[:n] - values[:n])
        for t in (-1.0, 0.0, 0.8):
            s = onp.exp(t)
            cov = onp.asarray(
                gains.covariance(
                    errors[:n] * s, jac, gains.widths_for(gain_terms)
                )
            )
            chi2, own = at(np.asarray([t, 0.0]))
            # the surface's norm is ½ log det(C) - Σ log(s σ)
            half_logdet = 0.5 * onp.linalg.slogdet(cov)[1]
            assert float(chi2[0]) == pytest.approx(
                r @ onp.linalg.solve(cov, r), rel=1e-9
            )
            assert float(own[0]) == pytest.approx(
                half_logdet - onp.sum(onp.log(errors[:n] * s)), rel=1e-9
            )


@pytest.mark.parametrize("case", CASES)
def test_analytic_derivatives_match_autodiff(case):
    with run_in("float64"):
        data = _night(case)
        surface = _Surface(data, S_MAX)
        at = surface._at(*_prediction_and_errors(TRUTH, data, {}), data)
        log_s = _log_s(surface, 0)
        _, _, d_chi2, d_own = at(log_s, True)
        ones = np.ones_like(log_s)
        _, (j_chi2, j_own) = jax.jvp(lambda t: at(t), (log_s,), (ones,))
        assert onp.allclose(d_chi2, j_chi2, rtol=1e-8)
        assert onp.allclose(d_own, j_own, rtol=1e-8, atol=1e-10)


def _score(surface, data, model_of, x, dof, oracle):
    model = model_of(x)
    if oracle:
        return _oracle_score(surface, data, model, dof)
    return surface.score(surface.chi2(model, data, None, dof), dof, data)


@pytest.mark.integration  # compiles the oracle's gradient and Hessian
@pytest.mark.parametrize(
    "case, inflated",
    [("gains_offsets", False), ("gains_offsets", True), ("von_mises", False)],
)
def test_value_gradient_and_hessian_match_the_oracle(case, inflated):
    with run_in("float64"):
        data = _night(case)
        surface = _Surface(data, S_MAX)
        surface = surface.inflated if inflated else surface
        dof = np.asarray(surface.dof_vector({"vis": 0.5, "phi": 0.7}))
        dof = np.broadcast_to(dof, (len(surface.blocks),))

        def model_of(x):
            return BinaryModelCartesian(x[0], x[1], 0.3)

        x = np.asarray([6.1, -3.9])
        eps = onp.finfo(onp.float64).eps
        kappa = _kappa(data, TRUTH, onp.exp(2 * surface._low))
        q = float(
            np.sum(surface.plain_chi2(surface.chi2(TRUTH, data, None, dof)))
        )
        # the quadrature's own error (1e-9 at 32 nodes) plus rounding
        # scaled by the condition number and the size of χ²
        tol = 1e-7 + 8 * eps * kappa * q
        values = [
            _score(surface, data, model_of, x, dof, o) for o in (False, True)
        ]
        assert float(values[0]) == pytest.approx(float(values[1]), abs=tol)
        grads, hess = [], []
        for o in (False, True):
            f = lambda y, o=o: _score(surface, data, model_of, y, dof, o)  # noqa: E731
            grads.append(jax.grad(f)(x))
            hess.append(jax.hessian(f)(x))
        scale = max(1.0, float(np.max(np.abs(grads[1]))))
        assert onp.allclose(grads[0], grads[1], rtol=1e-6, atol=tol * scale)
        scale = max(1.0, float(np.max(np.abs(hess[1]))))
        assert onp.allclose(hess[0], hess[1], rtol=1e-5, atol=tol * scale)


@pytest.mark.parametrize("case", ["gains_offsets", "von_mises"])
def test_fixed_score_matches_the_oracle(case):
    with run_in("float64"):
        data = _night(case)
        surface = _Surface(data, S_MAX)
        dof = np.asarray([0.5, 0.7])
        log_s = np.asarray([0.3, -0.4])
        old = _whiten_at(surface, data, TRUTH)
        chi2, own = old(log_s)
        expect = sum(
            dof[k]
            * surface._log_f(k, log_s[k : k + 1], chi2[k], own[k], data)[0]
            for k in range(len(surface.blocks))
        )
        got = surface.fixed_score(TRUTH, data, None, dof, log_s)
        assert float(got) == pytest.approx(float(expect), rel=1e-10)


def test_gauss_newton_weights_use_the_plain_chi2_of_the_table():
    with run_in("float64"):
        data = _night("gains_offsets")
        surface = _Surface(data, S_MAX)
        dof = np.asarray([0.5, 0.7])
        table = surface.chi2(TRUTH, data, None, dof)
        old = _whiten_at(surface, data, TRUTH)(np.zeros(2))[0]
        assert onp.allclose(surface.plain_chi2(table), old, rtol=1e-9)
        w = surface.weights(table, dof, data)
        assert onp.allclose(w, dof * surface.nu / old, rtol=1e-9)
        r = onp.random.default_rng(0).normal(size=data.n_residuals)
        rows = surface.weighted_rows(np.asarray(r), dof, data)
        # the rows carry the weights of their own block χ²
        w_r = dof * surface.nu / onp.asarray(surface.block_chi2(np.asarray(r)))
        want = onp.concatenate(
            [
                onp.sqrt(w_r[k]) * r[a:b]
                for k, (_, a, b, _, _) in enumerate(surface.blocks)
            ]
        )
        assert onp.allclose(rows, want)


@pytest.mark.parametrize("case", ["gains_offsets", "extra", "collinear"])
@pytest.mark.parametrize("at_low_edge", [False, True])
def test_float32_matches_float64_on_the_same_data(case, at_low_edge):
    """The float32 path on cast float64 data is within twice the float32
    error of the old rank-one path plus 64 ulps of the value (also at the
    window's low edge, where ``s² I + G`` is worst conditioned, and with a
    spanning mode near the per-frame span)."""
    with run_in("float64"):
        data = _night("gains_offsets" if case == "collinear" else case)
        if case == "collinear":
            n = int(onp.asarray(data.vis).size)
            modes = onp.ones((2, n))
            modes[1] += 1e-3 * onp.random.default_rng(2).normal(size=n)
            data = data.with_gains(
                telescope=0.05, baseline=0.03, chromatic=0.01, modes=modes
            )
        surface = _Surface(data, S_MAX)
        log_s = _log_s(surface, 3)
        if at_low_edge:
            log_s = np.full_like(log_s, surface._low)
        chi2_ref, own_ref = (
            onp.asarray(a) for a in _whiten_at(surface, data, TRUTH)(log_s)
        )
        # the chi2 before the marginal's subtraction, in float64, whitened as
        # the oracle is but with gains and offsets off (so chords and sines
        # included): the magnitude float32 rounding scales with (see below)
        naive = _plain_chi2(surface, data, TRUTH, log_s)
        assert onp.all(naive >= chi2_ref * (1 - 1e-12))  # float64 roundoff
        if at_low_edge:  # the sum really is the pre-subtraction one
            assert naive[0] > 1.5 * chi2_ref[0]
            assert naive[1] > (1 + 1e-3) * chi2_ref[1]  # offsets removed too
        n_terms = onp.array([b - a for _, a, b, _, _ in surface.blocks])
        data32 = cast_tree(data, "float32")
        model32 = cast_tree(TRUTH, "float32")
    with run_in("float32"):
        surface = _Surface(data32, S_MAX)
        args = _prediction_and_errors(model32, data32, {})
        chi2, own = (
            onp.asarray(a)
            for a in surface._at(*args, data32)(log_s.astype("float32"))
        )
        old = tuple(
            onp.asarray(a)
            for a in _whiten_at(surface, data32, model32)(
                log_s.astype("float32")
            )
        )
    assert chi2.dtype == onp.float32
    # Empirical, scaled by gamma_n (not a proof). The marginal chi2 is the
    # whitened sum of squares (``naive``, n non-negative terms) minus a
    # Woodbury correction that cancels part of it, so float32 rounding scales
    # with ``naive``, not with the smaller result: a sum of n squares is off
    # by at most gamma_n = n eps / (1 - n eps) of itself (Higham, eq. 3.2),
    # with n the block's terms (54 and 63 here). The correction comes out of
    # an ill-conditioned solve (kappa 3.5e7 at the low edge, kappa * eps > 1),
    # which nothing bounds; gamma_n * naive is taken as the scale of that
    # error too. At the low edge naive is 2.3x the chi2 (18367 against 8029)
    # and the worst error seen, 0.069 (Linux CI), is 0.6 of the bound (0.117),
    # 122 eps of the value against the old 64. A platform that exceeds it
    # measures the solve's error, not a broken proof. The other output (the
    # log normalizer) has no cancellation: 64 ulps of its value, empirical.
    # The absolute cap still guards.
    eps32 = float(onp.finfo(onp.float32).eps)
    gamma = n_terms * eps32 / (1 - n_terms * eps32)
    ulps = 64 * eps32
    for new, ref, rank_one, slack in (
        (
            chi2,
            chi2_ref,
            old[0],
            onp.maximum(ulps * onp.abs(chi2_ref), gamma * naive),
        ),
        (own, own_ref, old[1], ulps * onp.abs(own_ref)),
    ):
        assert onp.isfinite(new).all() and onp.isfinite(rank_one).all()
        # absolute cap, so a drift shared by both paths still fails: 3e-5
        # (about 250 float32 ulps) is 3x the worst observed (1.06e-5, Linux CI)
        assert onp.all(onp.abs(new - ref) <= 3e-5 * onp.abs(ref))
        assert onp.all(
            onp.abs(new - ref) <= 2 * onp.abs(rank_one - ref) + slack
        )


def test_arrow_marginal_is_the_dense_cholesky_marginal():
    rng = onp.random.default_rng(0)
    x, u = rng.normal(size=40), rng.normal(size=(40, 5))
    with run_in("float64"):
        problem = arrow_problem(x, onp.arange(40)[None], u[None])
        for s in (0.2, 1.0, 3.0):
            chi2, norm, _ = arrow_at(problem, s**2)
            white, half = whiten_cholesky(x / s, u / s)
            assert float(chi2) == pytest.approx(
                float(white @ white), rel=1e-10
            )
            assert float(norm) == pytest.approx(float(half), rel=1e-10)


_XS = np.tile(np.asarray([6.2, -3.9, 0.31]), (4, 1))


def test_the_memory_model_bounds_the_compiled_working_set():
    """``_table_floats`` counts the arrays of a gradient through the table:
    it must not undercount the compiler's temporaries, nor exceed them by an
    order of magnitude."""
    data = _night("gains_offsets")

    def f(x):
        model = BinaryModelCartesian(x[0], x[1], x[2])
        surface = _Surface(data, S_MAX)
        return surface.score(
            surface.chi2(model, data, None, 1.0), np.ones(2), data
        )

    compiled = jax.jit(jax.vmap(jax.value_and_grad(f))).lower(_XS).compile()
    temp = compiled.memory_analysis().temp_size_in_bytes
    model = 4 * 4 * _table_floats(data)  # float32, four points
    assert temp <= model < 20 * temp
    assert _N_NODES == 32


def test_the_memory_model_bounds_the_compiled_working_set_with_modes():
    """The same bound on a ``DifferentialPhase(prior_width=..., modes=...)``
    block."""
    from virgil.observables import DifferentialPhase

    spec = vlti_oidata(
        stations=VLTI_UTS,
        hour_angles_h=(-1.0, 0.0, 1.0),
        wavelengths_m=onp.linspace(2.0e-6, 2.4e-6, 8),
        sigma_v2=0.03,
        sigma_cp_deg=3.0,
    ).with_model(TRUTH, jax.random.PRNGKey(9), noise_scale=1.5)
    n_u = spec.u.size
    rng_vp = onp.random.default_rng(11)
    vp_modes = onp.zeros((3, n_u))
    frames = onp.asarray(spec.frame)
    vp_modes[0, frames == 0] = rng_vp.normal(
        0.0, 0.08, int((frames == 0).sum())
    )
    vp_modes[1:] = rng_vp.normal(0.0, 0.05, (2, n_u))
    vp_block = DifferentialPhase.build(
        onp.zeros(n_u),
        onp.full(n_u, 0.05),
        onp.arange(n_u, dtype=onp.int32),
        spec.wavel,
        spec.frame,
        spec.stations,
        prior_width=(0.12, 0.08),
        modes=vp_modes,
    )
    data_vp = eqx.tree_at(lambda d: d.extras, spec, (vp_block,))
    n_b = len(_Surface(data_vp, S_MAX).blocks)

    def f_vp(x):
        m = BinaryModelCartesian(x[0], x[1], x[2])
        surf = _Surface(data_vp, S_MAX)
        return surf.score(
            surf.chi2(m, data_vp, None, 1.0), np.ones(n_b), data_vp
        )

    comp_vp = jax.jit(jax.vmap(jax.value_and_grad(f_vp))).lower(_XS).compile()
    temp_vp = comp_vp.memory_analysis().temp_size_in_bytes
    model_vp = 4 * 4 * _table_floats(data_vp)
    assert temp_vp <= model_vp < 20 * temp_vp


def test_the_hessian_memory_model_bounds_the_compiled_working_set():
    """``_hessian_groups`` budgets ``8 · _N_SITES · _table_floats`` bytes per
    night (float64, a Hessian over the orbit's 8 sites and the diameter)."""
    with run_in("float64"):
        data = _night("gains_offsets")

        def f(x):
            shift = 1e-3 * np.sum(x[3:])  # every coordinate reaches the table
            model = BinaryModelCartesian(x[0] + shift, x[1], x[2])
            surface = _Surface(data, S_MAX)
            return surface.score(
                surface.chi2(model, data, None, 1.0), np.ones(2), data
            )

        x = np.asarray([6.2, -3.9, 0.31] + [0.1] * (_N_SITES - 3))
        compiled = jax.jit(jax.hessian(f)).lower(x).compile()
        temp = compiled.memory_analysis().temp_size_in_bytes
        assert temp <= 8 * _N_SITES * _table_floats(data) < 20 * temp


def test_an_all_padding_block_adds_nothing():
    """A block whose rows are all padded contributes no χ² and no log det,
    as in ``whiten_blocks``."""
    rng = onp.random.default_rng(1)
    n, m, k = 24, 3, 2
    x_, span_ = rng.normal(size=n), rng.normal(size=(n, k))
    local = rng.normal(size=(3, 8, m))
    rows = onp.arange(n).reshape(3, 8)
    rows[1] = n  # all padding
    local[1] = rng.normal(size=(8, m))  # nonzero columns on padded rows
    rows_j = rows
    with run_in("float64"):
        x, span = np.asarray(x_), np.asarray(span_)
        rows_j, local_j = np.asarray(rows), np.asarray(local)
        for s in (0.5, 1.0, 2.0):
            problem = arrow_problem(x / s, rows_j, local_j / s, span / s)
            chi2, norm, _ = arrow_at(problem, 1.0)
            white, extra = whiten_blocks(x / s, rows_j, local_j / s, span / s)
            assert float(chi2) == pytest.approx(float(white @ white), rel=1e-9)
            assert float(norm) == pytest.approx(float(extra.sum()), rel=1e-9)


def test_surface_with_spanning_closure_offsets_and_amplitude_extras():
    """Woodbury surface handles spanning ClosureOffsets and single-block
    amplitude extras, while multi-block amplitude gains direct callers to
    include_extras=False."""
    with run_in("float64"):
        base = vlti_oidata(
            stations=VLTI_UTS,
            hour_angles_h=(-1.0, 0.0, 1.0),
            wavelengths_m=onp.linspace(2.0e-6, 2.4e-6, 3),
            sigma_v2=0.02,
            sigma_cp_deg=0.5,
        ).with_model(TRUTH, jax.random.PRNGKey(7), noise_scale=1.5)
        n_phi = int(onp.asarray(base.phi).size)
        span_phi = onp.random.default_rng(8).normal(0.0, 0.04, size=(2, n_phi))
        data_span = base.with_closure_offsets(triangle=0.03, modes=span_phi)
        assert data_span.phase_offsets.spanning is not None

        surf_span = _Surface(data_span, S_MAX)
        dof2 = np.ones(len(surf_span.blocks))
        got_span = surf_span.score(
            surf_span.chi2(TRUTH, data_span, None, 1.0), dof2, data_span
        )
        want_span = _oracle_score(surf_span, data_span, TRUTH, dof2)
        assert float(got_span) == pytest.approx(float(want_span), rel=1e-6)

        # Attach a VisibilityAmplitude extra block and apply with_gains.
        n_vis = int(onp.asarray(base.vis).size)
        visamp = VisibilityAmplitude(
            np.sqrt(np.asarray(base.vis)),
            np.full(n_vis, 0.02),
            onp.arange(n_vis, dtype=onp.int32),
        )
        with_extra = eqx.tree_at(lambda d: d.extras, base, (visamp,))
        shared_amp = with_extra.with_gains(telescope=0.03)
        with pytest.raises(NotImplementedError, match="include_extras=False"):
            _Surface(shared_amp, S_MAX)

        # Opting out via include_extras=False works with both vis and visamp.
        vis_only = with_extra.with_gains(telescope=0.03, include_extras=False)
        surf_vo = _Surface(vis_only, S_MAX)
        dof3 = np.ones(len(surf_vo.blocks))
        assert float(
            surf_vo.score(
                surf_vo.chi2(TRUTH, vis_only, None, 1.0), dof3, vis_only
            )
        ) == pytest.approx(
            float(_oracle_score(surf_vo, vis_only, TRUTH, dof3)), rel=1e-6
        )

        # Selecting a single amplitude block (visamp + phi, n_vis == 0) works
        # with default include_extras=True and matches the quadrature oracle.
        amp_only = shared_amp.select(observables=("visamp", "phi"))
        assert amp_only.vis.size == 0 and amp_only.gains.n_vis == n_vis
        surf_ao = _Surface(amp_only, S_MAX)
        dof_ao = np.ones(len(surf_ao.blocks))
        assert float(
            surf_ao.score(
                surf_ao.chi2(TRUTH, amp_only, None, 1.0), dof_ao, amp_only
            )
        ) == pytest.approx(
            float(_oracle_score(surf_ao, amp_only, TRUTH, dof_ao)), rel=1e-6
        )
        assert _table_floats(amp_only) > _table_floats(
            amp_only.select(observables="phi")
        )
