"""Closure-phase offsets per frame (virgil.gains.ClosureOffsets, Stage 6d)."""

import equinox as eqx
import jax
import jax.numpy as np
import numpy as onp
import numpyro.distributions as dist
import pytest

from virgil.coverage import vlti_oidata
from virgil.fitting import fit
from virgil.likelihood import model_loglike
from virgil.models import BinaryModelCartesian
from tests._shared import PAIRS, TRIANGLES

TRUTH = BinaryModelCartesian(dra=6.0, ddec=-4.0, flux=0.3)
N_WAVE = 4


def _data(key=0, stations=None, hours=(-2.0, 0.0, 2.0)):
    kwargs = {} if stations is None else {"stations": stations}
    data = vlti_oidata(
        hour_angles_h=hours,
        wavelengths_m=onp.linspace(2.0e-6, 2.4e-6, N_WAVE),
        sigma_v2=0.01,
        sigma_cp_deg=0.5,
        **kwargs,
    )
    return data.with_model(TRUTH, jax.random.PRNGKey(key))


def _observable(modes, cp_noise, sigma):
    """Dense ``modes`` (n_phase, n_mode) projected, per correlated group and in
    the σ-whitened space, onto the observable closure phases (column space
    of T)."""
    modes, sigma = onp.asarray(modes, float), onp.asarray(sigma, float)
    out = onp.zeros_like(modes)
    for g in range(cp_noise.groups.shape[0]):
        keep = onp.asarray(cp_noise.mask[g], bool)
        idx = onp.asarray(cp_noise.groups[g])[keep]
        q = onp.asarray(cp_noise.basis[g], float)[:, keep]
        x = modes[idx] / sigma[idx, None]
        out[idx] = sigma[idx, None] * (q.T @ (q @ x))
    return out


@pytest.mark.validates(
    "virgil.gains.ClosureOffsets", roots=["self-consistency"], kind="check"
)
def test_offsets_match_the_dense_whitened_covariance():
    data = _data()
    with_offsets = data.with_closure_offsets(baseline=0.01, triangle=0.005)
    offsets, cp_noise = with_offsets.phase_offsets, data.cp_noise
    assert offsets.group.shape[0] == 3  # a block per frame
    n_vis = data.vis.size
    prediction = data.model(TRUTH)
    resid = prediction[n_vis:] - data.phi
    sigma = data.d_phi
    w = onp.asarray(cp_noise.whiten(np.sin(resid), sigma)[0], float)
    modes = onp.asarray(offsets.modes(cp_noise, data.phi.size))
    wu = onp.stack(
        [onp.asarray(cp_noise.whiten(m, sigma)[0]) for m in modes.T], axis=1
    )
    cov = onp.eye(w.size) + wu @ wu.T
    chi2 = w @ onp.linalg.solve(cov, w)
    logdet = onp.linalg.slogdet(cov)[1]
    std = onp.sqrt(onp.sum(_observable(modes, cp_noise, sigma) ** 2, axis=1))
    pen_num = 2.0 * onp.sin(0.5 * onp.asarray(resid, float)) ** 2
    sigma_f = onp.asarray(sigma, float)
    pen_diff = -0.5 * onp.sum(
        (pen_num / onp.hypot(sigma_f, std)) ** 2 - (pen_num / sigma_f) ** 2
    )
    expected = -0.5 * (chi2 - w @ w) - 0.5 * logdet + pen_diff
    difference = model_loglike(TRUTH, with_offsets) - model_loglike(
        TRUTH, data
    )
    assert float(difference) == pytest.approx(expected, rel=1e-4, abs=1e-4)


@pytest.mark.validates(
    "virgil.gains.ClosureOffsets", roots=["mathematics"], kind="check"
)
def test_offset_covariance_matches_an_independent_triangle_incidence():
    # Built here from the raw station indices: a baseline offset e_ab (one
    # per frame and baseline, shared by channels) enters triangle (a, b, c) as
    # e_ab + e_bc - e_ac; a triangle offset is added to that triangle alone.
    widths = {"baseline": 0.01, "triangle": 0.005}
    hours = (-2.0, 0.0, 2.0)
    data = _data(hours=hours).with_closure_offsets(**widths)
    pairs = [tuple(p) for p in PAIRS.tolist()]
    n_frame = len(hours)
    n_phase = data.phi.size
    assert n_phase == n_frame * len(TRIANGLES) * N_WAVE
    expected = onp.zeros((n_phase, n_phase))
    for f in range(n_frame):
        rows = {
            (t, w): (f * len(TRIANGLES) + t) * N_WAVE + w
            for t in range(len(TRIANGLES))
            for w in range(N_WAVE)
        }
        for p in pairs:
            column = onp.zeros(n_phase)
            for t, (a, b, c) in enumerate(TRIANGLES.tolist()):
                sign = {(a, b): 1.0, (b, c): 1.0, (a, c): -1.0}.get(p, 0.0)
                for w in range(N_WAVE):
                    column[rows[t, w]] = sign
            expected += widths["baseline"] ** 2 * onp.outer(column, column)
        for t in range(len(TRIANGLES)):
            column = onp.zeros(n_phase)
            for w in range(N_WAVE):
                column[rows[t, w]] = 1.0
            expected += widths["triangle"] ** 2 * onp.outer(column, column)
    modes = onp.asarray(
        data.phase_offsets.modes(data.cp_noise, n_phase), float
    )
    onp.testing.assert_allclose(modes @ modes.T, expected, atol=1e-9)


def test_baseline_offsets_close_around_four_telescopes():
    # Offsets on baselines reach the closure phases as T·e, so the four
    # triangles of four telescopes still satisfy
    # φ123 − φ124 + φ134 − φ234 = 0, unlike offsets per triangle.
    data = _data(hours=(0.0,)).with_closure_offsets(baseline=0.02)
    drawn = onp.asarray(
        data.phase_offsets.sample(
            jax.random.PRNGKey(1),
            data.cp_noise,
            data.phi.size,
            data.phase_offsets.widths,
        )
    ).reshape(4, N_WAVE)
    assert onp.abs(drawn).max() > 1e-3
    closure = drawn[0] - drawn[1] + drawn[2] - drawn[3]
    assert onp.allclose(closure, 0.0, atol=1e-6)
    # ...and are common to the channels.
    assert onp.allclose(drawn, drawn[:, :1], atol=1e-6)


def test_widths_zero_widths_and_refusals():
    data = _data()
    plain = float(model_loglike(TRUTH, data))
    zero = data.with_closure_offsets(baseline=0.0)
    assert float(model_loglike(TRUTH, zero)) == pytest.approx(plain, rel=1e-6)
    fixed_unscaled = data.with_closure_offsets(
        baseline=0.02, scale_penalty=False
    )
    zero_override = float(model_loglike(TRUTH, zero, phi_offset_baseline=0.02))
    assert float(model_loglike(TRUTH, fixed_unscaled)) == pytest.approx(
        zero_override, rel=1e-6
    )
    fixed = data.with_closure_offsets(baseline=0.02)
    with jax.enable_x64(True):
        from virgil._precision import cast_tree

        d64 = cast_tree(data, "float64")
        f64 = d64.with_closure_offsets(baseline=0.02)
        z64 = d64.with_closure_offsets(baseline=0.0)
        t64 = cast_tree(TRUTH, "float64")
        resid = onp.asarray(d64.model(t64)[d64.vis.size :] - d64.phi, float)
        sigma = onp.asarray(d64.d_phi, float)
        pen_num = 2.0 * onp.sin(0.5 * resid) ** 2
        pen_diff = -0.5 * float(
            onp.sum(
                (pen_num / onp.hypot(sigma, onp.sqrt(3.0) * 0.02)) ** 2
                - (pen_num / sigma) ** 2
            )
        )
        got_diff = float(model_loglike(t64, f64)) - float(
            model_loglike(t64, z64, phi_offset_baseline=0.02)
        )
        assert got_diff == pytest.approx(pen_diff, rel=1e-12, abs=1e-12)
    with pytest.raises(ValueError, match="with_closure_offsets"):
        model_loglike(TRUTH, data, phi_offset_baseline=0.01)
    with pytest.raises(ValueError, match="no modes"):
        model_loglike(TRUTH, fixed, phi_offset_triangle=0.01)
    selected = fixed.select(wavel_max=2.3e-6)
    fresh = data.select(wavel_max=2.3e-6).with_closure_offsets(baseline=0.02)
    assert float(model_loglike(TRUTH, selected)) == pytest.approx(
        float(model_loglike(TRUTH, fresh)), rel=1e-6
    )


def _three_telescopes(hours=(0.0, 1.0)):
    return vlti_oidata(
        stations=onp.array([[0.0, 0.0], [50.0, 10.0], [20.0, 60.0]]),
        hour_angles_h=hours,
        wavelengths_m=onp.linspace(2.0e-6, 2.4e-6, N_WAVE),
    ).with_model(TRUTH, jax.random.PRNGKey(1))


def test_three_telescopes_get_triangle_offsets_and_fold_baseline_into_them():
    data = _three_telescopes()
    assert data.cp_noise is None
    with pytest.warns(UserWarning, match="three telescopes"):
        both = data.with_closure_offsets(baseline=0.01, triangle=0.02)
    assert both.phase_offsets.groups_present == ("triangle",)
    # A second call replaces the offsets and still folds (the structure, not
    # the call history, says three telescopes).
    with pytest.warns(UserWarning, match="three telescopes"):
        twice = data.with_closure_offsets(triangle=0.02).with_closure_offsets(
            baseline=0.01
        )
    with pytest.warns(UserWarning, match="three telescopes"):
        once = data.with_closure_offsets(baseline=0.01)
    assert float(model_loglike(TRUTH, twice)) == pytest.approx(
        float(model_loglike(TRUTH, once)), rel=1e-6
    )
    modes = onp.zeros((1, data.phi.size))
    modes[0, :N_WAVE] = 0.01  # one frame
    with_modes = data.with_closure_offsets(modes=modes)
    assert with_modes.phase_offsets.groups_present == ("modes",)
    # The offsets' effect on the sines, against a direct Gaussian per frame:
    # covariance diag(σ²) + w² 11ᵀ, w² = 0.02² + 3 · 0.01².
    zero = data.with_closure_offsets(triangle=0.0)
    resid = onp.asarray(data.phi - data.with_model(TRUTH).phi)
    sigma = onp.asarray(data.d_phi)
    width2 = 0.02**2 + 3 * 0.01**2

    def gaussian(w2):
        total = 0.0
        for r, s in zip(
            onp.sin(resid).reshape(-1, N_WAVE), sigma.reshape(-1, N_WAVE)
        ):
            c = onp.diag(s**2) + w2
            total -= (
                0.5 * r @ onp.linalg.solve(c, r)
                + 0.5 * onp.linalg.slogdet(c)[1]
            )
        return total

    expected = gaussian(width2) - gaussian(0.0)
    got = float(model_loglike(TRUTH, both)) - float(model_loglike(TRUTH, zero))
    assert got == pytest.approx(expected, rel=1e-3, abs=1e-6)
    for d in (both, with_modes, zero):
        assert onp.isfinite(float(model_loglike(TRUTH, d)))


def _mode_loglike_change(frames, value, triangle=None):
    """The log-likelihood change from a mode of ``value`` on every channel of
    ``frames`` (width 1), with optional triangle offsets of width ``triangle``
    in every frame, and the dense Gaussian's. The sines (three telescopes: one
    triangle per group) have covariance diag(σ²) + m mᵀ + τ² Σ_f 1_f 1_fᵀ over
    all closure phases, 1_f the channels of frame f."""
    data = _three_telescopes(hours=(0.0, 1.0, 2.0))
    n_phase = data.phi.size
    ref = data.with_closure_offsets(triangle=0.0)
    mode = onp.zeros((1, n_phase))
    for f in frames:
        mode[0, f * N_WAVE : (f + 1) * N_WAVE] = value
    with_mode = data.with_closure_offsets(modes=mode, triangle=triangle)
    angle = onp.asarray(data.phi - data.with_model(TRUTH).phi)
    resid = onp.sin(angle)
    pen_num = 2.0 * onp.sin(0.5 * angle) ** 2
    sigma = onp.asarray(data.d_phi)

    def gaussian(m, tau):
        c = onp.diag(sigma**2) + onp.outer(m, m)
        for f in range(n_phase // N_WAVE):
            one = onp.zeros(n_phase)
            one[f * N_WAVE : (f + 1) * N_WAVE] = 1.0
            c = c + tau**2 * onp.outer(one, one)
        pen = -0.5 * onp.sum(pen_num**2 / (sigma**2 + m**2 + tau**2))
        return (
            -0.5 * resid @ onp.linalg.solve(c, resid)
            - 0.5 * (onp.linalg.slogdet(c)[1])
            + pen
        )

    tau = 0.0 if triangle is None else triangle
    got = float(model_loglike(TRUTH, with_mode)) - float(
        model_loglike(TRUTH, ref)
    )
    return got, gaussian(mode[0], tau) - gaussian(0 * mode[0], 0.0)


@pytest.mark.parametrize(
    "frames, triangle",
    [((0,), None), ((0, 1), None), ((0, 1), 0.03), ((0, 2), 0.03)],
)
def test_modes_give_the_common_offset_covariance(frames, triangle):
    # One offset δ ~ N(0, 1) times the mode is common to its frames. Two
    # float64 pipelines (Woodbury blocks vs a dense solve) of O(1) terms agree
    # to a few hundred ulp: 1e-12. Frame 2 (or 1) gets its own padded block
    # beside the spanning one when triangle offsets are on.
    with jax.enable_x64(True):
        got, expected = _mode_loglike_change(frames, 0.05, triangle)
    assert abs(expected) > 1e-3  # the mode matters
    assert got == pytest.approx(expected, rel=1e-12, abs=1e-12)


def test_with_model_draws_offsets_common_to_the_channels():
    data = _data().with_closure_offsets(triangle=0.02)
    noiseless = data.with_model(TRUTH)
    drawn = data.with_model(TRUTH, jax.random.PRNGKey(5), noise_scale=0.0)
    shift = onp.asarray(drawn.phi - noiseless.phi).reshape(-1, N_WAVE)
    assert onp.abs(shift).max() > 1e-3
    assert onp.allclose(shift, shift[:, :1], atol=1e-6)


def test_fit_with_a_fitted_offset_width():
    data = _data(key=3).with_closure_offsets(triangle=0.005)
    result = fit(
        TRUTH.set("flux", 0.25),
        {"flux": dist.Uniform(0.0, 1.0)},
        data,
        noise={"phi_offset_triangle": dist.Uniform(0.0, 0.2)},
    )
    assert result.info["method"] == "lbfgs"
    assert 0.0 <= float(result.values["noise.phi_offset_triangle"]) < 0.2


def test_fit_with_nonzero_injected_closure_offsets_recovers_flux_and_width():
    # High-SNR data (σ_cp = 0.3 deg ≈ 0.0052 rad) with an injected 0.15 rad
    # closure offset per triangle: the whitened sine rows absorb the offset so
    # the fit recovers the companion flux and offset width, while the
    # unwhitened periodic penalty still rejects a π phase flip.
    import equinox as eqx

    from virgil.likelihood import whitened_residuals

    base = vlti_oidata(
        hour_angles_h=(-2.0, -1.0, 0.0, 1.0, 2.0),
        wavelengths_m=onp.linspace(2.0e-6, 2.4e-6, N_WAVE),
        sigma_v2=0.005,
        sigma_cp_deg=0.3,
    ).with_model(TRUTH, jax.random.PRNGKey(11), noise_scale=0.2)
    rng = onp.random.default_rng(12)
    n_tri = base.phi.size // N_WAVE
    offsets = onp.repeat(rng.choice([-0.15, 0.15], size=n_tri), N_WAVE)
    shifted = eqx.tree_at(
        lambda d: d.phi, base, base.phi + np.asarray(offsets)
    )
    data = shifted.with_closure_offsets(triangle=0.15)
    n_vis = data.vis.size
    k = data.cp_noise.size
    r = onp.asarray(whitened_residuals(TRUTH, data))
    assert onp.max(onp.abs(r[n_vis : n_vis + k])) < 2.0
    # A π phase flip on the closure phases is still strongly rejected by the
    # periodic penalty 2 sin²(Δ/2)/hypot(σ, σ_off) (~1780 nats on 80 phases at
    # σ_off = 0.3 rad) while avoiding unmarginalized 1/σ² bias on small offsets.
    pi_flipped = eqx.tree_at(lambda d: d.phi, data, data.phi + np.pi)
    assert (
        float(model_loglike(TRUTH, data, phi_offset_triangle=0.3))
        - float(model_loglike(TRUTH, pi_flipped, phi_offset_triangle=0.3))
        > 1e3
    )
    result = fit(
        TRUTH.set("flux", 0.2),
        {"flux": dist.Uniform(0.05, 0.8)},
        data,
        noise={"phi_offset_triangle": dist.LogUniform(0.02, 0.4)},
    )
    assert float(result.values["flux"]) == pytest.approx(0.3, abs=0.05)
    assert float(result.values["noise.phi_offset_triangle"]) == pytest.approx(
        0.15, rel=0.4
    )


def test_spanning_closure_offsets_keep_per_frame_blocks_and_match_dense():
    hours = (-2.5, -1.5, -0.5, 0.5, 1.5, 2.5)
    data = _data(hours=hours)
    n_phase = data.phi.size
    rng = onp.random.default_rng(7)
    night_modes = rng.normal(0.0, 0.02, (2, n_phase))

    # Spanning-only: 1 empty padding block, no zero-size leaves.
    span_only = data.with_closure_offsets(modes=night_modes)
    off_span = span_only.phase_offsets
    assert off_span.group.shape == (1, 1)
    assert not onp.any(off_span.group_mask)
    assert off_span.spanning.shape == (n_phase, 2)
    assert not [
        a
        for a in jax.tree_util.tree_leaves(span_only)
        if hasattr(a, "size") and a.size == 0
    ]

    # Frame-local + spanning: stays 1 block per frame (6 blocks, not merged).
    mixed = data.with_closure_offsets(
        baseline=0.01, triangle=0.005, modes=night_modes
    )
    off_mix = mixed.phase_offsets
    assert off_mix.group.shape[0] == len(hours)
    assert off_mix.spanning.shape == (n_phase, 2)
    assert not [
        a
        for a in jax.tree_util.tree_leaves(mixed)
        if hasattr(a, "size") and a.size == 0
    ]

    with jax.enable_x64(True):
        from virgil._precision import cast_tree

        d64 = cast_tree(data, "float64")
        for cand in (span_only, mixed):
            c64 = cast_tree(cand, "float64")
            offsets, cp_noise = c64.phase_offsets, d64.cp_noise
            pred = d64.model(TRUTH)
            resid = onp.asarray(pred[d64.vis.size :] - d64.phi, float)
            sigma = onp.asarray(d64.d_phi, float)
            w = onp.asarray(
                cp_noise.whiten(resid * 0 + onp.sin(resid), sigma)[0]
            )
            dense_modes = onp.asarray(offsets.modes(cp_noise, n_phase), float)
            wu = onp.stack(
                [
                    onp.asarray(cp_noise.whiten(m, sigma)[0])
                    for m in dense_modes.T
                ],
                axis=1,
            )
            cov = onp.eye(w.size) + wu @ wu.T
            chi2 = w @ onp.linalg.solve(cov, w)
            logdet = onp.linalg.slogdet(cov)[1]
            std = onp.sqrt(
                onp.sum(_observable(dense_modes, cp_noise, sigma) ** 2, axis=1)
            )
            pen_num = 2.0 * onp.sin(0.5 * resid) ** 2
            pen_diff = -0.5 * onp.sum(
                (pen_num / onp.hypot(sigma, std)) ** 2 - (pen_num / sigma) ** 2
            )
            expected = -0.5 * (chi2 - w @ w) - 0.5 * logdet + pen_diff
            got = float(model_loglike(TRUTH, c64) - model_loglike(TRUTH, d64))
            assert got == pytest.approx(expected, rel=1e-11, abs=1e-11)

    keys = jax.random.split(jax.random.PRNGKey(9), 15000)
    draws = onp.asarray(
        jax.vmap(
            lambda k: off_mix.sample(k, data.cp_noise, n_phase, off_mix.widths)
        )(keys)
    )
    emp_cov = (draws.T @ draws) / len(draws)
    dense_m = onp.asarray(off_mix.modes(data.cp_noise, n_phase))
    assert onp.allclose(emp_cov, dense_m @ dense_m.T, atol=2e-4)


@pytest.mark.parametrize("three_tel", [False, True])
def test_select_and_split_by_epoch_preserve_closure_offsets(three_tel):
    from virgil._precision import cast_tree

    kwargs = (
        {"stations": onp.array([[0.0, 0.0], [50.0, 10.0], [20.0, 60.0]])}
        if three_tel
        else {}
    )
    two_epoch = vlti_oidata(
        hour_angles_h=(-0.5, 0.5),
        nights_mjd=(60000.0, 60005.0),
        wavelengths_m=onp.linspace(2.0e-6, 2.4e-6, N_WAVE),
        sigma_v2=0.01,
        sigma_cp_deg=0.5,
        **kwargs,
    ).with_model(TRUTH, jax.random.PRNGKey(0))
    n_phase = two_epoch.phi.size
    half = n_phase // 2
    # Multi-frame mode confined to Epoch 0 (touches frames 0 and 1 only).
    epoch0_mode = onp.zeros((1, n_phase))
    epoch0_mode[0, :half] = 0.025
    with_off = two_epoch.with_closure_offsets(
        triangle=0.015, modes=epoch0_mode
    )
    assert not with_off.phase_offsets.labels_shared(
        two_epoch.epochs()[onp.asarray(two_epoch.i_cps1)]
    )
    parts = with_off.split_by_epoch()
    assert len(parts) == 2
    assert parts[0].phase_offsets.spanning is not None
    assert parts[1].phase_offsets.spanning is None
    with jax.enable_x64(True):
        w64 = cast_tree(with_off, "float64")
        p64 = [cast_tree(p, "float64") for p in parts]
        total = sum(float(model_loglike(TRUTH, p)) for p in p64)
        assert total == pytest.approx(
            float(model_loglike(TRUTH, w64)), rel=1e-12, abs=1e-12
        )

    # A mode crossing epochs is refused by split_by_epoch.
    cross = onp.full((1, n_phase), 0.02)
    shared = two_epoch.with_closure_offsets(modes=cross)
    assert shared.phase_offsets.labels_shared(
        two_epoch.epochs()[onp.asarray(two_epoch.i_cps1)]
    )
    with pytest.raises(ValueError, match="spans several epochs"):
        shared.split_by_epoch()


def test_wrap_penalty_scaling_gradients_and_unbiased_fit_at_tiny_photon_noise():
    import equinox as eqx

    base = vlti_oidata(
        hour_angles_h=(-2.0, -1.0, 0.0, 1.0, 2.0),
        wavelengths_m=onp.linspace(2.0e-6, 2.4e-6, N_WAVE),
        sigma_v2=0.005,
        sigma_cp_deg=0.1,
    ).with_model(TRUTH, jax.random.PRNGKey(21), noise_scale=0.2)
    n_phase = base.phi.size
    partial_mode = onp.zeros((1, n_phase))
    partial_mode[0, : n_phase // 2] = 0.12
    partial_data = base.with_closure_offsets(modes=partial_mode)
    off = partial_data.phase_offsets
    std0 = onp.asarray(off.marginal_std(np.array([0.0])))
    assert onp.array_equal(std0, onp.zeros(n_phase))
    std1 = onp.asarray(off.marginal_std(np.array([1.0])))
    assert onp.allclose(std1[: n_phase // 2], 0.12)
    assert onp.array_equal(std1[n_phase // 2 :], onp.zeros(n_phase // 2))

    # Dropping closure phases via select(observables="vis") clears phase_offsets.
    vis_only = partial_data.select(observables="vis")
    assert vis_only.phase_offsets is None
    assert not vis_only.cp_flag

    # Smooth finite gradients with respect to model flux and width, even at 0.
    for w in (0.0, 0.15):
        g_flux, g_w = jax.grad(
            lambda f, tau: model_loglike(
                TRUTH.set("flux", f), partial_data, phi_offset_modes=tau
            ),
            argnums=(0, 1),
        )(0.28, w)
        assert bool(np.isfinite(g_flux)) and bool(np.isfinite(g_w))

    # 10 deg (~0.1745 rad) instrumental closure-phase offsets at 0.1 deg photon
    # noise: fit recovers TRUTH.flux without quartic wrap-penalty bias, while a
    # π flip is still strongly rejected, and scale_penalty=False keeps /sigma.
    rng = onp.random.default_rng(22)
    deg10 = onp.deg2rad(10.0)
    n_tri = n_phase // N_WAVE
    inj = onp.repeat(rng.choice([-deg10, deg10], size=n_tri), N_WAVE)
    shifted = eqx.tree_at(lambda d: d.phi, base, base.phi + np.asarray(inj))
    data = shifted.with_closure_offsets(triangle=deg10)
    unscaled = shifted.with_closure_offsets(
        triangle=deg10, scale_penalty=False
    )
    assert float(model_loglike(TRUTH, data)) > (
        float(model_loglike(TRUTH, unscaled)) + 100.0
    )
    pi_flipped = eqx.tree_at(lambda d: d.phi, data, data.phi + np.pi)
    assert (
        float(model_loglike(TRUTH, data))
        - float(model_loglike(TRUTH, pi_flipped))
        > 500.0
    )
    result = fit(
        TRUTH.set("flux", 0.2),
        {"flux": dist.Uniform(0.05, 0.8)},
        data,
    )
    assert float(result.values["flux"]) == pytest.approx(0.3, abs=0.015)


def test_independent_dense_kammerer_plus_offset_loglike_and_penalty():
    """Verify ClosureOffsets log-likelihood against a standalone dense NumPy
    construction of the Kammerer (2020) + offset covariance and hypot penalty."""
    from virgil._precision import cast_tree

    with jax.enable_x64(True):
        base = cast_tree(
            vlti_oidata(
                hour_angles_h=(-1.0, 0.5),
                wavelengths_m=onp.linspace(2.0e-6, 2.4e-6, 3),
                sigma_v2=0.01,
                sigma_cp_deg=0.5,
            ).with_model(TRUTH, jax.random.PRNGKey(31), noise_scale=1.5),
            "float64",
        )
        n_phi = base.phi.size
        rng = onp.random.default_rng(32)
        span_modes = rng.normal(0.0, 0.04, size=(2, n_phi))
        tau_tri_nom, tau_mode_nom = 0.08, 1.0
        data = base.with_closure_offsets(
            triangle=tau_tri_nom, modes=span_modes
        )

        # Build raw triangle-offset design columns directly from frame & stations.
        legs = [
            onp.asarray(i) for i in (base.i_cps1, base.i_cps2, base.i_cps3)
        ]
        frame = onp.asarray(base.frame)[legs[0]]
        stations = onp.asarray(base.stations)
        wavel = onp.broadcast_to(onp.asarray(base.wavel), base.u.shape)[
            legs[0]
        ]
        tri_keys = [
            (
                int(frame[t]),
                int(stations[legs[0][t], 0]),
                int(stations[legs[0][t], 1]),
                int(stations[legs[1][t], 1]),
            )
            for t in range(n_phi)
        ]
        uniq_tris = list(dict.fromkeys(tri_keys))
        m_tri = onp.zeros((n_phi, len(uniq_tris)))
        for j, key in enumerate(uniq_tris):
            for t, k in enumerate(tri_keys):
                if k == key:
                    m_tri[t, j] = 1.0

        # Build dense Kammerer covariance block-by-block per (frame, wavelength).
        d_phi = onp.asarray(base.d_phi, dtype=float)
        q_blocks = []
        idx_blocks = []
        c_kam = onp.zeros((n_phi, n_phi))
        chan_keys = [(int(frame[t]), float(wavel[t])) for t in range(n_phi)]
        for ck in list(dict.fromkeys(chan_keys)):
            idx = onp.array([t for t, k in enumerate(chan_keys) if k == ck])
            bl_set = sorted(
                {
                    (min(int(a), int(b)), max(int(a), int(b)))
                    for leg in legs
                    for a, b in stations[leg[idx]]
                }
            )
            t_mat = onp.zeros((idx.size, len(bl_set)))
            for row_i, t in enumerate(idx):
                for leg, sgn in zip(legs, (1.0, 1.0, -1.0)):
                    a, b = (int(x) for x in stations[leg[t]])
                    col_j = bl_set.index((min(a, b), max(a, b)))
                    t_mat[row_i, col_j] += sgn if a < b else -sgn
            corr = (t_mat @ t_mat.T) / 3.0
            sig = d_phi[idx]
            c_kam[onp.ix_(idx, idx)] = onp.outer(sig, sig) * corr
            eigvals, eigvecs = onp.linalg.eigh(corr)
            q_blocks.append(eigvecs[:, eigvals > 1e-10])
            idx_blocks.append(idx)

        q_full = onp.zeros((n_phi, sum(q.shape[1] for q in q_blocks)))
        col = 0
        for idx, q in zip(idx_blocks, q_blocks):
            q_full[idx, col : col + q.shape[1]] = q
            col += q.shape[1]

        design = onp.concatenate(
            [tau_tri_nom * m_tri, tau_mode_nom * span_modes.T], axis=1
        )
        observable = onp.zeros_like(design)
        for idx, q in zip(idx_blocks, q_blocks):
            x = design[idx] / d_phi[idx, None]
            observable[idx] = d_phi[idx, None] * (q @ (q.T @ x))
        sigma_off_nom = onp.sqrt(onp.sum(observable**2, axis=1))
        pen_denom2 = d_phi**2 + sigma_off_nom**2

        def dense_phi_term(model, tau_tri, tau_mode):
            pred = onp.asarray(base.model(model))
            n_vis = base.vis.size
            vis_ll = -0.5 * onp.sum(
                (
                    (pred[:n_vis] - onp.asarray(base.vis))
                    / onp.asarray(base.d_vis)
                )
                ** 2
            )
            resid = pred[n_vis:] - onp.asarray(base.phi)
            sines = onp.sin(resid)
            c_tot = (
                c_kam
                + (tau_tri**2) * (m_tri @ m_tri.T)
                + (tau_mode**2) * (span_modes.T @ span_modes)
            )
            # Kammererwhitening divides by sigma BEFORE projecting onto Q.
            c_scaled = c_tot / onp.outer(d_phi, d_phi)
            c_proj = q_full.T @ c_scaled @ q_full
            y_proj = q_full.T @ (sines / d_phi)
            _, logdet = onp.linalg.slogdet(c_proj)
            quad = float(y_proj @ onp.linalg.solve(c_proj, y_proj))
            pen = float(
                onp.sum((2.0 * onp.sin(0.5 * resid) ** 2) ** 2 / pen_denom2)
            )
            return vis_ll - 0.5 * (quad + logdet + pen)

        m_a = cast_tree(TRUTH, "float64")
        m_b = cast_tree(BinaryModelCartesian(5.5, -3.7, 0.24), "float64")
        ll_a1 = float(
            model_loglike(
                m_a, data, phi_offset_triangle=0.06, phi_offset_modes=1.3
            )
        )
        ll_b2 = float(
            model_loglike(
                m_b, data, phi_offset_triangle=0.11, phi_offset_modes=0.7
            )
        )
        ref_diff = dense_phi_term(m_a, 0.06, 1.3) - dense_phi_term(
            m_b, 0.11, 0.7
        )
        assert (ll_a1 - ll_b2) == pytest.approx(ref_diff, rel=1e-11, abs=1e-11)


def test_fitted_offset_width_is_unbiased_across_many_channels():
    """With N_CHAN=200 shared channels and 0.1 deg photon noise, fitting
    phi_offset_triangle recovers the injected ~0.17 rad width without the
    unnormalized O(N tau^4) upward bias."""
    import equinox as eqx

    n_chan = 200
    base = vlti_oidata(
        hour_angles_h=(-2.0, -1.0, 0.0, 1.0, 2.0),
        wavelengths_m=onp.linspace(2.0e-6, 2.4e-6, n_chan),
        sigma_v2=0.005,
        sigma_cp_deg=0.1,
    ).with_model(TRUTH, jax.random.PRNGKey(41), noise_scale=1.0)
    rng = onp.random.default_rng(42)
    tau_true = 0.17
    # Inject achromatic baseline phase offsets (so triangle closures are exact)
    # of width tau_true / sqrt(3), giving triangle closure RMS = tau_true.
    legs = [onp.asarray(i) for i in (base.i_cps1, base.i_cps2, base.i_cps3)]
    frame = onp.asarray(base.frame)[legs[0]]
    stations = onp.asarray(base.stations)
    bl_offsets = {}
    inj = onp.zeros(base.phi.size)
    for t in range(base.phi.size):
        for leg, sgn in zip(legs, (1.0, 1.0, -1.0)):
            a, b = (int(x) for x in stations[leg[t]])
            key = (int(frame[t]), min(a, b), max(a, b))
            if key not in bl_offsets:
                bl_offsets[key] = rng.normal(0.0, tau_true / onp.sqrt(3.0))
            inj[t] += (sgn if a < b else -sgn) * bl_offsets[key]
    emp_rms = float(onp.sqrt(onp.mean(inj[::n_chan] ** 2)))

    shifted = eqx.tree_at(lambda d: d.phi, base, base.phi + np.asarray(inj))
    # Nominal triangle width on with_closure_offsets sets the fixed penalty scale;
    # fitting phi_offset_triangle with a flat prior must stay near emp_rms (~0.17),
    # not inflate by ~2.4x to >0.38.
    data = shifted.with_closure_offsets(baseline=tau_true / onp.sqrt(3.0))
    result = fit(
        TRUTH.set("flux", 0.25),
        {"flux": dist.Uniform(0.05, 0.8)},
        data,
        noise={"phi_offset_baseline": dist.Uniform(0.02, 0.4)},
    )
    fitted_tri_rms = float(result.values["noise.phi_offset_baseline"]) * float(
        onp.sqrt(3.0)
    )
    assert float(result.values["flux"]) == pytest.approx(0.3, abs=0.015)
    assert fitted_tri_rms == pytest.approx(emp_rms, rel=0.25)
    assert fitted_tri_rms < 0.25


def test_scorer_does_not_profile_a_zero_width_offset_group():
    """A group of width 0 is disabled: it costs no degrees of freedom."""
    from virgil.orbit_search import _Scorer

    data = _data()

    def nu_phi(d):
        return dict((b[0], b[3]) for b in _Scorer(d, None).surface.blocks)[
            "phi"
        ]

    off = data.with_closure_offsets(triangle=0.0)
    on = data.with_closure_offsets(triangle=0.005)
    assert nu_phi(off) == nu_phi(data)
    assert nu_phi(on) < nu_phi(data)


def test_scorer_does_not_profile_a_zero_width_gain_group():
    from virgil.orbit_search import _Scorer

    data = _data()

    def nu_vis(d):
        return dict((b[0], b[3]) for b in _Scorer(d, None).surface.blocks)[
            "vis"
        ]

    assert nu_vis(data.with_gains(telescope=0.0)) == nu_vis(data)
    assert nu_vis(data.with_gains(telescope=0.05)) < nu_vis(data)


def test_scorer_chi2_does_not_profile_zero_width_groups():
    """χ² agrees with the unprofiled data for width-0 groups, and its
    gradient stays finite."""
    from virgil.orbit_search import _Scorer

    data = _data()

    def chi2(d, scale=1.0):
        sc = _Scorer(d, None)
        cvis = d._cvis(TRUTH) * scale
        return sc.chi2(cvis, sc.plain, sc.gains, sc.offsets)

    base = chi2(data)
    for zero in (
        data.with_closure_offsets(triangle=0.0),
        data.with_gains(telescope=0.0),
    ):
        onp.testing.assert_allclose(chi2(zero), base, rtol=1e-5)
    live = chi2(data.with_gains(telescope=0.05))
    mixed = chi2(data.with_gains(telescope=0.05, chromatic=0.0))
    onp.testing.assert_allclose(mixed, live, rtol=1e-5)
    g = jax.grad(lambda a: chi2(data.with_gains(telescope=0.0), a).sum())(1.0)
    assert onp.isfinite(float(g))


def test_scorer_chi2_is_unchanged_when_every_width_is_positive():
    """The width mask is all ones then: χ² is bit-identical to the old
    formula, which profiled every column with ``ones_like(widths)``."""
    from virgil import orbit_search as os_
    from virgil.orbit_search import _Scorer

    data = (
        _data().with_gains(telescope=0.05).with_closure_offsets(triangle=0.005)
    )
    sc = _Scorer(data, None)
    plain, gains, offsets = sc.plain, sc.gains, sc.offsets
    cvis = data._cvis(TRUTH)

    prediction = plain.model(os_._Fixed(cvis))
    errors = os_.inflated_errors(plain, prediction)
    r = os_._whiten(plain, prediction, plain.flatten_data()[0], errors)[0]
    n_vis = sc.n_vis
    jac = os_._gain_jacobian(plain, prediction[:n_vis]) / errors[:n_vis]
    local, spanning = gains._columns(jac, np.ones_like(gains.widths))
    r = r.at[:n_vis].set(os_._profile(r[:n_vis], gains.rows, local, spanning))
    stop = n_vis + offsets.n_out
    cols, span = offsets._columns(
        plain.cp_noise,
        errors[n_vis : sc.n_phase],
        np.ones_like(offsets.widths),
    )
    r = r.at[n_vis:stop].set(
        os_._profile(r[n_vis:stop], np.asarray(offsets.rows), cols, span)
    )
    if offsets.scale_penalty:
        err_phi = errors[n_vis : sc.n_phase]
        scale = err_phi / np.hypot(
            err_phi, offsets.marginal_std(offsets.widths)
        )
        r = r.at[stop : stop + err_phi.size].multiply(scale)
    old = sc.surface.block_chi2(r)
    onp.testing.assert_array_equal(
        onp.asarray(sc.chi2(cvis, plain, gains, offsets)), onp.asarray(old)
    )


def _frame_modes(data, rng, null):
    """Modes common to the channels of each frame: along the left null space
    of the frame's triangle-baseline matrix T (``null``) or its column space.

    T is built here from the station pairs, not from the library's ClosureNoise.
    """
    legs = [onp.asarray(i) for i in (data.i_cps1, data.i_cps2, data.i_cps3)]
    sta = onp.asarray(data.stations)
    frame = onp.asarray(data.frame)[legs[0]]
    n_phi = legs[0].size

    def row(t):
        out = {}
        for leg, sign in zip(legs, (1.0, 1.0, -1.0)):
            a, b = (int(x) for x in sta[leg[t]])
            out[(min(a, b), max(a, b))] = sign * (1.0 if a < b else -1.0)
        return out

    tri = [tuple(sorted(row(t).items())) for t in range(n_phi)]
    modes = []
    for f in onp.unique(frame):
        rows = onp.flatnonzero(frame == f)
        unique = list(dict.fromkeys(tri[t] for t in rows))
        pairs = sorted({p for u in unique for p, _ in u})
        t_mat = onp.zeros((len(unique), len(pairs)))
        for i, u in enumerate(unique):
            for p, s in u:
                t_mat[i, pairs.index(p)] = s
        _, sv, vt = onp.linalg.svd(t_mat.T)
        rank = int(onp.sum(sv > 1e-9))
        space = vt[rank:] if null else vt[:rank]
        assert (space.shape[0] > 0) or not null
        vec = rng.normal(size=space.shape[0]) @ space
        if null:
            assert onp.abs(vec @ t_mat).max() < 1e-12
        mode = onp.zeros(n_phi)
        for t in rows:
            mode[t] = vec[unique.index(tri[t])]
        modes.append(mode)
    return onp.array(modes)


@pytest.mark.validates(
    "virgil.gains.ClosureOffsets", roots=["self-consistency"], kind="check"
)
@pytest.mark.parametrize("n_tel", [4, 5])
@pytest.mark.parametrize("amplitude", [0.05, 0.3, 1.0])
def test_scaled_penalty_ignores_the_closure_null_mode(n_tel, amplitude):
    """An offset along the left null vector of T (nᵀT = 0) is unobservable:
    with scale_penalty it leaves model_loglike at the offset-free value, and
    added to an observable offset it changes nothing (F26)."""
    from virgil._precision import cast_tree

    rng = onp.random.default_rng(7 + n_tel)
    angle = onp.linspace(0.0, 2 * onp.pi, n_tel, endpoint=False)
    stations = 40.0 * onp.stack([onp.cos(angle), 1.3 * onp.sin(angle)], 1)
    with jax.enable_x64(True):
        data = cast_tree(
            _data(stations=stations, hours=(-1.0, 1.0)), "float64"
        )
        # Unequal errors: the projection is in the σ-whitened space.
        spread = 1.0 + rng.uniform(0.0, 1.5, data.phi.size)
        data = eqx.tree_at(lambda d: d.d_phi, data, data.d_phi * spread)
        model = cast_tree(TRUTH, "float64")
        plain = float(model_loglike(model, data))
        # The closure covariance is σσᵀ ∘ corr(T), so the unobservable modes
        # are σ times the null vectors of T.
        unit = onp.asarray(data.d_phi) / onp.median(onp.asarray(data.d_phi))
        null = amplitude * unit * _frame_modes(data, rng, True)
        live = 0.1 * unit * _frame_modes(data, rng, False)
        only_null = data.with_closure_offsets(modes=null)
        assert (
            onp.abs(
                only_null.phase_offsets.marginal_std(
                    None, only_null.cp_noise, data.d_phi
                )
            ).max()
            < 1e-12
        )
        assert float(model_loglike(model, only_null)) == pytest.approx(
            plain, abs=1e-9
        )
        base = float(
            model_loglike(model, data.with_closure_offsets(modes=live))
        )
        both = data.with_closure_offsets(modes=live + null)
        assert float(model_loglike(model, both)) == pytest.approx(
            base, abs=1e-9
        )


@pytest.mark.validates(
    "virgil.gains.ClosureOffsets", roots=["self-consistency"], kind="check"
)
def test_scaled_penalty_uses_observable_offsets_only_on_three_telescopes():
    """With three telescopes every offset is observable: the penalty divides
    by hypot(σ, |m| τ) of the unprojected mode, as an independent sum gives."""
    from virgil._precision import cast_tree

    with jax.enable_x64(True):
        data = cast_tree(_three_telescopes(), "float64")
        model = cast_tree(TRUTH, "float64")
        mode = onp.random.default_rng(3).normal(0.0, 0.2, (2, data.phi.size))
        scaled = data.with_closure_offsets(modes=mode)
        std = onp.sqrt(onp.sum(mode**2, axis=0))
        got = onp.asarray(
            scaled.phase_offsets.marginal_std(
                None, scaled.cp_noise, data.d_phi
            )
        )
        assert onp.allclose(got, std, atol=1e-12)
        unscaled = data.with_closure_offsets(modes=mode, scale_penalty=False)
        resid = onp.asarray(
            data.model(model)[data.vis.size :] - data.phi, float
        )
        sigma = onp.asarray(data.d_phi, float)
        pen = 2.0 * onp.sin(0.5 * resid) ** 2
        want = -0.5 * float(
            onp.sum((pen / onp.hypot(sigma, std)) ** 2 - (pen / sigma) ** 2)
        )
        diff = float(model_loglike(model, scaled)) - float(
            model_loglike(model, unscaled)
        )
        assert diff == pytest.approx(want, abs=1e-10)


@pytest.mark.validates(
    "virgil.gains.ClosureOffsets", roots=["mathematics"], kind="check"
)
@pytest.mark.parametrize("n_tel", [4, 5])
def test_triangle_offsets_sigma_off_closed_form(n_tel):
    """With equal errors, a unit offset on every triangle of one frame has an
    observable part of rank(T)/n_triangle per triangle: the mean over triangles
    of σ_off² is τ² · rank(T) / n_triangle = τ² (n-1)(n-2)/2 / C(n,3)
    = τ² · 3 / n, i.e. σ_off = τ √(3/n) on every triangle by symmetry."""
    tau = 0.17
    angle = onp.linspace(0.0, 2 * onp.pi, n_tel, endpoint=False)
    stations = 40.0 * onp.stack([onp.cos(angle), 1.3 * onp.sin(angle)], 1)
    data = _data(stations=stations, hours=(0.0,)).with_closure_offsets(
        triangle=tau
    )
    sigma = np.full(data.phi.size, 0.01)
    got = onp.asarray(
        data.phase_offsets.marginal_std(None, data.cp_noise, sigma)
    )
    assert onp.allclose(got, tau * onp.sqrt(3.0 / n_tel), rtol=1e-5)
