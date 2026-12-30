"""The opt-in bispectrum likelihood (``OIData.with_bispectrum``).

Expected values come from NumPy written out here: the binary's visibility,
the triangle-by-baseline matrix and a dense pseudo-inverse.
"""

import itertools

import equinox as eqx
import jax
import jax.numpy as np
import numpy as onp
import pytest

from virgil.imaging import diagnose
from virgil.likelihood import inflated_errors, model_loglike
from virgil.likelihood import whitened_residuals
from virgil.models import BinaryModelCartesian, Image
from virgil.noise_spec import apply_noise_spec
from virgil.oidata import OIData
from virgil.pipeline import BinaryPipeline
from virgil._residuals import white_blocks
from tests._shared import tol

DRA, DDEC, FLUX = 7.0, -4.0, 0.3
MAS = onp.pi / 180 / 3600 / 1000
WAVEL = 2.2e-6
MODEL = BinaryModelCartesian(DRA, DDEC, FLUX)


def binary_vis(u, v):
    """V of a star and a companion, by hand (East and North positive)."""
    phase = -2j * onp.pi * (u * DRA + v * DDEC) * MAS / WAVEL
    return (1 + FLUX * onp.exp(phase)) / (1 + FLUX)


def geometry(n_tel, n_frame, seed=1):
    pairs = list(itertools.combinations(range(n_tel), 2))
    triangles = list(itertools.combinations(range(n_tel), 3))
    rng = onp.random.default_rng(seed)
    u, v, legs, stations = [], [], [], []
    for frame in range(n_frame):
        xy = rng.uniform(-60, 60, (n_tel, 2))
        delta = onp.array([xy[b] - xy[a] for a, b in pairs])
        u.append(delta[:, 0])
        v.append(delta[:, 1])
        stations += [(a + 1, b + 1) for a, b in pairs]
        for a, b, c in triangles:
            start = frame * len(pairs)
            legs.append(
                [start + pairs.index(p) for p in [(a, b), (b, c), (a, c)]]
            )
    return (
        onp.concatenate(u),
        onp.concatenate(v),
        onp.array(legs),
        onp.array(stations),
    )


def closure_data(n_tel, n_frame=2, noise=0.05, unit_amp=False, **entries):
    """A record near the binary, with T3AMP, not yet a bispectrum."""
    u, v, legs, stations = geometry(n_tel, n_frame)
    cvis = binary_vis(u, v)
    n = len(legs)
    n_base = u.size // n_frame
    frame = onp.repeat(onp.arange(n_frame), n_base)
    amp, phi = measured(n_tel, n_frame, noise)
    record = {
        "u": u,
        "v": v,
        "wavel": WAVEL,
        "vis": onp.abs(cvis) ** 2,
        "d_vis": onp.full(u.size, 0.02),
        "phi": phi,
        "d_phi": onp.full(n, 0.07),
        "i_cps1": legs[:, 0],
        "i_cps2": legs[:, 1],
        "i_cps3": legs[:, 2],
        "stations": stations,
        "frame": frame,
        "mjd": 60000.0 + frame * 2.0,
        "t3amp": {
            "value": onp.ones(n) if unit_amp else amp,
            "error": onp.full(n, 0.07 if unit_amp else 0.05),
        },
    }
    record.update(entries)
    return OIData(record)


def bispectrum(n_tel, **kw):
    return closure_data(n_tel, **kw).with_bispectrum(vis="drop")


def measured(n_tel, n_frame=2, noise=0.05):
    """The amplitudes and closure phases of ``closure_data``, as given."""
    u, v, legs, _ = geometry(n_tel, n_frame)
    rng = onp.random.default_rng(2)
    cvis = binary_vis(u, v)
    b = cvis[legs[:, 0]] * cvis[legs[:, 1]] * onp.conj(cvis[legs[:, 2]])
    amp = onp.abs(b) * (1 + noise * rng.standard_normal(len(legs)))
    return amp, onp.angle(b) + noise * rng.standard_normal(len(legs))


def dense(n_tel, n_frame):
    """χ² and log-likelihood from dense per-frame covariances."""
    u, v, legs, _ = geometry(n_tel, n_frame)
    cvis = binary_vis(u, v)
    model = cvis[legs[:, 0]] * cvis[legs[:, 1]] * onp.conj(cvis[legs[:, 2]])
    amp, phase = measured(n_tel, n_frame)
    n = len(legs)
    z = model * onp.exp(-1j * phase)
    resid = [z.real - amp, z.imag]
    sigma = [onp.full(n, 0.05), amp * 0.07]
    per_frame = n // n_frame

    chi2, log_det, rank = 0.0, 0.0, 0
    for frame in range(n_frame):
        rows = onp.arange(per_frame) + frame * per_frame
        base = sorted(set(legs[rows].reshape(-1)))
        t = onp.zeros((per_frame, len(base)))
        for k, (a, b, c) in enumerate(legs[rows]):
            for leg, sign in ((a, 1), (b, 1), (c, -1)):
                t[k, base.index(leg)] = sign
        for part, matrix in enumerate((onp.abs(t), t)):
            corr = matrix @ matrix.T / 3
            values, vectors = onp.linalg.eigh(corr)
            keep = values > 1e-9
            q = vectors[:, keep]
            s = sigma[part][rows]
            x = resid[part][rows] / s
            chi2 += x @ onp.linalg.pinv(corr, rcond=1e-9) @ x
            log_det += onp.sum(onp.log(values[keep]))
            log_det += onp.linalg.slogdet(q.T @ onp.diag(s**2) @ q)[1]
            rank += keep.sum()
    loglike = -0.5 * (chi2 + log_det + rank * onp.log(2 * onp.pi))
    return chi2, loglike, int(rank)


@pytest.mark.parametrize("x64", [True, False])
@pytest.mark.parametrize("n_tel, rank", [(3, 2), (4, 7), (6, 25)])
def test_matches_the_dense_covariance(n_tel, rank, x64):
    with jax.enable_x64(x64):
        data = bispectrum(n_tel)
        chi2, loglike, dense_rank = dense(n_tel, 2)
        # Built here, so that its parameters have this case's precision.
        model = BinaryModelCartesian(DRA, DDEC, FLUX)
        got = np.sum(whitened_residuals(model, data) ** 2)
        got_loglike = model_loglike(model, data)

    # Three, seven and twenty-five independent rows of each frame.
    assert dense_rank == 2 * rank == data.n_independent
    assert data.n_residuals == data.n_independent
    # float32: phases of ~10 rad carry ~1e-6, over errors of 0.01. tol()
    # would read the ambient precision, not this case's.
    rtol = 1e-9 if x64 else 1e-3
    onp.testing.assert_allclose(got, chi2, rtol=rtol)
    onp.testing.assert_allclose(got_loglike, loglike, rtol=rtol)


def test_three_telescopes_reduce_to_the_closure_phase_likelihood():
    """With unit amplitudes and σ_r = σ_φ = σ, |r| is the chord 2 sin(Δ/2).

    The χ² are then equal, and the log-likelihoods differ by the normalizers
    alone: a von Mises circle against two Gaussian rows.
    """
    with jax.enable_x64(True):
        closure = closure_data(3, unit_amp=True).select(observables="phi")
        bis = closure_data(3, unit_amp=True).with_bispectrum(vis="drop")
        # A point source has |B| = 1 and zero closure phase.
        point = BinaryModelCartesian(DRA, DDEC, 0.0)
        r_cp = whitened_residuals(point, closure)
        r_bis = whitened_residuals(point, bis)
        diff = model_loglike(point, bis) - model_loglike(point, closure)

    sigma, n = 0.07, 2
    onp.testing.assert_allclose(np.sum(r_bis**2), np.sum(r_cp**2), rtol=1e-10)
    von_mises = onp.log(2 * onp.pi * onp.exp(-1 / sigma**2))
    von_mises += onp.log(onp.i0(1 / sigma**2))
    expected = n * (von_mises - onp.log(2 * onp.pi * sigma**2))
    onp.testing.assert_allclose(diff, expected, rtol=1e-9)


def test_imaginary_rows_are_the_closure_phase_sines():
    with jax.enable_x64(True):
        closure = closure_data(4, unit_amp=True).select(observables="phi")
        bis = closure_data(4, unit_amp=True).with_bispectrum(vis="drop")
        point = BinaryModelCartesian(DRA, DDEC, 0.0)
        r_cp = whitened_residuals(point, closure)
        r_bis = whitened_residuals(point, bis)

    # Radial rows come first; for two frames of four telescopes, 2 × 4.
    n_cp = closure.n_independent
    onp.testing.assert_allclose(r_bis[8:], r_cp[:n_cp], rtol=1e-10)


def test_continuous_where_the_data_phase_crosses_pi():
    with jax.enable_x64(True):
        u, v, legs, _ = geometry(4, 2)
        cvis = binary_vis(u, v)
        b = cvis[legs[:, 0]] * cvis[legs[:, 1]] * onp.conj(cvis[legs[:, 2]])

        def at(offset):
            phi = onp.angle(onp.exp(1j * (onp.angle(b) + offset)))
            data = closure_data(4, phi=phi).with_bispectrum(vis="drop")
            return jax.value_and_grad(
                lambda dra: model_loglike(
                    BinaryModelCartesian(dra, DDEC, FLUX), data
                )
            )(DRA)

        below, above = at(onp.pi - 1e-7), at(onp.pi + 1e-7)

    onp.testing.assert_allclose(below[0], above[0], rtol=1e-5)
    onp.testing.assert_allclose(below[1], above[1], rtol=1e-5)


def test_finite_at_a_zero_model_bispectrum():
    data = bispectrum(4)
    block = data.extras[0]

    def loss(cvis):
        prediction = block.predict(None, cvis)
        blocks, _ = white_blocks(
            data,
            prediction,
            data.flatten_data()[0],
            data.flatten_data()[1],
        )
        white = blocks["extra[0]"]
        return np.sum(white.x**2) + np.sum(np.log(white.errors))

    value, grad = jax.value_and_grad(loss)(np.zeros(data.u.size, np.complex64))
    assert np.isfinite(value)
    assert np.all(np.isfinite(grad))


def test_vis_must_be_dropped_or_declared_independent():
    data = closure_data(4)
    with pytest.raises(ValueError, match="vis='drop'"):
        data.with_bispectrum()
    with pytest.raises(ValueError, match="None, 'drop' or 'independent'"):
        data.with_bispectrum(vis="keep")

    kept = data.with_bispectrum(vis="independent")
    assert kept.vis.size == data.vis.size
    assert kept.phi.size == 0 and [b.kind for b in kept.extras] == [
        "bispectrum"
    ]
    assert kept.has_phases
    assert bispectrum(4).vis.size == 0
    no_vis = data.select(observables=("phi", "t3amp"))
    assert no_vis.with_bispectrum().vis.size == 0


def test_refusals():
    without_t3amp = closure_data(4).select(observables=("vis", "phi"))
    with pytest.raises(ValueError, match="needs T3AMP"):
        without_t3amp.with_bispectrum(vis="drop")
    with pytest.raises(ValueError, match="needs closure phases"):
        closure_data(4).select(observables=("vis", "t3amp")).with_bispectrum(
            vis="drop"
        )

    t3 = {"value": onp.ones(8), "error": onp.full(8, 0.05)}
    flagged = dict(t3, flag=onp.arange(8) < 2)
    with pytest.raises(ValueError, match="2 closure phases have no T3AMP"):
        bispectrum(4, t3amp=flagged)

    noisy = dict(t3, error=onp.where(onp.arange(8) < 3, 0.5, 0.05))
    with pytest.raises(ValueError, match="3 triangles"):
        bispectrum(4, t3amp=noisy)
    closure_data(4, t3amp=noisy).with_bispectrum(vis="drop", min_snr=1.5)
    zero = dict(t3, value=onp.where(onp.arange(8) < 1, 0.0, 1.0))
    with pytest.raises(ValueError, match="1 triangles"):
        closure_data(4, t3amp=zero).with_bispectrum(vis="drop", min_snr=0)

    for marginalized in (
        closure_data(4).with_gains(telescope=0.02),
        closure_data(4).with_closure_offsets(triangle=0.02),
    ):
        with pytest.raises(ValueError, match="marginalized"):
            marginalized.with_bispectrum(vis="drop")

    bis = bispectrum(4)
    for add in (
        lambda: bis.with_bispectrum(vis="drop"),
        lambda: bis.with_gains(telescope=0.02),
        lambda: bis.with_closure_offsets(triangle=0.02),
    ):
        with pytest.raises(ValueError, match="with a bispectrum block"):
            add()
    with pytest.raises(ValueError, match="no effect"):
        inflated_errors(bis, bis.model(MODEL), phi_error=0.1)
    with pytest.raises(ValueError, match="Relative floors"):
        bis.with_error_floor(relative={"bispectrum": 0.1})


def test_large_phase_errors_are_refused():
    data = closure_data(4, d_phi=onp.where(onp.arange(8) < 2, 0.4, 0.07))
    with pytest.raises(ValueError, match="2 triangles have T3PHIERR"):
        data.with_bispectrum(vis="drop")
    data.with_bispectrum(vis="drop", min_snr=2)


def test_repeated_triangles_are_refused():
    data = closure_data(4)
    where = lambda d: (d.i_cps1, d.i_cps2, d.i_cps3)  # noqa: E731
    repeated = tuple(leg.at[1].set(leg[0]) for leg in where(data))
    with pytest.raises(ValueError, match="T3PHI repeats a triangle"):
        eqx.tree_at(where, data, repeated).with_bispectrum(vis="drop")

    (t3,) = data.extras
    where = lambda d: (d.extras[0].i1, d.extras[0].i2, d.extras[0].i3)  # noqa: E731
    repeated = tuple(leg.copy() for leg in (t3.i1, t3.i2, t3.i3))
    for leg in repeated:
        leg[1] = leg[0]
    with pytest.raises(ValueError, match="T3AMP repeats a triangle"):
        eqx.tree_at(where, data, repeated).with_bispectrum(vis="drop")


def test_a_noise_spec_says_what_it_skips():
    spec = {
        "schema": "virgil.noise_spec/1",
        "white": {"phi": 2.0, "bispectrum": 3.0},
        "closure_offsets": {"triangle": 0.01},
        "provenance": {"run": "test", "date": "2026-12-31"},
    }
    data = bispectrum(4)
    with pytest.warns(UserWarning, match="white.phi, closure_offsets skipped"):
        out = apply_noise_spec(data, spec)
    onp.testing.assert_allclose(
        whitened_residuals(MODEL, out),
        whitened_residuals(MODEL, data) / 3,
        rtol=1e-5,
    )


def test_pipelines_refuse_a_bispectrum(tmp_path):
    data = bispectrum(4)
    for given in (data, [data], {"night": {"a": data}}):
        with pytest.raises(ValueError, match="do not support bispectrum"):
            BinaryPipeline(given, output=tmp_path)


def test_without_phases_nothing_fixes_the_position():
    image = Image.from_brightness(np.ones((8, 8)), 2.0)
    closure = closure_data(4)
    for data in (bispectrum(4), closure.select(observables="vis")):
        assert not diagnose(image, data).checks["anchored"]
    absolute = closure_data(
        4,
        phi=onp.zeros(12),
        d_phi=onp.full(12, 0.1),
        cp_flag=False,
        i_cps1=None,
        i_cps2=None,
        i_cps3=None,
        t3amp=None,
    )
    assert diagnose(image, absolute).checks["anchored"]


def test_a_triple_amplitude_without_a_closure_phase_is_warned_about():
    flag = onp.arange(8) < 1
    with pytest.warns(UserWarning, match="1 triple amplitudes"):
        data = bispectrum(4, phi_flag=flag)
    assert data.extras[0].i1.size == 7


@pytest.mark.parametrize("n_tel", [3, 4, 6])
def test_simulated_data_have_unit_reduced_chi2(n_tel):
    template = bispectrum(n_tel, n_frame=60)
    data = template.with_model(MODEL, key=jax.random.PRNGKey(3))
    chi2 = np.sum(whitened_residuals(MODEL, data) ** 2)
    nu = data.n_independent

    # χ²/ν has standard deviation sqrt(2/ν); four of them.
    assert abs(chi2 / nu - 1) < 4 * onp.sqrt(2 / nu)
    clean = template.with_model(MODEL)
    assert np.max(np.abs(whitened_residuals(MODEL, clean))) < 1e-2


def test_correlated_fluxes_count_as_amplitudes():
    size = geometry(4, 2)[0].size
    visamp = {
        "sample": onp.arange(size),
        "value": onp.ones(size),
        "error": onp.full(size, 0.05),
        "flag": onp.zeros(size, bool),
        "amptyp": "correlated flux",
    }
    data = closure_data(4, visamp=visamp).select(
        observables=("phi", "t3amp", "corrflux")
    )
    with pytest.raises(ValueError, match="correlated fluxes"):
        data.with_bispectrum()
    dropped = data.with_bispectrum(vis="drop")
    assert [b.kind for b in dropped.extras] == ["bispectrum"]


@pytest.mark.parametrize("n_tel", [4, 6])
def test_whitened_baseline_noise_is_white(n_tel):
    """Noise drawn on the baseline visibilities, not by virgil.

    This checks the radial and tangential correlations of the triangles:
    the whitened rows of many draws must have the identity covariance.
    """
    s, n_draw = 1e-4, 20000  # relative noise per part of each baseline
    with jax.enable_x64(True):
        u, v, legs, _ = geometry(n_tel, 1)
        cvis = binary_vis(u, v)
        b = cvis[legs[:, 0]] * cvis[legs[:, 1]] * onp.conj(cvis[legs[:, 2]])
        data = closure_data(
            n_tel,
            n_frame=1,
            noise=0.0,
            d_phi=onp.full(len(legs), onp.sqrt(3) * s),
            t3amp={
                "value": onp.abs(b),
                "error": onp.sqrt(3) * s * onp.abs(b),
            },
        ).with_bispectrum(vis="drop")
        block = data.extras[0]
        rng = onp.random.default_rng(4)
        a, c = rng.standard_normal((2, n_draw, u.size))

        def white(vis):
            x, _ = block.whiten(
                block.predict(None, vis), block.values, block.errors
            )
            return x

        rows = onp.asarray(
            jax.vmap(white)(np.asarray(cvis * (1 + s * (a + 1j * c))))
        )

    covariance = rows.T @ rows / n_draw
    # An element's standard error is at most sqrt(2 / n_draw); five of them.
    onp.testing.assert_allclose(
        covariance,
        onp.eye(data.n_independent),
        atol=5 * onp.sqrt(2 / n_draw),
    )


def test_select_and_splits_keep_triangles_whole():
    data = bispectrum(4)
    parts = data.split_by_epoch()
    total = model_loglike(MODEL, data)

    assert [p.extras[0].i1.size for p in parts] == [4, 4]
    onp.testing.assert_allclose(
        sum(model_loglike(MODEL, p) for p in parts),
        total,
        rtol=tol(1e-9, 1e-4),
    )
    selected = data.select(2e-6, 2.4e-6, observables="bispectrum")
    onp.testing.assert_allclose(
        model_loglike(MODEL, selected), total, rtol=tol(1e-9, 1e-4)
    )
    with pytest.raises(ValueError, match="split"):
        data._subset(onp.arange(data.u.size) != 0)


def test_one_error_scale_covers_both_parts():
    data = bispectrum(4)
    scaled = data.with_error_scale({"bispectrum": 2.0})
    onp.testing.assert_allclose(
        whitened_residuals(MODEL, scaled),
        whitened_residuals(MODEL, data) / 2,
        rtol=1e-5,
    )
    assert data.noise_groups().labels == ("bispectrum",)


def test_jit_and_float32_against_float64():
    def evaluate():
        data = bispectrum(4)
        return jax.jit(model_loglike)(MODEL, data)

    single = evaluate()
    with jax.enable_x64(True):
        double = evaluate()
    onp.testing.assert_allclose(single, double, rtol=1e-3)


def test_plot_data_shows_the_bispectrum_phase():
    plt = pytest.importorskip("matplotlib.pyplot")
    from virgil.plotting import plot_oidata_overview

    data = bispectrum(4)
    _, (_, _, ax_phi) = plot_oidata_overview(data)
    plotted = ax_phi.containers[0].lines[0].get_ydata()
    onp.testing.assert_allclose(
        plotted,
        onp.rad2deg(closure_data(4).phi),
        atol=1e-4,
    )
    plt.close("all")
