"""Per-dataset companion positions on the scale-marginalized surface
(``epoch_positions``, ``marginal_loglike``) and scale-aware rankings
(``rank_orbits(scales=...)``): virgil#268, PR A of the automatic-orbits
design.

Every case runs on two arrays: three VLTI telescopes (one closure phase
per frame and channel, uncorrelated, with a von Mises likelihood) and the
four UTs (correlated closure phases). Noise is drawn with NumPy, so that
the data do not depend on the JAX version.
"""

import warnings

import jax
import jax.numpy as np
import numpy as onp
import numpyro.distributions as dist
import pytest
from scipy.ndimage import maximum_filter

from virgil._precision import cast_tree
from virgil.coverage import VLTI_UTS, vlti_oidata
from virgil.epochs import (
    Epochs,
    epoch_positions,
    marginal_loglike,
    rank_orbits,
)
from virgil.fitting import fit
from virgil.likelihood import model_loglike
from virgil.models import BinaryModelCartesian
from virgil.simulate import simulate

AXIS = onp.arange(-15.0, 15.01, 0.5)
GRID = {"dra": AXIS, "ddec": AXIS, "flux": [0.25, 0.5, 1.0]}
TRUTH = (4.0, -2.0, 0.6)
ARRAYS = {"3T": VLTI_UTS[:3], "4T": VLTI_UTS}


def _night(
    stations,
    seed,
    truth=TRUTH,
    *,
    s_vis=3.0,
    s_phi=3.0,
    sigma_v2=0.05,
    sigma_cp_deg=6.0,
    hours=(-1.0, 0.0, 1.0),
    wavelengths=(2.1e-6, 2.3e-6),
    scene=None,
    mjd=60000.0,
):
    """A night of V² and closure phases whose noise is ``s_vis`` and
    ``s_phi`` times the quoted errors (drawn with NumPy)."""
    template = vlti_oidata(
        stations=stations,
        hour_angles_h=hours,
        wavelengths_m=onp.asarray(wavelengths),
        sigma_v2=sigma_v2,
        sigma_cp_deg=sigma_cp_deg,
        nights_mjd=[mjd],
    )
    with jax.enable_x64(True):
        model = simulate(
            BinaryModelCartesian(*truth) if scene is None else scene, template
        )
    rng = onp.random.default_rng(seed)
    vis, d_vis = onp.asarray(model.vis), onp.asarray(model.d_vis)
    phi, d_phi = onp.asarray(model.phi), onp.asarray(model.d_phi)
    vis = vis + s_vis * d_vis * rng.standard_normal(vis.shape)
    phi = phi + s_phi * d_phi * rng.standard_normal(phi.shape)
    return model.set(["vis", "phi"], [vis, phi])


def _scaled(data, vis=1.0, phi=1.0):
    return data.set(["d_vis", "d_phi"], [data.d_vis * vis, data.d_phi * phi])


def _positions(data, **options):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return epoch_positions(Epochs({"night": data}), GRID, **options)


# The seeds of a night with two peaks 0.6 < Δm < 1 apart whose errors are
# quoted 3× too small, found by a scan of seeds 0-140.
AMBIGUOUS = {
    "3T": dict(seed=27),
    "4T": dict(seed=65, sigma_v2=0.1, sigma_cp_deg=12.0),
}


# ---------------------------------------------------------------------------
# 1. Per-block invariance
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("array", ARRAYS)
def test_rescaling_one_dataset_or_only_its_closure_phases_changes_nothing(
    array,
):
    data = _night(ARRAYS[array], 1)
    base = _positions(data)
    grid_base = _positions(data, refine=False)
    for factor in ({"vis": 3.0, "phi": 3.0}, {"phi": 3.0}):
        scaled = _scaled(data, **factor)
        other = _positions(scaled)
        grid_other = _positions(scaled, refine=False)
        # Grid quantities: the same best point, and the same gap to the
        # same rival.
        assert grid_other.dra == grid_base.dra
        assert grid_other.ddec == grid_base.ddec
        assert grid_other.flux == grid_base.flux
        onp.testing.assert_allclose(
            other.gap_marginal, base.gap_marginal, rtol=1e-9
        )
        # Refined values, to the fit's tolerance.
        onp.testing.assert_allclose(other.dra, base.dra, atol=1e-4)
        onp.testing.assert_allclose(other.ddec, base.ddec, atol=1e-4)
        onp.testing.assert_allclose(other.flux, base.flux, atol=1e-4)
        onp.testing.assert_allclose(other.cov, base.cov, rtol=1e-3)
        onp.testing.assert_allclose(
            other.scale[0]["phi_scale"] * factor["phi"],
            base.scale[0]["phi_scale"],
            rtol=1e-6,
        )
    # With every block scaled, the marginal gap is unchanged.
    every = _positions(_scaled(data, 3.0, 3.0), refine=False)
    grid_gap = _positions(data, refine=False).gap_marginal
    onp.testing.assert_allclose(every.gap_marginal, grid_gap, rtol=1e-6)


def test_the_covariance_is_the_analytic_curvature_of_the_marginal_surface():
    # Independent of the code under test: each block's χ² is built from the
    # data's predictions directly (three telescopes, so the closure phases
    # are uncorrelated chords 2 sin(Δ/2)/σ), and the Hessian of
    # -m = Σ_b (ν_b/2) ln χ²_b is Σ_b [H_b/(2ŝ_b²) - (ν_b/2) g_b g_bᵀ/χ_b⁴].
    data = _night(VLTI_UTS[:3], 1, s_vis=2.0, s_phi=4.0)
    found = _positions(data)
    x = np.asarray([found.dra[0], found.ddec[0], found.flux[0]])
    with jax.enable_x64(True):
        d64 = cast_tree(data, "float64")
        reference, errors = d64.flatten_data()
        n_vis = onp.asarray(data.vis).size

        def chi2(v, block):
            r = d64.model(BinaryModelCartesian(*v)) - reference
            if block == "vis":
                return np.sum((r[:n_vis] / errors[:n_vis]) ** 2)
            return np.sum((2 * np.sin(r[n_vis:] / 2) / errors[n_vis:]) ** 2)

        curvature = 0.0
        for block, nu in (("vis", n_vis), ("phi", reference.size - n_vis)):
            c = float(chi2(x, block))
            g = onp.asarray(jax.grad(chi2)(x, block))
            h = onp.asarray(jax.hessian(chi2)(x, block))
            curvature = (
                curvature + h / (2 * c / nu) - nu / 2 * onp.outer(g, g) / c**2
            )
    onp.testing.assert_allclose(
        found.cov[0], onp.linalg.inv(curvature)[:2, :2], rtol=1e-4
    )
    # Not the quoted-error covariance times one ŝ²: the scales differ.
    assert found.scale[0]["phi_scale"] > 1.5 * found.scale[0]["vis_scale"]


@pytest.mark.integration  # the grid whitens every point at 32 scales: 37-84 s on CI
def test_data_with_gains_are_scored_with_the_scale_integrated_numerically():
    data = _night(VLTI_UTS, 1).with_gains(telescope=0.05)
    model = BinaryModelCartesian(*TRUTH)
    assert onp.isfinite(float(marginal_loglike(model, data, s_max=30.0)))
    found = epoch_positions(Epochs({"night": data}), GRID)
    assert onp.all(onp.isfinite(found.dra))


def test_one_kernel_serves_every_dataset_of_one_shape(monkeypatch):
    import virgil.epochs as epochs_module

    kernels = [
        epochs_module._grid_scores,
        epochs_module._grid_marginal,
        epochs_module._negative_marginal_hessian,
        epochs_module._block_chi2,
    ]
    # The refinement's damped-Newton kernel is jitted inside _gauss_newton:
    # count how often its problem's rows are traced.
    traces = []
    rows = epochs_module._RefineProblem.rows
    monkeypatch.setattr(
        epochs_module._RefineProblem,
        "rows",
        lambda self, x: (traces.append(1), rows(self, x))[1],
    )
    first = _night(VLTI_UTS[:3], 1, sigma_cp_deg=5.0)
    _positions(first, s_max=10.0)
    _positions(first)
    sizes = [k._cache_size() for k in kernels]
    n_traces = len(traces)
    assert n_traces > 0
    # Other values (data, quoted errors, dof) of the same shapes.
    other = _night(
        VLTI_UTS[:3], 2, TRUTH[::-1], sigma_v2=0.03, sigma_cp_deg=8.0
    )
    _positions(other, s_max=10.0, dof=0.5)
    _positions(other, dof=0.7)
    assert [k._cache_size() for k in kernels] == sizes
    assert len(traces) == n_traces


def test_the_von_mises_marginal_is_the_gaussian_one_for_small_errors():
    from virgil.epochs import _Surface

    data = _night(VLTI_UTS[:3], 1, sigma_cp_deg=0.05, s_phi=1.0, s_vis=1.0)
    surface = _Surface(data, s_max=10.0)
    gaussian = _Surface(data, s_max=10.0)
    gaussian.blocks = tuple(b[:4] + (False,) for b in surface.blocks)
    assert any(b[4] for b in surface.blocks)
    with jax.enable_x64(True):
        d64 = cast_tree(data, "float64")
        chi2 = surface.chi2(BinaryModelCartesian(*TRUTH), d64)
        exact = float(surface.score(chi2, 1.0, d64))
        limit = float(gaussian.score(chi2, 1.0, d64))
    assert exact == pytest.approx(limit, abs=1e-6)


def _bounded_gaussian_marginal(chi2, nu, dof, s_max):
    """log ∫ exp(dof (-χ²/(2s²) - ν ln s)) d ln s over [1/s_max, s_max], in
    closed form: with y = dof χ²/(2s²) and a = dof ν/2 it is
    ½ (2/(dof χ²))^a Γ(a) [P(a, y(1/s_max)) - P(a, y(s_max))]."""
    from scipy import special

    a = dof * nu / 2.0
    y_lo, y_hi = dof * chi2 / (2.0 * s_max**2), dof * chi2 * s_max**2 / 2.0
    if y_lo > a:  # both in the upper tail: difference the upper functions
        mass = special.gammaincc(a, y_lo) - special.gammaincc(a, y_hi)
    else:
        mass = special.gammainc(a, y_hi) - special.gammainc(a, y_lo)
    return (
        onp.log(0.5)
        + a * onp.log(2.0 / (dof * chi2))
        + special.gammaln(a)
        + onp.log(mass)
    )


@pytest.mark.parametrize(
    "chi2, nu, dof, s_max",
    [
        (1787.0, 60, 1.0, 1.2),  # s ≈ 5.5 against s_max = 1.2: steep edge
        (15.0, 60, 1.0, 1.2),  # s ≈ 0.5 against 1/s_max: steep lower edge
        (60.0, 60, 1.0, 10.0),  # smooth, peak inside
        (66.0, 60, 0.5, 1.2),  # bound within a posterior width, dof < 1
        (1.69e5, 1e5, 1.0, 10.0),  # a peak far narrower than the old grid
    ],
)
def test_bounded_marginal_is_the_incomplete_gamma_integral(
    chi2, nu, dof, s_max
):
    # F18 (virgil-validation): the bounded integral on a fixed ln s grid
    # missed by up to 0.7 where the likelihood falls steeply from a bound.
    from virgil.epochs import _Surface

    surface = _Surface.__new__(_Surface)
    surface.blocks = (("v2", 0, 1, nu, False),)
    surface.nu = onp.array([nu], dtype=float)
    surface.s_max = s_max
    surface.numeric = False
    with jax.enable_x64(True):
        got = float(surface.score(np.asarray([chi2]), dof, None))
    want = _bounded_gaussian_marginal(chi2, nu, dof, s_max)
    assert got == pytest.approx(want, abs=1e-6)


def _bounded_surface(nu, s_max):
    from virgil.epochs import _Surface

    surface = _Surface.__new__(_Surface)
    surface.blocks = (("v2", 0, 1, nu, False),)
    surface.nu = onp.array([nu], dtype=float)
    surface.s_max = s_max
    surface.numeric = False
    return surface


@pytest.mark.parametrize(
    "chi2, nu, dof, s_max",
    [
        (1787.0, 60, 1.0, 1.2),
        (15.0, 60, 1.0, 1.2),
        (60.0, 60, 1.0, 10.0),
        (66.0, 60, 0.5, 1.2),
    ],
)
def test_bounded_marginal_gradient_matches_finite_difference(
    chi2, nu, dof, s_max
):
    # The integration window is detached, so d score / d chi2 is that of the
    # integrand alone and equals the derivative of the closed form.
    surface = _bounded_surface(nu, s_max)
    with jax.enable_x64(True):
        grad = float(
            jax.grad(lambda c: surface.score(c, dof, None))(
                np.asarray([chi2])
            )[0]
        )
    h = 1e-4 * chi2
    fd = (
        _bounded_gaussian_marginal(chi2 + h, nu, dof, s_max)
        - _bounded_gaussian_marginal(chi2 - h, nu, dof, s_max)
    ) / (2.0 * h)
    assert grad == pytest.approx(fd, rel=1e-5)


def test_bounded_marginal_steep_edge_in_float32():
    chi2, nu, dof, s_max = 1787.0, 60, 1.0, 1.2
    surface = _bounded_surface(nu, s_max)
    got = float(surface.score(np.asarray([chi2], np.float32), dof, None))
    want = _bounded_gaussian_marginal(chi2, nu, dof, s_max)
    print(f"float32 steep-edge error: {got - want:.3e} on {want:.3f}")
    assert got == pytest.approx(want, rel=1e-3)


@pytest.mark.parametrize("s_max", [1.2, 10.0])
def test_bounded_von_mises_marginal_matches_quad(s_max):
    from scipy import integrate, special

    from virgil.epochs import _Surface

    # Weak closure phases (σ = 40°) scattered 3 times more: sσ is not small.
    data = _night(VLTI_UTS[:3], 3, sigma_cp_deg=40.0, s_vis=5.0)
    surface = _Surface(data, s_max=s_max)
    with jax.enable_x64(True):
        d64 = cast_tree(data, "float64")
        chi2 = surface.chi2(BinaryModelCartesian(*TRUTH), d64)
        got = float(surface.score(chi2, 1.0, d64))
    sigma = onp.asarray(data.d_phi, float).ravel()
    want = 0.0
    for k, (_, _, _, nu, von_mises) in enumerate(surface.blocks):
        c = float(chi2[k])

        def log_f(t, c=c, nu=nu, von_mises=von_mises):
            out = -0.5 * c * onp.exp(-2.0 * t)
            if not von_mises:
                return out - nu * t
            kappa = 1.0 / (onp.exp(2.0 * t) * sigma**2)
            norm = onp.log(onp.sqrt(2.0 * onp.pi) * special.i0e(kappa))
            return out - onp.sum(norm) + onp.sum(onp.log(sigma))

        grid = onp.linspace(-onp.log(s_max), onp.log(s_max), 4001)
        peak = max(log_f(t) for t in grid)
        value, _ = integrate.quad(
            lambda t: onp.exp(log_f(t) - peak),
            -onp.log(s_max),
            onp.log(s_max),
            points=[grid[onp.argmax([log_f(t) for t in grid])]],
            epsabs=0.0,
            epsrel=1e-12,
            limit=500,
        )
        want += peak + onp.log(value)
    assert any(b[4] for b in surface.blocks)
    assert got == pytest.approx(want, abs=1e-6)


# ---------------------------------------------------------------------------
# 2. The fix, pinned; 3. raw χ²/N
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("array", ARRAYS)
def test_an_ambiguous_night_with_underestimated_errors_is_not_decisive(array):
    data = _night(ARRAYS[array], **AMBIGUOUS[array])
    found = _positions(data, refine=False)
    assert 0.6 < found.gap_marginal[0] < 1.0
    assert not found.decisive(5.0)[0]
    # So start_from_positions would not seed from it.
    with pytest.raises(ValueError, match="No dataset is decisive"):
        found.positions(t_ref=60000.0, min_gap=5.0)


@pytest.mark.parametrize("array", ARRAYS)
def test_raw_chi2_per_dof_is_the_square_of_the_noise_scale(array):
    s = 3.0
    data = _night(ARRAYS[array], 11, s_vis=s, s_phi=s, hours=(-2, -1, 0, 1, 2))
    with pytest.warns(UserWarning, match="exceeds 4"):
        found = epoch_positions(Epochs({"night": data}), GRID)
    raw = found.chi2_raw[0]
    nu = data.n_independent
    # E[χ²] = (ν - 3) s² at the fitted point, with scatter s² √(2ν).
    expected = (nu - 3) / nu * s**2
    assert abs(raw["all"] - expected) < 4.0 * s**2 * onp.sqrt(2.0 / nu)
    assert set(raw) == {"vis", "phi", "all"}
    assert found.scale[0]["vis_scale"] == pytest.approx(
        onp.sqrt(raw["vis"]), rel=1e-12
    )
    # Correct errors give no warning.
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        epoch_positions(
            Epochs({"night": _scaled(data, s, s)}), GRID, refine=False
        )


# ---------------------------------------------------------------------------
# 4. Rankings under the rescaling of one dataset
# ---------------------------------------------------------------------------


def test_rescaling_one_dataset_leaves_the_marginal_ranking_unchanged():
    pytest.importorskip("jaxoplanet")
    from virgil.models import OrbitalBinary
    from virgil.orbits import KeplerOrbit

    truth = dict(
        period=700.0, dt_peri=-120.0, ecc=0.3, inc=50.0, omega=60.0,
        Omega=120.0, a_mas=8.0, t_ref=60000.0,
    )  # fmt: skip
    times = (60000.0, 60150.0)
    scene = OrbitalBinary(KeplerOrbit(**truth), 0.3)
    nights = [
        _night(
            VLTI_UTS,
            20 + k,
            s_vis=1.0,
            s_phi=1.0,
            mjd=t,
            hours=(0.0,),
            scene=scene,
        )  # fmt: skip
        for k, t in enumerate(times)
    ]
    rng = onp.random.default_rng(3)
    orbits = [
        KeplerOrbit(
            **{
                **truth,
                "Omega": 120.0 + rng.normal(0, 4.0),
                "inc": 50.0 + rng.normal(0, 4.0),
                "period": 700.0 + rng.normal(0, 15.0),
            }
        )
        for _ in range(24)
    ]

    def model(orbit):
        return OrbitalBinary(orbit, 0.3)

    def ranked(first, scales):
        epochs = Epochs({"a": first, "b": nights[1]})
        return rank_orbits(model, epochs, orbits, scales=scales)

    rescaled = _scaled(nights[0], 1 / 3, 1 / 3)
    marginal = ranked(nights[0], "marginal")
    again = ranked(rescaled, "marginal")
    onp.testing.assert_array_equal(again.order, marginal.order)
    onp.testing.assert_allclose(
        onp.diff(again.loglike), onp.diff(marginal.loglike), atol=1e-8
    )
    quoted = ranked(nights[0], "quoted")
    assert not onp.array_equal(ranked(rescaled, "quoted").order, quoted.order)
    # The default is the marginal ranking: on the rescaled night the quoted
    # ranking moves (above) and the default does not.
    both = Epochs({"a": rescaled, "b": nights[1]})
    default = rank_orbits(model, both, orbits)
    onp.testing.assert_array_equal(default.order, marginal.order)
    assert not onp.array_equal(ranked(rescaled, "quoted").order, default.order)


# ---------------------------------------------------------------------------
# 5. Weak closure phases
# ---------------------------------------------------------------------------


def test_weak_closure_phases_use_the_bounded_numerical_marginal():
    # sσ ≈ 0.7 rad: closure phases quoted at 0.23 rad, scattered 3× more.
    sigma = onp.rad2deg(0.7 / 3.0)
    data = _night(VLTI_UTS[:3], 5, sigma_cp_deg=sigma, hours=(-1.0, 1.0))
    axis = onp.arange(-12.0, 12.01, 1.0)
    xx, yy, ff = onp.meshgrid(axis, axis, [0.3, 0.6], indexing="ij")
    points = np.asarray(onp.stack([xx.ravel(), yy.ravel(), ff.ravel()], -1))
    log_s = np.linspace(-onp.log(10.0), onp.log(10.0), 161)
    with jax.enable_x64(True):
        d64 = cast_tree(data, "float64")

        def bounded(x):
            return marginal_loglike(BinaryModelCartesian(*x), d64, s_max=10.0)

        def profile(x):
            # The exact likelihood (von Mises closure phases) profiled over
            # each block's scale; the blocks separate, so profile each on
            # its own and remove the doubly counted base.
            m = BinaryModelCartesian(*x)

            def at(v, p):
                return model_loglike(m, d64, vis_scale=v, phi_scale=p)

            base = at(1.0, 1.0)
            vis = jax.vmap(lambda u: at(np.exp(u), 1.0))(log_s).max()
            phi = jax.vmap(lambda u: at(1.0, np.exp(u)))(log_s).max()
            return vis + phi - base

        score = onp.asarray(jax.lax.map(bounded, points, batch_size=256))
        exact = onp.asarray(jax.lax.map(profile, points, batch_size=256))
    assert onp.all(onp.isfinite(score))
    assert onp.argmax(score) == onp.argmax(exact)
    # And the positions of a bounded marginal are finite and on the grid.
    found = _positions(data, s_max=10.0)
    assert onp.isfinite(found.gap_marginal[0]) and onp.all(
        onp.isfinite(found.cov)
    )


# ---------------------------------------------------------------------------
# 6. Per-night ranking against an independent fit
# ---------------------------------------------------------------------------


@jax.jit
def _quoted_loglike(points, data):
    return jax.vmap(
        lambda x: model_loglike(BinaryModelCartesian(x[0], x[1], x[2]), data)
    )(points)


def _reference(data, starts=(), half=16.0, step=0.25, n_peaks=10):
    """The peaks of an independent per-night fit, best first: local maxima
    of its own finer grid on the quoted errors (fluxes 0.05-1), each
    refined by ``fit`` with a free ``vis_scale`` and ``phi_scale``
    (Jeffreys priors, so the fit maximizes the exact likelihood profiled
    over the scales), ranked by loss. ``(loss, dra, ddec, flux)``."""
    axis = onp.arange(-half, half + 1e-9, step)
    fluxes = onp.geomspace(0.05, 1.0, 8)
    xx, yy, ff = onp.meshgrid(axis, axis, fluxes, indexing="ij")
    points = onp.stack([xx.ravel(), yy.ravel(), ff.ravel()], -1)
    with jax.enable_x64(True):
        loglike = onp.asarray(
            _quoted_loglike(np.asarray(points), cast_tree(data, "float64"))
        ).reshape(xx.shape)
    by_position = loglike.max(2)
    peaks = onp.argwhere(
        by_position == maximum_filter(by_position, size=5, mode="nearest")
    )
    peaks = sorted(peaks, key=lambda ij: -by_position[tuple(ij)])[:n_peaks]
    starts = [
        (axis[i], axis[j], fluxes[onp.argmax(loglike[i, j])]) for i, j in peaks
    ] + list(starts)
    priors = {
        "dra": dist.Uniform(-half - 1, half + 1),
        "ddec": dist.Uniform(-half - 1, half + 1),
        "flux": dist.LogUniform(1e-3, 1.0),
    }
    noise = {
        "vis_scale": dist.LogUniform(0.05, 50.0),
        "phi_scale": dist.LogUniform(0.05, 50.0),
    }
    found = []
    for x, y, f in starts:
        result = fit(
            BinaryModelCartesian(x, y, min(f, 0.95)), priors, data, noise=noise
        )
        v = result.values
        found.append(
            (float(result.info["loss"]), float(v["dra"]), float(v["ddec"]),
             float(v["flux"]))
        )  # fmt: skip
    return sorted(f for f in found if onp.isfinite(f[0]))


def _motion_scene():
    from virgil.models import OrbitalBinary
    from virgil.orbits import KeplerOrbit

    # A face-on circular orbit of 4.5 mas and 3.4 days: 0.7 mas, about
    # 0.2 λ/B, over the two hours of the night.
    orbit = KeplerOrbit(
        period=3.4, dt_peri=0.0, ecc=0.0, inc=0.0, omega=0.0, Omega=0.0,
        a_mas=4.5, t_ref=60000.0,
    )  # fmt: skip
    return OrbitalBinary(orbit, 0.4)


CROSS_CHECK = {
    "3T, two near-equal peaks, errors 3x too small": ("3T", AMBIGUOUS["3T"]),
    "4T, two near-equal peaks, errors 3x too small": ("4T", AMBIGUOUS["4T"]),
    "4T, closure phases alone 3x too small": (
        "4T",
        dict(seed=3, s_vis=1.0, s_phi=3.0),
    ),
    "4T, flux near the bound": ("4T", dict(seed=5, truth=(4.0, -2.0, 0.95))),
    "4T, peak near the grid edge": (
        "4T",
        dict(seed=6, truth=(14.2, -6.0, 0.4)),
    ),
    "4T, motion of 0.2 lambda/B within the night": (
        "4T",
        dict(seed=7, scene="motion"),
    ),
}


@pytest.mark.parametrize("case", CROSS_CHECK)
def test_the_per_night_ranking_agrees_with_an_independent_fit(case):
    array, options = CROSS_CHECK[case]
    options = dict(options)
    if options.get("scene") == "motion":
        pytest.importorskip("jaxoplanet")
        options["scene"] = _motion_scene()
    data = _night(ARRAYS[array], **options)
    epochs = Epochs({"night": data})
    resolution = epochs.resolution_mas
    found = _positions(data)
    best = onp.array([found.dra[0], found.ddec[0]])
    reference = _reference(
        data, starts=[(*best, found.flux[0]), (*-best, found.flux[0])]
    )
    loss, *top = reference[0]
    top = onp.array(top[:2])
    if reference[0][3] > 0.99:
        # At flux 1 the companion at r and at -r is one scene: the peak's
        # sign is undetermined, and the marginal gap says so. (The refined
        # peaks, at fluxes just below 1, differ by a few hundredths.)
        assert min(onp.hypot(*(best - top)), onp.hypot(*(best + top))) < 0.05
        assert found.gap_marginal[0] < 0.1
        return
    # The same best peak, to the fits' tolerance ...
    assert onp.hypot(*(best - top)) < 0.05, (best, reference[:3])
    # ... and a gap like the independent fit's: the loss of its best rival
    # more than λ/B away, less that of its best.
    rival = next(
        r
        for r in reference
        if onp.hypot(r[1] - top[0], r[2] - top[1]) > resolution
    )
    gap = rival[0] - loss
    assert abs(found.gap_marginal[0] - gap) < max(0.6, 0.3 * gap), (
        found.gap_marginal[0],
        gap,
    )
    if options.get("scene") is not None:
        # A static fit of a night with 0.2 λ/B of motion agrees; the motion
        # is visible in the night's spread of times.
        assert epochs.spread_days[0] > 0.0


# ---------------------------------------------------------------------------
# 7. The peak catalogue: refine several grid peaks before committing
# ---------------------------------------------------------------------------

COARSE = {
    "dra": onp.arange(-15.0, 15.01, 1.5),
    "ddec": onp.arange(-15.0, 15.01, 1.5),
    "flux": [0.1, 1.0],
}
FLIP_TRUTH = (4.3, -2.2, 0.4)
# At flux 1.0 the closure phases vanish, so mirror-image grid points score
# alike, and on COARSE the cells nearest r and -r tie to rounding error
# (which one wins depended on the platform). This grid has a point on
# -(4.7, -2.3), the flux-1.0 best near r, and none there, so the grid best
# is the mirror by a margin of about 2.
DECOY = dict(
    COARSE,
    dra=onp.arange(-15.2, 15.01, 1.5),
    ddec=onp.arange(-14.2, 15.01, 1.5),
)


def test_the_refined_best_peak_wins_when_the_grid_best_is_a_decoy():
    # On a coarse grid whose fluxes miss the companion's (0.4), the best
    # grid point is near the mirror image -r, and refining it alone
    # commits there with a clear-looking gap (the Gl 229 failure).
    # Refining the top peaks finds the companion at r.
    epochs = Epochs({"night": _night(VLTI_UTS, 5, FLIP_TRUTH)})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        alone = epoch_positions(epochs, DECOY, n_peaks=1)
        found = epoch_positions(epochs, DECOY)
    truth = onp.array(FLIP_TRUTH[:2])
    assert onp.hypot(alone.dra[0] + truth[0], alone.ddec[0] + truth[1]) < 1.0
    assert alone.gap_marginal[0] > 2.0
    assert onp.hypot(found.dra[0] - truth[0], found.ddec[0] - truth[1]) < 0.5
    assert abs(found.flux[0] - FLIP_TRUTH[2]) < 0.1
    peaks = found.peaks[0]
    assert peaks.marginal[0] > alone.peaks[0].marginal[0] + 1.0
    # The gap is the refined best's score less its best refined rival's
    # (here the decoy, which no grid point beats).
    decoy = onp.hypot(peaks.dra + truth[0], peaks.ddec + truth[1]) < 1.0
    assert decoy.any()
    onp.testing.assert_allclose(
        found.gap_marginal[0],
        peaks.marginal[0] - peaks.marginal[decoy].max(),
        rtol=1e-9,
    )
    assert not found.decisive(5.0)[0]


def test_the_catalogue_holds_scored_peaks_with_weights():
    data = _night(VLTI_UTS, 5, FLIP_TRUTH)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        found = epoch_positions(Epochs({"night": data}), COARSE, n_peaks=4)
        grid = epoch_positions(
            Epochs({"night": data}), COARSE, refine=False, n_peaks=4
        )
    peaks = found.peaks[0]
    n = len(peaks)
    assert 2 <= n <= 4
    # Best first, and the best is the fitted position.
    assert onp.all(onp.diff(peaks.marginal) <= 0.0)
    assert (peaks.dra[0], peaks.ddec[0], peaks.flux[0]) == (
        found.dra[0],
        found.ddec[0],
        found.flux[0],
    )
    # Distinct refined peaks (more than λ/B apart), each scored on the
    # data directly.
    xy = onp.stack([peaks.dra, peaks.ddec], -1)
    apart = onp.hypot(*(xy[:, None] - xy[None]).transpose(2, 0, 1))
    resolution = Epochs({"night": data}).resolution_mas
    assert onp.all(apart[onp.triu_indices(n, 1)] > resolution)
    log_mass = []
    with jax.enable_x64(True):
        d64 = cast_tree(data, "float64")

        def negative(x):
            return -marginal_loglike(BinaryModelCartesian(*x), d64)

        for k in range(n):
            x = np.array([peaks.dra[k], peaks.ddec[k], peaks.flux[k]])
            model = BinaryModelCartesian(*x)
            assert float(marginal_loglike(model, d64)) == pytest.approx(
                peaks.marginal[k], abs=1e-6
            )
            assert float(model_loglike(model, d64)) == pytest.approx(
                peaks.loglike[k], abs=1e-6
            )
            hess = onp.asarray(jax.hessian(negative)(x))
            positive = bool(onp.all(onp.linalg.eigvalsh(hess) > 0))
            assert peaks.laplace[k] == positive
            log_mass.append(
                peaks.marginal[k]
                - (0.5 * onp.linalg.slogdet(hess)[1] if positive else 0.0)
            )
    # The weights are the Laplace masses, normalized.
    weight = onp.exp(onp.array(log_mass) - max(log_mass))
    onp.testing.assert_allclose(peaks.weight, weight / weight.sum(), rtol=1e-6)
    assert peaks.weight.sum() == pytest.approx(1.0)
    assert peaks.laplace[0]
    assert not found.edge[0]
    # Without refinement the peaks are grid points, weighted by height,
    # and the position the best of them, as before.
    assert grid.peaks[0].dra[0] == grid.dra[0]
    assert not grid.peaks[0].laplace.any()
    height = onp.exp(grid.peaks[0].marginal - grid.peaks[0].marginal.max())
    onp.testing.assert_allclose(grid.peaks[0].weight, height / height.sum())
    assert grid.dra[0] in COARSE["dra"] and grid.ddec[0] in COARSE["ddec"]


def test_peak_selection_and_reranking_on_a_synthetic_surface():
    from virgil.epochs import _grid_peaks, _rank_peaks, _refined_gap

    axis = onp.arange(-10.0, 10.01, 1.0)
    xx, yy, _ = onp.meshgrid(axis, axis, [0.5], indexing="ij")

    def bump(x, y, height, width=1.5):
        return height - ((xx - x) ** 2 + (yy - y) ** 2) / (2 * width**2)

    # A decoy at (3, 1) higher on the grid than the companion at (-2, 5),
    # and a low peak on the edge.
    score = onp.maximum.reduce(
        [bump(3, 1, 10.0), bump(-2, 5, 9.0), bump(10, -10, 2.0)]
    )
    cells = _grid_peaks(score, xx, yy, rival=2.0, n_peaks=5)
    found = [(axis[i], axis[j]) for i, j, _ in cells]
    assert found == [(3.0, 1.0), (-2.0, 5.0), (10.0, -10.0)]
    assert _grid_peaks(score, xx, yy, rival=2.0, n_peaks=1) == [cells[0]]
    # A stub refinement that finds the companion's narrow peak 8.9 above
    # its grid point, the decoy's barely above its own, and the edge
    # peak's below its grid point (so that grid point is kept).
    lifted = {(3.0, 1.0): 10.2, (-2.0, 5.0): 17.9, (10.0, -10.0): 1.0}
    points = [[axis[i], axis[j], 0.5] for i, j, _ in cells]

    def refine(x0):
        return x0 + onp.array([0.3, 0.0, 0.0]), lifted[tuple(x0[:2])]

    def stub_score(x):
        values = []
        for p in x:
            key = (round(p[0] - 0.3, 6), p[1])
            values.append(lifted[key] if key in lifted else 2.0)
        values = onp.array(values)
        return values - 1.0, values

    best, loglike, marginal, order = _rank_peaks(
        points, [score[c] for c in cells], refine, stub_score, 2.0
    )
    onp.testing.assert_allclose(best[0], [-1.7, 5.0, 0.5])
    onp.testing.assert_allclose(best[2], [10.0, -10.0, 0.5])
    assert list(order) == [1, 0, 2]
    onp.testing.assert_allclose(marginal, [17.9, 10.2, 2.0])
    onp.testing.assert_allclose(loglike, marginal - 1.0)
    gap = _refined_gap(best, marginal, score, xx, yy, rival=2.0)
    assert gap == pytest.approx(17.9 - 10.2)
    # The grid is a floor for the rival: here a grid point beats every
    # refined rival.
    floor = score.copy()
    floor[0, 0, 0] = 15.0
    assert _refined_gap(
        best, marginal, floor, xx, yy, rival=2.0
    ) == pytest.approx(2.9)


def test_grid_peaks_that_refine_to_one_maximum_are_counted_once():
    from virgil.epochs import _rank_peaks

    # Three grid peaks, the first two in one basin: the stub refinement
    # takes both to (0, 0).
    points = [[-2.0, 0.0, 0.5], [2.0, 0.0, 0.5], [8.0, 0.0, 0.5]]
    targets = {-2.0: [0.0, 0.0, 0.5], 2.0: [0.0, 0.0, 0.5]}

    def refine(x0):
        if x0[0] in targets:
            return onp.array(targets[x0[0]]), 5.0
        return x0, 1.0

    def stub_score(x):
        m = onp.array([5.0 if p[0] == 0.0 else 1.0 for p in x])
        return m, m

    best, _, marginal, order = _rank_peaks(
        points, [1.0, 1.0, 1.0], refine, stub_score, 2.0
    )
    onp.testing.assert_allclose(best[:, 0], [0.0, 8.0])
    onp.testing.assert_allclose(marginal, [5.0, 1.0])
    assert list(order) == [0, 2]


def test_peaks_of_equal_height_are_weighted_by_their_volumes():
    from virgil.epochs import _peak_weights

    # Two Gaussian peaks of equal height with widths σ and 2σ in each of
    # (dra, ddec, flux): their masses are in the ratio of their volumes,
    # 1 : 2³.
    narrow = onp.diag([1.0, 1.0, 1.0]) / 0.3**2
    broad = onp.diag([1.0, 1.0, 1.0]) / 0.6**2
    weight, laplace = _peak_weights([4.0, 4.0], [narrow, broad])
    onp.testing.assert_allclose(weight, [1.0 / 9.0, 8.0 / 9.0])
    assert laplace.all()
    # A Hessian that is not positive definite, or none, falls back to
    # the height.
    flat = onp.diag([1.0, 1.0, 0.0])
    weight, laplace = _peak_weights([4.0, 4.0, 3.0], [narrow, flat, None])
    assert list(laplace) == [True, False, False]
    expected = onp.array([4.0 + 3.0 * onp.log(0.3), 4.0, 3.0])
    expected = onp.exp(expected - expected.max())
    onp.testing.assert_allclose(weight, expected / expected.sum())


@pytest.mark.parametrize("n_peaks", [0, -1, 2.5, True, "3"])
def test_n_peaks_must_be_a_positive_integer(n_peaks):
    data = Epochs({"night": _night(VLTI_UTS[:3], 1)})
    with pytest.raises(ValueError, match="n_peaks"):
        epoch_positions(data, GRID, n_peaks=n_peaks)


# ---------------------------------------------------------------------------
# 8. The IRLS weights and the kernel refinement
# ---------------------------------------------------------------------------


def test_the_irls_weight_is_dof_nu_over_chi2_without_s_max():
    from virgil.epochs import _Surface

    data = _night(VLTI_UTS[:3], 1)
    surface = _Surface(data)
    chi2 = np.asarray([37.0, 52.0][: len(surface.nu)])
    w = surface.weights(chi2, 0.7, data)
    onp.testing.assert_allclose(w, 0.7 * surface.nu / chi2, rtol=1e-5)
    # It is the profile scale: w_b = dof/ŝ_b².
    onp.testing.assert_allclose(w, 0.7 / surface.scales(chi2) ** 2, rtol=1e-5)


@pytest.mark.parametrize("dof", [1.0, 0.5])
def test_the_irls_weight_is_twice_the_slope_of_minus_the_bounded_score(dof):
    from virgil.epochs import _Surface

    with jax.enable_x64(True):
        data = cast_tree(_night(VLTI_UTS[:3], 1, sigma_cp_deg=20.0), "float64")
        surface = _Surface(data, s_max=3.0)
        chi2 = np.asarray([70.0, 30.0][: len(surface.nu)])
        w = onp.asarray(surface.weights(chi2, dof, data))
        h = 1e-4
        for k in range(len(chi2)):
            step = np.zeros_like(chi2).at[k].set(h)
            slope = (
                float(surface.score(chi2 + step, dof, data))
                - float(surface.score(chi2 - step, dof, data))
            ) / (2 * h)
            assert w[k] == pytest.approx(-2 * slope, rel=1e-6)
            assert w[k] > 0


@pytest.mark.parametrize(
    "case",
    [
        ("3T-plain", "3T", dict(seed=1)),
        ("4T-ambiguous", "4T", AMBIGUOUS["4T"]),
    ],
)
def test_refined_peaks_match_the_lbfgs_refinement(case):
    # The best two peaks of epoch_positions from main's L-BFGS-B refinement
    # (commit 5f600a3): dra, ddec, flux and the score m.
    old = {
        "3T-plain": dict(
            dra=[-5.318477, 3.782279],
            ddec=[2.651273, -1.902586],
            flux=[0.221803, 1.0],
            marginal=[-44.468897, -45.563913],
        ),
        "4T-ambiguous": dict(
            dra=[4.146854, -4.234045],
            ddec=[-2.223253, 2.389963],
            flux=[0.779335, 1.0],
            marginal=[-151.408063, -152.375217],
        ),
    }
    name, array, options = case
    peaks = _positions(_night(ARRAYS[array], **options)).peaks[0]
    for key in ("dra", "ddec"):
        onp.testing.assert_allclose(
            getattr(peaks, key)[:2], old[name][key], atol=1e-4
        )
    onp.testing.assert_allclose(peaks.flux[:2], old[name]["flux"], atol=1e-4)
    # m is flat at the peak, so it agrees far better than the position.
    onp.testing.assert_allclose(
        peaks.marginal[:2], old[name]["marginal"], atol=1e-5
    )


def _one_step(monkeypatch):
    """Let every refinement run one damped-Newton step (stop ``LIMIT``)."""
    from virgil import _gauss_newton

    real = _gauss_newton.solve

    def one_step(problem, start, **kw):
        return real(problem, start, **{**kw, "max_steps": 1})

    monkeypatch.setattr(_gauss_newton, "solve", one_step)


def test_a_refinement_that_does_not_converge_keeps_its_best_point(monkeypatch):
    """The kernel only accepts steps that lower the loss, so a run that stops
    early (here after one step) still beats the grid point and is kept,
    with a warning that it did not converge."""
    night = _night(ARRAYS["3T"], seed=1)
    grid = _positions(night, refine=False).peaks[0]
    _one_step(monkeypatch)
    with pytest.warns(UserWarning, match="did not converge"):
        found = epoch_positions(Epochs({"night": night}), GRID)
    peaks = found.peaks[0]
    # The best peak moved off its grid cell.
    assert peaks.dra[0] != grid.dra[0] or peaks.ddec[0] != grid.ddec[0]
    assert peaks.marginal[0] >= grid.marginal[0]
    # The converged refinement is better still.
    monkeypatch.undo()
    assert _positions(night).peaks[0].marginal[0] > peaks.marginal[0]


def test_a_non_finite_hessian_falls_back_to_the_step_covariance(monkeypatch):
    """A kept point can sit where the Hessian is not finite (a flux at its
    bound): the covariance is then the step size, not a crash in pinv."""
    import virgil.epochs as epochs_module

    night = _night(ARRAYS["3T"], seed=1)
    monkeypatch.setattr(
        epochs_module,
        "_negative_marginal_hessian",
        lambda *a, **k: np.full((3, 3), np.nan),
    )
    found = epoch_positions(Epochs({"night": night}), GRID)
    assert onp.all(onp.isfinite(found.cov))
    assert not found.peaks[0].laplace[0]


def test_a_converged_refinement_raises_no_warning():
    night = _night(ARRAYS["3T"], seed=1)
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*did not converge.*")
        warnings.simplefilter("ignore", RuntimeWarning)
        epoch_positions(Epochs({"night": night}), GRID)


@pytest.mark.parametrize(
    "stop_name, kept",
    [
        ("CONVERGED", True),
        ("STALLED", True),
        ("LIMIT", True),
        ("NON_FINITE", False),
    ],
)
def test_refine_marginal_keeps_the_point_unless_the_start_is_not_finite(
    monkeypatch, stop_name, kept
):
    """Only a start that is not finite returns ``(x0, inf)``; a stall or the
    step limit keeps the best point reached; the kernel's stop code says why."""
    from types import SimpleNamespace

    from virgil import _gauss_newton, epochs

    x0 = onp.array([1.0, 2.0, 0.3])
    z = np.asarray([1.5, 2.5, 0.2])
    stop = getattr(_gauss_newton, stop_name)
    monkeypatch.setattr(
        epochs._gauss_newton,
        "solve",
        lambda *a, **k: SimpleNamespace(
            z=z, value=np.asarray(-7.0), stop=stop
        ),
    )
    bounds = [(-9.0, 9.0), (-9.0, 9.0), (1e-4, 1.0)]
    x, value, code = epochs._refine_marginal(x0, 1.0, None, None, bounds)
    assert code == stop
    if kept:
        onp.testing.assert_array_equal(x, onp.asarray(z))
        assert value == -7.0
    else:
        onp.testing.assert_array_equal(x, x0)
        assert value == float("inf")


def test_unconverged_cause_names_each_stop_code():
    from virgil import _gauss_newton as gn
    from virgil.epochs import _unconverged_cause

    assert _unconverged_cause([gn.STALLED]) == "the damping limit"
    assert _unconverged_cause([gn.LIMIT, gn.LIMIT]) == "the step limit"
    both = _unconverged_cause([gn.LIMIT, gn.NON_FINITE, gn.STALLED])
    assert "the damping limit" in both
    assert "the step limit" in both
    assert "not finite" in both
