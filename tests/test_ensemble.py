import dataclasses
import platform

import equinox as eqx
import warnings

import jax
import numpy as onp
import pytest

from virgil.coverage import ami_grid_record
from virgil.ensemble import (
    Draw,
    GPFit,
    EnsembleSpec,
    EvidenceGrid,
    Group,
    combine,
    _grow_grid,
    _on_common_grid,
    _elongation,
    _oriented,
    draw_groups,
    ensemble,
    evidence_grid,
    gp_members,
    hyper_samples,
    hyper_weights,
    reference_starts,
    _refine_grid,
    _warn_subpixel,
    _mixture,
    run_group,
)
from virgil.fitting import FitResult
from virgil.imaging import (
    LCurve,
    _chi2,
    field_of_view,
    image_field,
    nyquist_pixel_scale,
)
from virgil.metrics import score
from virgil.models import Image, PointSource, System
from virgil.oidata import OIData
from virgil.scenes import gaussian_blob

from ._compiles import count_compiles

NPIX, SCALE = 12, 24.0
DATA = OIData(ami_grid_record(pitch_m=0.5))


def _scene(sigma=40.0, dra=48.0, flux=0.3):
    blob = gaussian_blob(NPIX, SCALE, sigma, dra=dra)
    image = Image.from_brightness(blob, SCALE, flux=flux)
    return System(star=PointSource(), env=image)


TRUTH = _scene()
# Two noise draws of the same scene stand for two datasets.
DATASETS = [DATA.with_model(TRUTH, key=jax.random.PRNGKey(k)) for k in (1, 2)]


def _group(index, models):
    """A Group of ready-made "fits", weights largest first."""
    weights = onp.array([1e3, 1e2, 1e1][: len(models)])
    results = []
    for model in models:
        chi2 = _chi2(model, DATASETS)
        ndata = [d.n_independent for d in DATASETS]
        results.append(FitResult(model, {}, {"chi2": chi2, "ndata": ndata}))
    # A stand-in L-curve (chi2 falls as w falls, then flattens; the corner is
    # the middle point): the fits' own chi2 is not monotone, so the curve would
    # have no clockwise turn. The selection tests read chi2 from the results.
    chi2 = onp.array([1000.0, 100.0, 50.0][: len(models)])
    curve = LCurve(
        weights,
        chi2,
        onp.array(
            [
                [c / n for c, n in zip(r.info["chi2"], r.info["ndata"])]
                for r in results
            ]
        ),
        onp.array([1.0, 2.0, 4.0][: len(models)]),
        results,
    )
    draw = Draw(index, "tsv", NPIX, SCALE, "flat", tuple(weights))
    return Group(draw, curve)


def test_selection_drops_a_member_that_fits_badly():
    # The window keeps the two weakest weights of each group (the corner
    # of a three-point L-curve is its middle point).
    good = _group(0, [_scene(38.0), _scene(42.0), _scene(40.0)])
    bad = _group(1, [_scene(40.0), _scene(dra=-48.0), _scene(40.0)])
    result = combine(DATASETS, [good, bad])
    reasons = [(m.draw.index, m.weight, m.reason) for m in result.members]
    assert (1, 1e2, "chi2") in reasons
    assert all(m.reason == "window" for m in result.members if m.weight == 1e3)
    assert all(m.kept for m in result.members if m.reason is None)
    assert 1 <= len(result.kept) <= 3


def _sweep(models, weights, penalty, diverged=()):
    """A Group of ready-made fits; the ``diverged`` ones have a NaN chi2."""
    results = []
    for k, model in enumerate(models):
        chi2 = _chi2(model, DATASETS)
        if k in diverged:
            chi2 = [float("nan")] * len(DATASETS)
        ndata = [d.n_independent for d in DATASETS]
        results.append(FitResult(model, {}, {"chi2": chi2, "ndata": ndata}))
    # As in l_curve: the total chi2 of a diverged fit is NaN too.
    total = onp.array([sum(r.info["chi2"]) for r in results])
    red = onp.array(
        [
            [c / n for c, n in zip(r.info["chi2"], r.info["ndata"])]
            for r in results
        ]
    )
    weights = onp.asarray(weights, dtype=float)
    curve = LCurve(weights, total, red, onp.asarray(penalty), results)
    return Group(Draw(0, "tsv", NPIX, SCALE, "flat", tuple(weights)), curve)


def test_a_diverged_member_is_dropped_and_does_not_move_the_corner():
    sigmas = [37.0, 38.0, 40.0, 44.0, 52.0, 64.0]
    models = [_scene(s) for s in sigmas]
    weights = [1e5, 1e4, 1e3, 1e2, 1e1, 1e0]
    penalty = [1.0, 1.1, 1.4, 2.5, 6.0, 20.0]
    spec = EnsembleSpec(window_dex=2, chi2_ratio=1e9, mean_rtol=1e9)

    # The fit at weight 1e1, inside the window, diverged: the same sweep
    # without it is the reference for where the corner and the window
    # should be.
    diverged = _sweep(models, weights, penalty, diverged=(4,))
    keep = [0, 1, 2, 3, 5]
    reference = _sweep(
        [models[i] for i in keep],
        [weights[i] for i in keep],
        [penalty[i] for i in keep],
    )
    corner = reference.curve.corner()
    assert diverged.curve.corner() == corner

    result = combine(DATASETS, [diverged], spec=spec)
    expected = combine(DATASETS, [reference], spec=spec)
    assert corner == 1e3
    assert result.members[4].reason == "diverged"
    assert not result.members[4].kept
    windowed = {m.weight for m in result.members if m.reason == "window"}
    assert windowed == {
        m.weight for m in expected.members if m.reason == "window"
    }
    assert result.kept
    assert all(onp.isfinite(m.chi2_red).all() for m in result.kept)


def test_window_keeps_the_weights_just_below_the_corner():
    sigmas = [37.0, 38.0, 40.0, 44.0, 52.0, 64.0]
    weights = [1e5, 1e4, 1e3, 1e2, 1e1, 1e0]
    penalty = [1.0, 1.05, 1.2, 2.5, 6.0, 20.0]
    group = _sweep([_scene(s) for s in sigmas], weights, penalty)
    corner = group.curve.corner()
    assert 1e0 < corner < 1e5
    spec = EnsembleSpec(window_dex=1, chi2_ratio=1e9, mean_rtol=1e9)
    result = combine(DATASETS, [group], spec=spec)
    inside = {m.weight for m in result.members if m.reason != "window"}
    # MYTHRA: from a decade below the corner up to it, never above it.
    assert inside == {corner, corner / 10}


@pytest.mark.parametrize("mean_rtol", [None, 0.0])
def test_iterative_mean_stays_within_mean_rtol_of_the_best(mean_rtol):
    groups = [
        _group(0, [_scene(36.0), _scene(44.0), _scene(40.0)]),
        _group(1, [_scene(40.0, flux=0.25), _scene(dra=40.0), TRUTH]),
    ]
    spec = EnsembleSpec(chi2_ratio=1e3, mean_rtol=mean_rtol, min_kept=1)
    result = combine(DATASETS, groups, spec=spec)
    trace = onp.array(result.trace)
    if mean_rtol is None:
        rtol = onp.sqrt(2.0 / onp.array([d.n_independent for d in DATASETS]))
    else:
        rtol = onp.zeros(len(DATASETS))
    # Judged against the best member, up to rounding, so the tolerance
    # cannot compound.
    assert onp.all(trace <= trace[0] * (1 + rtol + 1e-9))
    assert onp.all(onp.array(result.chi2_red) <= trace[0] * (1 + rtol + 1e-6))
    assert len(trace) == len(result.kept)
    assert "raw chi2/N per dataset" in result.summary()


def test_too_few_members_warns():
    groups = [_group(0, [_scene(36.0), _scene(dra=-48.0), _scene(40.0)])]
    spec = EnsembleSpec(chi2_ratio=1.01, mean_rtol=0.0, min_kept=3)
    with pytest.warns(UserWarning, match="min_kept"):
        combine(DATASETS, groups, spec=spec)


def test_identical_members_have_zero_spread():
    groups = [_group(i, [TRUTH, TRUTH, TRUTH]) for i in range(2)]
    result = combine(DATASETS, groups)
    assert len(result.kept) == 4
    assert onp.allclose(result.std, 0.0, atol=1e-7)
    assert onp.allclose(
        result.mean.brightness, TRUTH.env.brightness, atol=1e-6
    )
    assert onp.isclose(float(result.mean.flux), 0.3, rtol=1e-5)


def test_mean_is_judged_on_the_members_own_grids():
    # The common grid has the finest pixels and the largest field, so a
    # member on a coarser, incommensurate grid is resampled to it, which
    # smooths the image and on these data raises its chi2 several-fold.
    # Judged on its own grid, the best member alone keeps its own chi2.
    coarse = SCALE * 4 / 3
    best = System(
        star=PointSource(),
        env=Image.from_brightness(
            gaussian_blob(9, coarse, 40.0, dra=48.0), coarse, flux=0.3
        ),
    )
    group = _group(0, [_scene(36.0), best, _scene(44.0)])
    group = Group(
        Draw(0, "tsv", 9, coarse, "flat", group.draw.weights), group.curve
    )
    other = _group(1, [_scene(30.0), _scene(32.0), _scene(34.0)])
    # Keep the fine-grid members live, so that the common grid is theirs.
    spec = EnsembleSpec(chi2_ratio=1e9, mad_cut=1e9)
    result = combine(DATASETS, [group, other], spec=spec)
    first = min(
        (m for m in result.members if m.reason != "window"),
        key=lambda m: m.total_chi2_red,
    )
    assert first.result.model is best
    assert onp.allclose(result.trace[0], first.chi2_red, rtol=1e-4)
    ndata = [d.n_independent for d in DATASETS]
    chi2 = [c / n for c, n in zip(_chi2(result.model, DATASETS), ndata)]
    assert onp.allclose(result.chi2_red, chi2, rtol=1e-4)


def test_mixture_is_the_mean_of_the_members_scenes():
    # Members with different image fluxes, on different grids.
    members = [
        _scene(36.0, flux=0.1),
        System(
            star=PointSource(),
            env=Image.from_brightness(
                gaussian_blob(9, SCALE * 4 / 3, 44.0, dra=-30.0),
                SCALE * 4 / 3,
                flux=0.6,
            ),
        ),
        _scene(40.0, flux=0.3),
    ]
    images = [m.env for m in members]
    fractions = [
        float(m.env.flux) / (1.0 + float(m.env.flux)) for m in members
    ]
    u, v, wavel = DATA.u, DATA.v, DATA.wavel
    mixture = _mixture(images, fractions, [0, 1], True)
    expected = (
        members[0].model(u, v, wavel) + members[1].model(u, v, wavel)
    ) / 2
    assert onp.allclose(mixture.model(u, v, wavel), expected, atol=1e-6)


def test_draws_are_reproducible_and_grouped_by_geometry():
    spec = EnsembleSpec(n_weights=4)
    a = draw_groups(DATA, 8, jax.random.PRNGKey(3), spec)
    b = draw_groups(DATA, 8, jax.random.PRNGKey(3), spec)
    assert a == b
    assert [d.geometry for d in a] == sorted(d.geometry for d in a)
    assert sorted(d.index for d in a) == list(range(8))
    n_data = DATA.n_independent
    for d in a:
        assert d.npix <= spec.max_npix
        low, high = spec.weight_ranges[d.family]
        assert all(low * n_data <= w <= high * n_data for w in d.weights)
        assert list(d.weights) == sorted(d.weights, reverse=True)
    with pytest.raises(ValueError, match="Unknown regularizer"):
        EnsembleSpec(families=("l2",))


def test_draws_span_each_range_and_keep_the_field():
    # Sparse uv coverage: the same samples without the AMI lattice.
    sparse = eqx.tree_at(
        lambda d: d.uv_grid, DATA, None, is_leaf=lambda x: x is None
    )
    n_data = sparse.n_independent
    # Without visibility amplitudes to size it, the field is the
    # interferometric one (here the 500 mas cap).
    field = image_field(sparse)
    assert field == field_of_view(sparse)
    nyquist = nyquist_pixel_scale(sparse)
    spec = EnsembleSpec(field_factors=(1.0,), max_npix=8)
    for d in draw_groups(sparse, 8, jax.random.PRNGKey(0), spec):
        # One weight in each equal bin of log w.
        low, high = onp.log(spec.weight_ranges[d.family]) + onp.log(n_data)
        edges = onp.linspace(low, high, spec.n_weights + 1)
        bins = onp.digitize(onp.log(d.weights), edges[1:-1])
        assert sorted(bins) == list(range(spec.n_weights))
        # Too big for max_npix: the field is kept, the pixels coarsened,
        # but not beyond Nyquist.
        assert d.npix == 8
        assert onp.isclose(d.npix * d.pixel_scale_mas, field)
        assert d.pixel_scale_mas <= nyquist
    # Even Nyquist pixels cannot cover it: the field is cropped instead.
    spec = EnsembleSpec(field_factors=(1.0,), max_npix=4)
    for d in draw_groups(sparse, 4, jax.random.PRNGKey(0), spec):
        assert d.npix == 4
        assert onp.isclose(d.pixel_scale_mas, nyquist)


def test_fields_are_capped_at_one_on_a_uv_lattice():
    assert DATA.uv_grid is not None
    # A factor of 4 on 100 mas would be 400 mas, within the 500 mas field
    # of view; the lattice caps it at the 100 mas itself.
    spec = EnsembleSpec(field_factors=(4.0,), field_mas=100.0, max_npix=1024)
    for d in draw_groups(DATA, 4, jax.random.PRNGKey(0), spec):
        assert d.npix * d.pixel_scale_mas <= 100.0 + d.pixel_scale_mas


def test_the_default_families_leave_out_starlet_but_accept_it():
    # starlet is opt-in, not one of the default families
    assert "starlet" not in EnsembleSpec().families
    spec = EnsembleSpec(families=("starlet",))
    draws = draw_groups(DATA, 2, jax.random.PRNGKey(0), spec)
    assert {d.family for d in draws} == {"starlet"}


# The tsv fit is the one that compiles the LM solver (about 50 s on CI). Since I5
# the certified fits at high weights take up to 20,000 steps, so tv and maxent are
# integration too; take the marks off if the pixel repair (K3) brings them under 30 s.
@pytest.mark.parametrize(
    "family",
    [
        pytest.param("tsv", marks=pytest.mark.integration),
        pytest.param("tv", marks=pytest.mark.integration),
        pytest.param("maxent", marks=pytest.mark.integration),
    ],
)
def test_default_weight_ranges_hold_the_corner_with_room_below(family):
    data = DATASETS[0]
    spec = EnsembleSpec()
    n_data = data.n_independent
    low, high = spec.weight_ranges[family]
    weights = tuple(
        float(w) for w in onp.geomspace(high * n_data, low * n_data, 11)
    )
    starts = reference_starts(data, True, ("flat",))
    # Converged fits (see virgil#802: a fit stopping at a non-optimal point
    # makes the penalty non-monotone; corner() leaves such fits out).
    method, steps = ("lm", 200) if family == "tsv" else ("lbfgs", 20_000)
    group = run_group(
        data,
        Draw(0, family, NPIX, SCALE, "flat", weights),
        starts=starts,
        method=method,
        max_steps=steps,
        # a long history keeps the converged fits within the fast-test budget
        lbfgs_memory=100,
    )
    curve = group.curve
    try:  # the model name, as /proc/cpuinfo gives it on Linux runners
        with open("/proc/cpuinfo") as cpuinfo:
            cpu = next(
                line.split(":", 1)[1].strip()
                for line in cpuinfo
                if line.startswith("model name")
            )
    except (OSError, StopIteration):
        cpu = platform.processor() or platform.machine()
    detail = (
        f"chi2 {onp.asarray(curve.chi2)}, "
        f"penalty {onp.asarray(curve.penalty)}; cpu {cpu}"
    )
    try:
        corner = curve.corner() / n_data
    except ValueError as error:
        raise AssertionError(f"{family}: {error} {detail}") from error
    where = f"{family}: corner {corner:.4g}; {detail}"
    # The whole window below the corner lies inside the range.
    assert low * 10**spec.window_dex <= corner * (1 + 1e-9), where
    assert corner < high, where


SMALL = EnsembleSpec(
    families=("tsv",),
    n_weights=3,
    oversample=(2.0,),
    field_factors=(0.5,),
    starts=("flat",),
    max_npix=8,
)


def test_ensemble_smoke():
    data = DATASETS[0]
    result = ensemble(
        data, 2, jax.random.PRNGKey(0), spec=SMALL, method="lm", max_steps=50
    )
    assert len(result.members) == 6
    assert len(result.groups) == 2
    assert result.kept
    assert onp.all(onp.isfinite(onp.asarray(result.mean.brightness)))
    assert result.std.shape == result.mean.brightness.shape
    assert len(result.chi2_red) == 1
    assert "kept" in result.summary()


def test_groups_sharing_a_geometry_compile_once():
    data = DATASETS[0]
    starts = reference_starts(data, True, ("flat",))
    first, second = (
        Draw(i, "tsv", 8, 38.0, "flat", weights)
        for i, weights in enumerate([(1e4, 1e3, 1e2), (5e4, 2e3, 7e1)])
    )
    with count_compiles() as compiles:
        run_group(data, first, starts=starts, method="lm", max_steps=20)
    assert compiles  # the first group compiles its fit
    with count_compiles() as compiles:
        run_group(data, second, starts=starts, method="lm", max_steps=20)
    assert not compiles


def test_without_a_star_members_are_recentred_on_the_best():
    def image(dra):
        blob = gaussian_blob(NPIX, SCALE, 40.0, dra=dra)
        return Image.from_brightness(blob, SCALE)

    data = [DATA.with_model(image(0.0), key=jax.random.PRNGKey(5))]
    weights = onp.array([1e3, 1e2, 1e1])
    results = [
        FitResult(m, {}, {"chi2": _chi2(m, data), "ndata": [220]})
        for m in (image(-SCALE), image(0.0), image(SCALE))
    ]
    curve = LCurve(
        weights,
        onp.array([sum(r.info["chi2"]) for r in results]),
        onp.array([[r.info["chi2"][0] / 220] for r in results]),
        onp.array([1.0, 2.0, 4.0]),
        results,
    )
    group = Group(Draw(0, "tsv", NPIX, SCALE, "flat", tuple(weights)), curve)
    # Keep every member whatever its fit: only the recentring is tested.
    spec = EnsembleSpec(window_dex=3, chi2_ratio=1e9, mean_rtol=1e9)
    result = combine(data, [group], star=False, spec=spec)
    assert len(result.kept) == 2
    peak = float(result.mean.brightness.max())
    assert onp.abs(result.std).max() < 0.02 * peak
    # The model moves each member by its shift too. These kernel phases
    # cannot see a shift, so compare the complex visibilities: shifted,
    # the second member is the best one's image.
    u, v, wavel = DATA.u, DATA.v, DATA.wavel
    best = result.model.member0.model(u, v, wavel)
    moved = result.model.member1.model(u, v, wavel)
    assert onp.abs(moved - best).max() < 0.01


def test_v2_only_combine_registers_point_inverted_members():
    from virgil.coverage import vlti_oidata

    blob = gaussian_blob(NPIX, SCALE, 30.0, dra=36.0, ddec=-24.0) + 0.4 * (
        gaussian_blob(NPIX, SCALE, 25.0, dra=-24.0, ddec=24.0)
    )
    ref = Image.from_brightness(blob, SCALE)
    inverted = Image.from_brightness(blob[::-1, ::-1], SCALE)
    v2_data = [
        vlti_oidata(hour_angles_h=(-1.0, 1.0), wavelengths_m=[3.5e-6])
        .with_model(ref, key=jax.random.PRNGKey(2))
        .select(observables="vis")
    ]
    weights = onp.array([1e3, 1e2, 1e1])
    results = [
        FitResult(m, {}, {"chi2": _chi2(m, v2_data), "ndata": [18]})
        for m in (ref, ref, inverted)
    ]
    curve = LCurve(
        weights,
        # A stand-in L-curve with a clockwise corner at the middle point (the
        # fits' own chi2 is not monotone); combine reads chi2 from the results.
        onp.array([1000.0, 100.0, 50.0]),
        onp.array([[r.info["chi2"][0] / 18] for r in results]),
        onp.array([1.0, 2.0, 4.0]),
        results,
    )
    group = Group(Draw(0, "tsv", NPIX, SCALE, "flat", tuple(weights)), curve)
    spec = EnsembleSpec(window_dex=3, chi2_ratio=1e9, mean_rtol=1e9)
    result = combine(v2_data, [group], star=False, spec=spec)
    assert len(result.kept) == 2
    peak = float(result.mean.brightness.max())
    assert onp.abs(result.std).max() < 0.02 * peak
    onp.testing.assert_allclose(
        result.model.member1.brightness,
        result.model.member0.brightness,
        atol=1e-5,
    )


@pytest.mark.integration
@pytest.mark.acceptance
def test_ensemble_recovers_two_blobs():
    npix, scale = 24, 19.0
    blobs = gaussian_blob(npix, scale, 25.0, dra=60.0) + 0.6 * gaussian_blob(
        npix, scale, 35.0, dra=-40.0, ddec=50.0
    )
    truth = System(
        star=PointSource(),
        env=Image.from_brightness(blobs, scale, flux=0.5),
    )
    data = DATA.with_model(truth, key=jax.random.PRNGKey(7))
    # One family and few weights, to keep this fast; mean_rtol=0 so a member
    # joins the mean only if it does not raise the mean's chi2.
    spec = EnsembleSpec(families=("tsv",), n_weights=4, mean_rtol=0.0)
    result = ensemble(data, 3, jax.random.PRNGKey(1), spec=spec)
    best = min(result.kept, key=lambda m: m.total_chi2_red)
    assert all(
        c <= b * (1 + 1e-6) for c, b in zip(result.chi2_red, result.trace[0])
    )
    assert best.chi2_red[0] < 2.0
    scores = score(result.mean, truth.env)
    # One fixed dataset and seed (the noise draw, key 7, is the only
    # randomness). Passing runs show no stdout, so report the margin over
    # 0.8 in the warnings summary.
    warnings.warn(
        f"two blobs: ncc {float(scores['ncc']):.3f} (floor 0.8)", stacklevel=1
    )
    assert scores["ncc"] > 0.8


# Gaussian-process members.

GP_SPEC = EnsembleSpec(
    families=("gp",),
    starts=("moments",),
    oversample=(2.0,),
    field_factors=(1.0,),
    gp_sigmas=(1.0, 2.0),
    gp_lengths=(1.0,),
    gp_growths=0,
    gp_axis_ratio=None,
)
GP_OPTIONS = {"method": "lm", "max_steps": 30}


def test_grid_grows_toward_an_optimum_off_the_edge_and_stops_at_limits():
    def evidence(length, sigma):
        return -(onp.log2(length / 4.0) ** 2) - onp.log2(sigma / 0.5) ** 2

    ls, ss, values = _grow_grid(
        evidence, [1.0, 2.0], [1.0, 2.0], (0.1, 100.0), (0.1, 100.0), 5
    )
    assert max(values, key=values.get) == (4.0, 0.5)
    assert ls[0] < 4.0 < ls[-1] and ss[0] < 0.5 < ss[-1]
    ls, ss, _ = _grow_grid(
        evidence, [1.0, 2.0], [1.0, 2.0], (1.0, 2.0), (0.5, 2.0), 5
    )
    assert (ls, ss) == ([1.0, 2.0], [0.5, 1.0, 2.0])


def test_oriented_template_renders_back_onto_the_sky_template():
    # An asymmetric template (a blob to the North-East), so that the sign of
    # the rotation matters.
    n = 41
    y, x = onp.mgrid[:n, :n] - n // 2
    template = onp.exp(-((x - 6.0) ** 2 + (y + 8.0) ** 2) / 8.0) + 1e-6
    rotated = _oriented(template, 30.0, 1.0)
    sky = onp.asarray(
        Image.from_brightness(rotated, 1.0, rotation_deg=30.0).render(n, n)
    )
    assert onp.unravel_index(sky.argmax(), sky.shape) == (
        onp.unravel_index(template.argmax(), template.shape)
    )
    wrong = _oriented(template, -30.0, 1.0)
    sky_wrong = onp.asarray(
        Image.from_brightness(wrong, 1.0, rotation_deg=30.0).render(n, n)
    )
    assert onp.unravel_index(sky_wrong.argmax(), sky.shape) != (
        onp.unravel_index(template.argmax(), template.shape)
    )


def test_rotated_member_is_rendered_onto_the_common_grid_without_cropping():
    # A 16-pixel member whose blob is 5.5 mas out on its diagonal, turned by 45
    # degrees, sits 5.5 sqrt 2 mas East on the sky, beyond the member's own
    # field, on a common grid of 24 pixels. The normalization hides lost flux,
    # so the test reads the position: a rendering cropped to the member's field
    # (or one that ignores the rotation) moves the centroid.
    n, npix = 16, 24
    blob = gaussian_blob(n, 1.0, 1.0, dra=5.5, ddec=5.5)
    image = Image.from_brightness(blob, 1.0, rotation_deg=45.0)
    pixels = _on_common_grid(image, npix, 1.0)
    offset = (npix - 1) / 2 - onp.arange(
        npix
    )  # mas; column 0 is East, row 0 North
    dra = (pixels.sum(axis=0) * offset).sum()
    ddec = (pixels.sum(axis=1) * offset).sum()
    # limit: rounding: the member's 576 float64 pixels sum to one, n eps = 1.3e-13
    assert abs(pixels.sum() - 1.0) < 1e-12
    # limit: science: the member sits at its rotated position to a tenth of a
    # pixel (0.01 here); a crop to the member's field is 0.74 off
    assert abs(dra - 5.5 * onp.sqrt(2.0)) < 0.1 and abs(ddec) < 0.1


def test_gp_draw_has_no_regulariser_weights():
    # The cheap part of the GP-member test below, whose fits are slow (their
    # JIT compiles take about 30 s on a CI runner).
    draw = draw_groups(DATASETS[0], 1, jax.random.PRNGKey(0), GP_SPEC)[0]
    assert draw.family == "gp" and draw.weights == ()


def test_tiny_evidence_grid_and_gp_members():
    # The smallest grid (one point) and three steps: structure and ordering
    # only. The full-size test below is slow.
    tiny = dataclasses.replace(GP_SPEC, gp_sigmas=(1.0,))
    data = DATASETS[0]
    draw = draw_groups(data, 1, jax.random.PRNGKey(0), tiny)[0]
    options = {"method": "lm", "max_steps": 3}
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*pixel scale")
        grid = evidence_grid(data, draw, spec=tiny, **options)
    assert grid.pixel_scale_mas == draw.pixel_scale_mas
    assert set(grid.log_evidence) == {"iso"}
    assert grid.log_evidence["iso"].shape == (1, 1)
    assert onp.all(onp.isfinite(grid.log_evidence["iso"]))
    assert grid.best.log_evidence == grid.log_evidence["iso"][0, 0]
    group = gp_members(data, draw, spec=tiny, **options)
    assert group.curve is None and len(group.gp) == 1
    assert isinstance(group.gp[0], GPFit)
    assert group.gp[0].log_evidence == grid.best.log_evidence


def test_the_evidence_grid_warns_about_a_length_below_the_pixel_scale():
    fine = dataclasses.replace(GP_SPEC, gp_sigmas=(1.0,), gp_lengths=(0.02,))
    data = DATASETS[0]
    draw = draw_groups(data, 1, jax.random.PRNGKey(0), fine)[0]
    with pytest.warns(UserWarning, match="below the pixel scale") as caught:
        grid = evidence_grid(data, draw, spec=fine, method="lm", max_steps=3)
    below = [w for w in caught if "pixel scale" in str(w.message)]
    assert len(below) == 1 and grid.lengths_mas["iso"][0] < SCALE


def test_the_grid_fits_fields_of_the_spec_order():
    tiny = dataclasses.replace(GP_SPEC, gp_sigmas=(1.0,), gp_order=1.5)
    data = DATASETS[0]
    draw = draw_groups(data, 1, jax.random.PRNGKey(0), tiny)[0]
    grid = evidence_grid(data, draw, spec=tiny, method="lm", max_steps=3)
    assert grid.best.order == 1.5
    field = grid.best.result.model.env.log_brightness
    assert float(field.order) == 1.5
    assert GPFit("iso", 1.0, 1.0, 0.0, None).order == 2.0


@pytest.mark.integration
def test_evidence_grid_and_gp_members():
    data = DATASETS[0]
    draw = draw_groups(data, 1, jax.random.PRNGKey(0), GP_SPEC)[0]
    assert draw.family == "gp" and draw.weights == ()
    group = gp_members(data, draw, spec=GP_SPEC, **GP_OPTIONS)
    grid = group.grid
    assert group.curve is None and group.gp
    assert grid.log_evidence["iso"].shape == (1, 2)
    assert onp.all(onp.isfinite(grid.log_evidence["iso"]))
    assert grid.best.log_evidence == onp.max(grid.log_evidence["iso"])
    assert group.gp[0] is grid.best or group.gp[0].log_evidence == (
        grid.best.log_evidence
    )
    top = grid.best.log_evidence
    assert all(
        isinstance(f, GPFit) and f.log_evidence >= top - GP_SPEC.gp_window_nats
        for f in group.gp
    )
    # A zero window keeps the best alone.
    tight = dataclasses.replace(GP_SPEC, gp_window_nats=0.0)
    assert len(gp_members(data, draw, spec=tight, **GP_OPTIONS).gp) == 1


@pytest.mark.integration
def test_gp_group_without_a_star():
    data = DATASETS[0]
    draw = draw_groups(data, 1, jax.random.PRNGKey(0), GP_SPEC)[0]
    group = gp_members(data, draw, star=False, spec=GP_SPEC, **GP_OPTIONS)
    assert group.gp
    assert onp.all(onp.isfinite(group.grid.log_evidence["iso"]))


def test_elongated_data_fall_below_the_axis_ratio_that_adds_the_variant():
    # The condition on which evidence_grid adds its anisotropic variant; the
    # grid itself is the slow test below (its JIT compiles take about 30 s on
    # a CI runner).
    ratio, pa = _elongation(DATASETS[0], True, NPIX * SCALE)
    assert 0.0 < ratio < 1.01 and 0.0 <= pa < 180.0


@pytest.mark.integration
def test_evidence_grid_adds_an_anisotropic_variant_for_elongated_data():
    elongated = dataclasses.replace(GP_SPEC, gp_axis_ratio=1.01)
    data = DATASETS[0]
    draw = draw_groups(data, 1, jax.random.PRNGKey(0), elongated)[0]
    grid = evidence_grid(data, draw, spec=elongated, **GP_OPTIONS)
    assert set(grid.log_evidence) == {"iso", "aniso"}
    assert grid.axis_ratio is not None and 0.0 < grid.axis_ratio <= 1.0
    assert onp.all(onp.isfinite(grid.log_evidence["aniso"]))


@pytest.mark.integration
def test_combine_handles_gp_and_regulariser_members_together():
    data = DATASETS[0]
    spec = dataclasses.replace(
        SMALL,
        families=("tsv", "gp"),
        gp_sigmas=(1.0,),
        gp_lengths=(1.0,),
        gp_growths=0,
        gp_axis_ratio=None,
        chi2_ratio=1e6,
        mad_cut=1e6,
    )
    draws = draw_groups(data, 6, jax.random.PRNGKey(3), spec)
    families = {d.family for d in draws}
    assert families == {"tsv", "gp"}
    starts = reference_starts(data, True, sorted({d.start for d in draws}))
    draws = [
        next(d for d in draws if d.family == "tsv"),
        next(d for d in draws if d.family == "gp"),
    ]
    groups = [
        run_group(data, d, starts=starts, spec=spec, **GP_OPTIONS)
        for d in draws
    ]
    result = combine(data, groups, spec=spec)
    gp = [m for m in result.members if m.gp is not None]
    assert gp and all(onp.isnan(m.weight) for m in gp)
    assert all(m.reason != "window" for m in gp)
    assert any(m.draw.family == "tsv" for m in result.members)
    assert result.kept
    assert onp.all(onp.isfinite(onp.asarray(result.mean.brightness)))
    assert "gp" in result.summary()


def test_gp_only_combine_has_no_window():
    data = DATASETS[0]
    result = ensemble(
        data, 1, jax.random.PRNGKey(0), spec=GP_SPEC, **GP_OPTIONS
    )
    assert all(m.reason != "window" for m in result.members)
    assert result.groups[0].curve is None


def test_max_chi2_red_is_deprecated():
    with pytest.warns(FutureWarning, match="chi2_ratio"):
        EnsembleSpec(max_chi2_red=10.0)
    assert EnsembleSpec().max_chi2_red is None


def test_relative_cut_error_names_chi2_ratio():
    good = _group(0, [_scene(38.0), _scene(42.0), _scene(40.0)])
    spec = EnsembleSpec(chi2_ratio=0.5)  # below the best: drops every member
    with pytest.raises(ValueError, match="chi2_ratio=0.5") as err:
        combine(DATASETS, [good], spec=spec)
    assert "max_chi2_red" not in str(err.value)


def test_deprecated_absolute_cut_still_applies():
    good = _group(0, [_scene(38.0), _scene(42.0), _scene(40.0)])
    with pytest.warns(FutureWarning, match="chi2_ratio"):
        spec = EnsembleSpec(max_chi2_red=1e-12)
    with pytest.raises(ValueError, match="max_chi2_red=1e-12"):
        combine(DATASETS, [good], spec=spec)


# Evidence weights over the grid.


def _hand_grid(log_z, order=2.0, tag="a", pixel_scale_mas=None):
    """An EvidenceGrid of one variant built by hand, with no fits behind it."""
    log_z = onp.asarray(log_z, dtype=float)
    ls, ss = (2.0 ** onp.arange(n) for n in log_z.shape)
    fits = {
        ("iso", l, s): GPFit("iso", l, s, log_z[i, j], f"{tag}{i}{j}", order)
        for i, l in enumerate(ls)
        for j, s in enumerate(ss)
    }
    best = max(fits.values(), key=lambda f: f.log_evidence)
    return EvidenceGrid(
        {"iso": tuple(ls)},
        {"iso": tuple(ss)},
        {"iso": log_z},
        fits,
        best,
        True,
        priors={"env.flux": "prior"},
        regularizers=("reg",),
        path="env",
        pixel_scale_mas=pixel_scale_mas,
    )


FLAT_Z = onp.array([[0.0, -1.0], [-0.5, -2.0], [-3.0, -1.5]])
UNRESOLVED = pytest.mark.filterwarnings("ignore:The grid does not resolve")


@UNRESOLVED
def test_hyper_weights_sum_to_one_across_grids_and_follow_the_evidence():
    first, second = _hand_grid(FLAT_Z), _hand_grid(FLAT_Z + onp.log(3.0))
    fits, w, n_eff = hyper_weights(first)
    assert len(fits) == 6 and w.sum() == pytest.approx(1.0)
    assert n_eff == pytest.approx(1.0 / onp.sum(w**2)) and 1.0 < n_eff < 6.0
    fits, w, _ = hyper_weights([first, second])
    assert len(fits) == 12 and w.sum() == pytest.approx(1.0)
    # Same shape, evidence 3 times larger: it carries 3 times the mass.
    assert w[6:].sum() / w[:6].sum() == pytest.approx(3.0)


@UNRESOLVED
def test_hyper_weights_leave_out_non_finite_evidence_and_warn_when_peaked():
    log_z = FLAT_Z.copy()
    log_z[0, 0] = onp.nan
    fits, w, _ = hyper_weights(_hand_grid(log_z))
    assert len(fits) == 5 and all(onp.isfinite(f.log_evidence) for f in fits)
    peaked = FLAT_Z.copy()
    peaked[1, 0] = 40.0
    with pytest.warns(UserWarning, match="gp_refine"):
        hyper_weights(_hand_grid(peaked))


@UNRESOLVED
def test_blocks_that_grid_different_hyperparameters_are_not_combined():
    with pytest.raises(ValueError, match="same hyperparameters"):
        hyper_weights([_hand_grid(FLAT_Z), _hand_grid(FLAT_Z[:1])])
    # The same axis fixed in every block is fine.
    fits, w, _ = hyper_weights(
        [_hand_grid(FLAT_Z[:1]), _hand_grid(FLAT_Z[:1])]
    )
    assert len(fits) == 4 and w.sum() == pytest.approx(1.0)


def test_hyper_weights_warn_about_edge_mass_not_about_a_resolved_grid():
    index = onp.arange(5.0)
    bump = -0.5 * ((index[:, None] - 2) ** 2 + (index - 2) ** 2) / 0.8**2
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        hyper_weights(_hand_grid(bump))
    # Flat evidence: no cell above 1/2, but 1/8 of the mass on each edge row.
    with pytest.warns(UserWarning, match="edge mass"):
        hyper_weights(_hand_grid(onp.zeros((5, 5))))


@UNRESOLVED
def test_hyper_samples_check_the_misfit_once_over_all_the_draws(monkeypatch):
    # The Gaussian expects 10 + 5 per draw; the draws' median is 60.
    def fake(result, data, n, key, path, npix, fov_mas, priors, regularizers):
        out = {
            "latents": onp.zeros((n, 2, 2)),
            "chi2": onp.full(n, 60.0),
            "chi2_map": 10.0,
        }
        return out, 15.0, 20

    monkeypatch.setattr("virgil.ensemble._laplace_draws", fake)
    grids = [_hand_grid(FLAT_Z), _hand_grid(FLAT_Z - 1.0, 1.5, "b")]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        hyper_samples(grids, "data", 50, jax.random.PRNGKey(0))
    assert len([w for w in caught if "not reliable" in str(w.message)]) == 1


def _subpixel_warnings(caught):
    return [w for w in caught if "below the pixel scale" in str(w.message)]


@UNRESOLVED
def test_a_gridded_length_below_the_pixel_scale_warns_and_changes_nothing():
    # The hand grid's lengths are 1, 2 and 4 mas.
    plain = hyper_weights(_hand_grid(FLAT_Z))
    with pytest.warns(UserWarning, match="below the pixel scale") as caught:
        coarse = hyper_weights(_hand_grid(FLAT_Z, pixel_scale_mas=1.5))
    assert len(_subpixel_warnings(caught)) == 1
    assert [f.length_mas for f in coarse[0]] == [
        f.length_mas for f in plain[0]
    ]
    onp.testing.assert_array_equal(coarse[1], plain[1])
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*pixel scale")
        hyper_weights(_hand_grid(FLAT_Z, pixel_scale_mas=1.0))
    # Two grids below the pixel scale still warn once.
    grids = [
        _hand_grid(FLAT_Z, pixel_scale_mas=1.5),
        _hand_grid(FLAT_Z, 1.5, "b", pixel_scale_mas=1.5),
    ]
    with pytest.warns(UserWarning, match="below the pixel scale") as caught:
        hyper_weights(grids)
    assert len(_subpixel_warnings(caught)) == 1


def test_the_shorter_axis_of_an_anisotropic_grid_sets_the_pixel_scale_warning():
    # Geometric-mean lengths 1, 2, 4 mas: the short axes are length * sqrt(0.25).
    grid = _hand_grid(FLAT_Z, pixel_scale_mas=0.75)
    aniso = dataclasses.replace(
        grid,
        lengths_mas={"aniso": grid.lengths_mas["iso"]},
        axis_ratio=0.25,
    )
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*pixel scale")
        _warn_subpixel([grid])
    with pytest.warns(UserWarning, match=r"\(0\.5 mas\) is below"):
        _warn_subpixel([aniso])


def test_refinement_adds_the_midpoints_and_evaluates_nothing_twice():
    calls = []

    def evidence(length, sigma):
        calls.append((length, sigma))
        return -(onp.log2(length / 2.0) ** 2) - onp.log2(sigma / 1.0) ** 2

    ls, ss = [1.0, 2.0, 4.0], [1.0, 2.0]
    values = {(l, s): evidence(l, s) for l in ls for s in ss}
    before = list(calls)
    ls, ss, values = _refine_grid(evidence, ls, ss, values, 1)
    # Best (2, 1): midpoints with both length neighbours, and with the one
    # sigma neighbour (sigma = 1 is the grid's edge).
    assert ls == pytest.approx([1.0, 2**0.5, 2.0, 8**0.5, 4.0])
    assert ss == pytest.approx([1.0, 2**0.5, 2.0])
    new = calls[len(before) :]
    assert len(new) == len(set(new)) == 5 * 3 - 6
    assert not set(new) & set(before)
    assert set(values) == {(l, s) for l in ls for s in ss}
    # Zero rounds change nothing.
    same = _refine_grid(
        evidence, [1.0, 2.0], [1.0], {(1.0, 1.0): 0.0, (2.0, 1.0): 1.0}, 0
    )
    assert same[0] == [1.0, 2.0] and len(calls) == len(before) + len(new)


@UNRESOLVED
def test_hyper_samples_allocate_draws_by_weight_and_label_them(monkeypatch):
    grids = [_hand_grid(FLAT_Z), _hand_grid(FLAT_Z - 1.0, 1.5, "b")]
    counts = {}

    def fake(result, data, n, key, path, npix, fov_mas, priors, regularizers):
        counts[result] = n
        assert path == "env" and priors == {"env.flux": "prior"}
        assert regularizers == ("reg",)
        out = {
            "latents": onp.zeros((n, 2, 2)),
            "chi2": onp.full(n, 10.0),
            "chi2_map": 9.0,
        }
        if npix is not None:
            out["images"] = onp.full((n, npix, npix), 1.0)
        return out, 10.0, 20

    monkeypatch.setattr("virgil.ensemble._laplace_draws", fake)
    key, n = jax.random.PRNGKey(0), 4000
    out = hyper_samples(grids, "data", n, key, npix=3, fov_mas=9.0)
    assert out["chi2"].shape == (n,)
    assert out["images"].shape == (n, 3, 3) and out["latents"].shape == (
        n,
        2,
        2,
    )
    for name in ("sigma", "length_mas", "order", "variant"):
        assert out[name].shape == (n,)
    assert sum(counts.values()) == n
    fits, w, _ = hyper_weights(grids)
    for fit_, weight in zip(fits, w):
        mean = weight * n
        sd = onp.sqrt(mean * (1.0 - weight))
        assert abs(counts.get(fit_.result, 0) - mean) <= 5 * sd + 1
    # Each draw is labelled with its fit's hyperparameters, in fit order.
    start = 0
    for fit_ in fits:
        count = counts.get(fit_.result, 0)
        block = slice(start, start + count)
        assert onp.all(out["sigma"][block] == fit_.sigma)
        assert onp.all(out["length_mas"][block] == fit_.length_mas)
        assert onp.all(out["order"][block] == fit_.order)
        start += count
    again = hyper_samples(grids, "data", n, key, npix=3, fov_mas=9.0)
    assert onp.array_equal(out["sigma"], again["sigma"])
    # Without a common grid the latents are the samples.
    bare = hyper_samples(grids, "data", n, key)
    assert bare["latents"].shape == (n, 2, 2) and "images" not in bare
    with pytest.warns(UserWarning, match="edge mass"):
        hyper_samples(_hand_grid(onp.zeros((5, 5))), "data", 2, key)


@pytest.mark.integration
@UNRESOLVED
# The shapes are the test; its draws do fit worse than the Gaussian predicts.
@pytest.mark.filterwarnings("ignore:The Laplace draws misfit")
def test_refined_evidence_grid_feeds_hyper_weights_and_samples():
    data = DATASETS[0]
    draw = draw_groups(data, 1, jax.random.PRNGKey(0), GP_SPEC)[0]
    plain = evidence_grid(data, draw, spec=GP_SPEC, **GP_OPTIONS)
    refined_spec = dataclasses.replace(GP_SPEC, gp_refine=1)
    grid = evidence_grid(data, draw, spec=refined_spec, **GP_OPTIONS)
    # The default grid is 1 x 2; one round adds the one midpoint between the
    # best sigma and its only neighbour, and re-evaluates nothing.
    assert plain.log_evidence["iso"].shape == (1, 2)
    assert grid.log_evidence["iso"].shape == (1, 3)
    sigmas = grid.sigmas["iso"]
    assert sigmas[1] == pytest.approx(onp.sqrt(sigmas[0] * sigmas[2]))
    for j in (0, 2):
        assert (
            grid.log_evidence["iso"][0, j]
            == plain.log_evidence["iso"][0, j // 2]
        )
    fits, weights, _ = hyper_weights(grid)
    assert len(fits) == 3 and weights.sum() == pytest.approx(1.0)
    out = hyper_samples(
        grid, data, 6, jax.random.PRNGKey(1), npix=NPIX, fov_mas=NPIX * SCALE
    )
    assert out["images"].shape == (6, NPIX, NPIX)
    assert onp.all(onp.isfinite(out["images"]))
    assert set(out["sigma"]) <= set(sigmas)
