import dataclasses
import types

import jax
import jax.numpy as np
import numpy as onp
import pytest

from virgil import radio
from virgil.coverage import ami_grid_record
from virgil.fitting import FitResult, fit
from virgil.imaging import (
    _polish_setup,
    LEVEL2_NATS,
    Z_TOL,
    TSV,
    Beam,
    beam,
    convolve_beam,
    dirty_image,
    field_of_view,
    TV,
    Centroid,
    LCurve,
    LogSum,
    MaxEntropy,
    StarletL1,
    image_priors,
    kkt_report,
    l_curve,
    newton_polish,
    nyquist_pixel_scale,
    starting_image,
)
from virgil.models import (
    GaussianDisk,
    Image,
    LinearImage,
    PointSource,
    System,
)
from virgil.oidata import OIData
from virgil.plotting import plot_model
from virgil.scenes import gaussian_blob

from ._compiles import count_compiles

NPIX, SCALE = 16, 12.0
DATA = OIData(ami_grid_record(pitch_m=0.5))


def _image(brightness, **kwargs):
    return Image.from_brightness(brightness, SCALE, **kwargs)


BEAM = 100.0  # a fixed angular beam, mas


def test_tsv_and_tv_penalize_edges_and_structure():
    flat = _image(np.ones((NPIX, NPIX)))
    blob = _image(gaussian_blob(NPIX, SCALE, 15.0))
    # A flat image only has steps at its (zero-padded) edges.
    b = flat.brightness
    # beam = pixel scale: no normalisation.
    assert np.isclose(
        TSV(1.0, beam_mas=SCALE).value(flat),
        4 * NPIX * b[0, 0] ** 2,
        rtol=1e-4,
    )
    for cls in (TSV, TV):
        assert cls(2.0, beam_mas=BEAM).value(blob) > 0.0
        assert np.isclose(
            cls(2.0, beam_mas=BEAM).value(blob),
            2.0 * cls(1.0, beam_mas=BEAM).value(blob),
        )
    tsv = TSV(3.0, beam_mas=BEAM)
    assert np.isclose(0.5 * np.sum(tsv.residuals(blob) ** 2), tsv.value(blob))


@pytest.mark.parametrize("cls", [TSV, TV])
def test_n_data_multiplies_the_weight(cls):
    sky = _sky(NPIX)
    base = float(cls(1.0, beam_mas=BEAM).value(sky))
    got = float(cls(0.3, beam_mas=BEAM, n_data=40).value(sky))
    assert got == pytest.approx(0.3 * 40 * base, rel=1e-5)


def test_beam_is_required():
    with pytest.raises(TypeError, match="beam_mas"):
        TSV(1.0)
    with pytest.raises(TypeError, match="beam_mas"):
        TV(1.0)


def _sky(npix, field=None):
    """The same Gaussian sky on ``npix`` pixels across ``field`` mas."""
    scale = (field or SCALE * NPIX) / npix
    return Image.from_brightness(gaussian_blob(npix, scale, 30.0), scale)


@pytest.mark.parametrize("cls", [TSV, TV])
def test_penalty_is_independent_of_grid_size(cls):
    reg = cls(1.0, beam_mas=BEAM)
    values = [float(reg.value(_sky(n))) for n in (NPIX, 2 * NPIX)]
    assert values[1] == pytest.approx(values[0], rel=0.03)


@pytest.mark.parametrize("cls", [TSV, TV])
def test_penalty_is_independent_of_the_field(cls):
    # The same sky, zero-padded to twice the field at the same pixel scale.
    small = _sky(NPIX)
    big = Image.from_brightness(
        np.pad(np.asarray(small.brightness), NPIX // 2), SCALE
    )
    reg = cls(1.0, beam_mas=BEAM)
    # TV's epsilon is a fraction of the mean pixel flux, which padding changes.
    rel = 3e-2 if cls is TV else 1e-3
    assert float(reg.value(big)) == pytest.approx(
        float(reg.value(small)), rel=rel
    )


class _Scaled(TSV):
    """TSV on pixels carrying total flux 3."""

    def pixels(self, model):
        return 3.0 * super().pixels(model)


class _ScaledTV(TV):
    def pixels(self, model):
        return 3.0 * super().pixels(model)


def test_penalty_is_independent_of_total_flux():
    sky = _sky(NPIX)
    assert float(_Scaled(1.0, beam_mas=BEAM).value(sky)) == pytest.approx(
        float(TSV(1.0, beam_mas=BEAM).value(sky)), rel=1e-5
    )
    assert float(_ScaledTV(1.0, beam_mas=BEAM).value(sky)) == pytest.approx(
        float(TV(1.0, beam_mas=BEAM).value(sky)), rel=1e-5
    )


def test_old_weights_convert_exactly():
    from virgil.imaging import _differences

    sky = _sky(NPIX)
    b = sky.brightness
    old = 7.0
    dx, dy = _differences(b)
    legacy_tsv = old * float(np.sum(dx**2 + dy**2))
    eps = 1e-2 / b.size
    legacy_tv = (
        old
        * sum(
            float(np.sum(np.sqrt(sum(d**2 for d in _differences(f)) + eps**2)))
            for f in (b, b[::-1], b[:, ::-1], b[::-1, ::-1])
        )
        / 4.0
    )
    # beam = pixel scale reproduces the old weight.
    assert float(TSV(old, beam_mas=SCALE).value(sky)) == pytest.approx(
        legacy_tsv, rel=1e-5
    )
    assert float(TV(old, beam_mas=SCALE).value(sky)) == pytest.approx(
        legacy_tv, rel=1e-5
    )
    # Any other beam: the old weight times (p/B)**4 (TSV) or p/B (TV).
    ratio = SCALE / BEAM
    assert float(
        TSV(old * ratio**4, beam_mas=BEAM).value(sky)
    ) == pytest.approx(legacy_tsv, rel=1e-5)
    assert float(TV(old * ratio, beam_mas=BEAM).value(sky)) == pytest.approx(
        legacy_tv, rel=1e-5
    )


def test_tv_has_no_preferred_direction():
    b = np.array([[1.0, 2.0], [3.0, 7.0]])
    values = [
        TV(1.0, beam_mas=SCALE).value(_image(x))
        for x in (b, b[::-1], b[:, ::-1], b[::-1, ::-1])
    ]
    assert np.allclose(np.array(values), values[0], rtol=1e-5)


def test_max_entropy_residuals_square_to_its_value():
    blob = _image(gaussian_blob(NPIX, SCALE, 15.0))
    flat = _image(np.ones((NPIX, NPIX)))
    for reg in (
        MaxEntropy(3.0),
        MaxEntropy(3.0, prior=flat.brightness),
        MaxEntropy(3.0, prior=blob.brightness),
    ):
        r = reg.residuals(blob)
        assert np.all(np.isfinite(r))
        assert np.isclose(
            0.5 * np.sum(r**2), reg.value(blob), rtol=1e-4, atol=1e-5
        )
        # the gradient is finite where the image is exactly at the default
        grad = jax.grad(lambda m, g=reg: np.sum(g.residuals(m) ** 2))(blob)
        assert np.all(np.isfinite(grad.log_brightness))


def test_max_entropy_on_an_empty_pixel_is_finite_and_agrees_with_its_residuals():
    pixels = np.full((NPIX, NPIX), 1.0 / NPIX).at[0, 0].set(0.0)
    image = LinearImage(
        pixels, SCALE, parametrization="sqrt", reference_flux=1.0
    )
    reg = MaxEntropy(2.0)
    # Skilling's Σ b ln(b/q) - b + q by hand, the empty pixel giving q
    b, q = onp.asarray(pixels, float) ** 2, 1.0 / NPIX**2
    lit = b[b > 0]
    expected = 2.0 * (onp.sum(lit * onp.log(lit / q) - lit) + 1.0)
    assert reg.value(image) == pytest.approx(expected, rel=1e-5)
    r = reg.residuals(image)
    assert 0.5 * np.sum(r**2) == pytest.approx(expected, rel=1e-5)
    for f in (reg.value, lambda m: np.sum(reg.residuals(m) ** 2)):
        assert np.all(np.isfinite(jax.grad(f)(image).pixels))


@pytest.mark.parametrize("method", [None, "lm"])
def test_max_entropy_refuses_a_start_it_cannot_move(method):
    pixels = np.full((NPIX, NPIX), 1.0 / NPIX).at[0, 0].set(0.0)
    image = LinearImage(
        pixels, SCALE, parametrization="sqrt", reference_flux=1.0
    )
    priors, reg = image_priors(image), MaxEntropy(1.0)
    with pytest.raises(ValueError, match="'pixels' starts with 1 empty pixel"):
        fit(image, priors, DATA, [reg], method=method)
    # the same zero off the support is not fitted, so it is no fault
    support = onp.ones((NPIX, NPIX), bool)
    support[0, 0] = False
    inside = LinearImage(
        pixels,
        SCALE,
        parametrization="sqrt",
        reference_flux=1.0,
        support=support,
    )
    result = fit(inside, image_priors(inside), DATA, [reg], method=method)
    assert result.model.pixels[0, 0] == 0.0


def test_max_entropy_residuals_are_accurate_in_float32_near_the_default():
    q = np.ones((NPIX, NPIX)) / NPIX**2
    t = np.linspace(-0.02, 0.02, NPIX * NPIX).reshape(NPIX, NPIX)
    reg = MaxEntropy(3.0, prior=q)
    r = {}
    for dtype in (np.float32, np.float64):
        brightness = (q * (1.0 + t)).astype(dtype)
        r[dtype] = reg.residuals(_image(brightness))
    assert np.allclose(r[np.float32], r[np.float64], rtol=2e-3, atol=1e-7)


def test_max_entropy_is_zero_at_the_default_image():
    blob = _image(gaussian_blob(NPIX, SCALE, 15.0))
    assert np.isclose(
        MaxEntropy(1.0, prior=blob.brightness).value(blob), 0.0, atol=1e-5
    )
    assert MaxEntropy(1.0).value(blob) > 0.0
    flat = _image(np.ones((NPIX, NPIX)))
    assert np.isclose(MaxEntropy(1.0).value(flat), 0.0, atol=1e-5)


def test_centroid_measures_sky_offsets_with_rotation():
    npix = 9
    one = np.full((npix, npix), -np.inf).at[0, 4].set(0.0)  # top centre
    image = Image(one, 5.0, rotation_deg=90.0, dra=1.0)
    # The top of a frame rotated to PA 90 is due East: +x.
    assert np.allclose(
        Centroid(2.0).centroid(image), np.array([21.0, 0.0]), atol=1e-5
    )
    assert np.allclose(
        Centroid(2.0).residuals(image), np.array([10.5, 0.0]), atol=1e-5
    )


def test_regularizers_find_the_image_by_path():
    scene = System(star=PointSource(), env=_image(np.ones((NPIX, NPIX))))
    assert np.isclose(
        TSV(1.0, path="env", beam_mas=SCALE).value(scene),
        TSV(1.0, beam_mas=SCALE).value(scene.env),
    )
    with pytest.raises(TypeError, match="not an Image"):
        TSV(1.0, path="star", beam_mas=SCALE).value(scene)


def test_image_priors_cover_every_image():
    scene = System(
        star=PointSource(),
        disk=_image(np.ones((NPIX, NPIX))),
        outer=System(ring=_image(np.ones((8, 8)))),
    )
    priors = image_priors(scene)
    assert set(priors) == {"disk.log_brightness", "outer.ring.log_brightness"}
    assert priors["outer.ring.log_brightness"].event_shape == (8, 8)
    with pytest.raises(ValueError, match="no Image"):
        image_priors(PointSource())


def test_nyquist_pixel_scale():
    longest = float(np.max(np.hypot(DATA.u, DATA.v)))
    expected = 4.3e-6 / (2 * longest) / (onp.pi / 180 / 3600 / 1000)
    assert 60.0 < expected < 90.0  # λ / 2B for B of about 6 m
    assert np.isclose(nyquist_pixel_scale(DATA), expected, rtol=1e-3)
    assert np.isclose(nyquist_pixel_scale([DATA, DATA]), expected, rtol=1e-3)


def test_translation_leaves_disco_data_unchanged():
    # DISCO phases are insensitive to shifts, and amplitudes too: rolling
    # an image by a pixel (away from its edges) changes nothing.
    blob = gaussian_blob(NPIX, SCALE, 12.0)
    image, rolled = _image(blob), _image(np.roll(blob, 1, axis=1))
    shifted = DATA.model(rolled) - DATA.model(image)
    assert np.max(np.abs(shifted)) < 0.1 * float(DATA.d_vis[0])  # float32
    assert (
        np.max(np.abs(np.angle(image.model(DATA.u, DATA.v, DATA.wavel))))
        < 1e-4
    )
    shift = np.angle(rolled.model(DATA.u, DATA.v, DATA.wavel))
    assert np.max(np.abs(shift)) > 0.05  # the raw phases do move


def test_centroid_prior_centres_an_image_only_fit():
    truth = _image(gaussian_blob(NPIX, SCALE, 25.0))
    data = DATA.with_model(truth, key=jax.random.PRNGKey(2))
    start = _image(gaussian_blob(NPIX, SCALE, 40.0, dra=30.0, ddec=-20.0))
    result = fit(
        start,
        image_priors(start),
        data,
        [TSV(1e3, beam_mas=SCALE), Centroid(1.0)],
        method="lm",
    )
    assert np.all(np.abs(Centroid(1.0).centroid(result.model)) < 3.0)


def test_a_star_anchors_the_image_position():
    # With an analytic star at the origin, an off-centre blob is recovered
    # in place without any centroid prior.
    truth = System(
        star=PointSource(),
        env=_image(
            gaussian_blob(NPIX, SCALE, 20.0, dra=36.0, ddec=24.0), flux=0.2
        ),
    )
    data = DATA.with_model(truth, key=jax.random.PRNGKey(3))
    start = System(
        star=PointSource(),
        env=Image.from_model(GaussianDisk(40.0), NPIX, SCALE, flux=0.2),
    )
    result = fit(
        start,
        image_priors(start),
        data,
        [TSV(1e3, path="env", beam_mas=SCALE)],
        method="lm",
    )
    centroid = Centroid(1.0, path="env").centroid(result.model)
    assert np.allclose(centroid, np.array([36.0, 24.0]), atol=6.0)


def test_l_curve_trades_chi2_against_the_penalty():
    truth = System(
        star=PointSource(),
        env=_image(gaussian_blob(NPIX, SCALE, 20.0, dra=24.0), flux=0.2),
    )
    data = DATA.with_model(truth, key=jax.random.PRNGKey(4))
    start = System(
        star=PointSource(), env=_image(np.ones((NPIX, NPIX)), flux=0.2)
    )
    curve = l_curve(
        start,
        image_priors(start),
        data,
        TSV(1.0, path="env", beam_mas=SCALE),
        [1e1, 1e3, 1e5],
        method="lm",
    )
    assert list(curve.weights) == [1e5, 1e3, 1e1]
    assert np.all(np.diff(curve.chi2) <= 1e-3 * curve.chi2[:-1])  # falls
    assert np.all(np.diff(curve.penalty) >= 0.0)  # rises
    assert curve.ndata == data.n_independent  # the merge scale of corner()


def _starlet_like_curve(scale_at_1e4=1.0):
    # w/n from 3.2 down to 3e-5; χ² falls gently and the penalty rises gently at
    # the weak end, as in the starlet sweep of virgil#802.
    w = onp.geomspace(10**0.5, 10**-4.5, 11)
    t = onp.log10(w)
    chi2 = 100 * (1 + 10.0 ** (1.5 * onp.clip(t + 0.5, 0, None)))
    chi2 = chi2 * (1 + 0.001 * (t + 5.0))
    penalty = 10.0 ** (-0.02 * (t + 0.5)) / (
        1 + 4 * 10.0 ** (2 * onp.clip(t + 0.5, None, 0))
    )
    penalty[onp.argmin(abs(w - 1e-4))] *= scale_at_1e4
    return LCurve(w, chi2, chi2 / 100, penalty, [], ndata=100)


def _without(curve, drop):
    keep = onp.setdiff1d(onp.arange(len(curve.weights)), drop)
    return LCurve(
        curve.weights[keep],
        curve.chi2[keep],
        curve.chi2_red[keep],
        curve.penalty[keep],
        [],
        ndata=curve.ndata,
    )


def test_corner_ignores_fits_with_out_of_order_penalty():
    # virgil#802: a weak-end fit with a penalty 9% out of line made the
    # curvature there beat the true corner, which sits at w = 0.316.
    clean = _starlet_like_curve()
    assert onp.all(onp.diff(clean.penalty) >= 0.0)
    assert onp.all(onp.diff(clean.chi2) <= 0.0)
    assert onp.isclose(clean.corner(), 10**-0.5)
    bad = _starlet_like_curve(0.91)
    assert onp.isclose(bad.corner(), 10**-0.5), (
        f"corner {bad.corner():.4g}; weights {bad.weights}, "
        f"chi2 {bad.chi2}, penalty {bad.penalty}"
    )


def test_corner_drops_only_the_inverted_fit():
    # One early-stopped fit must not remove the good fits it crosses: the
    # corner of the damaged sweep is that of the sweep without the bad fit.
    # Fit 3 sits next to the corner (index 2) and crosses fits 0-2.
    clean = _starlet_like_curve()
    for index in (3, 9):
        bad = _starlet_like_curve()
        bad.penalty[index] = 0.05
        assert bad.corner() == _without(bad, [index]).corner()
    assert onp.isclose(_without(clean, [9]).corner(), 10**-0.5)


def test_corner_drops_an_ambiguous_inverted_pair():
    # [.., 2, 1, 3, ..]: penalty order cannot say which of the pair is
    # wrong, so neither is kept.
    curve = _starlet_like_curve()
    curve.penalty[4], curve.penalty[5] = curve.penalty[5], curve.penalty[4]
    assert curve.corner() == _without(curve, [4, 5]).corner()


def test_corner_raises_when_too_few_fits_are_in_order():
    w = onp.array([1.0, 0.1, 0.01])
    curve = LCurve(
        w,
        onp.array([3.0, 2.0, 1.0]),
        onp.ones(3),
        onp.array([2.0, 1.0, 3.0]),
        [],
    )
    with pytest.raises(ValueError, match="at least three"):
        curve.corner()


def _curve_from_turns(angles_deg, length=0.3, ndata=100):
    # A curve (ln chi2, ln penalty) whose segments have the given directions
    # (degrees; 90-180 keeps chi2 falling and the penalty rising), weights
    # falling by a decade per fit. Angles that fall turn clockwise.
    steps = length * onp.array(
        [[onp.cos(a), onp.sin(a)] for a in onp.radians(angles_deg)]
    )
    xy = onp.cumsum(onp.vstack([[onp.log(1000.0), 0.0], steps]), axis=0)
    chi2, penalty = onp.exp(xy[:, 0]), onp.exp(xy[:, 1])
    w = 10.0 ** -onp.arange(len(chi2), dtype=float)
    return LCurve(w, chi2, chi2 / ndata, penalty, [], ndata=ndata)


def test_corner_counts_only_clockwise_turns():
    # Turns at fits 1-4 are 0, +55 (counterclockwise), -25 (clockwise), 0
    # degrees: the sharper counterclockwise wiggle at fit 2 must not win.
    curve = _curve_from_turns([120, 120, 175, 150, 150])
    assert curve.corner() == curve.weights[3]


def test_corner_raises_when_no_turn_is_clockwise():
    curve = _curve_from_turns([100, 120, 150, 175])
    with pytest.raises(ValueError, match="no clockwise turn"):
        curve.corner()


def test_corner_raises_when_the_order_filter_leaves_nothing():
    # Penalties [2, 1, 4, 3] have two equal-length longest runs per fit.
    w = onp.array([1e3, 1e2, 1e1, 1e0])
    chi2 = onp.array([40.0, 30.0, 20.0, 10.0])
    curve = LCurve(w, chi2, chi2, onp.array([2.0, 1.0, 4.0, 3.0]), [])
    with pytest.raises(ValueError, match="order filter left 0 of 4"):
        curve.corner()


def test_corner_does_not_depend_on_the_order_of_the_fits():
    clean = _starlet_like_curve()
    shuffled = LCurve(
        clean.weights[::-1],
        clean.chi2[::-1],
        clean.chi2_red[::-1],
        clean.penalty[::-1],
        [],
        ndata=clean.ndata,
    )
    assert shuffled.corner() == clean.corner()


def test_corner_ignores_a_stalled_weak_end():
    # virgil#802, CI run 47618039989: a monotone sweep whose last fits barely
    # move gave a corner at the stalled end (index 9, curvature 202) instead of
    # at index 3 (curvature 29).
    chi2 = onp.array(
        [468.5466, 278.99692, 247.6036, 242.89, 238.79889, 236.16547]
        + [234.5957, 233.6821, 233.21361, 233.21303, 233.21254]
    )
    penalty = onp.array(
        [1.3381081, 1.4060416, 1.4412979, 1.4611459, 1.5254093, 1.6305007]
        + [1.8666625, 2.231015, 2.7667983, 2.7688959, 2.7745411]
    )
    w = onp.logspace(0, -5, 11)
    for ndata in (100, 233, 1000, 10000):
        curve = LCurve(w, chi2, chi2 / ndata, penalty, [], ndata=ndata)
        assert curve.corner() == w[3], f"N={ndata}: {curve.corner()}"


def test_corner_merges_stuck_fits():
    # A known L plus three fits stuck at the weak end with 1e-7 jitter.
    w = onp.logspace(3, -3, 13)
    t = onp.log10(w)
    chi2 = 100.0 * (1.0 + 10.0 ** onp.clip(t, 0, None))
    penalty = 1.0 + 10.0 ** onp.clip(-t, 0, None)
    reference = LCurve(w, chi2, chi2 / 100, penalty, [], ndata=100).corner()
    jitter = 1e-7 * onp.array([1.0, -2.0, 3.0])
    stuck = 1e-3 * 10.0 ** -onp.arange(1, 4)
    wide = onp.concatenate([w, w[-1] * stuck / stuck[0] * 0.1])
    chi2_all = onp.concatenate([chi2, chi2[-1] * (1.0 + jitter)])
    penalty_all = onp.concatenate(
        [penalty, penalty[-1] * (1.0 + 1e-7 * onp.arange(1, 4))]
    )
    curve = LCurve(wide, chi2_all, chi2_all / 100, penalty_all, [], ndata=100)
    assert curve.corner() == reference


def test_corner_merges_fits_closer_than_one_data_point():
    # Errors too small by 10: chi2 is about 100 N, so the tail fits sit
    # 1e-3 apart in ln chi2, far inside 1/N for N = 100. The corner is at 1e-2
    # when ndata is given; with min chi2 standing in for N, the merge radius is
    # 1e-4 and the stalled end makes the corner (1e-5).
    w = onp.logspace(0, -7, 8)
    chi2 = 1e4 * onp.array([4, 2, 1.2, 1.05, 1.0, 0.9985, 0.9984, 0.9970])
    penalty = onp.array([1, 1.05, 1.15, 1.6, 3.0, 3.0003, 3.006, 3.0062])
    with_n = LCurve(w, chi2, chi2 / 100, penalty, [], ndata=100)
    assert with_n.corner() == w[2]
    assert LCurve(w, chi2, chi2 / 100, penalty, []).corner() == w[5]


def test_corner_and_discrepancy_on_a_known_curve():
    # An "L": chi2 falls fast as w drops to 1, then flattens; the penalty
    # grows slowly, then fast.
    w = np.logspace(3, -3, 13)
    t = np.log10(w)
    chi2 = 100.0 * (1.0 + 10.0 ** np.clip(t, 0, None))
    penalty = 1.0 + 10.0 ** np.clip(-t, 0, None)
    curve = LCurve(w, chi2, chi2 / 100.0, penalty, [])
    assert 0.1 <= curve.corner() <= 10.0
    assert np.isclose(curve.discrepancy(target=11.0), 10.0, rtol=0.05)
    assert curve.discrepancy(target=0.5) is None
    # With two datasets, the worse-fitted one decides.
    joint = LCurve(
        w, chi2, np.stack([chi2 / 100.0, chi2 / 200.0], axis=1), penalty, []
    )
    assert np.isclose(joint.discrepancy(target=11.0), 10.0, rtol=0.05)


def _ring_of_baselines(radius_m, n=36, stretch=1.0):
    angle = onp.linspace(0.0, onp.pi, n, endpoint=False)
    u, v = radius_m * onp.cos(angle) * stretch, radius_m * onp.sin(angle)
    return OIData(
        {
            "u": u,
            "v": v,
            "wavel": 4.8e-6,
            "vis": onp.ones(n),
            "d_vis": onp.full(n, 0.01),
            "phi": onp.zeros(n),
            "d_phi": onp.full(n, 0.1),
        }
    )


def test_beam_of_a_ring_of_baselines_is_round_and_about_lambda_over_b():
    result = beam(_ring_of_baselines(6.0))
    b = 6.0 / 4.8e-6 * onp.pi / 180 / 3600 / 1000  # cycles per mas
    expected = 2 * onp.sqrt(2 * onp.log(2)) / (onp.pi * onp.sqrt(2) * b)
    assert np.isclose(result.major_mas, expected, rtol=1e-3)
    assert np.isclose(result.minor_mas, expected, rtol=1e-3)


def test_beam_is_long_across_the_long_baselines():
    # Baselines stretched East-West resolve finely East-West, so the beam's
    # major axis points North-South (PA 0 or 180).
    result = beam(_ring_of_baselines(4.0, stretch=2.0))
    assert result.major_mas > 1.5 * result.minor_mas
    assert min(result.pa_deg, 180.0 - result.pa_deg) < 1.0


def test_plot_model_draws_the_beam_in_the_lower_left():
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    plot_model(
        _image(np.ones((NPIX, NPIX))),
        fov_mas=NPIX * SCALE,
        npix=NPIX,
        ax=ax,
        beam=Beam(60.0, 30.0, 45.0),
    )
    (patch,) = ax.patches
    x, y = patch.center
    assert x > 0 and y < 0  # East (displayed left) and South (bottom)
    assert np.isclose(patch.width, 60.0) and np.isclose(patch.angle, 45.0)
    plt.close(fig)


def _point(npix=21):
    return np.zeros((npix, npix)).at[npix // 2, npix // 2].set(1.0)


def test_convolve_beam_keeps_flux_and_centre():
    smooth = convolve_beam(_point(), 1.0, Beam(4.0, 2.0, 30.0))
    assert np.isclose(smooth.sum(), 1.0, atol=1e-5)
    assert np.unravel_index(np.argmax(smooth), smooth.shape) == (10, 10)
    assert np.allclose(smooth, smooth[::-1, ::-1], atol=1e-7)  # unshifted


def test_convolve_beam_follows_north_to_east_pa():
    # Row 0 is North and column 0 is East. A beam at PA 45° spreads a
    # point to the North-East (up-left) and South-West, not North-West.
    smooth = convolve_beam(_point(), 1.0, Beam(6.0, 1.0, 45.0))
    assert smooth[8, 8] > 10 * smooth[8, 12]  # NE vs NW
    assert np.isclose(smooth[8, 8], smooth[12, 12])  # NE = SW
    # At PA 0° it spreads North-South (along a column).
    smooth = convolve_beam(_point(), 1.0, Beam(6.0, 1.0, 0.0))
    assert smooth[7, 10] > 10 * smooth[10, 7]


def test_convolve_beam_widths_are_the_fwhms():
    # Major axis East-West (PA 90°): the row's second moment is the major
    # axis's variance, and the column's the minor axis's.
    smooth = onp.asarray(convolve_beam(_point(41), 0.5, Beam(6.0, 3.0, 90.0)))
    offsets = (onp.arange(41) - 20) * 0.5
    sigma_per_fwhm = 1.0 / (2.0 * onp.sqrt(2.0 * onp.log(2.0)))
    across_row, down_column = smooth.sum(axis=0), smooth.sum(axis=1)
    assert np.isclose(
        onp.sqrt(across_row @ offsets**2), 6.0 * sigma_per_fwhm, rtol=1e-3
    )
    assert np.isclose(
        onp.sqrt(down_column @ offsets**2), 3.0 * sigma_per_fwhm, rtol=1e-3
    )


@pytest.mark.parametrize("npix", [48, 49])
def test_convolve_beam_of_a_gaussian_adds_variances(npix):
    # Even and odd grids: a round beam of FWHM f turns a Gaussian of σ into
    # one of √(σ² + (f / 2.355)²), in place. The field reaches 6σ, so
    # little flux is lost over the edge.
    fwhm, sigma, scale = 3.0, 1.5, 0.5
    sigma_beam = fwhm / (2.0 * onp.sqrt(2.0 * onp.log(2.0)))
    fov = npix * scale
    smooth = convolve_beam(
        GaussianDisk(sigma).render(npix, fov), scale, Beam(fwhm, fwhm, 0.0)
    )
    wider = GaussianDisk(onp.hypot(sigma, sigma_beam)).render(npix, fov)
    assert np.allclose(smooth, wider, atol=1e-4 * wider.max())


def test_convolve_beam_promotes_integer_images():
    # An integer or boolean image must not truncate the Gaussian kernel.
    point = _point()
    b = Beam(4.0, 2.0, 30.0)
    expected = convolve_beam(point, 1.0, b)
    for image in (point.astype(int), point.astype(bool)):
        smooth = convolve_beam(image, 1.0, b)
        assert np.issubdtype(smooth.dtype, np.floating)
        assert np.allclose(smooth, expected)


@pytest.mark.parametrize(
    "image, scale, b, match",
    [
        (np.ones((5, 5)), 1.0, Beam(2.0, 0.0, 0.0), "FWHMs"),
        (np.ones((5, 5)), 1.0, Beam(np.inf, 1.0, 0.0), "FWHMs"),
        (np.ones((5, 5)), 1.0, Beam(2.0, 1.0, np.nan), "PA"),
        (np.ones((5, 5)), 0.0, Beam(2.0, 1.0, 0.0), "pixel_scale"),
        (np.ones((5, 5)), np.nan, Beam(2.0, 1.0, 0.0), "pixel_scale"),
        (np.ones(5), 1.0, Beam(2.0, 1.0, 0.0), "2D"),
    ],
)
def test_convolve_beam_rejects_bad_geometry_and_images(image, scale, b, match):
    with pytest.raises(ValueError, match=match):
        convolve_beam(image, scale, b)


def test_plot_model_convolve_shows_the_convolved_image():
    import matplotlib.pyplot as plt

    disk = GaussianDisk(1.0)
    b = Beam(4.0, 2.0, 30.0)
    fig, ax = plt.subplots()
    plot_model(disk, fov_mas=16.0, npix=32, ax=ax, beam=b, convolve=True)
    expected = convolve_beam(disk.render(32, 16.0), 0.5, b)
    assert onp.allclose(ax.images[0].get_array().filled(), expected)
    with pytest.raises(ValueError, match="beam"):
        plot_model(disk, fov_mas=16.0, npix=32, ax=ax, convolve=True)
    plt.close(fig)


def test_field_of_view_is_at_most_500_mas_or_lambda_over_b_min():
    # A ring of 6 m baselines measures nothing larger than λ/B ~ 165 mas.
    assert np.isclose(
        field_of_view(_ring_of_baselines(6.0)),
        4.8e-6 / 6.0 / (onp.pi / 180 / 3600 / 1000),
        rtol=1e-3,
    )
    assert field_of_view(DATA) == 500.0  # AMI-like data reach much further


def test_starting_image_is_sized_from_the_data():
    truth = System(star=PointSource(), env=GaussianDisk(120.0, flux=0.1))
    data = DATA.with_model(truth, key=jax.random.PRNGKey(5))
    start = starting_image(data)
    env = start.env
    assert isinstance(start.star, PointSource) and isinstance(env, Image)
    assert np.isclose(env.flux, 0.1, rtol=0.1)
    fov = env.log_brightness.shape[0] * env.pixel_scale_mas
    assert fov >= 6 * 2.3548 * 120.0 * 0.8
    assert env.pixel_scale_mas <= nyquist_pixel_scale(data) / 4 + 1e-9
    # Without a star, the result is the Image alone.
    alone = starting_image(DATA.with_model(GaussianDisk(120.0)), star=False)
    assert isinstance(alone, Image)


def test_dirty_image_finds_a_companion_once_the_star_is_removed():
    scene = System(
        star=PointSource(), comp=PointSource(flux=0.1, dra=200.0, ddec=120.0)
    )
    data = DATA.with_model(scene)
    dirty = dirty_image(data, 64, 20.0, flux_ratio=0.1)
    row, col = np.unravel_index(np.argmax(dirty), dirty.shape)
    assert (
        abs(row - (31.5 - 120 / 20)) <= 1 and abs(col - (31.5 - 200 / 20)) <= 1
    )


def test_removing_the_star_leaves_no_residual_point_at_the_centre():
    # DISCO data are normalized on the shortest baselines, where a resolved
    # ring makes |V| < 1. Subtracting the best-fitting point source keeps
    # the star's residual small, although 1/flux_ratio amplifies any error.
    from virgil.scenes import ring

    image = ring(64, 20.0, radius_mas=240.0, width_mas=36.0, inc_deg=50.0)
    scene = System(
        star=PointSource(), dust=Image.from_brightness(image, 20.0, flux=0.05)
    )
    dirty = onp.asarray(
        dirty_image(DATA.with_model(scene), 64, 20.0, flux_ratio=0.05)
    )
    centre = dirty[30:34, 30:34].mean()
    on_ring = dirty[onp.asarray(image) > 0.5 * float(image.max())].mean()
    assert abs(centre) < 0.2 * on_ring


def test_dirty_image_uses_absolute_phases_and_refuses_closure_phases():
    rng = onp.random.default_rng(6)
    u, v = rng.uniform(-6.0, 6.0, (2, 200))
    point = PointSource(dra=-110.0, ddec=70.0)  # on a pixel centre
    cvis = onp.asarray(point.model(u, v, 4.8e-6))
    data = OIData(
        {
            "u": u,
            "v": v,
            "wavel": 4.8e-6,
            "vis": onp.abs(cvis),
            "d_vis": onp.full(200, 0.01),
            "phi": onp.angle(cvis),
            "d_phi": onp.full(200, 0.01),
            "v2_flag": False,
            "cp_flag": False,
        }
    )
    dirty = dirty_image(data, 32, 20.0)
    row, col = np.unravel_index(np.argmax(dirty), dirty.shape)
    assert (row, col) == (12, 21)  # 15.5 - 70 / 20, 15.5 + 110 / 20
    assert np.isclose(dirty.max(), 1.0, atol=0.05)
    from virgil.coverage import nrm_oidata

    with pytest.raises(ValueError, match="complex visibilities"):
        dirty_image(nrm_oidata(), 32, 20.0)


def test_a_dirty_start_is_a_positive_image():
    truth = System(
        star=PointSource(),
        env=_image(gaussian_blob(NPIX, SCALE, 40.0, dra=30.0), flux=0.1),
    )
    data = DATA.with_model(truth, key=jax.random.PRNGKey(7))
    start = starting_image(data, start="dirty")
    assert np.all(start.env.brightness > 0.0)
    moments = starting_image(data)
    assert start.env.log_brightness.shape == moments.env.log_brightness.shape


@pytest.mark.filterwarnings("ignore:fit\\(method=:RuntimeWarning")
@pytest.mark.parametrize(
    "regularizers, method",
    [
        (lambda v: [TSV(1e2, beam_mas=SCALE), Centroid(v)], "lm"),
        (
            lambda v: [
                TV(1e2, epsilon=v * 1e-3, beam_mas=SCALE),
                Centroid(5.0),
            ],
            "lbfgs",
        ),
        (lambda v: [StarletL1(1.0, epsilon=v * 1e-3)], "lbfgs"),
        (lambda v: [LogSum(1e-3, epsilon=v * 1e-3)], "lbfgs"),
    ],
)
def test_new_centroid_widths_and_tv_smoothing_do_not_recompile(
    regularizers, method
):
    # sigma_mas and epsilon are arrays, like weight, so they are traced:
    # a new value reuses the fit's compilation. As Python floats they were
    # static, and every value recompiled the whole fit.
    truth = _image(gaussian_blob(NPIX, SCALE, 25.0))
    data = DATA.with_model(truth, key=jax.random.PRNGKey(4))
    start = _image(np.ones((NPIX, NPIX)) / NPIX**2)
    priors = image_priors(start)

    def run(value):
        fit(
            start,
            priors,
            data,
            regularizers(value),
            method=method,
            max_steps=5,
        )

    run(5.0)
    with count_compiles() as compiles:
        run(7.0)
    assert not compiles


def test_dirty_image_in_chunks_matches_the_dense_synthesis(monkeypatch):
    # The chunked sum equals the all-samples einsum it replaced, whatever
    # the chunk size (including one that leaves a short last chunk).
    from virgil import imaging
    from virgil._utils import mas2rad

    rng = onp.random.default_rng(7)
    u, v = rng.uniform(-6.0, 6.0, (2, 203))
    cvis = onp.asarray(PointSource(dra=-50.0, ddec=30.0).model(u, v, 4.8e-6))
    data = OIData(
        {
            "u": u,
            "v": v,
            "wavel": 4.8e-6,
            "vis": onp.abs(cvis),
            "d_vis": onp.full(203, 0.01),
            "phi": onp.angle(cvis),
            "d_phi": onp.full(203, 0.01),
            "v2_flag": False,
            "cp_flag": False,
        }
    )
    npix, scale = 24, 20.0
    offsets = onp.asarray(imaging.pixel_offsets(npix, scale))
    fu, fv = u / 4.8e-6 * mas2rad, v / 4.8e-6 * mas2rad
    cols = onp.exp(2j * onp.pi * onp.outer(fu, offsets))
    rows = onp.exp(2j * onp.pi * onp.outer(fv, offsets))
    dense = onp.real(onp.einsum("k,kr,kc->rc", cvis, rows, cols)) / 203
    for batch in (1, 50, 203, 4096):
        monkeypatch.setattr(imaging, "_DIRTY_BATCH", batch)
        got = onp.asarray(dirty_image(data, npix, scale))
        onp.testing.assert_allclose(got, dense, rtol=1e-5, atol=1e-6)


def test_a_dirty_start_padded_beyond_the_field_keeps_the_natural_block():
    truth = System(
        star=PointSource(),
        env=_image(gaussian_blob(NPIX, SCALE, 40.0, dra=30.0), flux=0.1),
    )
    data = DATA.with_model(truth, key=jax.random.PRNGKey(7))
    natural = starting_image(data, start="dirty")
    n = natural.env.log_brightness.shape[0]
    wide = starting_image(
        data, start="dirty", pad_to_mas=3.0 * n * natural.env.pixel_scale_mas
    )
    m = wide.env.log_brightness.shape[0]
    assert m >= 3 * n and (m - n) % 2 == 0
    margin = (m - n) // 2
    centre = wide.env.log_brightness[margin : margin + n, margin : margin + n]
    assert np.allclose(centre, natural.env.log_brightness, atol=1e-6)


def _non_pixel_prior_scene(n=8):
    from virgil.fields import GaussianField

    field = GaussianField(onp.zeros((n, n)), 1.5, 24.0)
    scene = System(star=PointSource(), env=Image(field, SCALE, flux=0.3))
    return scene, DATA.with_model(scene, key=jax.random.PRNGKey(9))


# The fit stops after 5 steps, short of the MAP, so its draws do misfit; the
# test checks the evidence algebra and the draws' shape.
@pytest.mark.filterwarnings("ignore:The Laplace draws misfit")
def test_evidence_and_laplace_account_for_non_pixel_priors():
    import numpyro.distributions as dist

    from virgil.imaging import error_scale, laplace_samples, log_evidence
    from virgil.likelihood import whitened_residuals

    n = 8
    scene, data = _non_pixel_prior_scene(n)
    base_priors = image_priors(scene)
    full_priors = base_priors | {"env.flux": dist.LogUniform(1e-3, 10.0)}
    result = fit(scene, full_priors, data, max_steps=5)

    ev_fixed = float(log_evidence(result, data, priors=base_priors))
    ev_free = float(log_evidence(result, data, priors=full_priors))
    # Freeing env.flux under a wide LogUniform prior adds an Occam penalty.
    assert ev_free < ev_fixed
    # Pin the exact Laplace formula (-½χ² - L - ½|z|² + log π(f̂) + ½ log det 2πΣ)
    # against an explicit full-block Hessian H = diag(I_k, 0) + JᵀJ in float64.
    with jax.enable_x64(True):
        m64 = jax.tree_util.tree_map(
            lambda x: (
                np.asarray(x, np.float64)
                if hasattr(x, "dtype")
                and onp.issubdtype(x.dtype, onp.floating)
                else x
            ),
            result.model,
        )
        d64 = jax.tree_util.tree_map(
            lambda x: (
                np.asarray(x, np.float64)
                if hasattr(x, "dtype")
                and onp.issubdtype(x.dtype, onp.floating)
                else x
            ),
            data,
        )
        z0 = m64.get("env.log_brightness.latent").reshape(-1)
        f0 = np.asarray([m64.get("env.flux")], np.float64)
        theta0 = np.concatenate([z0, f0])

        def resid_zf(theta):
            m = m64.set(
                ["env.log_brightness.latent", "env.flux"],
                [theta[: n * n].reshape(n, n), theta[n * n]],
            )
            return whitened_residuals(m, d64)

        r0 = onp.asarray(resid_zf(theta0), float)
        jac = onp.asarray(jax.jacfwd(resid_zf)(theta0), float)
    prior_prec = onp.diag([1.0] * (n * n) + [0.0])
    # LogUniform is fitted in log f without its density: the MAP is the
    # likelihood's mode, so the prior precision in f is 0.
    hess = prior_prec + jac.T @ jac
    with jax.enable_x64(True):
        log_pi_f = float(
            full_priors["env.flux"].log_prob(np.float64(float(f0[0])))
        )
    expected_ev_free = (
        ev_fixed
        + 0.5
        * float(
            onp.linalg.slogdet(
                onp.eye(n * n) + jac[:, : n * n].T @ jac[:, : n * n]
            )[1]
        )
        + log_pi_f
        + 0.5 * float(onp.log(2.0 * onp.pi))
        - 0.5 * float(onp.linalg.slogdet(hess)[1])
    )
    assert ev_free == pytest.approx(expected_ev_free, rel=1e-10)
    scale_free = float(error_scale(result, data, priors=full_priors))
    beta = 1.0 / scale_free**2
    gamma_beta = float(
        onp.trace(
            onp.linalg.solve(
                prior_prec + beta * (jac.T @ jac), beta * (jac.T @ jac)
            )
        )
    )
    # The flat env.flux is re-solved with the scale (REML): the residual along
    # its column goes, which is not zero as the fit stopped short of the MAP.
    column = jac[:, n * n]
    r_flat = r0 - column * (column @ r0) / (column @ column)
    assert beta * float(r_flat @ r_flat) + gamma_beta == pytest.approx(
        float(data.n_independent), rel=1e-10
    )
    # Unit-rescaling invariance: scaling both star.flux and env.flux by 10
    # (with a 10x LogUniform prior on env.flux) leaves the evidence and
    # error_scale invariant.
    scaled_model = result.model.set(
        ["star.flux", "env.flux"],
        [10.0, 10.0 * float(result.model.env.flux)],
    )
    scaled_priors = base_priors | {"env.flux": dist.LogUniform(1e-2, 100.0)}
    assert float(
        log_evidence(scaled_model, data, priors=scaled_priors)
    ) == pytest.approx(ev_free, rel=1e-6)
    assert float(
        error_scale(scaled_model, data, priors=scaled_priors)
    ) == pytest.approx(scale_free, rel=1e-6)
    assert scale_free != pytest.approx(
        float(error_scale(result, data, priors=base_priors))
    )
    draws = laplace_samples(
        result, data, 6, jax.random.PRNGKey(0), priors=full_priors
    )
    assert draws["latents"].shape == (6, n, n) and onp.all(
        onp.isfinite(draws["latents"])
    )


def test_evidence_and_laplace_account_for_the_centroid_regularizer():
    from virgil.fields import GaussianField
    from virgil.imaging import error_scale, log_evidence
    from virgil.likelihood import whitened_residuals

    n = 8
    _, data = _non_pixel_prior_scene(n)
    # Probabilistic regularizer (Centroid) contributes to log_evidence:
    # check against explicit augmented residual and Jacobian in float64.
    reg = Centroid(5.0)
    img = Image(GaussianField(onp.zeros((n, n)), 1.5, 24.0), SCALE)
    fit_img = fit(img, image_priors(img), data, [reg], max_steps=5)
    ev_no_reg = float(log_evidence(fit_img, data, path=None))
    ev_reg = float(log_evidence(fit_img, data, path=None, regularizers=(reg,)))
    assert ev_reg < ev_no_reg
    with jax.enable_x64(True):
        im64 = jax.tree_util.tree_map(
            lambda x: (
                np.asarray(x, np.float64)
                if hasattr(x, "dtype")
                and onp.issubdtype(x.dtype, onp.floating)
                else x
            ),
            fit_img.model,
        )
        d64 = jax.tree_util.tree_map(
            lambda x: (
                np.asarray(x, np.float64)
                if hasattr(x, "dtype")
                and onp.issubdtype(x.dtype, onp.floating)
                else x
            ),
            data,
        )
        z_im = im64.get("log_brightness.latent").reshape(-1)

        def resid_c(z):
            m = im64.set("log_brightness.latent", z.reshape(n, n))
            return np.concatenate(
                [whitened_residuals(m, d64), reg.residuals(m)]
            )

        rc = onp.asarray(resid_c(z_im), float)
        jc = onp.asarray(jax.jacfwd(resid_c)(z_im), float)
    rc_data = rc[:-2]
    jc_data = jc[:-2]
    jc_reg = jc[-2:]
    expected_diff = -0.5 * float(rc @ rc - rc_data @ rc_data) - 0.5 * float(
        onp.linalg.slogdet(onp.eye(n * n) + jc.T @ jc)[1]
        - onp.linalg.slogdet(onp.eye(n * n) + jc_data.T @ jc_data)[1]
    )
    assert (ev_reg - ev_no_reg) == pytest.approx(expected_diff, rel=1e-10)
    scale_reg = float(
        error_scale(fit_img, data, path=None, regularizers=(reg,))
    )
    beta_reg = 1.0 / scale_reg**2
    gamma_reg = float(
        onp.trace(
            onp.linalg.solve(
                onp.eye(n * n)
                + jc_reg.T @ jc_reg
                + beta_reg * (jc_data.T @ jc_data),
                beta_reg * (jc_data.T @ jc_data),
            )
        )
    )
    assert beta_reg * float(rc_data @ rc_data) + gamma_reg == pytest.approx(
        float(data.n_independent), rel=1e-10
    )


def _tiny_gp_scene():
    """A 1×2 latent field plus a free envelope flux: three parameters."""
    import numpyro.distributions as dist

    from virgil.coverage import vlti_oidata
    from virgil.fields import GaussianField

    def scene(latent):
        field = GaussianField(latent, 1.0, 12.0)
        return System(star=PointSource(), env=Image(field, 6.0, flux=3.0))

    template = vlti_oidata(
        hour_angles_h=(-1.0, 1.0),
        wavelengths_m=[3.5e-6],
        sigma_v2=0.03,
        sigma_cp_deg=3.0,
    )
    data = template.with_model(
        scene(onp.array([[0.8, -0.5]])), key=jax.random.PRNGKey(1)
    )
    model = scene(onp.zeros((1, 2)))
    priors = image_priors(model) | {"env.flux": dist.LogUniform(1e-2, 1e2)}
    return fit(model, priors, data, max_steps=200), data, priors


def test_log_evidence_matches_numerical_integration_with_a_free_flux():
    from scipy.integrate import trapezoid

    from virgil._precision import cast_tree, run_in
    from virgil.imaging import _log_norm, log_evidence
    from virgil.likelihood import whitened_residuals

    result, data, priors = _tiny_gp_scene()
    laplace = float(log_evidence(result, data, priors=priors))
    paths = ["env.log_brightness.latent", "env.flux"]
    with run_in("float64"):
        model, data64 = cast_tree((result.model, data), "float64")

        def chi2(theta):
            m = model.set(paths, [theta[:2].reshape(1, 2), np.exp(theta[2])])
            return np.sum(whitened_residuals(m, data64) ** 2)

        def neg_log_post(theta):
            return 0.5 * chi2(theta) + 0.5 * np.sum(theta[:2] ** 2)

        z = onp.asarray(model.get(paths[0]), float).ravel()
        theta0 = np.array([z[0], z[1], onp.log(float(model.get(paths[1])))])
        # Grid: ±8 posterior standard deviations in (z, log flux) about the MAP.
        sd = onp.sqrt(
            onp.diag(
                onp.linalg.inv(onp.asarray(jax.hessian(neg_log_post)(theta0)))
            )
        )
        axes = [
            onp.linspace(theta0[i] - 8 * sd[i], theta0[i] + 8 * sd[i], 21)
            for i in range(3)
        ]
        cube = onp.meshgrid(*axes, indexing="ij")
        points = np.asarray(onp.stack([c.ravel() for c in cube], 1))
        chi2s = onp.asarray(jax.vmap(chi2)(points)).reshape(cube[0].shape)
        log_norm = _log_norm(model, data64)
    low, high = 1e-2, 1e2
    # N(z; 0, I) × LogUniform(f) df, with df = f d(log f).
    log_prior = (
        -0.5 * (cube[0] ** 2 + cube[1] ** 2)
        - onp.log(2.0 * onp.pi)
        - onp.log(onp.log(high / low))
    )
    log_integrand = -0.5 * chi2s - log_norm + log_prior
    shift = log_integrand.max()
    integral = onp.exp(log_integrand - shift)
    for axis, x in reversed(list(enumerate(axes))):
        integral = trapezoid(integral, x, axis=axis)
    exact = shift + float(onp.log(integral))
    # The Laplace error is the posterior's non-Gaussianity: 0.012 nats here.
    # Putting the flux in the unit-Gaussian latents instead gives 1.9 nats off.
    assert laplace == pytest.approx(exact, abs=0.05)


def test_laplace_samples_have_the_marginal_covariance_of_the_full_hessian():
    from virgil.imaging import laplace_samples
    from virgil.likelihood import whitened_residuals

    result, data, priors = _tiny_gp_scene()
    paths = ["env.log_brightness.latent", "env.flux"]
    with jax.enable_x64(True):
        model = result.model

        def residuals(theta):
            m = model.set(paths, [theta[:2].reshape(1, 2), theta[2]])
            return whitened_residuals(m, data)

        z = onp.asarray(model.get(paths[0]), float).ravel()
        theta0 = np.array([z[0], z[1], float(model.get(paths[1]))])
        jac = onp.asarray(jax.jacfwd(residuals)(theta0), float)
    hessian = onp.diag([1.0, 1.0, 0.0]) + jac.T @ jac
    marginal = onp.linalg.inv(hessian)[:2, :2]
    conditional = onp.linalg.inv(hessian[:2, :2])
    n = 40000
    out = laplace_samples(
        result, data, n, jax.random.PRNGKey(0), priors=priors
    )
    draws = onp.asarray(out["latents"]).reshape(n, 2)
    # The draws' mean χ² is the MAP's plus tr(J H⁻¹ Jᵀ), with the flux in H.
    gamma = onp.trace(jac @ onp.linalg.solve(hessian, jac.T))
    chi2 = out["chi2"]
    onp.testing.assert_allclose(
        chi2.mean(),
        out["chi2_map"] + gamma,
        atol=5 * chi2.std() / onp.sqrt(n),
    )
    sample = onp.cov(draws.T)
    # The sampling error of a variance is √(2/n) = 0.7%; the flux's
    # correlation with the field moves the variance by 4.5%.
    onp.testing.assert_allclose(
        onp.diag(sample), onp.diag(marginal), rtol=0.025
    )
    assert abs(sample[1, 1] / conditional[1, 1] - 1.0) > 0.025


def _dense_evidence(result, data, paths, precision, log_prior):
    """Laplace evidence from an explicit dense float64 Hessian JᵀJ + Λ."""
    from virgil.imaging import _log_norm
    from virgil.likelihood import whitened_residuals

    with jax.enable_x64(True):
        m = jax.tree_util.tree_map(
            lambda x: (
                np.asarray(x, np.float64)
                if hasattr(x, "dtype")
                and onp.issubdtype(x.dtype, onp.floating)
                else x
            ),
            result.model,
        )
        d = jax.tree_util.tree_map(
            lambda x: (
                np.asarray(x, np.float64)
                if hasattr(x, "dtype")
                and onp.issubdtype(x.dtype, onp.floating)
                else x
            ),
            data,
        )
        shapes = [onp.shape(m.get(p)) for p in paths]
        sizes = [int(onp.prod(s)) for s in shapes]
        theta0 = np.concatenate([np.ravel(m.get(p)) for p in paths])

        def resid(theta):
            parts = np.split(theta, onp.cumsum(sizes)[:-1])
            return whitened_residuals(
                m.set(paths, [x.reshape(s) for x, s in zip(parts, shapes)]), d
            )

        r = onp.asarray(resid(theta0), float)
        jac = onp.asarray(jax.jacfwd(resid)(theta0), float)
        log_norm = _log_norm(m, d)
    z = onp.asarray(m.get(paths[0]), float).ravel()
    hess = jac.T @ jac + precision
    return (
        -0.5 * float(r @ r)
        - log_norm
        - 0.5 * float(z @ z)
        + log_prior
        + 0.5 * (len(theta0) - z.size) * onp.log(2.0 * onp.pi)
        - 0.5 * onp.linalg.slogdet(hess)[1],
        onp.linalg.inv(hess),
    )


def test_log_evidence_adds_the_prior_precision_of_scene_parameters():
    import numpyro.distributions as dist

    from virgil.imaging import log_evidence

    result, data, priors = _tiny_gp_scene()
    base = {k: v for k, v in priors.items() if k != "env.flux"}
    paths = ["env.log_brightness.latent", "env.flux"]
    f0 = float(result.model.env.flux)
    flat = base | {"env.flux": dist.Uniform(0.0, 100.0)}
    ev_flat = float(log_evidence(result, data, priors=flat))
    with jax.enable_x64(True):
        log_flat = float(flat["env.flux"].log_prob(np.float64(f0)))
    dense, cov = _dense_evidence(
        result, data, paths, onp.diag([1.0, 1.0, 0.0]), log_flat
    )
    # All priors flat: the Hessian block is JᵀJ alone, as before.
    assert ev_flat == pytest.approx(dense, rel=1e-10)

    # One Normal(mu, sigma): ln Z drops by its log density over the flat one
    # and by the rank-one term -½ ln(1 + sd_flat²/σ²).
    sd_flat2 = cov[2, 2]
    mu, sigma = f0 + 0.3, 0.5
    normal = base | {"env.flux": dist.Normal(mu, sigma)}
    ev_normal = float(log_evidence(result, data, priors=normal))
    with jax.enable_x64(True):
        log_normal = float(dist.Normal(mu, sigma).log_prob(np.float64(f0)))
    expected = (
        ev_flat
        + (log_normal - log_flat)
        - 0.5 * onp.log(1.0 + sd_flat2 / sigma**2)
    )
    assert ev_normal == pytest.approx(expected, rel=1e-8)


def test_log_evidence_is_finite_for_a_prior_constrained_parameter():
    import numpyro.distributions as dist

    from virgil.imaging import log_evidence

    result, data, priors = _tiny_gp_scene()
    base = {k: v for k, v in priors.items() if k != "env.flux"}
    # The scene is normalized, so star.flux and env.flux enter only through
    # their ratio: with flat priors the Hessian block is singular (before the
    # fix, ln Z = -inf or noise); Normal priors regularize it.
    sigma = 0.7
    paths = ["env.log_brightness.latent", "star.flux", "env.flux"]
    f_star, f_env = float(result.model.star.flux), float(result.model.env.flux)
    pri = {
        "star.flux": dist.Normal(f_star + 0.1, sigma),
        "env.flux": dist.Normal(f_env - 0.2, sigma),
    }
    ev = float(log_evidence(result, data, priors=base | pri))
    with jax.enable_x64(True):
        log_prior = sum(
            float(pri[p].log_prob(np.float64(float(result.model.get(p)))))
            for p in pri
        )
    dense, _ = _dense_evidence(
        result,
        data,
        paths,
        onp.diag([1.0, 1.0, sigma**-2, sigma**-2]),
        log_prior,
    )
    assert onp.isfinite(ev)
    assert ev == pytest.approx(dense, rel=1e-8)


def test_corner_skips_a_fit_that_did_not_converge():
    # I5: an uncertified fit at its step or time limit (converged=False) is out
    # of the sweep, like a non-finite one.
    curve = _curve_from_turns([120, 120, 175, 150, 150])
    assert curve.corner() == curve.weights[3]

    class Fit:
        def __init__(self, converged):
            self.info = {"converged": converged}

    flags = [True, True, True, False, True, True]
    marked = LCurve(
        curve.weights,
        curve.chi2,
        curve.chi2_red,
        curve.penalty,
        [Fit(c) for c in flags],
        ndata=curve.ndata,
    )
    assert marked.corner() == _without(curve, [3]).corner()
    assert marked.corner() != curve.weights[3]


def test_the_flat_start_is_flat_and_needs_complex_visibilities():
    truth = System(
        star=PointSource(),
        env=_image(gaussian_blob(NPIX, SCALE, 40.0, dra=30.0), flux=0.1),
    )
    data = DATA.with_model(truth, key=jax.random.PRNGKey(7))
    start = starting_image(data, start="flat")
    brightness = onp.asarray(start.env.brightness)
    assert onp.allclose(brightness, brightness.flat[0])
    assert brightness.shape == starting_image(data).env.brightness.shape
    from virgil.coverage import nrm_oidata

    with pytest.raises(ValueError, match="complex visibilities"):
        starting_image(nrm_oidata(), start="flat")
    with pytest.raises(ValueError, match="'moments', 'dirty' or 'flat'"):
        starting_image(data, start="nope")


# Level 2 and newton_polish. A radio √ image with fixed calibration is data
# linear in the pixel fluxes, so the loss, its gradient and its Hessian can be
# written out here from the visibilities of single pixels.

_NR, _WR = 8, 0.3  # pixels a side; entropy weight
_FREQ, _SIG = 22e9, 0.01


def _sqrt_image(fluxes, flux=1.0):
    return LinearImage(
        np.sqrt(fluxes), 3.0, parametrization="sqrt", reference_flux=flux
    )


@pytest.fixture
def radio_mem():
    """``(image, priors, kw, regs, dense)``: a disc seen by 80 baselines, and
    ``dense(f) -> (loss, gradient, Hessian)`` in the pixel fluxes ``f``."""
    with jax.enable_x64(True):
        rng = onp.random.default_rng(101)
        u, v = rng.uniform(-2e7, 2e7, (2, 80))
        wavel = 299792458.0 / _FREQ
        yy, xx = onp.mgrid[:_NR, :_NR] - (_NR - 1) / 2
        disc = (xx**2 + yy**2 < 7.0).astype(float)
        image = _sqrt_image(onp.full((_NR, _NR), 1.0 / _NR**2))
        # model() takes baselines in metres, the data in wavelengths
        uv = np.asarray(u * wavel), np.asarray(v * wavel), wavel
        noise = rng.standard_normal(80) + 1j * rng.standard_normal(80)
        vis = onp.asarray(_sqrt_image(disc / disc.sum()).model(*uv))
        data = radio.ComplexVisData.from_arrays(
            u,
            v,
            vis + _SIG * noise,
            onp.full(80, _SIG**-2),
            onp.full(80, _FREQ),
        )
        nuisance = radio.CalibrationNuisance(
            data,
            gains=False,
            offsets=False,
            sigmas=False,
            alpha=False,
            fit_flux=False,
        )
        term = data.term(
            lambda values: image.set("pixels", values["pixels"]), nuisance
        )
        A = onp.stack(
            [
                onp.asarray(_sqrt_image(e.reshape(_NR, _NR)).model(*uv))
                for e in onp.eye(_NR**2)
            ],
            axis=1,
        )
        y = vis + _SIG * noise
        q = 1.0 / _NR**2

        def dense(f):
            r = (A @ f - y) / _SIG
            entropy = onp.sum(f * onp.log(f / q) - f + q)
            loss = 0.5 * onp.vdot(r, r).real + _WR * entropy
            grad = (A.conj().T @ r).real / _SIG + _WR * onp.log(f / q)
            hess = (A.conj().T @ A).real / _SIG**2 + onp.diag(_WR / f)
            return loss, grad, hess

        kw = dict(likelihoods=[term])
        yield image, image_priors(image), kw, [MaxEntropy(_WR)], dense


def _dense_decrement(dense, pixels):
    f = onp.asarray(pixels, float).ravel() ** 2
    _, g, H = dense(f)
    return 0.5 * g @ onp.linalg.solve(H, g)


def test_level_2_bounds_the_dense_newton_decrement(radio_mem):
    image, priors, kw, regs, dense = radio_mem
    for seed, spread in [(1, 0.3), (2, 3.0)]:
        jitter = onp.random.default_rng(seed).normal(0.0, spread, (_NR, _NR))
        pixels = np.asarray(onp.exp(0.5 * jitter) / _NR)
        hand = FitResult(image, {"pixels": pixels}, {})
        report = kkt_report(hand, priors, (), regs, level=2, **kw)
        exact = _dense_decrement(dense, pixels)
        assert report["level"] == 2 and report["level2_reason"] is None
        # rigorous above; CG stops with the residual's share below 0.1 eps.
        # limit: rounding: n eps cond(M), cond < 1e6
        assert exact * (1 - 1e-8) <= report["decrement_upper"]
        assert report["decrement_upper"] <= exact * (1 + 1e-8) + 5e-4
        assert not report["certified"]  # far from the optimum


def test_newton_polish_reaches_level_2(radio_mem):
    image, priors, kw, regs, dense = radio_mem
    with pytest.warns(RuntimeWarning, match="certificate failed"):
        rough = fit(
            image, priors, (), regs, method="lbfgsb", max_steps=3, **kw
        )
    start = onp.array(rough.values["pixels"])
    info = dict(rough.info)
    before = kkt_report(rough, priors, (), regs, level=2, **kw)
    assert not before["certified"]

    out = newton_polish(rough, priors, (), regs, **kw)

    pixels = out.values["pixels"]
    cert = out.info["certificate"]
    assert out.info["converged"] and out.info["stop"] is None
    assert cert["certified"] and cert["level"] == 2
    # limit: science: the pre-registered Level 2 gate, in nats
    assert _dense_decrement(dense, pixels) <= 0.005
    assert pixels.dtype == onp.float64 and out.info["steps"] > 0
    # the input is left as it was
    onp.testing.assert_array_equal(rough.values["pixels"], start)
    assert rough.info.keys() == info.keys()
    loss = [dense(onp.ravel(p).astype(float) ** 2)[0] for p in (start, pixels)]
    assert loss[1] < loss[0]
    # limit: rounding: the same sum over 80 visibilities and 64 pixels
    assert out.info["loss"] == pytest.approx(loss[1], rel=1e-9)


@pytest.mark.parametrize(
    "stop, limits",
    [
        ("limit", {"max_steps": 1}),
        ("time", {"time_limit": 0.0}),
        ("stalled", {}),
    ],
)
def test_newton_polish_returns_what_it_could_not_converge(
    radio_mem, monkeypatch, stop, limits
):
    image, priors, kw, regs, _ = radio_mem
    if stop == "stalled":  # a solver that can take no step

        def stuck(value_and_grad, hvp, f, **unused):
            return types.SimpleNamespace(f=f, steps=0, reason="stalled")

        monkeypatch.setattr("virgil.imaging.newton_cg", stuck)
    flat = FitResult(image, {"pixels": image.pixels}, {})
    with pytest.warns(
        UserWarning, match=f"did not converge \\({stop}\\)"
    ) as w:
        out = newton_polish(flat, priors, (), regs, **limits, **kw)
    assert ("raise max_steps" in str(w[0].message)) == (stop == "limit")
    assert not out.info["converged"] and out.info["stop"] == stop
    assert out.info["steps"] == (1 if stop == "limit" else 0)
    assert not out.info["certificate"]["certified"]


def test_level_2_refuses_what_level_1_passes(radio_mem):
    image, priors, kw, regs, dense = radio_mem
    flat = FitResult(image, {"pixels": image.pixels}, {})
    best = newton_polish(flat, priors, (), regs, **kw)
    f = onp.asarray(best.values["pixels"], float).ravel() ** 2
    # off the optimum by a fraction of each pixel's data-only sigma
    sigma = 1 / onp.sqrt(onp.diag(dense(f)[2]) - _WR / f.sum() / f)
    step = 0.025 * sigma * onp.random.default_rng(101).choice([-1, 1], f.size)
    moved = f + onp.where(f > 5 * onp.abs(step), step, 0.0)
    pixels = np.asarray(onp.sqrt(moved).reshape(_NR, _NR))
    near = FitResult(image, {"pixels": pixels}, {})

    first = kkt_report(near, priors, (), regs, **kw)
    assert first["certified"] and first["z_max"] <= Z_TOL
    second = kkt_report(near, priors, (), regs, level=2, **kw)
    # limit: science: the Level 2 criterion itself, half of Z_TOL squared
    assert second["decrement_upper"] > LEVEL2_NATS
    assert not second["certified"] and not second["converged"]


def test_level_2_says_when_its_bound_is_loose(radio_mem, monkeypatch):
    image, priors, kw, regs, _ = radio_mem
    flat = FitResult(image, {"pixels": image.pixels}, {})
    assert (
        kkt_report(flat, priors, (), regs, level=2, **kw)["level2_reason"]
        is None
    )
    monkeypatch.setattr("virgil.imaging._L2_CG_ITERS", 3)
    report = kkt_report(flat, priors, (), regs, level=2, **kw)
    assert "iteration limit" in report["level2_reason"]
    assert onp.isfinite(report["decrement_upper"]) and not report["certified"]


@pytest.mark.parametrize("value", [onp.nan, 0.0, 1e200])
def test_level_2_reports_a_point_with_no_loss(radio_mem, value):
    image, priors, kw, regs, _ = radio_mem
    hand = FitResult(image, {"pixels": np.full((_NR, _NR), value)}, {})
    report = kkt_report(hand, priors, (), regs, level=2, **kw)
    assert report["decrement_upper"] == onp.inf and not report["converged"]
    assert report["level2_reason"] and report["level"] == 2


@pytest.mark.parametrize(
    "regularizers, match",
    [
        ([TSV(1.0, beam_mas=10.0)], "lone MaxEntropy"),
        ([MaxEntropy(1.0), TSV(1.0, beam_mas=10.0)], "lone MaxEntropy"),
        ([MaxEntropy(1.0, smoothed=True)], "smoothed"),
    ],
)
def test_level_2_says_why_it_cannot_bound(radio_mem, regularizers, match):
    """A report is never refused or left without a number; the polish raises."""
    image, priors, kw, _, _ = radio_mem
    hand = FitResult(image, {"pixels": image.pixels}, {})
    report = kkt_report(hand, priors, (), regularizers, level=2, **kw)
    assert report["decrement_upper"] == onp.inf and not report["certified"]
    assert match in report["level2_reason"]
    with pytest.raises(ValueError, match=match):
        newton_polish(hand, priors, (), regularizers, **kw)


def test_level_2_needs_a_sqrt_image():
    start = Image(np.zeros((6, 6)), pixel_scale_mas=SCALE)
    hand = FitResult(start, {"log_brightness": start.log_brightness}, {})
    priors, regs = image_priors(start), [MaxEntropy(1.0)]
    report = kkt_report(hand, priors, DATA, regs, level=2)
    assert report["decrement_upper"] == onp.inf and not report["certified"]
    assert "sqrt" in report["level2_reason"]
    with pytest.raises(ValueError, match="sqrt"):
        newton_polish(hand, priors, DATA, regs)


def test_polish_difference_form_matches_the_loss(radio_mem):
    """For quadratic data the polish sums ``g_ref·δ + ½ δᵀHδ``; it equals the
    change of the loss written out from the visibilities."""
    image, priors, kw, regs, dense = radio_mem
    hand = FitResult(image, {"pixels": image.pixels}, {})
    rng = onp.random.default_rng(5)
    with jax.enable_x64(True):
        a, b = rng.uniform(0.2, 2.0, (2, _NR**2)) / _NR**2
        setup = _polish_setup(hand, priors, (), regs, None, kw["likelihoods"])
        assert setup.options == {"line_search": "quadratic"}
        change = float(setup.value_and_grad(b, setup.context(a))[0])
        data_term = lambda f: dense(f)[0] - _WR * onp.sum(  # noqa: E731
            f * onp.log(f * _NR**2) - f + 1.0 / _NR**2
        )
        # limit: rounding: the direct difference loses eps |loss| / |change|
        assert change == pytest.approx(data_term(b) - data_term(a), rel=1e-12)


def _disc(n):
    yy, xx = onp.mgrid[:n, :n] - (n - 1) / 2
    disc = (xx**2 + yy**2 < (n / 5) ** 2).astype(float)
    return disc / disc.sum()


def _weak_optical(n=32):
    """A disc round a star, AMI-like data: ``(model, priors, data, kw, regs)``."""

    def scene(pixels):
        env = LinearImage(
            pixels, 120.0 / n, parametrization="sqrt", reference_flux=0.5
        )
        return System(star=PointSource(), env=env)

    start = scene(onp.full((n, n), onp.sqrt(0.5) / n))
    data = OIData(ami_grid_record(pitch_m=1.0)).with_model(
        scene(onp.sqrt(0.5 * _disc(n))),
        key=jax.random.PRNGKey(101),
        noise_scale=1.0,
    )
    return start, image_priors(start), data, {}, [MaxEntropy(1e-4, path="env")]


def _weak_radio(n=32):
    """A disc seen by 600 baselines, with a `CalibrationNuisance` term."""

    def image(pixels):
        return LinearImage(
            pixels, 24.0 / n, parametrization="sqrt", reference_flux=1.0
        )

    rng = onp.random.default_rng(101)
    u, v = rng.uniform(-3e7, 3e7, (2, 600))
    wavel = 299792458.0 / _FREQ
    clean = image(onp.sqrt(_disc(n))).model(
        np.asarray(u * wavel), np.asarray(v * wavel), wavel
    )
    noise = rng.standard_normal(600) + 1j * rng.standard_normal(600)
    data = radio.ComplexVisData.from_arrays(
        u,
        v,
        onp.asarray(clean) + 0.005 * noise,
        onp.full(600, 0.005**-2),
        onp.full(600, _FREQ),
    )
    nuisance = radio.CalibrationNuisance(
        data,
        gains=False,
        offsets=False,
        sigmas=False,
        alpha=False,
        fit_flux=False,
    )
    start = image(onp.full((n, n), 1.0 / n))

    def model(**values):
        return start.set("pixels", values["pixels"])

    term = data.term(lambda values: model(**values), nuisance)
    priors = {**image_priors(start), **nuisance.priors()}
    init = {"pixels": onp.asarray(start.pixels), **nuisance.defaults()}
    kw = {"likelihoods": [term], "init": init}
    return model, priors, (), kw, [MaxEntropy(0.1)]


@pytest.mark.integration
# radio is cut off early: run out, it stops too close to Level 2 to test
@pytest.mark.parametrize(
    "make, lbfgsb_steps", [(_weak_optical, 20000), (_weak_radio, 10000)]
)
def test_newton_polish_certifies_what_lbfgsb_left(make, lbfgsb_steps):
    """MEM on 32² pixels at weights weak for L-BFGS-B."""
    with jax.enable_x64(True):
        model, priors, data, kw, regs = make()
        result = fit(
            model,
            priors,
            data,
            regs,
            method="lbfgsb",
            max_steps=lbfgsb_steps,
            certify=False,
            **kw,
        )
        kw.pop("init", None)
        if result.info["function_model"]:
            result = dataclasses.replace(result, model=model)
        before = kkt_report(result, priors, data, regs, level=2, **kw)
        assert not before["certified"]
        out = newton_polish(result, priors, data, regs, max_steps=1000, **kw)
        cert = out.info["certificate"]
        assert out.info["converged"], (out.info["stop"], cert)
        # limit: measured: lifting zero pixels adds 4e-9 nats; slack 1e-6
        assert out.info["loss"] <= result.info["loss"] + 1e-6
        chi2 = cert["chi2_red_raw"]
        if chi2 is None:  # the data are in the likelihood term
            term = kw["likelihoods"][0]
            chi2 = float(onp.mean(onp.asarray(term(out.values)) ** 2))
        print(f"{out.info['steps']} steps, raw chi2/N {chi2:.3f}")


def test_level_2_refuses_a_unit_sum_image():
    """The penalty is not convex in the total flux, so neither can bound."""
    start = LinearImage(
        np.full((6, 6), 1.0 / 6),
        SCALE,
        parametrization="sqrt",
        regularize_unit_sum=True,
    )
    priors, regs = image_priors(start), [MaxEntropy(1.0)]
    hand = FitResult(start, {"pixels": start.pixels}, {})
    report = kkt_report(hand, priors, DATA, regs, level=2)
    assert report["decrement_upper"] == onp.inf and not report["certified"]
    assert "regularize_unit_sum" in report["level2_reason"]
    with pytest.raises(ValueError, match="regularize_unit_sum"):
        newton_polish(hand, priors, DATA, regs)
