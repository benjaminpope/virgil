"""CLEAN of complex visibilities: point source, Gaussians, beam, weighting."""

import warnings

import numpy as onp
import pytest

from virgil._utils import mas2rad
from virgil.radio import ComplexVisData
from virgil.radio_clean import (
    _auto_mask,
    _gaussian,
    _minor_cycle,
    clean,
    fit_beam,
    restore,
)

S = 40.0  # mas per pixel
N = 97
C = (N - 1) / 2


def _uv(n=3000, umax=1.2e6, seed=0):
    rng = onp.random.default_rng(seed)
    r = umax * onp.sqrt(rng.uniform(0.02, 1.0, n))
    t = rng.uniform(0, 2 * onp.pi, n)
    return r * onp.cos(t), r * onp.sin(t)


def _vis(u, v, sources, blobs=()):
    """Point sources (flux, row, col) and circular Gaussians (flux, row,
    col, FWHM in pixels); V = Σ F exp(-2πi(u dra + v ddec))."""
    out = onp.zeros(len(u), complex)
    for flux, row, col in sources:
        dra, ddec = (C - col) * S * mas2rad, (C - row) * S * mas2rad
        out += flux * onp.exp(-2j * onp.pi * (u * dra + v * ddec))
    for flux, row, col, fwhm in blobs:
        dra, ddec = (C - col) * S * mas2rad, (C - row) * S * mas2rad
        t = fwhm * S * mas2rad
        taper = onp.exp(
            -((onp.pi * t) ** 2) * (u**2 + v**2) / (4 * onp.log(2))
        )
        out += flux * taper * onp.exp(-2j * onp.pi * (u * dra + v * ddec))
    return out


def _data(sources, blobs=(), seed=0):
    u, v = _uv(seed=seed)
    return ComplexVisData.from_arrays(
        u, v, _vis(u, v, sources, blobs), 1.0, 230e9
    )


@pytest.mark.parametrize("n", [96, 97])
@pytest.mark.parametrize("pa", [0.0, 30.0, 100.0, 165.0])
def test_fit_beam_recovers_a_gaussian(n, pa):
    psf = _gaussian((n, n), ((n - 1) / 2, (n - 1) / 2), 9.0, 5.0, pa)
    bmaj, bmin, pa_fit = fit_beam(psf, 2.0)
    assert bmaj == pytest.approx(18.0, rel=0.02)
    assert bmin == pytest.approx(10.0, rel=0.02)
    assert abs((pa_fit - pa + 90) % 180 - 90) < 1.0


def test_fit_beam_position_angle_from_explicit_sky_arithmetic():
    # elongated 30 deg East of North, built from (east, north) directly
    rr, cc = onp.indices((N, N), dtype=float)
    east, north = C - cc, C - rr  # column 0 is East, row 0 is North
    pa = onp.deg2rad(30.0)
    along = east * onp.sin(pa) + north * onp.cos(pa)
    across = east * onp.cos(pa) - north * onp.sin(pa)
    psf = onp.exp(-4 * onp.log(2) * ((along / 9.0) ** 2 + (across / 5.0) ** 2))
    assert fit_beam(psf, 1.0)[2] == pytest.approx(30.0, abs=1.0)
    # north-south baselines only: the beam is long in the East direction
    u = onp.zeros(40)
    v = onp.linspace(-3e5, 3e5, 40)
    one = ComplexVisData.from_arrays(u, v, onp.ones(40, complex), 1.0, 230e9)
    res = clean(one, N, S, niter=0)
    assert abs(res.beam[2] - 90.0) < 5.0


def test_point_source_is_recovered():
    data = _data([(2.0, C + 5, C - 7)])
    res = clean(data, N, S, niter=400, threshold=1e-3)
    assert res.stop == "threshold"
    row, col = onp.unravel_index(onp.argmax(res.model), res.model.shape)
    assert (row, col) == (C + 5, C - 7)
    assert res.model.sum() == pytest.approx(2.0, rel=0.02)
    assert res.image.max() == pytest.approx(2.0, rel=0.03)
    assert onp.abs(res.residual).max() < 1e-3
    assert res.psf[int(C), int(C)] == pytest.approx(1.0)
    # the model's visibilities reproduce the data
    miss = onp.asarray(data.vis) - res.model_visibilities(data)
    assert onp.abs(miss).max() < 5e-3


def test_two_sources_with_a_negative_residual_sidelobe_cleaned():
    data = _data([(1.0, C - 10, C + 12), (0.4, C + 14, C - 3)])
    res = clean(data, N, S, niter=2000, threshold=2e-3, cycleniter=100)
    assert res.history[-1]["peak_residual"] < 2e-3
    assert len(res.history) > 2  # several Cotton-Schwab major cycles
    assert res.model.sum() == pytest.approx(1.4, rel=0.03)


def test_multiscale_recovers_an_extended_source():
    blob = (1.0, C - 4, C + 6, 10.0)
    data = _data([], [blob])
    ms = clean(
        data,
        N,
        S,
        deconvolver="multiscale",
        scales_mas=[m * S for m in (0, 5, 10, 20)],
        niter=1500,
        threshold=3e-4,
    )
    hog = clean(data, N, S, niter=1500, threshold=3e-4)
    assert ms.model.sum() == pytest.approx(1.0, rel=0.05)
    # one extended component replaces many points: fewer iterations, and a
    # model that is smoother than the Hogbom point model
    assert ms.iterations < hog.iterations
    peak = ms.image[int(C - 4), int(C + 6)]
    assert peak == pytest.approx(_restored_peak(ms.beam), rel=0.1)


def _restored_peak(beam):
    """Peak (Jy/beam) of the unit-flux 10-pixel Gaussian seen with ``beam``:
    the beam area over the area of the blob convolved with it."""
    a2 = (10.0 * S) ** 2
    return beam[0] * beam[1] / (a2 + beam[0] * beam[1])


def test_weighting_and_taper_change_the_beam():
    data = _data([(1.0, C, C)])
    beams = {}
    for name, kw in {
        "natural": dict(weighting="natural"),
        "uniform": dict(weighting="uniform"),
        "taper": dict(weighting="natural", uvtaper=(400.0, 300.0, 20.0)),
    }.items():
        beams[name] = clean(data, N, S, niter=0, **kw).beam
    assert beams["uniform"][0] < beams["natural"][0]
    assert beams["taper"][0] > beams["natural"][0]
    assert beams["taper"][0] > beams["taper"][1]
    # a taper of FWHM t widens a Gaussian beam b towards √(b² + t²) (the
    # PSF is not Gaussian, so the fitted lobe falls a little short)
    b = beams["natural"]
    assert beams["taper"][0] == pytest.approx(onp.hypot(b[0], 400.0), rel=0.25)
    assert beams["taper"][2] == pytest.approx(20.0, abs=2.0)


def test_taper_beam_peaks_at_one_and_matches_dirty_beam():
    data = _data([(1.0, C, C)])
    res = clean(data, N, S, niter=0, uvtaper=300.0)
    ref = data.dirty_beam(N, S, uvtaper=300.0)
    onp.testing.assert_allclose(res.psf, ref, atol=2e-6)  # measured 7.4e-7
    assert ref[int(C), int(C)] == pytest.approx(1.0)


def test_auto_mask_finds_the_source_and_nsigma_stops():
    data = _data([(1.0, C - 6, C + 8)])
    rng = onp.random.default_rng(1)
    noise = 0.02 * (
        rng.normal(size=data.vis.shape) + 1j * rng.normal(size=data.vis.shape)
    )
    data = ComplexVisData.from_arrays(
        data.u, data.v, onp.asarray(data.vis) + noise, 1.0, 230e9
    )
    res = clean(data, N, S, niter=500, usemask="auto-multithresh", nsigma=3.0)
    assert res.mask[int(C - 6), int(C + 8)]
    assert res.mask.sum() < 0.2 * N * N
    assert res.model.sum() == pytest.approx(1.0, rel=0.05)
    assert res.stop == "nsigma"


def test_auto_mask_seeds_the_peak_when_the_psf_sidelobe_is_high():
    # sidelobethreshold x sidelobe x peak = 1.8 x the peak: the rule alone
    # selects nothing, and clean() used to stop at once with no_progress
    rng = onp.random.default_rng(3)
    resid = _gaussian(
        (N, N), (C - 5, C + 7), 6.0, 6.0, 0.0
    ) + 0.01 * rng.normal(size=(N, N))
    mask = _auto_mask(resid, 5.0, 0.6, 3.0, 5.0, 1.5)
    assert mask[int(C - 5), int(C + 7)] and 0 < mask.sum() < 0.2 * N * N


def test_user_mask_limits_components():
    data = _data([(1.0, C - 6, C + 8), (1.0, C + 10, C - 10)])
    mask = onp.zeros((N, N), bool)
    mask[int(C - 12) : int(C), int(C + 2) : int(C + 14)] = True
    res = clean(data, N, S, niter=200, mask=mask)
    assert onp.all(res.model[~mask] == 0)
    assert res.model.sum() == pytest.approx(1.0, rel=0.1)


def test_restoring_beam_and_stop_codes():
    data = _data([(1.0, C, C)])
    res = clean(data, N, S, niter=5, restoringbeam=(300.0, 250.0, 10.0))
    assert res.beam == (300.0, 250.0, 10.0)
    assert res.stop == "niter" and res.iterations == 5


def test_write_fits_header_and_orientation(tmp_path):
    from astropy.io import fits
    from astropy.wcs import WCS

    row, col = int(C - 6), int(C + 8)  # North and West of the centre
    data = _data([(1.0, row, col)])
    res = clean(data, N, S, niter=300, threshold=1e-3)
    res.write_fits(tmp_path / "t", ra_deg=10.0, dec_deg=-30.0, freq_hz=230e9)
    hdul = fits.open(tmp_path / "t.image.fits")
    hdr = hdul[0].header
    assert hdr["BUNIT"] == "Jy/beam"
    assert hdr["BMAJ"] * 3.6e6 == pytest.approx(res.beam[0], rel=1e-5)
    assert hdr["RESTFRQ"] == 230e9
    assert fits.getheader(tmp_path / "t.model.fits")["BUNIT"] == "Jy/pixel"
    y, x = onp.unravel_index(onp.argmax(hdul[0].data), hdul[0].data.shape)
    ra, dec = WCS(hdr).all_pix2world([x], [y], 0)
    # col > centre is West (RA decreases), row < centre is North
    assert ra[0] < 10.0 and dec[0] > -30.0


def test_errors():
    data = _data([(1.0, C, C)])
    with pytest.raises(ValueError, match="odd"):
        clean(data, 96, S)
    with pytest.raises(ValueError, match="deconvolver"):
        clean(data, N, S, deconvolver="mtmfs")
    with pytest.raises(TypeError):
        clean(object(), N, S)


def test_off_axis_point_source_cleans_and_restores_to_its_true_pixel():
    """An off-axis point source cleaned on an odd grid restores to its true
    sky coordinates without a half-pixel shift (even grids are rejected)."""
    npix = 65
    c = 0.5 * (npix - 1)
    row_true, col_true = 20, 41
    dra_true = (c - col_true) * S
    ddec_true = (c - row_true) * S
    # restore alone has no shift on a single pixel component
    model = onp.zeros((npix, npix))
    model[row_true, col_true] = 1.5
    restored = restore(
        model, onp.zeros_like(model), (4.0 * S, 3.0 * S, 25.0), S
    )
    assert onp.unravel_index(onp.argmax(restored), restored.shape) == (
        row_true,
        col_true,
    )
    assert restored[row_true, col_true] == pytest.approx(1.5, rel=1e-12)
    # the full clean: the centroid of the cleaned component
    u, v = _uv(seed=4)
    vis = 1.5 * onp.exp(
        -2j * onp.pi * (u * dra_true + v * ddec_true) * mas2rad
    )
    data = ComplexVisData.from_arrays(u, v, vis, 1.0, 230e9)
    res = clean(data, npix, S, niter=400, threshold=1e-3)
    assert res.stop == "threshold"
    rr, cc = onp.indices((npix, npix), dtype=float)
    box = (onp.abs(rr - row_true) <= 4) & (onp.abs(cc - col_true) <= 4)
    w = onp.where(box, onp.maximum(res.image, 0.0), 0.0)
    assert abs(float(onp.sum(w * rr) / onp.sum(w)) - row_true) < 0.05
    assert abs(float(onp.sum(w * cc) / onp.sum(w)) - col_true) < 0.05


@pytest.mark.parametrize("n", [128, 129])
def test_restore_keeps_a_component_on_its_pixel_on_even_and_odd_grids(n):
    # virgil audit 724#11.1: the kernel centre sat half a pixel off on even
    # grids, shifting the restored source by (0.5, 0.5) and losing ~4% peak
    model = onp.zeros((n, n))
    model[40, 50] = 1.0
    restored = restore(
        model, onp.zeros_like(model), (6.0 * S, 5.0 * S, 20.0), S
    )
    assert onp.unravel_index(onp.argmax(restored), restored.shape) == (40, 50)
    assert restored[40, 50] == pytest.approx(1.0, rel=1e-12)
    rr, cc = onp.indices(restored.shape, dtype=float)
    box = (onp.abs(rr - 40) <= 8) & (onp.abs(cc - 50) <= 8)
    w = onp.where(box, restored, 0.0)
    assert abs(float((w * rr).sum() / w.sum()) - 40) < 1e-6
    assert abs(float((w * cc).sum() / w.sum()) - 50) < 1e-6


def test_auto_mask_selects_nothing_on_a_source_free_noise_map():
    # virgil audit 727#4.1: the 0.5 x peak cap used to override the noise floor,
    # seeding masks on pure noise whenever the smoothed peak < 2 x noise x rms
    n_masked = []
    for seed in range(20):
        resid = onp.random.default_rng(seed).normal(size=(100, 100))
        n_masked.append(int(_auto_mask(resid, 3.0, 0.1, 3.0, 5.0, 1.5).sum()))
    assert n_masked == [0] * 20


def test_auto_mask_seeds_sources_when_the_residual_is_sidelobe_dominated():
    # sparse track: the MAD rms (0.06) is ~1000 x thermal and the median is
    # 0.11, so the beam-smoothed peak is only 2.7 x rms above the median, but
    # the residual's own peak is 7 x rms above it (Kepley et al. 2020 measure
    # the noise on the residual, plus the median)
    data = _sparse_track_data()
    res = clean(data, 65, 4.0, niter=0)
    beam_pix = onp.sqrt(res.beam[0] * res.beam[1]) / 4.0
    resid = onp.asarray(res.residual)
    mask = _auto_mask(resid, beam_pix, 0.015, 3.0, 5.0, 1.5)
    assert mask[onp.unravel_index(onp.argmax(resid), resid.shape)]
    # growth is above rms + median too: without the median the level (0.09) is
    # below the map median (0.11) and the mask percolates over most of the image
    assert mask.sum() < 0.15 * mask.size


@pytest.mark.parametrize("psf_sidelobe", [0.6, 1.0, 5.0])
def test_auto_mask_sidelobe_term_is_capped_at_half_the_peak(psf_sidelobe):
    # virgil#551 (a departure from Kepley et al. 2020 Eq. 1, which has no cap):
    # an uncapped sidelobe x psf_sidelobe >= 1 puts the seed above the peak and
    # masks nothing; capped, the brightest region is always seeded
    rng = onp.random.default_rng(3)
    resid = _gaussian(
        (N, N), (C - 5, C + 7), 6.0, 6.0, 0.0
    ) + 0.01 * rng.normal(size=(N, N))
    mask = _auto_mask(resid, 5.0, psf_sidelobe, 3.0, 5.0, 1.5)
    assert mask[int(C - 5), int(C + 7)]


def test_auto_mask_sidelobe_term_uses_the_absolute_peak():
    # Kepley et al. (2020) Eq. 1 uses |peakResidual|: a dominant negative
    # trough sets the sidelobe level, so a 0.2 positive blob (its sidelobe
    # confusion, 0.3 here) is not seeded
    rng = onp.random.default_rng(3)
    trough = -_gaussian((N, N), (C - 20, C - 20), 6.0, 6.0, 0.0)
    blob = 0.2 * _gaussian((N, N), (C + 15, C + 15), 6.0, 6.0, 0.0)
    resid = trough + blob + 0.005 * rng.normal(size=(N, N))
    mask = _auto_mask(resid, 5.0, 0.1, 3.0, 5.0, 1.5)
    assert not mask[int(C + 15), int(C + 15)]


def test_auto_mask_finds_a_source_on_a_negative_pedestal():
    rng = onp.random.default_rng(5)
    resid = (
        _gaussian((N, N), (C - 5, C + 7), 6.0, 6.0, 0.0)
        + 0.01 * rng.normal(size=(N, N))
        - 3.0
    )
    mask = _auto_mask(resid, 5.0, 0.1, 3.0, 5.0, 1.5)
    assert mask[int(C - 5), int(C + 7)] and mask.sum() < 0.2 * mask.size


@pytest.mark.parametrize("psf_sidelobe", [0.1, 0.6])
@pytest.mark.parametrize("offset", [-3.0, 3.0])
def test_auto_mask_seeds_sources_on_a_constant_residual_offset(
    offset, psf_sidelobe
):
    # Kepley et al. (2020) Eq. 4 adds the location (the median) to the seed
    # threshold, and |peak| is measured from it: interior and near-edge
    # sources stay seeded on a pedestal. (Growth is not exactly offset-
    # invariant: the zero-padded smoother turns the pedestal into a border.)
    rng = onp.random.default_rng(7)
    resid = (
        _gaussian((N, N), (C - 5, C + 7), 6.0, 6.0, 0.0)
        + 0.5 * _gaussian((N, N), (3.0, 4.0), 4.0, 4.0, 0.0)
        + 0.01 * rng.normal(size=(N, N))
    )
    mask = _auto_mask(resid + offset, 5.0, psf_sidelobe, 3.0, 5.0, 1.5)
    assert mask[int(C - 5), int(C + 7)] and mask[3, 4]


def test_auto_mask_keeps_a_seed_the_smoothed_residual_does_not_support():
    # a lone pixel above the seed threshold stays masked even when its beam-
    # smoothed value is below the growth threshold (low == noise)
    resid = 0.01 * onp.random.default_rng(2).normal(size=(N, N))
    resid[40, 40] = 1.0
    mask = _auto_mask(resid, 5.0, 0.1, 3.0, 5.0, 5.0)
    assert mask[40, 40]


@pytest.mark.parametrize(
    "nsigma, stop", [(5.0, "nsigma"), (3.0, "no_progress")]
)
def test_auto_mask_with_nothing_seeded_stops_at_the_floor_or_makes_no_progress(
    nsigma, stop
):
    # noise peaks reach ~4 rms: below the 5 rms seed threshold (nothing
    # seeded, whole-image peak tested), at or below an nsigma=5 floor but above
    # an nsigma=3 one
    u, v = _uv(seed=0)
    rng = onp.random.default_rng(1)
    vis = 0.02 * (rng.normal(size=u.size) + 1j * rng.normal(size=u.size))
    data = ComplexVisData.from_arrays(u, v, vis, 1.0, 230e9)
    res = clean(
        data, N, S, niter=100, nsigma=nsigma, usemask="auto-multithresh"
    )
    assert not res.mask.any() and res.iterations == 0
    assert res.stop == stop and len(res.history) == 1


def _sparse_track_data(n=65, scale=4.0):
    """300 baselines x 80 hour angles (a poor, sidelobe-ridden beam) and three
    point sources summing to 1 Jy, one near an edge (virgil#551)."""
    rng = onp.random.default_rng(1)
    bl = onp.exp(rng.uniform(onp.log(100), onp.log(1e4), (300, 2)))
    bl *= rng.choice([-1, 1], (300, 2))
    ha = onp.deg2rad(onp.linspace(-45, 45, 80))
    dec, lat = onp.deg2rad(-37), onp.deg2rad(-23)
    u = bl[:, :1] * onp.cos(ha) - bl[:, 1:] * onp.sin(lat) * onp.sin(ha)
    v = bl[:, :1] * onp.sin(dec) * onp.sin(ha) + bl[:, 1:] * (
        onp.sin(lat) * onp.sin(dec) * onp.cos(ha) + onp.cos(lat) * onp.cos(dec)
    )
    u, v = (u / 1.3e-3).ravel(), (v / 1.3e-3).ravel()
    c = (n - 1) / 2
    vis = onp.zeros(len(u), complex)
    for flux, row, col in [
        (0.5, c + 16, c - 13),
        (0.3, c - 21, c + 21),
        (0.2, c, c),
    ]:
        phase = u * (c - col) + v * (c - row)
        vis += flux * onp.exp(-2j * onp.pi * phase * scale * mas2rad)
    noise = 0.01 * (rng.normal(size=u.size) + 1j * rng.normal(size=u.size))
    return ComplexVisData.from_arrays(u, v, vis + noise, 1e4, 230e9)


def test_clean_converges_when_the_psf_reaches_beyond_half_the_image():
    # the PSF sidelobes are 0.13 at lags 32-48 pixels of a 65-pixel image; a PSF
    # window clipped at 32 left them in the minor-cycle residual and the
    # components ran away (virgil#551)
    data = _sparse_track_data()
    sigma = 1 / onp.sqrt(onp.sum(onp.asarray(data.weight)))
    res = clean(data, 65, 4.0, niter=3000, threshold=3 * sigma)
    peaks = [h["peak_residual"] for h in res.history]
    assert res.stop == "threshold"
    assert all(b < a for a, b in zip(peaks, peaks[1:]))
    # compact sources, so the total flux is constrained despite the missing
    # short spacings
    assert res.model.sum() == pytest.approx(1.0, abs=0.01)


def test_clean_stops_with_diverged_when_the_psf_window_is_too_small():
    data = _sparse_track_data()
    res = clean(data, 65, 4.0, niter=3000, threshold=1e-4, psfpatch=6)
    assert res.stop == "diverged"
    assert (
        res.history[-1]["peak_residual"] < 10 * res.history[0]["peak_residual"]
    )


def test_the_returned_psf_and_restoring_beam_stay_image_sized():
    # only the minor cycle's PSF is larger than the image
    data = _sparse_track_data()
    res = clean(data, 65, 4.0, niter=50, threshold=1e-3)
    assert res.psf.shape == res.residual.shape == (65, 65)
    assert res.beam == fit_beam(res.psf, 4.0)


def test_one_component_clears_the_whole_residual_with_the_full_window():
    # a corner source: the PSF window must reach the opposite corner
    n, c = 65, 32
    data = _sparse_track_data(n)
    w = data._imaging_weights(
        "natural", 0.5, 1 / (n * 4.0 * mas2rad), None, None, uvtaper=None
    )
    ones = onp.ones(len(data), complex)
    phase = (data.u + data.v) * 25 * 4.0 * mas2rad
    resid = data._adjoint(onp.exp(2j * onp.pi * phase), w, n, 4.0, 10**6)
    full = data._adjoint(ones, w, 2 * n - 1, 4.0, 10**6)
    kw = dict(
        scales=[0],
        mask=onp.ones((n, n), bool),
        gain=1.0,
        niter=5,
        threshold=1e-4,
        bias=0.6,
        patch=256,
    )
    _, used, _ = _minor_cycle(resid, full, **kw)
    assert used == 1
    # the image-sized PSF leaves the far sidelobes behind (virgil#551)
    _, used, _ = _minor_cycle(resid, full[c : c + n, c : c + n], **kw)
    assert used > 1


@pytest.mark.parametrize(
    "kw",
    [
        dict(
            deconvolver="multiscale",
            scales_mas=[0, 16, 48],
            usemask="auto-multithresh",
        ),
        dict(weighting="briggs", robust=0.0),
    ],
    ids=["multiscale-auto-multithresh", "briggs"],
)
def test_convergent_runs_are_not_stopped_as_diverged(kw):
    data = _sparse_track_data()
    sigma = 1 / onp.sqrt(onp.sum(onp.asarray(data.weight)))
    res = clean(data, 65, 4.0, niter=3000, threshold=3 * sigma, **kw)
    assert res.stop == "threshold"
    assert res.model.sum() == pytest.approx(1.0, abs=0.01)
    # each major cycle that was followed by a minor cycle says why it ended
    assert all(
        h["minor_stop"] in ("threshold", "diverged", "niter")
        for h in res.history[:-1]
    )


def test_the_minor_cycle_psf_agrees_with_the_image_sized_one():
    # the 2N - 1 PSF is the same adjoint on a bigger grid: peak at its centre,
    # equal to the image-sized PSF in the overlap to the NUFFT's accuracy
    n = 65
    data = _sparse_track_data(n)
    w = data._imaging_weights(
        "natural", 0.5, 1 / (n * 4.0 * mas2rad), None, None, uvtaper=None
    )
    ones = onp.ones(len(data), complex)
    small = data._adjoint(ones, w, n, 4.0, 10**6)
    large = data._adjoint(ones, w, 2 * n - 1, 4.0, 10**6)
    assert onp.unravel_index(large.argmax(), large.shape) == (n - 1, n - 1)
    overlap = large[n // 2 : n // 2 + n, n // 2 : n // 2 + n]
    assert onp.abs(overlap - small).max() < 7e-6  # measured 3.7e-6


def test_the_returned_psf_and_beam_match_stored_reference_values():
    # A regression pin, not an independent check: the values came from
    # clean() itself, before the minor cycle got its own PSF. Measured drift
    # on macOS is 0; ubuntu x64 CI differs by 4.5e-8 absolute on psf[10, 50]
    # (the NUFFT error is absolute against the unit peak, so the two PSF
    # elements are pinned with abs=1e-7; the sums and beam keep rel=1e-7).
    res = clean(_sparse_track_data(), 65, 4.0, niter=0)
    assert res.beam == pytest.approx(
        (49.0283201406404, 45.953434550067186, 130.89339973020668), rel=1e-7
    )
    assert res.psf.sum() == pytest.approx(570.4904774509284, rel=1e-7)
    assert (res.psf**2).sum() == pytest.approx(137.9294823556553, rel=1e-7)
    assert res.psf[32, 32] == pytest.approx(0.9999999550513774, abs=1e-7)
    assert res.psf[10, 50] == pytest.approx(0.11298123905795, abs=1e-7)


# ----------------------------------------------------------------------
# R1: seeding on a field-filling source (virgil#809), Kepley et al. Eq. 2
# ----------------------------------------------------------------------


def _field_filling_data(sig=0.01):
    """The sparse-track coverage and two Gaussians (14 and 8 pixels FWHM, 1 Jy
    in all) that fill the 65-pixel field: the MAD rms of the dirty image
    exceeds its own peak deviation, so nothing seeds."""
    d0 = _sparse_track_data()
    u, v = onp.asarray(d0.u), onp.asarray(d0.v)
    c, scale = 32, 4.0
    vis = onp.zeros(len(u), complex)
    for flux, row, col, fwhm in [(0.5, c, c, 14), (0.5, c - 6, c + 8, 8)]:
        t = fwhm * scale * mas2rad
        taper = onp.exp(
            -((onp.pi * t) ** 2) * (u**2 + v**2) / (4 * onp.log(2))
        )
        phase = (u * (c - col) + v * (c - row)) * scale * mas2rad
        vis += flux * taper * onp.exp(-2j * onp.pi * phase)
    rng = onp.random.default_rng(2)
    vis += sig * (rng.normal(size=u.size) + 1j * rng.normal(size=u.size))
    return ComplexVisData.from_arrays(u, v, vis, 1 / sig**2, 230e9)


def test_auto_mask_on_a_field_filling_source_warns_and_seeds_nothing():
    with pytest.warns(UserWarning, match="usemask='user'"):
        res = clean(
            _field_filling_data(),
            65,
            4.0,
            niter=3000,
            threshold=1e-3,
            usemask="auto-multithresh",
        )
    assert not res.mask.any() and res.stop == "no_progress"


def test_seed_fallback_cleans_a_field_filling_source():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = clean(
            _field_filling_data(),
            65,
            4.0,
            niter=3000,
            threshold=1e-3,
            usemask="auto-multithresh",
            seedfallback=True,
        )
    assert res.stop == "threshold"
    assert abs(res.model.sum() - 1.0) < 0.05


def test_seeded_fields_never_warn_or_fall_back_in_later_cycles():
    data = _sparse_track_data()
    out = []
    for fallback in (False, True):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            out.append(
                clean(
                    data,
                    65,
                    4.0,
                    niter=300,
                    usemask="auto-multithresh",
                    seedfallback=fallback,
                )
            )
    assert len(out[0].history) > 1 and out[0].mask.any()
    assert onp.array_equal(out[0].mask, out[1].mask)
    assert onp.array_equal(out[0].model, out[1].model)


@pytest.mark.parametrize("fallback", [False, True])
def test_seed_fallback_and_warning_stay_silent_on_noise(fallback):
    u, v = _uv(seed=0)
    rng = onp.random.default_rng(1)
    sig = 0.02
    vis = sig * (rng.normal(size=u.size) + 1j * rng.normal(size=u.size))
    data = ComplexVisData.from_arrays(u, v, vis, 1 / sig**2, 230e9)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = clean(
            data,
            N,
            S,
            niter=100,
            usemask="auto-multithresh",
            seedfallback=fallback,
        )
    assert not res.mask.any() and res.iterations == 0


def _spy(monkeypatch, name, index):
    """Record positional argument ``index`` of every call to ``radio_clean.name``."""
    import virgil.radio_clean as rc

    seen, orig = [], getattr(rc, name)

    def wrapped(*args, **kw):
        seen.append(args[index])
        return orig(*args, **kw)

    monkeypatch.setattr(rc, name, wrapped)
    return seen


@pytest.mark.parametrize(
    "weighting, robust", [("natural", 0.0), ("uniform", 0.0), ("briggs", 0.5)]
)
def test_thermal_noise_matches_monte_carlo(monkeypatch, weighting, robust):
    seen = _spy(monkeypatch, "_seed_when_empty", 5)
    u, v = _uv(n=800, seed=0)
    n, scale, sig = 33, 40.0, 0.05
    rng = onp.random.default_rng(5)
    weight = onp.exp(rng.normal(size=u.size) * 0.5) / sig**2  # unequal
    maps = []
    for _ in range(400):
        noise = rng.normal(size=u.size) + 1j * rng.normal(size=u.size)
        d = ComplexVisData.from_arrays(
            u, v, noise / onp.sqrt(weight), weight, 230e9
        )
        maps.append(
            onp.asarray(
                d.dirty_image(n, scale, weighting=weighting, robust=robust)
            )
        )
    measured = onp.mean(onp.std(onp.array(maps), axis=0))
    d = ComplexVisData.from_arrays(u, v, 0 * u + 1e-9j, weight, 230e9)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        clean(
            d,
            n,
            scale,
            niter=0,
            weighting=weighting,
            robust=robust,
            usemask="auto-multithresh",
        )
    assert seen and seen[0] == pytest.approx(measured, rel=0.1)


def _clean_beam_from_sky_arithmetic(shape, pa_deg, bmaj, bmin):
    """Peak-1 Gaussian at the image centre, built from (east, north)."""
    c = (shape[0] - 1) / 2
    rr, cc = onp.indices(shape, dtype=float)
    east, north = c - cc, c - rr  # column 0 is East, row 0 is North
    pa = onp.deg2rad(pa_deg)
    along = east * onp.sin(pa) + north * onp.cos(pa)
    across = east * onp.cos(pa) - north * onp.sin(pa)
    return onp.exp(
        -4 * onp.log(2) * ((along / bmaj) ** 2 + (across / bmin) ** 2)
    )


def test_eq2_sidelobe_level_matches_independent_computation(monkeypatch):
    seen = _spy(monkeypatch, "_auto_mask", 2)
    # coverage twice as long in u as in v: an elongated beam, so a wrong
    # position angle of the clean beam changes the level (checked below)
    rng = onp.random.default_rng(0)
    r, t = onp.sqrt(rng.uniform(0.02, 1.0, 3000)), rng.uniform(0, 6.2832, 3000)
    ell = (1.2e6 * r * onp.cos(t), 4e5 * r * onp.sin(t))
    sparse = _sparse_track_data()
    for k, (u, v) in enumerate([ell, (sparse.u, sparse.v)]):
        u, v = onp.asarray(u), onp.asarray(v)
        data = ComplexVisData.from_arrays(
            u, v, onp.ones(u.size, complex), 1.0, 230e9
        )
        res = clean(data, 65, 4.0, niter=0, usemask="auto-multithresh")
        psf = onp.asarray(res.psf)
        bmaj, bmin, pa = res.beam[0] / 4.0, res.beam[1] / 4.0, res.beam[2]

        def level(angle):
            beam = _clean_beam_from_sky_arithmetic(
                psf.shape, angle, bmaj, bmin
            )
            return max(abs(psf.min()), abs((psf - beam).max()))

        assert seen[-1] == pytest.approx(level(pa), rel=1e-9)
        assert seen[-1] >= abs(psf.min())
        if k == 0:
            assert abs(level(pa + 90.0) - seen[-1]) > 0.02


def test_user_mask_run_recovers_the_flux_and_converges():
    # the user-mask path must not depend on the seeding change
    res = clean(_sparse_track_data(), 65, 4.0, niter=300, usemask="user")
    assert (res.stop, res.iterations) == ("niter", 300)
    assert abs(res.model.sum() - 1.0) < 2e-3
    assert res.history[-1]["peak_residual"] < 1e-3


def test_psf_frac_keeps_the_lobe_exterior_level_not_eq2(monkeypatch):
    # the Eq. 2 level is for the seed only; psf_frac moves to N4 with its own
    # census. Sparse track: lobe exterior 0.015 -> psf_frac = minpsffraction
    # 0.05, whereas the Eq. 2 level 0.267 would give 0.267.
    thresholds = _spy(monkeypatch, "_minor_cycle", 6)
    res = clean(_sparse_track_data(), 65, 4.0, niter=300, usemask="user")
    from scipy import ndimage

    psf = onp.asarray(res.psf)
    lab, _ = ndimage.label(psf > 0)
    peak_pix = onp.unravel_index(onp.argmax(psf), psf.shape)
    exterior = onp.where(lab == lab[peak_pix], 0.0, onp.abs(psf)).max()
    psf_frac = min(max(exterior, 0.05), 0.8)
    assert psf_frac == 0.05
    assert thresholds[0] == pytest.approx(
        psf_frac * res.history[0]["peak_residual"], rel=1e-9
    )


def _noisy(sources, sig=0.02, seed=1):
    data = _data(sources)
    rng = onp.random.default_rng(seed)
    noise = sig * (
        rng.normal(size=data.vis.shape) + 1j * rng.normal(size=data.vis.shape)
    )
    return ComplexVisData.from_arrays(
        data.u, data.v, onp.asarray(data.vis) + noise, 1 / sig**2, 230e9
    )


@pytest.mark.parametrize("fallback", [False, True])
def test_a_dominant_negative_source_warns_and_is_never_seeded(fallback):
    # the largest positive pixel is a PSF sidelobe of the -1 Jy source: the
    # fallback must not clean it (Kepley Eq. 1 uses |peak| for this reason)
    data = _noisy([(-1.0, C - 6, C + 8)])
    with pytest.warns(UserWarning, match="negative source"):
        res = clean(
            data,
            N,
            S,
            niter=3000,
            threshold=2e-3,
            usemask="auto-multithresh",
            seedfallback=fallback,
        )
    assert not res.mask.any() and res.model.sum() == 0.0


def test_seed_fallback_warns_when_the_user_mask_excludes_the_peak():
    data = _noisy([(1.0, C - 20, C - 20), (0.05, C + 20, C + 20)])
    mask = onp.zeros((N, N), bool)
    mask[int(C) + 10 :, int(C) + 10 :] = True  # only the faint source
    with pytest.warns(UserWarning, match="inside the mask"):
        res = clean(
            data,
            N,
            S,
            niter=500,
            threshold=2e-3,
            mask=mask,
            usemask="auto-multithresh",
            seedfallback=True,
        )
    assert not res.mask.any() and res.stop == "no_progress"


def test_empty_seed_on_a_positive_peak_seeds_it():
    from virgil.radio_clean import _seed_when_empty

    rng = onp.random.default_rng(0)
    resid = 0.01 * rng.normal(size=(65, 65)) + _gaussian(
        (65, 65), (32, 32), 8, 8, 0.0
    )
    mask = onp.ones(resid.shape, bool)
    seed = _seed_when_empty(resid, mask, 3.0, 1.5, 5.0, 0.01, True)
    assert seed[32, 32] and seed.sum() < 0.2 * seed.size


@pytest.mark.parametrize("pa", [15.0, 75.0, 105.0, 165.0])
def test_fit_beam_keeps_positive_ordered_axes_for_an_elongated_beam(pa):
    rr, cc = onp.indices((129, 129), dtype=float)
    east, north = 64 - cc, 64 - rr  # column 0 is East, row 0 is North
    t = onp.deg2rad(pa)
    along = east * onp.sin(t) + north * onp.cos(t)
    across = east * onp.cos(t) - north * onp.sin(t)
    psf = onp.exp(-4 * onp.log(2) * ((along / 24.0) ** 2 + (across / 3) ** 2))
    bmaj, bmin, fitted = fit_beam(psf, 1.0)
    assert (bmaj, bmin) == pytest.approx((24.0, 3.0), rel=0.02)
    assert abs((fitted - pa + 90) % 180 - 90) < 1.0
