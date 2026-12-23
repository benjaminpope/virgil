"""fit_staged_nuisances: image, nuisances, joint, with a reference gain and box edges."""

import jax
import jax.numpy as np
import numpy as onp
import numpyro.distributions as dist
import pytest

from virgil import CalibrationNuisance, ComplexVisData, Image, LinearImage
from virgil._utils import mas2rad
from virgil.fitting import FitResult
from virgil.imaging import (
    TSV,
    Z_TOL,
    MaxEntropy,
    _band_limit,
    image_priors,
    kkt_report,
)
from virgil.radio import fit_staged_nuisances

PIXEL = 2.0  # mas
NPIX = 6
NOBS = 3
PER_OBS = 150


@pytest.fixture(autouse=True)
def float64():
    with jax.enable_x64(True):
        yield


def _scene(values):
    return LinearImage(
        values["pixels"],
        PIXEL,
        ft="dft",
        parametrization="sqrt",
        reference_flux=1.0,
    )


def _truth(seed=3):
    flux = onp.random.default_rng(seed).uniform(0.5, 1.5, (NPIX, NPIX))
    return np.asarray(onp.sqrt(flux / flux.sum()))


def _data(gains, weights=(1.0, 1.0, 1.0), sigma=1e-3, seed=0):
    """Complex visibilities of ``_truth`` with per-observation gains."""
    rng = onp.random.default_rng(seed)
    n = NOBS * PER_OBS
    q = 0.4 / (2.0 * mas2rad * PIXEL) * onp.sqrt(rng.uniform(0.05, 1, n))
    phi = rng.uniform(0, 2 * onp.pi, n)
    u, v = q * onp.cos(phi), q * onp.sin(phi)
    obs = onp.repeat(onp.arange(NOBS), PER_OBS)
    w = onp.repeat(onp.asarray(weights, float), PER_OBS) / sigma**2
    clean = ComplexVisData.from_arrays(
        u, v, onp.ones(n) + 0j, w, onp.full(n, 230e9), obs=obs
    )
    nuis = _nuis(clean)
    model = onp.asarray(
        clean.model(_scene({"pixels": _truth()}), {"pixels": _truth()}, nuis)
    )
    g = onp.asarray(gains)[obs]
    noise = rng.normal(size=n) + 1j * rng.normal(size=n)
    vis = g * model + sigma / onp.sqrt(onp.repeat(weights, PER_OBS)) * noise
    return ComplexVisData.from_arrays(
        u, v, vis, w, onp.full(n, 230e9), obs=obs
    )


def _nuis(data):
    from virgil import CalibrationNuisance

    return CalibrationNuisance(
        data,
        gains=False,
        offsets=False,
        alpha=False,
        sigmas=False,
        fit_flux=False,
    )


def _run(data, nuisance=None, key="pixels", max_steps=500, w=1e-6, **kw):
    prior = dist.ImproperUniform(
        dist.constraints.real, (), event_shape=(NPIX, NPIX)
    )
    start = {key: np.full((NPIX, NPIX), onp.sqrt(1.0 / NPIX**2))}
    scene = _scene if key == "pixels" else lambda v: _scene({"pixels": v[key]})
    return fit_staged_nuisances(
        data,
        scene,
        {key: prior},
        [MaxEntropy(w)],
        init=start,
        nuisance=nuisance
        or dict(offsets=False, sigmas=False, alpha=False, fit_flux=False),
        weight=w,
        max_steps=max_steps,
        **kw,
    )


def test_reference_is_the_largest_sum_of_weights():
    # obs 1 has the largest Σw: the other gains are relative to it
    data = _data([1.1, 1.0, 0.9], weights=(0.2, 3.0, 1.0))
    result = _run(data)
    assert result.ref_obs == 1
    assert onp.argmax(result.sum_weights) == 1
    assert onp.allclose(result.values["cal.gain"], [1.1, 0.9], atol=0.02)


def test_explicit_reference_overrides():
    assert _run(_data([1, 1, 1]), ref_obs=2).ref_obs == 2


def test_gains_are_recovered_relative_to_the_reference():
    gains = onp.array([1.0, 1.08, 0.93])
    result = _run(_data(gains), ref_obs=0)
    assert onp.allclose(result.values["cal.gain"], gains[1:], atol=0.02)
    assert onp.all(result.nuisances["cal.gain"]["edge_frac"] > 0.05)
    # no edge flag; it is the unconverged stage 3 (500 steps) that fails
    assert not any(bool(onp.any(f)) for f in result.edge.values())


def test_an_unconverged_stage_three_fails_with_every_value_interior():
    result = _run(_data([1.0, 1.08, 0.93]), ref_obs=0)
    assert not result.stages[2].info["converged"]
    assert not any(bool(onp.any(f)) for f in result.edge.values())
    assert result.failed


def test_a_converged_stage_three_does_not_fail_on_a_small_image(monkeypatch):
    # a 3x3 image converges in 500 steps: `failed` is not always True
    monkeypatch.setitem(globals(), "NPIX", 3)
    result = _run(_data([1.0, 1.08, 0.93]), ref_obs=0)
    assert all(s.info["converged"] for s in result.stages)
    assert not result.failed
    # the Level 1 certificate (F29: no start-relative statistics)
    assert result.kkt["nuisances"]["cal.gain"]["z"] < Z_TOL
    assert result.kkt["images"]["."]["z_max"] < Z_TOL


@pytest.mark.integration
@pytest.mark.acceptance
def test_a_converged_stage_three_does_not_fail():
    # ~13 s locally but 160-200 s on CI (the entropy-regularized image needs
    # ~50k L-BFGS-B steps); as a plain `integration` test it ran in the PR gate beside
    # the radio tests and pushed a neighbour over the 30 s budget
    result = _run(_data([1.0, 1.08, 0.93]), ref_obs=0, max_steps=50000)
    assert all(s.info["converged"] for s in result.stages)
    assert not result.failed
    assert result.kkt["nuisances"]["cal.gain"]["z"] < Z_TOL
    assert result.kkt["images"]["."]["z_max"] < Z_TOL


def test_edge_flag_when_truth_is_outside_the_box():
    result = _run(_data([1.0, 1.5, 1.0]), ref_obs=0)
    assert result.failed
    assert bool(result.edge["cal.gain"][0])
    assert not bool(result.edge["cal.gain"][1])


def test_stage_three_reports_kkt():
    result = _run(_data([1.0, 1.05, 0.95]), ref_obs=0)
    assert len(result.stages) == 3
    image = result.kkt["images"]["."]
    assert onp.isfinite(image["kkt_w"]) and image["kkt_w"] > 0
    # 500 steps leave stage 3 unconverged: the certificate must say so
    assert onp.isfinite(image["z_max"]) and image["z_max"] > Z_TOL
    assert not result.kkt["certified"] and result.failed
    assert onp.isfinite(result.kkt["nuisances"]["cal.gain"]["grad_norm"])


def test_offsets_are_boxed_and_checked():
    result = _run(
        _data([1.0, 1.0, 1.0]),
        nuisance=dict(sigmas=False, alpha=False, fit_flux=False),
    )
    assert result.nuisances["cal.offset"]["value"].shape == (NOBS - 1, 2)
    assert not any(bool(onp.any(f)) for f in result.edge.values())


def test_unboxed_sigma_scales_are_refused():
    with pytest.raises(ValueError, match="no box"):
        _run(
            _data([1.0, 1.0, 1.0]),
            nuisance=dict(offsets=False, alpha=False, fit_flux=False),
        )


def test_kkt_refuses_an_unrecognized_image_site():
    with pytest.raises(ValueError, match="no image block"):
        _run(_data([1.0, 1.0, 1.0]), key="img")


def test_radio_term_counts_only_unmasked_points():
    data = _data([1.0, 1.0, 1.0])
    mask = onp.arange(len(data)) % 3 != 0
    term = data.term(_scene, _nuis(data), mask=mask, chi2="direct")
    assert term.n_data == 2 * int(mask.sum())
    assert term.n_data < 2 * len(data)
    # The Toeplitz term counts the same points.
    toeplitz = data.term(_scene, _nuis(data), mask=mask, chi2="toeplitz")
    assert toeplitz.n_data == term.n_data


def test_nan_staged_fit_is_reported_as_failed(monkeypatch):
    import dataclasses

    import virgil.radio as radio

    real, calls = radio.fit, []

    def nan_joint(*a, **k):
        res = real(*a, **k)
        calls.append(1)
        if len(calls) < 3:
            return res
        return dataclasses.replace(
            res, values={n: v * onp.nan for n, v in res.values.items()}
        )

    monkeypatch.setattr(radio, "fit", nan_joint)
    result = _run(_data([1.0, 1.05, 0.95]), ref_obs=0)
    assert result.failed
    assert bool(onp.all(result.edge["cal.gain"]))


def _gain_scene():
    """Three observations with gains 1.18, 1.0 and 0.84 of a smooth source."""
    from virgil import CalibrationNuisance

    rng = onp.random.default_rng(121)
    n, scale, npts = 6, 35.0, 180
    yy, xx = onp.mgrid[:n, :n] - (n - 1) / 2
    shape = onp.exp(
        -0.5 * (((xx - 0.3) ** 2 + (yy + 0.2) ** 2) * scale**2) / 45.0**2
    )
    shape = shape / shape.sum()
    max_q = 0.3 / (2.0 * mas2rad * scale)
    q = max_q * onp.sqrt(rng.uniform(0.04, 1.0, npts))
    ang = rng.uniform(0.0, 2.0 * onp.pi, npts)
    u, v = q * onp.cos(ang), q * onp.sin(ang)
    obs = onp.repeat(onp.arange(3), 60)
    weight = onp.repeat([300.0, 4000.0, 1200.0], 60)
    nominal = ComplexVisData.from_arrays(
        u, v, onp.ones(npts, complex), weight, onp.full(npts, 230e9), obs=obs
    )
    fixed = CalibrationNuisance(
        nominal,
        gains=False,
        offsets=False,
        alpha=False,
        sigmas=False,
        fit_flux=False,
    )

    def scene(values):
        return LinearImage(
            values["pixels"],
            scale,
            ft="dft",
            parametrization="linear",
            reference_flux=1.0,
        )

    vals = {"pixels": np.asarray(shape)}
    model_vis = onp.asarray(nominal.model(scene(vals), vals, fixed))
    vis = onp.array([1.18, 1.0, 0.84])[obs] * model_vis + (
        rng.normal(size=npts) + 1j * rng.normal(size=npts)
    ) / onp.sqrt(weight)
    radio = ComplexVisData.from_arrays(
        u, v, vis, weight, onp.full(npts, 230e9), obs=obs
    )
    return radio, scene, n, scale


def _stage(radio, scene, n, scale, **fit_kw):
    from virgil.imaging import TSV

    return fit_staged_nuisances(
        radio,
        scene,
        {"pixels": dist.Uniform(np.zeros((n, n)), np.full((n, n), 2.0))},
        [TSV(50.0, beam_mas=scale)],
        init={"pixels": np.full((n, n), 1.0 / n**2)},
        nuisance=dict(
            offsets=False, sigmas=False, alpha=False, fit_flux=False
        ),
        bounds={"gain": (0.7, 1.3)},
        weight=50.0,
        **fit_kw,
    )


def test_stage_three_kkt_does_not_depend_on_a_start(monkeypatch):
    # F29, design D-I 1.4: Stage 3's kkt_report once took a `start`, dividing
    # the gain gradient by a post-optimisation gradient (grad_rel 1.10 at a
    # stationary joint solution). `start` now warns and is ignored, so the
    # report is the same with or without one, and the certificate reads
    # converged on the stage-three result.
    from virgil import radio as radio_module

    radio, scene, n, scale = _gain_scene()
    real, seen = radio_module.kkt_report, []

    def both(*a, **k):
        plain = real(*a, **k)
        with pytest.warns(FutureWarning, match="stops working in virgil 0.5"):
            started = real(*a, start=dict(a[0].values), **k)
        seen.append((plain, started))
        return plain

    monkeypatch.setattr(radio_module, "kkt_report", both)
    staged = _stage(radio, scene, n, scale, max_steps=1500, gtol=8e-7)
    ((plain, started),) = seen
    for key in ("z_max", "certified", "converged", "guard", "path"):
        assert started[key] == plain[key], key
    assert (
        started["nuisances"]["cal.gain"]["z"]
        == plain["nuisances"]["cal.gain"]["z"]
    )
    assert staged.kkt["nuisances"]["cal.gain"]["z"] < Z_TOL
    assert staged.kkt["converged"] is True
    assert not staged.failed


def test_a_stalled_stage_three_that_is_certified_has_not_failed():
    # The solver cannot meet gtol=1e-14 and stalls (before I5 that set
    # `failed`), but the certificate passes at its optimum.
    staged = _stage(*_gain_scene(), max_steps=1500, gtol=1e-14)
    assert not staged.failed
    assert staged.kkt["certified"]
    assert staged.stages[2].info["certificate"]["certified"] is True


def test_a_stage_three_whose_certificate_fails_has_failed():
    staged = _stage(*_gain_scene(), max_steps=10, gtol=1e-14)
    assert not staged.kkt["certified"]
    assert staged.failed


@pytest.mark.parametrize("sigma", [1e-3, 0.3])
def test_stage_three_nuisance_certificate_holds_for_a_well_calibrated_dataset(
    sigma,
):
    # The nuisance z must be below Z_TOL for a well-calibrated dataset too.
    result = _run(
        _data([1.0, 1.0, 1.0], sigma=sigma), ref_obs=0, max_steps=2000
    )
    z = float(result.kkt["nuisances"]["cal.gain"]["z"])
    assert z < Z_TOL, z


def test_linear_pixels_keep_their_bound_at_zero():
    def scene(values):
        return LinearImage(
            values["pixels"],
            PIXEL,
            ft="dft",
            parametrization="linear",
            reference_flux=1.0,
        )

    start = np.full((NPIX, NPIX), 1.0 / NPIX**2)
    result = fit_staged_nuisances(
        _data([1.1, 1.0, 0.9]),
        scene,
        image_priors(scene({"pixels": start})),
        [TSV(1.0, beam_mas=0.01)],
        init={"pixels": start},
        nuisance=dict(
            offsets=False, sigmas=False, alpha=False, fit_flux=False
        ),
        max_steps=2000,
    )
    # A fit that never left its start would pass the last line alone. The
    # pixels are random and unresolved, so the gains are what to recover
    # (relative to observation 0).
    assert not result.failed
    assert result.kkt["certified"]
    gains = onp.array([1.0, 0.9]) / 1.1
    assert onp.allclose(result.values["cal.gain"], gains, atol=0.02)
    assert float(np.min(result.values["pixels"])) >= 0.0


def test_the_certificate_takes_a_toeplitz_term_with_maxentropy():
    data = _data([1.0, 1.0, 1.0])
    # an image with power at every frequency, so that the band limit is not 0
    rough = onp.random.default_rng(3).uniform(size=(NPIX, NPIX))
    start = np.asarray(rough / rough.sum())
    radius = onp.hypot(*(onp.asarray(x) for x in (data.u, data.v)))
    mask = radius < 0.9 * radius.max()  # the longest baselines are left out
    term = data.toeplitz(
        _scene({"pixels": start}), _nuis(data), mask=mask
    ).term(_scene, _nuis(data))
    # the band limit's cut: the longest used baseline, in wavelengths
    assert float(term.uv_max) == pytest.approx(radius[mask].max(), rel=1e-6)

    def model(**values):
        return _scene(values)

    priors = {
        "pixels": dist.ImproperUniform(
            dist.constraints.real, (), event_shape=(NPIX, NPIX)
        )
    }
    report = kkt_report(
        FitResult(model, {"pixels": start}, {}),
        priors,
        (),
        [MaxEntropy(10.0)],
        likelihoods=[term],
    )
    assert onp.isfinite(report["images"]["."]["z_max"])
    assert report["images"]["."]["band_limit"] == pytest.approx(
        _band_limit(onp.asarray(start), PIXEL, radius[mask].max()), rel=1e-6
    )


def test_a_flux_scales_z_is_the_datas_alone():
    # the default LogUniform is flat in ln s, so it adds no curvature: for
    # V = s·V(image), z of ln s is |Σ w Re[V*(d - sV)]| / (Σ w |sV|²)^½
    data = _data([1.0, 1.0, 1.0])
    nuis = CalibrationNuisance(
        data,
        fit_flux=True,
        gains=False,
        offsets=False,
        alpha=False,
        sigmas=False,
    )

    def scene(values):
        return Image(values["log_brightness"], PIXEL, ft="dft")

    def model(**values):
        return scene(values)

    term = data.term(scene, nuis)
    scale = 1.001
    priors = {
        "log_brightness": dist.ImproperUniform(
            dist.constraints.real, (), event_shape=(NPIX, NPIX)
        ),
        **nuis.priors(),
    }
    values = {
        "log_brightness": 2 * np.log(_truth()),
        "cal.flux": np.asarray(scale),
    }
    report = kkt_report(
        FitResult(model, values, {"method": "lbfgs"}),
        priors,
        (),
        [TSV(1e-6, beam_mas=1.0)],
        likelihoods=[term],
    )
    v = onp.asarray(data.model(scene(values), values, nuis))  # s V
    d, w = onp.asarray(data.vis), onp.asarray(data.weight)
    z = abs(onp.sum(w * onp.real(onp.conj(v) * (d - v)))) / onp.sqrt(
        onp.sum(w * onp.abs(v) ** 2)
    )
    assert report["nuisances"]["cal.flux"]["z"] == pytest.approx(z, rel=1e-6)
