"""fit_staged_nuisances: image, nuisances, joint, with a reference gain and box edges."""

import jax
import jax.numpy as np
import numpy as onp
import numpyro.distributions as dist
import pytest

from virgil import ComplexVisData, LinearImage
from virgil._utils import mas2rad
from virgil.imaging import MaxEntropy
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
    # kkt references are the staged fit's start, not the converged point
    assert result.kkt["nuisances"]["cal.gain"]["grad_rel"] < 1e-3
    assert result.kkt["images"]["."]["kkt_rel"] < 1e-3


@pytest.mark.slow
@pytest.mark.full_only
def test_a_converged_stage_three_does_not_fail():
    # ~13 s locally but 160-200 s on CI (the entropy-regularized image needs
    # ~50k L-BFGS-B steps); as a plain `slow` test it ran in the PR gate beside
    # the radio tests and pushed a neighbour over the 30 s budget
    result = _run(_data([1.0, 1.08, 0.93]), ref_obs=0, max_steps=50000)
    assert all(s.info["converged"] for s in result.stages)
    assert not result.failed
    # the kkt start is the staged fit's own start (init, nominal nuisances), so
    # grad_rel is relative to the starting gradient, not the converged one
    # (start=start3 gave 2e7 here)
    assert result.kkt["nuisances"]["cal.gain"]["grad_rel"] < 1e-3
    assert result.kkt["images"]["."]["kkt_rel"] < 1e-3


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
    assert 0 <= image["kkt_rel"] < 0.1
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


def test_stage_three_kkt_is_normalized_against_the_nominal_calibration():
    # F29: Stage 3's kkt_report took Stage 2's minimised nuisances as `start`,
    # dividing the gain gradient by a post-optimisation gradient (grad_rel 1.10
    # at a stationary joint solution). At the optimum it is ~7.6e-4 of the
    # nominal (g = 1) gradient, so the certificate must read converged.
    from virgil import CalibrationNuisance
    from virgil.fitting import NUISANCE_TOL
    from virgil.imaging import TSV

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
    staged = fit_staged_nuisances(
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
        max_steps=1500,
        gtol=8e-7,
    )
    rel = float(staged.kkt["nuisances"]["cal.gain"]["grad_rel"])
    assert rel < NUISANCE_TOL, rel
    assert staged.kkt["converged"] is True
    assert not staged.failed


@pytest.mark.parametrize("sigma", [1e-3, 0.3])
def test_stage_three_nuisance_certificate_holds_for_a_well_calibrated_dataset(
    sigma,
):
    # The nominal start's gradient is smallest when the true gains are 1; the
    # nuisance grad_rel must still be below NUISANCE_TOL there.
    from virgil.fitting import NUISANCE_TOL

    result = _run(
        _data([1.0, 1.0, 1.0], sigma=sigma), ref_obs=0, max_steps=2000
    )
    rel = float(result.kkt["nuisances"]["cal.gain"]["grad_rel"])
    assert rel < NUISANCE_TOL, rel
