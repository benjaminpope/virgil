"""DiskPipeline end to end on tiny synthetic data: API contract, outputs,
round trip, resume, quicklook and the CLI.

The data are one Gaussian ring with a lopsided harmonic and a companion,
observed with five channels (so the spectral index is fitted). The runs
are deliberately small, a coarse geometry grid, two ring counts, two
length scales and a few NUTS steps: these tests check the plumbing and the
contract, not the sampler.

The full runs and the fits that take a minute or more are marked integration (they
run on pushes to main, nightly, and on a pull request that changes the disk
pipeline or this file). On other pull requests the ``test_smoke_*`` tests run
a tiny problem: the rings model through the profile stage and a reload, the GP
through the profile stage, and the ring back-fit. The compare and posterior
stages, the quicklook, harmonics and the companion search run in the integration
tier: each stage's JIT compile alone takes several seconds on a CI runner.
"""

import dataclasses
import json
import math
import pathlib
import types

import jax
import numpy as onp
import pytest

pytest.importorskip("h5py")
pytest.importorskip("nbclient")

from tests._shared import executed_quicklook  # noqa: E402
from virgil.coverage import ami_grid_record, vlti_oidata  # noqa: E402
from virgil.oidata import OIData  # noqa: E402
from virgil.models import (  # noqa: E402
    GaussianRing,
    Harmonics,
    PointSource,
    MultipoleDisk,
    System,
)
from virgil.pipeline import (  # noqa: E402
    Check,
    ConfigMismatchError,
    DiskPipeline,
    load,
)
from virgil.pipeline import _io, cli, disk  # noqa: E402
from virgil._sampling import _quantiles  # noqa: E402

pytestmark = pytest.mark.xdist_group("pipeline_disk")

TRUTH = System(
    star=PointSource(flux=1.0),
    ring=MultipoleDisk(
        GaussianRing(5.0, 1.0),
        inc=50.0,
        pa=30.0,
        flux=0.4,
        n_r=48,
        harmonics=Harmonics(re=(0.4,), im=(0.2,)),
    ),
    planet=PointSource(dra=-6.0, ddec=-3.0, flux=0.05),
)
SMALL = {
    "n_inc": 5,
    "n_pa": 6,
    "max_rings": 2,
    "r_out_mas": 12.0,
    "ell_halffringes": [1.0, 3.0],
    "companion": True,
    "quicklook_execute": False,
}
TINY_NUTS = {
    "posterior": True,
    "num_warmup": 20,
    "num_samples": 20,
    "num_chains": 2,
}


@pytest.fixture(scope="module")
def data():
    template = vlti_oidata(
        wavelengths_m=onp.linspace(1.6e-6, 2.4e-6, 5),
        hour_angles_h=(-2.0, 0.0, 2.0),
        sigma_v2=0.01,
        sigma_cp_deg=3.0,
    )
    return template.with_model(TRUTH, key=jax.random.PRNGKey(3))


@pytest.fixture(scope="module")
def gp_run(data, tmp_path_factory):
    out = tmp_path_factory.mktemp("disk_gp") / "run"
    pipeline = DiskPipeline(data, output=out, **SMALL)  # notebook unexecuted
    return pipeline, pipeline.run()


@pytest.fixture(scope="module")
def rings_run(data, tmp_path_factory):
    out = tmp_path_factory.mktemp("disk_rings") / "run"
    pipeline = DiskPipeline(data, "rings", output=out, **SMALL, **TINY_NUTS)
    return pipeline, pipeline.run()


# --- the contract --------------------------------------------------------------

API = {
    "DiskPipeline": "(data, model=None, *, output='run', **settings)",
    "DiskPipeline.run": "(self, through=None, *, resume=True, progress=False)",
    "DiskPipeline.from_oifits": "(paths, model=None, *, output='run', **settings)",
    "DiskPipeline.from_config": "(path, model=None, **overrides)",
    "DiskPipeline.defaults": "()",
}
STAGES = (
    "load",
    "overview",
    "geometry",
    "profile",
    "compare",
    "posterior",
    "quicklook",
)
DEFAULTS = {
    "r_in_mas": None,
    "r_out_mas": None,
    "n_r": None,
    "n_inc": 10,
    "n_pa": 12,
    "inc_max_deg": 85.0,
    "max_rings": 4,
    "ell_halffringes": [1.0, 2.0, 4.0],
    "ell_floor_halffringes": 0.5,
    "harmonic_degree": 1,
    "spectral_index": None,
    "spectral_index_min_channels": 3,
    "ring_colour": "power_law",
    "wavel0_m": None,
    "star_temperature_k": None,
    "star_diameter_mas": None,
    "star_index": None,
    "companion": False,
    "companion_min_delta_chi2": 25.0,
    "companion_max_sep_mas": None,
    "companion_step_mas": None,
    "length_scale_nats": 3.0,
    "ring_count_nats": 3.0,
    "inner_edge_fraction": 0.1,
    "inner_edge_correlation": 0.9,
    "outer_edge_fraction": 0.01,
    "inclination_min_deg": 15.0,
    "render_tolerance": 0.1,
    "unconstrained_correlation": 0.8,
    "wavel_range": None,
    "error_floor": None,
    "error_scale": "auto",
    "batch_size": None,
    "posterior": False,
    "num_warmup": 1000,
    "num_samples": 1000,
    "num_chains": 4,
    "chain_method": "vectorized",
    "seed": 0,
    "quicklook_execute": True,
}
COMMON_KEYS = {
    "schema": None,
    "pipeline": None,
    "stability": None,
    "status": None,
    "worst_check": None,
    "warnings": None,
    "checks": None,
    "data": {
        "n_vis",
        "n_phi",
        "n_independent",
        "closure_phases",
        "wavel_min_m",
        "wavel_max_m",
        "baseline_min_m",
        "baseline_max_m",
        "resolution_mas",
        "fov_mas",
    },
    "model": {
        "name",
        "label",
        "resolution_mas",
        "r_in_mas",
        "r_out_mas",
        "n_r_rings",
        "n_r_gp",
        "n_channels",
        "colour",
        "wavel0_m",
        "ell_mas",
        "star",
    },
    "geometry": {
        "inc_deg",
        "pa_deg",
        "r_mas",
        "sigma_mas",
        "flux",
        "chi2_reduced",
        "converged",
        "gp_sigma",
        "laplace_sd",
        "grid",
    },
    "profile": {"candidates"},
    "chi2": {
        "n_independent",
        "error_scale",
        "error_scale_factor",
        "reduced",
        "error_scales",
    },
    "compare": {"best", "rows", "residual_search", "raised_search"},
}
GP_KEYS = {
    **COMMON_KEYS,
    "disk": {
        "model",
        "best",
        "ell_mas",
        "on_grid_edge",
        "grid_extended",
        "flux",
        "inc_deg",
        "pa_deg",
        "companion",
    },
}
RINGS_KEYS = {
    **COMMON_KEYS,
    "disk": {
        "model",
        "best",
        "n_rings",
        "rings",
        "inc_deg",
        "pa_deg",
        "companion",
    },
    "posterior": {
        "best",
        "params",
        "noise",
        "num_chains",
        "num_samples",
        "num_warmup",
        "r_hat_max",
        "ess_bulk_min",
        "divergence_fraction",
    },
}
GP_CHECKS = [
    "chi2_reduced",
    "error_scale",
    "length_scale",
    "structure_unconstrained",
    "inner_edge",
    "outer_edge",
    "inclination",
    "absorbed_companion",
    "render_consistency",
    "at_bound",
    "laplace_pd",
]
RINGS_CHECKS = [
    "chi2_reduced",
    "ring_count",
    "outer_edge",
    "inclination",
    "absorbed_companion",
    "at_bound",
    "laplace_pd",
    "prior_bound",
    "r_hat",
    "ess",
    "divergences",
]


def _keys(summary):
    return {
        k: (set(v) if isinstance(v, dict) else None)
        for k, v in summary.items()
    }


def test_pipeline_specific_contract():
    # The shared part (signatures, stages, defaults) is test_api_snapshot
    # in test_pipeline_robust_core.py.
    # model=None is "gp", the option that assumes least about the disk.
    assert DiskPipeline._default_model(None) == "gp"
    assert sorted(disk.models()) == ["gp", "rings"]
    assert disk.CHECKS == (
        "chi2_reduced",
        "length_scale",
        "structure_unconstrained",
        "ring_count",
        "inner_edge",
        "outer_edge",
        "inclination",
        "absorbed_companion",
        "render_consistency",
        "at_bound",
        "laplace_pd",
    )
    for entry in disk.models().values():
        assert set(entry.checks) <= set(disk.CHECKS)
        assert [c for c in disk.CHECKS if c in entry.checks] == list(
            entry.checks
        )


def test_provisional_tier_and_default_model(data):
    from virgil import _stability

    assert DiskPipeline.STABILITY == "provisional"
    assert (
        _stability.ADMONITION.splitlines()[0].strip() in DiskPipeline.__doc__
    )
    pipeline = DiskPipeline(data)
    assert pipeline.name == "gp" and pipeline.model == "gp"
    assert repr(pipeline) == "DiskPipeline(output='run', model='gp')"
    assert DiskPipeline(data, "rings").name == "rings"


def test_settings_and_model_are_validated(data):
    with pytest.raises(ValueError, match="model must be one of"):
        DiskPipeline(data, "cone")
    with pytest.raises(ValueError, match="model must be one of"):
        DiskPipeline(data, PointSource())
    with pytest.raises(ValueError, match="r_out_mas must exceed r_in_mas"):
        DiskPipeline(data, r_in_mas=5.0, r_out_mas=3.0)
    with pytest.raises(ValueError, match="n_r"):
        DiskPipeline(data, n_r=4)
    with pytest.raises(ValueError, match="inc_max_deg"):
        DiskPipeline(data, inc_max_deg=95.0)
    with pytest.raises(ValueError, match="max_rings"):
        DiskPipeline(data, max_rings=0)
    with pytest.raises(ValueError, match="ell_halffringes"):
        DiskPipeline(data, ell_halffringes=[1.0, -2.0])
    with pytest.raises(ValueError, match="spectral_index"):
        DiskPipeline(data, spectral_index="yes")
    with pytest.raises(ValueError, match="error_scale"):
        DiskPipeline(data, error_scale="rescaled")
    with pytest.raises(ValueError, match="ell_floor_halffringes"):
        DiskPipeline(data, ell_halffringes=[0.25, 1.0])
    with pytest.raises(ValueError, match="star_diameter_mas"):
        DiskPipeline(data, star_diameter_mas=-1.0)
    with pytest.raises(ValueError, match="not both"):
        DiskPipeline(data, star_temperature_k=6000.0, star_index=-3.0)
    with pytest.raises(ValueError, match="is for model"):
        DiskPipeline(data, "rings", error_scale="rescale")
    with pytest.raises(TypeError, match="unknown settings"):
        DiskPipeline(data, num_sample=10)
    # The Gaussian process's evidence needs the quoted errors.
    with pytest.raises(ValueError, match="not available for model="):
        DiskPipeline(data, "gp", error_scale="fit")
    # "auto" is the rescale for the Gaussian process, the quoted errors for rings.
    assert DiskPipeline(data).error_mode == "rescale"
    assert DiskPipeline(data, "rings").error_mode == "quoted"
    assert DiskPipeline(data, error_scale="quoted").error_mode == "quoted"
    DiskPipeline(data, "rings", error_scale="fit")


# --- the run folder -----------------------------------------------------------


@pytest.mark.integration
def test_gp_run_contract(gp_run):
    pipeline, res = gp_run
    assert res.status == "complete"
    assert _keys(res.summary) == GP_KEYS
    # stage_warnings appears only when a stage warned.
    names = [c.name for c in res.checks if c.name != "stage_warnings"]
    assert names == GP_CHECKS
    assert all(isinstance(c, Check) for c in res.checks)
    assert res.summary["stability"] == "provisional"
    assert res.summary["model"]["name"] == "gp"
    assert res.checks[0].name == "chi2_reduced"

    out = pipeline.output
    run = json.loads((out / "run.json").read_text())
    assert run["status"] == "complete" and list(run["stages"]) == list(STAGES)
    assert set(run["config"]) == set(DEFAULTS)
    assert run["model"]["models"] == ["gp"]
    for name in (
        "summary.json",
        "grids.h5",
        "quicklook.ipynb",
        "data/processed.oifits",
        "models/best/manifest.json",
        "models/geometry/values.npz",
        "models/gp_ell0/manifest.json",
        "models/gp_ell1/manifest.json",
        "plots/geometry_grid.png",
        "plots/disk_summary.png",
        "plots/overview_uv.png",
        "stages/compare/report.json",
    ):
        assert (out / name).exists(), name
    # posterior=False leaves no samples behind.
    assert not (out / "samples.h5").exists()
    assert not list(out.rglob("*.pkl")) and not list(out.rglob("*.pickle"))


@pytest.mark.integration
def test_gp_run_recovers_the_disk_and_the_companion(gp_run):
    pipeline, res = gp_run
    s = res.summary
    # The ring is lopsided with a companion, so the single-ring geometry is
    # only approximate; the point is that the pipeline finds the geometry's
    # neighbourhood, the companion and a good fit on the quoted errors.
    assert abs(s["geometry"]["inc_deg"] - 50.0) < 6.0
    assert abs(s["geometry"]["pa_deg"] - 30.0) < 15.0
    # The Gaussian process releases the geometry: the disk's inclination and
    # position angle are the fitted ones, closer to the truth than a ring's.
    best_values = _io.load_model_values(pipeline.output / "models" / "best")
    assert "disk.inc" in best_values and "disk.pa" in best_values
    assert s["disk"]["inc_deg"] == pytest.approx(
        float(best_values["disk.inc"])
    )
    assert s["disk"]["pa_deg"] == pytest.approx(float(best_values["disk.pa"]))
    assert abs(s["disk"]["inc_deg"] - 50.0) < 6.0
    assert abs(s["disk"]["pa_deg"] - 30.0) < 8.0
    assert s["chi2"]["reduced"][s["disk"]["best"]] < 1.6
    planet = s["disk"]["companion"]
    assert planet is not None
    assert abs(planet["dra_mas"] + 6.0) < 0.5
    assert abs(planet["ddec_mas"] + 3.0) < 0.5
    assert planet["flux"] == pytest.approx(0.05, rel=0.3)
    assert planet["detection_delta_chi2"] > 100.0
    assert s["compare"]["residual_search"]["delta_chi2"] < 25.0
    assert s["model"]["colour"] is True
    # The profile itself: the light is where the ring is (within a
    # half-fringe) and its total is the truth's, not traded against the star.
    hf = s["model"]["resolution_mas"]
    disk_model = res.model().disk
    r, w = (onp.asarray(a) for a in disk_model.profile.quadrature())
    assert abs(float(onp.sum(w * r) / onp.sum(w)) - 5.0) < hf
    assert float(disk_model.flux) == pytest.approx(0.4, rel=0.3)
    # ℓ is a Matérn length: the grid is √3 times the squared-exponential
    # equivalents of one and three half-fringes.
    assert s["model"]["ell_mas"] == pytest.approx(
        [3**0.5 * hf, 3**0.5 * 3 * hf]
    )


@pytest.mark.integration
def test_geometry_search_leaves_a_wrong_mode(gp_run):
    pipeline, _ = gp_run
    # A single ring can settle in a mode far from a lopsided multi-ring disk's
    # geometry; the Gaussian process must not start there.
    wrong = {**disk._gp_geometry(pipeline), "inc": 25.0, "pa": 117.0}
    geo, fit, rows = disk._geometry_search(
        pipeline, wrong, pipeline._ctx().ell_mid
    )
    assert rows[0]["inc_deg"] == 25.0 and rows[0]["pa_deg"] == 117.0
    assert abs(geo["inc"] - 50.0) <= 20.0
    assert min(abs(geo["pa"] - 30.0), 180.0 - abs(geo["pa"] - 30.0)) <= 25.0
    assert (
        fit.chi2 / int(pipeline.processed.n_independent)
        < rows[0]["chi2_reduced"]
    )
    # The search is recorded with the profile stage.
    assert pipeline._report("profile")["geometry_search"]


@pytest.mark.integration
def test_gp_round_trip(gp_run, data):
    pipeline, _ = gp_run
    res = load(pipeline.output)
    assert res.status == "complete"
    onp.testing.assert_allclose(res.data().vis, data.vis, rtol=1e-6)

    model = res.model()
    assert isinstance(model, System)
    assert set(model.components) == {"star", "disk", "planet"}
    assert type(model.disk) is MultipoleDisk
    # The rebuilt model is a live virgil object: it predicts the data.
    pred = res.data().model(model)
    assert onp.all(onp.isfinite(onp.asarray(pred)))
    best = res.summary["disk"]["best"]
    onp.testing.assert_allclose(
        float(res.model_values()["disk.flux"]),
        res.summary["disk"]["flux"],
        rtol=1e-6,
    )
    assert type(res.model(best)) is System
    assert res.model("geometry").components.keys() == {"star", "ring1"}
    assert res.fit_result(best).info["method"]

    grid = res.grid()
    assert list(grid["axes"]) == ["cos_inc", "pa"]
    assert grid["delta_chi2"].shape == (5, 6)
    assert grid["delta_chi2"].min() == 0.0
    assert grid["axes"]["pa"].max() < 180.0


@pytest.mark.integration
def test_quicklook_notebook(gp_run):
    pipeline, _ = gp_run
    # overview, geometry grid, disk summary
    cells, code = executed_quicklook(pipeline.output, images=3)
    text = "".join("".join(cells[i]["source"]) for i in code)
    assert "plot_summary" in text
    assert "| `absorbed_companion` |" in "".join(cells[-1]["source"])


@pytest.mark.integration
@pytest.mark.acceptance
# raised 2026-12-18 (Ben's ruling): worst 286 s on CI; C6p of the 0.4.3 plan (virgil#852) removes this
@pytest.mark.timeout(480)
def test_rings_run_contract_and_recovery(rings_run):
    pipeline, res = rings_run
    s = res.summary
    assert res.status == "complete"
    assert _keys(s) == RINGS_KEYS
    names = [c.name for c in res.checks if c.name != "stage_warnings"]
    assert names == RINGS_CHECKS
    assert (pipeline.output / "samples.h5").exists()
    assert s["disk"]["n_rings"] == 1
    ring = s["disk"]["rings"][0]
    # The geometry is the truth's, with pa folded into [0, 180).
    assert abs(s["disk"]["inc_deg"] - 50.0) < 8.0
    assert abs(s["disk"]["pa_deg"] - 30.0) < 10.0
    assert abs(ring["r_mas"] - 5.0) < 0.3
    assert ring["flux"] == pytest.approx(0.4, rel=0.2)
    # Raw chi^2/N on the quoted errors, with the harmonics and companion
    # fitted, is close to one.
    assert s["chi2"]["reduced"][s["disk"]["best"]] < 1.4
    planet = s["disk"]["companion"]
    assert (
        abs(planet["dra_mas"] + 6.0) < 0.5
        and abs(planet["ddec_mas"] + 3.0) < 0.5
    )
    # The profile stage reports a row per ring count kept, BIC and the
    # Laplace evidence included. The truth has one ring: a second ring is
    # either pruned away or split from the first (and left out), so only the
    # one-ring row is kept.
    rows = s["compare"]["rows"]
    assert [r["n"] for r in rows] == [1]
    assert all("bic" in r and "log_evidence" in r for r in rows)


@pytest.mark.integration
@pytest.mark.acceptance
# raised 2026-12-18 (Ben's ruling): worst 267 s on CI; C6p of the 0.4.3 plan (virgil#852) removes this
@pytest.mark.timeout(420)
def test_rings_posterior_is_folded(rings_run):
    _, res = rings_run
    samples = res.samples()
    assert samples["pa"].shape == (2, 20)
    # pa is folded to within 90 degrees of the MAP, harmonics rotated to match.
    map_pa = res.summary["disk"]["pa_deg"]
    assert onp.all(abs(samples["pa"] - map_pa) <= 90.0)
    assert {"inc", "pa", "r1", "s1", "f1", "dra", "ddec", "fp"} <= set(samples)
    assert res.sample_stats()["diverging"].shape == (2, 20)
    params = res.summary["posterior"]["params"]
    assert {"inc", "pa", "r1"} <= set(params)
    assert "pa_vec" not in params


def test_ring_colour_is_validated(data, tmp_path):
    with pytest.raises(ValueError, match="ring_colour"):
        DiskPipeline(data, "rings", ring_colour="grey")
    with pytest.raises(ValueError, match="model=.rings."):
        DiskPipeline(data, "gp", ring_colour="blackbody")
    assert DiskPipeline.defaults()["ring_colour"] == "power_law"


@pytest.mark.integration
def test_blackbody_ring_colour_recovers_the_temperature(tmp_path):
    from virgil.spectra import BlackBody

    w0 = 3.0e-6
    truth = System(
        star=PointSource(flux=BlackBody(1.0, 6000.0, w0)),
        ring=MultipoleDisk(
            GaussianRing(5.0, 1.0),
            inc=50.0,
            pa=30.0,
            flux=BlackBody(0.4, 600.0, w0),
            n_r=48,
        ),
    )
    broad = vlti_oidata(
        wavelengths_m=onp.linspace(2.4e-6, 3.6e-6, 5),
        hour_angles_h=(-2.0, 0.0, 2.0),
        sigma_v2=0.002,
        sigma_cp_deg=0.5,
    ).with_model(truth, key=jax.random.PRNGKey(5))
    settings = {
        **SMALL,
        "companion": False,
        "max_rings": 1,
        "harmonic_degree": 0,
        "star_temperature_k": 6000.0,
        "wavel0_m": w0,
    }
    chi2 = {}
    for law in ("power_law", "blackbody"):
        pipeline = DiskPipeline(
            broad,
            "rings",
            output=tmp_path / law,
            ring_colour=law,
            **settings,
        )
        res = pipeline.run(through="profile")
        row = res.summary["profile"]["candidates"][0]
        chi2[law] = row["chi2_reduced"]
        if law == "blackbody":
            values = _io.load_model_values(
                pipeline.output / "models" / "rings_1"
            )
            assert float(values["a1"]) == pytest.approx(600.0, rel=0.2)
    # A power law cannot follow the blackbody over this band; the blackbody
    # fits at the noise.
    assert chi2["blackbody"] < 1.5
    assert chi2["power_law"] > chi2["blackbody"]


_TINY = {
    **SMALL,
    "n_inc": 4,
    "n_pa": 4,
    "companion": False,
    "max_rings": 1,
    "harmonic_degree": 0,
    "ell_halffringes": [1.5],
}


@pytest.fixture(scope="module")
def tiny():
    template = vlti_oidata(
        wavelengths_m=onp.linspace(1.6e-6, 2.4e-6, 3),
        hour_angles_h=(-1.5, 1.5),
        sigma_v2=0.01,
        sigma_cp_deg=3.0,
    )
    return template.with_model(TRUTH, key=jax.random.PRNGKey(3))


def test_smoke_rings_runs_through_profile_and_loads(tiny, tmp_path):
    pipeline = DiskPipeline(tiny, "rings", output=tmp_path / "run", **_TINY)
    res = pipeline.run(through="profile")
    row = res.summary["profile"]["candidates"][0]
    assert row["n"] == 1 and onp.isfinite(row["chi2_reduced"])
    loaded = load(pipeline.output)
    assert loaded.status == "partial"
    assert isinstance(loaded.model("rings_1"), System)


@pytest.mark.integration
def test_smoke_gp_runs_through_profile(tiny, tmp_path, monkeypatch):
    # No lattice starts: the geometry search keeps the single ring's geometry
    # and the grid's rivals.
    monkeypatch.setattr(disk, "_GEOMETRY_LATTICE_INC", ())
    monkeypatch.setattr(disk, "_GEOMETRY_LATTICE_PA", ())
    pipeline = DiskPipeline(
        tiny,
        "gp",
        output=tmp_path / "run",
        **{**_TINY, "n_inc": 3, "r_out_mas": 9.0},
    )
    res = pipeline.run(through="profile")
    assert res.summary["profile"]["candidates"]
    report = pipeline._report("profile")
    assert report["geometry_search"]
    # error_scale="auto" is the MacKay rescale for the GP: one scale, found
    # once and applied to every later fit; the candidates' χ² stay on the
    # quoted errors, and each carries its evidence.
    factor = report["error_scale_factor"]
    assert factor is not None and 0.0 < factor < 10.0
    row = report["candidates"][0]
    assert row["chi2"] == pytest.approx(row["chi2_rescaled"] * factor**2)
    assert onp.isfinite(row["log_evidence"])
    assert set(report["grid"]) == {
        "first_best_on_edge",
        "extended",
        "on_grid_edge",
    }
    # A new object resumes the scale from the report, not from memory.
    again = DiskPipeline(
        tiny,
        "gp",
        output=tmp_path / "run",
        **{**_TINY, "n_inc": 3, "r_out_mas": 9.0},
    )
    assert again._rescale_factor() == pytest.approx(factor)
    assert again.processed.d_vis == pytest.approx(tiny.d_vis * factor)


def test_smoke_backfit_moves_a_ring(tmp_path, monkeypatch):
    monkeypatch.setattr(disk, "_BACKFIT_PASSES", 1)
    truth = System(
        star=PointSource(flux=1.0),
        inner=MultipoleDisk(
            GaussianRing(3.0, 0.8), inc=50.0, pa=30.0, flux=0.3, n_r=32
        ),
        outer=MultipoleDisk(
            GaussianRing(8.5, 1.0), inc=50.0, pa=30.0, flux=0.4, n_r=32
        ),
    )
    two = vlti_oidata(
        wavelengths_m=onp.linspace(1.6e-6, 2.4e-6, 3),
        hour_angles_h=(-1.5, 1.5),
        sigma_v2=0.005,
        sigma_cp_deg=1.0,
    ).with_model(truth, key=jax.random.PRNGKey(11))
    pipeline = DiskPipeline(
        two,
        "rings",
        output=tmp_path / "run",
        **{**_TINY, "max_rings": 2, "r_out_mas": 14.0},
    )
    pipeline.run(through="overview")
    shape = disk._Shape(2, False, 0, False)
    start = {
        "inc": 50.0,
        "pa": 30.0,
        "r1": 6.0,
        "s1": 1.0,
        "f1": 0.3,
        "r2": 8.5,
        "s2": 1.0,
        "f2": 0.4,
    }
    wrong = disk._fit_rings(pipeline, shape, start)
    better, steps = disk._backfit(pipeline, shape, wrong)
    assert better.chi2 < wrong.chi2 and any(s["accepted"] for s in steps)
    radii = sorted(float(better.values[f"r{i}"]) for i in (1, 2))
    assert radii == pytest.approx([3.0, 8.5], abs=0.6)


def test_without_ring_renumbers_the_later_rings():
    values = {
        "inc": 50.0,
        "fp": 0.04,
        **{
            f"{k}{i}": 10.0 * i + j
            for i in (1, 2, 3)
            for j, k in enumerate("rsfa")
        },
        **{f"h{i}_{c}1": float(i) for i in (1, 2, 3) for c in ("re", "im")},
    }
    out = disk._without_ring(values, 2)
    assert out["inc"] == 50.0 and out["fp"] == 0.04
    assert out["r1"] == values["r1"] and out["r2"] == values["r3"]
    assert out["a2"] == values["a3"] and out["h2_im1"] == 3.0
    assert not any(k.endswith("3") or "3_" in k for k in out)
    assert len(out) == len(values) - 6


@pytest.mark.integration
def test_backfit_moves_a_ring_off_a_wrong_minimum(tmp_path):
    truth = System(
        star=PointSource(flux=1.0),
        inner=MultipoleDisk(
            GaussianRing(3.0, 0.8), inc=50.0, pa=30.0, flux=0.3, n_r=48
        ),
        outer=MultipoleDisk(
            GaussianRing(8.5, 1.0), inc=50.0, pa=30.0, flux=0.4, n_r=48
        ),
    )
    two = vlti_oidata(
        wavelengths_m=onp.linspace(1.6e-6, 2.4e-6, 4),
        hour_angles_h=(-2.0, 0.0, 2.0),
        sigma_v2=0.005,
        sigma_cp_deg=1.0,
    ).with_model(truth, key=jax.random.PRNGKey(11))
    settings = {
        **SMALL,
        "companion": False,
        "harmonic_degree": 0,
        "max_rings": 2,
        "r_out_mas": 14.0,
    }
    pipeline = DiskPipeline(two, "rings", output=tmp_path / "run", **settings)
    pipeline.run(through="geometry")
    shape = disk._Shape(2, False, 0, False)
    start = {
        "inc": 50.0,
        "pa": 30.0,
        "r1": 6.0,
        "s1": 1.0,
        "f1": 0.3,
        "r2": 8.5,
        "s2": 1.0,
        "f2": 0.4,
    }
    wrong = disk._fit_rings(pipeline, shape, start)
    better, steps = disk._backfit(pipeline, shape, wrong)
    assert better.chi2 <= wrong.chi2
    assert any(s["accepted"] for s in steps)
    radii = sorted(float(better.values[f"r{i}"]) for i in (1, 2))
    assert radii == pytest.approx([3.0, 8.5], abs=0.6)


class _Scales:
    halffringe = 2.0


def test_unresolved_pairs_are_rings_closer_than_their_widths_or_a_halffringe():
    values = {
        "r1": 10.05, "s1": 0.3, "r2": 9.97, "s2": 0.3,
        "r3": 21.5, "s3": 1.0, "r4": 14.0, "s4": 0.5,
    }  # fmt: skip
    pairs = disk._unresolved_pairs(_Scales, values, 4)
    # 10.05 and 9.97 are 0.08 apart; 14.0 is 4 mas from them, more than the
    # half-fringe and more than twice the widths.
    assert [(i, j) for i, j, _, _ in pairs] == [(1, 2)]
    # Wide rings 3 mas apart overlap even though the half-fringe is 2 mas.
    wide = {"r1": 8.0, "s1": 2.0, "r2": 11.0, "s2": 2.0}
    assert len(disk._unresolved_pairs(_Scales, wide, 2)) == 1
    # Scaling every length leaves the verdict unchanged.
    scaled = {k: 2.0 * v for k, v in wide.items()}
    scaled_ctx = type("C", (), {"halffringe": 4.0})
    assert len(disk._unresolved_pairs(scaled_ctx, scaled, 2)) == 1
    # A narrow ring on a broad one is a second feature: the broad ring's
    # width does not hide it.
    halo = {"r1": 10.0, "s1": 4.0, "r2": 13.0, "s2": 0.3}
    assert disk._unresolved_pairs(_Scales, halo, 2) == []


@pytest.mark.integration
def test_rings_leave_out_an_unresolved_count_and_go_on(tmp_path, monkeypatch):
    # Two rings, fitted with up to three. The rule is forced to flag the
    # two-ring count, as a split ring would be: that count is recorded,
    # does not compete in `compare`, and does not stop the search.
    truth = System(
        star=PointSource(flux=1.0),
        inner=MultipoleDisk(
            GaussianRing(3.0, 0.8), inc=50.0, pa=30.0, flux=0.3, n_r=48
        ),
        outer=MultipoleDisk(
            GaussianRing(8.5, 1.0), inc=50.0, pa=30.0, flux=0.4, n_r=48
        ),
    )
    two = vlti_oidata(
        wavelengths_m=onp.linspace(1.6e-6, 2.4e-6, 4),
        hour_angles_h=(-2.0, 0.0, 2.0),
        sigma_v2=0.005,
        sigma_cp_deg=1.0,
    ).with_model(truth, key=jax.random.PRNGKey(13))

    def flag_two(ctx, values, n):
        return [(1, 2, 0.0, 1.0)] if n == 2 else []

    monkeypatch.setattr(disk, "_unresolved_pairs", flag_two)
    tried = []
    fit_with_planet = disk._fit_with_planet

    def record(p, shape, *args, **kwargs):
        tried.append(shape.n)
        return fit_with_planet(p, shape, *args, **kwargs)

    monkeypatch.setattr(disk, "_fit_with_planet", record)
    settings = {
        **SMALL,
        "companion": False,
        "harmonic_degree": 0,
        "max_rings": 3,
        "r_out_mas": 14.0,
    }
    pipeline = DiskPipeline(two, "rings", output=tmp_path / "run", **settings)
    res = pipeline.run()
    rows = res.summary["profile"]["candidates"]
    # The flagged count did not stop the search: three rings were tried (the
    # third is pruned back to two, whose fit the first already holds).
    assert tried == [1, 2, 3]
    flagged = [r["n"] for r in rows if r["unresolved"]]
    assert flagged == [2]
    kept = {r["n"] for r in res.summary["compare"]["rows"]}
    assert 1 in kept and 2 not in kept
    assert res.summary["disk"]["n_rings"] in kept


@pytest.mark.integration
def test_prune_drops_a_ring_that_carries_no_light(tmp_path):
    truth = System(
        star=PointSource(flux=1.0),
        inner=MultipoleDisk(
            GaussianRing(3.0, 0.8), inc=50.0, pa=30.0, flux=0.3, n_r=48
        ),
        outer=MultipoleDisk(
            GaussianRing(8.5, 1.0), inc=50.0, pa=30.0, flux=0.4, n_r=48
        ),
    )
    two = vlti_oidata(
        wavelengths_m=onp.linspace(1.6e-6, 2.4e-6, 4),
        hour_angles_h=(-2.0, 0.0, 2.0),
        sigma_v2=0.005,
        sigma_cp_deg=1.0,
    ).with_model(truth, key=jax.random.PRNGKey(14))
    settings = {
        **SMALL,
        "companion": False,
        "harmonic_degree": 0,
        "max_rings": 3,
        "r_out_mas": 14.0,
    }
    pipeline = DiskPipeline(two, "rings", output=tmp_path / "run", **settings)
    pipeline.run(through="geometry")
    ctx = pipeline._ctx()
    shape = disk._Shape(3, False, 0, False)
    start = {
        "inc": 50.0,
        "pa": 30.0,
        "r1": 3.0,
        "s1": 0.8,
        "f1": 0.3,
        "r2": 8.5,
        "s2": 1.0,
        "f2": 0.4,
        # The null ring: at the inner radius, the width floor, the flux floor.
        "r3": ctx.r_in,
        "s3": 0.1 * ctx.halffringe,
        "f3": 1e-3,
    }
    padded = disk._fit_rings(pipeline, shape, start)
    fit, pruned, dropped = disk._prune(pipeline, shape, padded)
    assert pruned.n == 2 and len(dropped) == 1
    assert dropped[0]["delta_bic"] < 0
    n_data = int(pipeline.processed.n_independent)
    assert disk._bic(fit, n_data) < disk._bic(padded, n_data)
    radii = sorted(float(fit.values[f"r{i}"]) for i in (1, 2))
    assert radii == pytest.approx([3.0, 8.5], abs=0.6)


@pytest.mark.integration
def test_backfit_runs_with_the_planet_in_the_scene(tmp_path):
    # The back-fit must lower the objective that is reported, planet included:
    # on the planet-free scene a ring and the geometry can move to mimic the
    # planet's signal and the refit with the planet starts from there.
    truth = System(
        star=PointSource(flux=1.0),
        inner=MultipoleDisk(
            GaussianRing(3.0, 0.8), inc=50.0, pa=30.0, flux=0.3, n_r=48
        ),
        outer=MultipoleDisk(
            GaussianRing(8.5, 1.0), inc=50.0, pa=30.0, flux=0.4, n_r=48
        ),
        planet=PointSource(dra=-6.0, ddec=-3.0, flux=0.06),
    )
    two = vlti_oidata(
        wavelengths_m=onp.linspace(1.6e-6, 2.4e-6, 4),
        hour_angles_h=(-2.0, 0.0, 2.0),
        sigma_v2=0.005,
        sigma_cp_deg=1.0,
    ).with_model(truth, key=jax.random.PRNGKey(12))
    settings = {
        **SMALL,
        "harmonic_degree": 0,
        "max_rings": 2,
        "r_out_mas": 14.0,
    }
    pipeline = DiskPipeline(two, "rings", output=tmp_path / "run", **settings)
    pipeline.run(through="geometry")
    shape = disk._Shape(2, False, 0, False)
    start = {
        "inc": 50.0,
        "pa": 30.0,
        "r1": 6.0,
        "s1": 1.0,
        "f1": 0.3,
        "r2": 8.5,
        "s2": 1.0,
        "f2": 0.4,
    }
    plain, _, _, _ = disk._fit_with_planet(pipeline, shape, start)
    fit, found, search, steps = disk._fit_with_planet(
        pipeline, shape, start, backfit=True
    )
    assert found.planet and search is not None
    assert steps and {"ring", "scan_r", "delta_bic", "accepted"} <= set(
        steps[0]
    )
    assert fit.chi2 <= plain.chi2
    radii = sorted(float(fit.values[f"r{i}"]) for i in (1, 2))
    assert radii == pytest.approx([3.0, 8.5], abs=0.6)
    assert float(fit.values["dra"]) == pytest.approx(-6.0, abs=0.3)
    assert float(fit.values["ddec"]) == pytest.approx(-3.0, abs=0.3)


def test_fold_pa_keeps_the_disk():
    # The fold's parity rule: pa → pa + 180° with the order-m harmonic times
    # (-1)^m is the same disk. Check it against MultipoleDisk itself.
    data = vlti_oidata(
        wavelengths_m=onp.array([2.0e-6]),
        hour_angles_h=(-1.0, 1.0),
        sigma_v2=0.01,
        sigma_cp_deg=3.0,
    )

    def disk_with(pa, re, im):
        return System(
            star=PointSource(flux=1.0),
            ring=MultipoleDisk(
                GaussianRing(5.0, 1.0),
                inc=55.0,
                pa=pa,
                flux=0.4,
                n_r=24,
                harmonics=Harmonics(re=re, im=im),
            ),
        )

    re, im = (0.3, -0.2), (0.1, 0.25)
    flipped = disk_with(30.0 + 180.0, (-re[0], re[1]), (-im[0], im[1]))
    base = disk_with(30.0, re, im)
    onp.testing.assert_allclose(
        onp.asarray(data.model(base)),
        onp.asarray(data.model(flipped)),
        atol=1e-5,
    )
    # And without the parity the model differs.
    wrong = disk_with(30.0 + 180.0, re, im)
    assert not onp.allclose(
        onp.asarray(data.model(base)),
        onp.asarray(data.model(wrong)),
        atol=1e-6,
    )

    samples = {
        "pa": onp.array([[30.0, 210.0, 395.0]]),
        "h1": onp.array([[0.3, -0.3, 0.3]]),
        "z": onp.ones((1, 3, 2, 2, 1)),
    }
    folded = disk._fold_pa(
        samples,
        "pa",
        {"h1": -1.0, "z": onp.array([-1.0, 1.0])[None, :, None]},
        30.0,
    )
    onp.testing.assert_allclose(folded["pa"], [[30.0, 30.0, 35.0]])
    onp.testing.assert_allclose(folded["h1"], [[0.3, 0.3, 0.3]])
    # The order-1 entry flips with the parity, the order-2 entry never.
    assert onp.all(folded["z"][0, 1, :, 0] == -1.0)
    assert onp.all(folded["z"][0, 1, :, 1] == 1.0)
    assert onp.all(folded["z"][0, 0] == 1.0)

    # About a MAP near the cut a fixed [0, 180) fold would split the samples:
    # here they stay together, and the harmonic keeps one sign.
    near = {
        "pa": onp.array([[2.0, 358.0, 182.0, 178.0]]),
        "h1": onp.array([[0.3, 0.3, -0.3, -0.3]]),
    }
    folded = disk._fold_pa(near, "pa", {"h1": -1.0}, 2.0)
    onp.testing.assert_allclose(folded["pa"], [[2.0, -2.0, 2.0, -2.0]])
    onp.testing.assert_allclose(folded["h1"], [[0.3, 0.3, 0.3, 0.3]])
    q = _quantiles(folded["pa"], angle=True, period=180.0)
    assert min(q["median"], 180.0 - q["median"]) < 1.5
    assert q["q84"] - q["q16"] < 10.0


def test_fold_fit_folds_the_map():
    # A MAP at pa = 210° is the disk at 30° with the harmonics turned.
    data = vlti_oidata(
        wavelengths_m=onp.array([2.0e-6]),
        hour_angles_h=(-1.0, 1.0),
        sigma_v2=0.01,
        sigma_cp_deg=3.0,
    )
    ctx = _context()
    shape = disk._Shape(1, False, 1, False)
    priors = disk._ring_priors(ctx, shape)
    values = {
        "inc": 55.0,
        "pa": 210.0,
        "pa_vec": onp.array(
            [onp.cos(onp.radians(210.0)), onp.sin(onp.radians(210.0))]
        ),
        "r1": 5.0,
        "s1": 1.0,
        "f1": 0.4,
        "h1_re1": 0.3,
        "h1_im1": 0.1,
    }
    model = disk._ring_scene(ctx, shape, values)
    folded_model, folded = disk._fold_fit(ctx, shape, priors, model, values)
    assert float(folded["pa"]) == pytest.approx(30.0)
    onp.testing.assert_allclose(
        folded["pa_vec"],
        [onp.cos(onp.radians(30.0)), onp.sin(onp.radians(30.0))],
    )
    assert float(folded["h1_re1"]) == pytest.approx(-0.3)
    assert float(folded["h1_im1"]) == pytest.approx(-0.1)
    onp.testing.assert_allclose(
        onp.asarray(data.model(folded_model)),
        onp.asarray(data.model(model)),
        atol=1e-5,
    )
    # A MAP already in [0, 180) is returned as it is.
    same, unchanged = disk._fold_fit(
        ctx, shape, priors, model, {**values, "pa": 30.0}
    )
    assert same is model and float(unchanged["pa"]) == 30.0


# --- helpers --------------------------------------------------------------------


def _context():
    return disk._Context(
        halffringe=1.0,
        r_in=1.0,
        r_out=11.0,
        n_ring=32,
        n_gp=24,
        wavel0=2e-6,
        colour=False,
        law="power_law",
        degree=1,
        star_teff=None,
        companion=False,
        max_sep=11.0,
        step=0.5,
        inc_max=85.0,
        ells=(1.7, 3.5),
    )


def test_builder_is_cached_so_equal_arguments_share_one_compile():
    ctx, shape = _context(), disk._Shape(2, False, 1, False)
    build = disk._builder(ctx, shape)
    assert disk._builder(_context(), disk._Shape(2, False, 1, False)) is build
    assert disk._builder(ctx, disk._Shape(3, False, 1, False)) is not build


def test_grid_minima_wrap_the_position_angle():
    # A bowl about (inc index 2, pa index 0): the pa axis is periodic.
    ii, jj = onp.meshgrid(onp.arange(4), onp.arange(6), indexing="ij")
    delta = 20.0 * abs(ii - 2) + 10.0 * onp.minimum(jj, 6 - jj)
    delta[3, 3] = 10.0  # a genuine second minimum
    inc = onp.array([2.0, 20.0, 40.0, 60.0])
    found = disk._grid_minima(delta, inc)
    assert [(i, j) for _, i, j in found] == [(2, 0), (3, 3)]
    # Face-on cells have no position angle and are skipped.
    delta[0, 2] = -5.0
    assert (0, 2) not in [(i, j) for _, i, j in disk._grid_minima(delta, inc)]


def test_fold_gp_values_turns_the_harmonics():
    z = onp.ones((2, 2, 3))
    values = {
        "disk.pa": onp.asarray(210.0),
        "disk.pa_vec": onp.array([-0.8, -0.5]),
        "disk.harmonics.z": z,
    }
    parity = disk._gp_parity(2)
    out = disk._fold_pa(values, "disk.pa", parity, vec_site="disk.pa_vec")
    assert float(out["disk.pa"]) == pytest.approx(30.0)
    onp.testing.assert_allclose(
        out["disk.pa_vec"],
        [onp.cos(onp.radians(30.0)), onp.sin(onp.radians(30.0))],
    )
    # Order 1 flips, order 2 does not.
    assert onp.all(out["disk.harmonics.z"][:, 0] == -1.0)
    assert onp.all(out["disk.harmonics.z"][:, 1] == 1.0)
    # A position angle already in [0, 180) is left alone.
    same = {**values, "disk.pa": onp.asarray(30.0)}
    assert (
        disk._fold_pa(same, "disk.pa", parity, vec_site="disk.pa_vec") is same
    )


def test_bic_scores_the_fitted_scales():
    quoted = disk._DiskFit(None, {}, {}, 400.0, {}, 6)
    assert disk._bic(quoted, 100) == pytest.approx(400.0 + 6 * onp.log(100))
    # Under error_scale="fit" the score is -2 log L at the fitted scales, not
    # the quoted-error chi^2 that unmodelled noise inflates.
    fitted = disk._DiskFit(None, {}, {}, 400.0, {"vis_scale": 2.0}, 7, 250.0)
    assert disk._bic(fitted, 100) == pytest.approx(250.0 + 7 * onp.log(100))


def test_dynamic_range_sigma_is_clipped():
    ctx = _context()
    # A thin ring has a large peak-to-mean contrast, a broad one almost none.
    thin = disk._dynamic_range_sigma(ctx, 5.0, 0.01)
    broad = disk._dynamic_range_sigma(ctx, 5.0, 8.0)
    assert 0.5 <= broad < thin <= 5.0
    assert thin == 5.0 and broad == 0.5


# --- resume ---------------------------------------------------------------------


def test_resume_and_config_mismatch(data, tmp_path, monkeypatch):
    out = tmp_path / "run"
    settings = {**SMALL, "companion": False, "max_rings": 1}
    res = DiskPipeline(data, "rings", output=out, **settings).run(
        through="geometry"
    )
    assert res.status == "partial" and "profile" not in res.summary
    before = json.loads((out / "run.json").read_text())["stages"]

    ran = []
    for name in ("_load_disk", "_overview", "_geometry_stage"):
        monkeypatch.setattr(disk, name, lambda p, n=name: ran.append(n))
    res = DiskPipeline(data, "rings", output=out, **settings).run(
        through="geometry"
    )
    assert ran == []  # nothing was recomputed
    after = json.loads((out / "run.json").read_text())["stages"]
    for name in ("load", "overview", "geometry"):
        assert after[name]["started"] == before[name]["started"]
    assert res.status == "partial"

    with pytest.raises(ConfigMismatchError, match="n_inc"):
        DiskPipeline(
            data, "rings", output=out, **{**settings, "n_inc": 6}
        ).run()
    with pytest.raises(ConfigMismatchError, match="model template differs"):
        DiskPipeline(data, "gp", output=out, **settings).run()


# --- CLI --------------------------------------------------------------------------


@pytest.mark.integration
def test_cli_disk_run_from_oifits(gp_run, tmp_path, capsys):
    pipeline, _ = gp_run
    path = pipeline.output / "data" / "processed.oifits"
    out = tmp_path / "cli"
    args = ["disk", str(path), "-o", str(out), "--through", "geometry"]
    args += ["--model", "rings", "--set", "n_inc=4", "--set", "n_pa=4"]
    args += ["--set", "r_out_mas=12.0"]
    assert cli.main(args) == 0
    run = json.loads((out / "run.json").read_text())
    assert run["status"] == "partial" and run["pipeline"] == "disk"
    assert run["model"]["models"] == ["rings"]
    assert run["config"]["n_inc"] == 4 and run["config"]["r_out_mas"] == 12.0
    assert "geometry.inc_deg" in capsys.readouterr().out
    assert cli.main(["info", str(out)]) == 0
    assert cli.main(["validate", str(out)]) == 0
    with pytest.raises(SystemExit):
        cli.main(["disk", str(path), "--model", "cone"])


# --- the policies learned on the post-AGB discs ---------------------------------


def _row(ell, z):
    return {"ell_mas": ell, "log_evidence": z}


def test_edge_side_finds_a_grid_that_chose_its_own_edge():
    assert disk._edge_side([_row(1.0, -5.0), _row(2.0, -9.0)]) == "low"
    assert disk._edge_side([_row(1.0, -9.0), _row(2.0, -5.0)]) == "high"
    inside = [_row(1.0, -9.0), _row(2.0, -5.0), _row(4.0, -8.0)]
    assert disk._edge_side(inside) is None
    # An extension row need not come last: order is by ℓ, not position.
    shuffled = [_row(1.0, -9.0), _row(4.0, -8.0), _row(0.5, -5.0)]
    assert disk._edge_side(shuffled) == "low"
    # One length (or a missing evidence) cannot sit on an edge.
    assert disk._edge_side([_row(1.0, -5.0)]) is None
    assert disk._edge_side([_row(1.0, None), _row(2.0, -5.0)]) is None


def test_length_scale_warns_when_the_grid_still_chose_its_edge():
    from virgil.pipeline import _checks_disk

    z, ell = [-10.0, -4.0, -1.0], [1.0, 2.0, 4.0]
    assert _checks_disk.length_scale(z, ell, 1.0).status == "pass"
    check = _checks_disk.length_scale(z, ell, 1.0, edge="high")
    assert check.status == "warn" and "its own edge" in check.message


def test_at_bound_lists_every_parameter_at_a_prior_bound():
    from virgil.pipeline import _checks

    assert _checks.at_bound([]).status == "pass"
    check = _checks.at_bound(["planet.flux", "disk.flux"])
    assert check.status == "warn"
    assert "planet.flux" in check.message and "disk.flux" in check.message


def test_render_consistency_compares_the_image_with_the_model():
    from virgil.pipeline import _checks_disk

    assert _checks_disk.render_consistency(1.86, 1.90).status == "pass"
    # IW Car at n_r = 48: 2.44 against the model's 1.86.
    check = _checks_disk.render_consistency(1.86, 2.44)
    assert check.status == "warn" and "larger n_r" in check.message
    assert _checks_disk.render_consistency(None, 1.0).status == "warn"


def test_structure_unconstrained_needs_flat_evidence_and_unstable_profiles():
    from virgil.pipeline import _checks_disk

    warn = _checks_disk.structure_unconstrained(0.5, 0.4)
    assert warn.status == "warn" and "prior" in warn.message
    # Flat evidence with a stable profile is the length_scale check's case.
    assert _checks_disk.structure_unconstrained(0.5, 0.97).status == "pass"
    # An unstable profile that the evidence separates is a measured ℓ.
    assert _checks_disk.structure_unconstrained(40.0, 0.4).status == "pass"
    assert _checks_disk.structure_unconstrained(None, None).status == "pass"


def test_star_is_a_point_source_until_given_a_size_or_a_spectrum(data):
    from virgil.models import UniformDisk

    def star(**settings):
        pipeline = DiskPipeline(data, **settings)
        report = {"star": disk._star_report(pipeline.settings)}
        ctx = disk._Context(
            halffringe=1.0,
            r_in=1.0,
            r_out=9.0,
            n_ring=16,
            n_gp=16,
            wavel0=2.0e-6,
            colour=True,
            law="power_law",
            degree=1,
            star_teff=pipeline.settings["star_temperature_k"],
            star_diam=pipeline.settings["star_diameter_mas"],
            star_index=pipeline.settings["star_index"],
            companion=False,
            max_sep=1.0,
            step=1.0,
            inc_max=85.0,
            ells=(1.0,),
            ell_floor=0.5,
        )
        return disk._star(ctx), report["star"]

    point, info = star()
    assert isinstance(point, PointSource) and info["spectrum"] == "grey"
    resolved, info = star(star_diameter_mas=0.8, star_index=-4.0)
    assert isinstance(resolved, UniformDisk)
    assert float(resolved.diam) == pytest.approx(0.8)
    assert info == {
        "shape": "uniform disk",
        "diameter_mas": 0.8,
        "spectrum": "power law, index -4",
    }
    assert float(resolved.flux.index) == pytest.approx(-4.0)


def test_the_hole_is_at_least_the_stars_radius(tiny, tmp_path):
    pipeline = DiskPipeline(
        tiny,
        "gp",
        output=tmp_path / "run",
        star_diameter_mas=40.0,
        r_out_mas=60.0,
    )
    pipeline.run(through="overview")
    assert pipeline._report("overview")["r_in_mas"] == pytest.approx(20.0)
    assert pipeline._report("overview")["star"]["shape"] == "uniform disk"


@pytest.mark.integration
def test_gp_render_check_runs_and_passes_on_a_well_sampled_disc(gp_run):
    # The render path (the colour swap, the reference channel, the pixel
    # convention) must work, or every gp run shows a meaningless warning.
    pipeline, res = gp_run
    render = pipeline._report("compare")["render"]
    assert onp.isfinite(render["chi2_model"])
    assert onp.isfinite(render["chi2_render"])
    check = next(c for c in res.checks if c.name == "render_consistency")
    assert check.status == "pass", check.message
    # Direct call on the best model gives the same numbers.
    again = disk._render_stats(pipeline, res.model())
    assert again["chi2_render"] == pytest.approx(render["chi2_render"])


def _disco(wavelengths):
    """AMI DISCO data of a ring that NIRISS resolves, one block per wavelength."""
    records = [
        ami_grid_record(wavelength_m=w, pitch_m=0.6) for w in wavelengths
    ]
    record = records[0]
    if len(records) > 1:
        a, b = records
        record = {
            k: onp.concatenate([a[k], b[k]])
            for k in ("u", "v", "disco_coefficients", "disco_sigma")
        }
        record["wavelength_m"] = onp.repeat(wavelengths, a["u"].size)
        order = onp.argsort(record["disco_sigma"])  # the reader requires it
        for k in ("disco_coefficients", "disco_sigma"):
            record[k] = record[k][order]
        for k in ("disco_logamp_model_operator", "disco_phase_model_operator"):
            zero = onp.zeros_like(a[k])
            record[k] = onp.block([[a[k], zero], [zero, b[k]]])[order]
    truth = System(
        star=PointSource(flux=1.0),
        ring=MultipoleDisk(
            GaussianRing(250.0, 60.0), inc=50.0, pa=30.0, flux=0.4, n_r=48
        ),
    )
    return OIData(record).with_model(truth, key=jax.random.PRNGKey(3))


@pytest.mark.integration
@pytest.mark.parametrize("wavelengths", [(4.3e-6,), (4.3e-6, 4.8e-6)])
def test_gp_compare_runs_on_disco_data(wavelengths, tmp_path, monkeypatch):
    # DISCO data cannot be split by wavelength, which the render check did.
    monkeypatch.setattr(disk, "_GEOMETRY_LATTICE_INC", ())
    monkeypatch.setattr(disk, "_GEOMETRY_LATTICE_PA", ())
    pipeline = DiskPipeline(
        _disco(wavelengths),
        output=tmp_path / "run",
        **{**_TINY, "n_inc": 3, "r_out_mas": 600.0},
    )
    res = pipeline.run(through="compare")
    render = pipeline._report("compare")["render"]
    check = next(c for c in res.checks if c.name == "render_consistency")
    if len(wavelengths) == 1:
        assert "skipped" not in render
        assert onp.isfinite(render["chi2_model"])
        assert onp.isfinite(render["chi2_render"])
    else:  # skipped, and not reported as passing
        assert render["chi2_render"] is None
        assert check.status == "warn"
        assert "not checked" in check.message


def test_length_scale_message_is_honest_about_the_extension():
    from virgil.pipeline import _checks_disk

    z, ell = [-1.0, -4.0, -9.0], [1.0, 2.0, 4.0]
    unextended = _checks_disk.length_scale(
        z, ell, 1.0, edge="low", extended=None
    )
    assert "could not be extended" in unextended.message
    assert "ell_floor_halffringes" in unextended.message
    done = _checks_disk.length_scale(z, ell, 1.0, edge="low", extended="low")
    assert "extended once" in done.message


def test_estimated_scale_is_not_called_fitted():
    from virgil.pipeline import _checks

    assert (
        "Estimated"
        in _checks.error_scale({"mackay": 0.8}, kind="estimated").message
    )
    assert "Fitted" in _checks.error_scale({"vis_scale": 0.8}).message


# === FALLBACKS THAT USED TO BE SILENT (audit CO-1, CO-2, CO-3) ===


def _laplace_of_hessian(monkeypatch, hess):
    monkeypatch.setattr(disk, "_builder", lambda ctx, shape: None)
    monkeypatch.setattr(
        "virgil.inference.observed_information",
        lambda *a, **k: onp.asarray(hess),
    )
    return disk._laplace(None, None, ["a", "b"], {"a": 1.0, "b": 2.0}, None)


def test_a_positive_definite_laplace_covariance_gives_widths(monkeypatch):
    sd, cov = _laplace_of_hessian(monkeypatch, [[0.25, 0.0], [0.0, 1 / 9]])
    assert sd == pytest.approx({"a": 2.0, "b": 3.0}) and cov is not None


def test_a_negative_laplace_variance_is_unconstrained_not_zero(monkeypatch):
    # Not positive definite: the old clip reported sd = 0, "perfectly known".
    sd, cov = _laplace_of_hessian(monkeypatch, [[0.25, 0.0], [0.0, -1 / 9]])
    assert sd == {"a": None, "b": None}
    assert cov is None  # no Laplace evidence from it


def test_an_indefinite_hessian_gives_no_widths_though_its_inverse_diagonal_is_positive(
    monkeypatch,
):
    # H^-1 = [[1, 2], [2, 1]]: a positive diagonal, but no Gaussian, so no
    # widths (laplace_pd then fails rather than reading them).
    hess = onp.linalg.inv([[1.0, 2.0], [2.0, 1.0]])
    sd, cov = _laplace_of_hessian(monkeypatch, hess)
    assert cov is None and sd == {"a": None, "b": None}


def test_a_programming_error_in_the_laplace_step_is_not_swallowed(monkeypatch):
    def broken(*a, **k):
        raise TypeError("a bug")

    monkeypatch.setattr(disk, "_builder", lambda ctx, shape: None)
    monkeypatch.setattr("virgil.inference.observed_information", broken)
    with pytest.raises(TypeError, match="a bug"):
        disk._laplace(None, None, ["a"], {"a": 1.0}, None)


def test_a_numerical_laplace_failure_warns_and_gives_none(monkeypatch):
    def singular(*a, **k):
        raise onp.linalg.LinAlgError("singular")

    monkeypatch.setattr(disk, "_builder", lambda ctx, shape: None)
    monkeypatch.setattr("virgil.inference.observed_information", singular)
    with pytest.warns(RuntimeWarning, match="could not be computed"):
        sd, cov = disk._laplace(None, None, ["a"], {"a": 1.0}, None)
    assert sd == {"a": None} and cov is None


def _synthetic_compare(name, sd):
    "Minimal overview, geometry and compare reports for ``_fit_checks``."
    row = {
        "name": "best",
        "n": 1,
        "bic": 0.0,
        "ell_mas": 2.0,
        "log_evidence": -1.0,
        "sd": sd,
    }
    overview = {"resolution_mas": 2.0}
    geometry = {"laplace_sd": sd, "grid": {"n_minima": 1}}
    compare = {
        "best": "best",
        "rows": [
            row,
            {**row, "name": "other", "ell_mas": 4.0, "log_evidence": -9.0},
        ],
        "grid": {"on_grid_edge": None, "extended": None},
        "outer_fraction": 0.0,
        "inc_deg": 40.0,
        "pa_sd_deg": sd.get("pa"),
        "at_bound": [],
        "raised_search": None,
        "residual_search": {"delta_chi2": 0.0},
        "degree": 1,
        "evidence_spread": 8.0,
        "profile_correlation": 0.5,
        "inner_fraction": 0.0,
        "inner_correlation": 0.0,
        "render": {"chi2_model": 1.0, "chi2_render": 1.0},
        "n_best": 1,
        "split_counts": [],
    }
    return overview, geometry, compare


@pytest.mark.parametrize("model", ["gp", "rings"])
def test_a_missing_laplace_width_is_flagged_and_reaches_the_other_checks(
    model,
):
    # A non-positive-definite Hessian leaves sd = None (never 0): the
    # laplace_pd check fails and names it, and the inclination check, which
    # reads the position angle's spread, accepts None.
    settings = dict(DiskPipeline._DEFAULTS)
    entry = disk.models()[model]
    for sd, status in (
        ({"pa": 5.0, "inc": 2.0}, "pass"),
        ({"pa": None, "inc": 2.0}, "fail"),
    ):
        overview, geometry, compare = _synthetic_compare(model, sd)
        checks = {
            c.name: c
            for c in disk._fit_checks(
                entry, settings, overview, geometry, compare
            )
        }
        assert checks["laplace_pd"].status == status
        assert checks["inclination"].status in ("pass", "warn", "fail")
        if status == "fail":
            assert "geometry.pa" in checks["laplace_pd"].message
            assert checks["laplace_pd"].value == 2  # geometry and best row


def _quadratic(a0, r0):
    """``-log L = ½ dᵀ A d``, ``d = (a - a0, r - r0)``, ``A = [[4, 1], [1, 2]]``:
    free variances 2/7, 4/7; a's is 1/4 with r held."""
    return lambda a, r: 2 * (a - a0) ** 2 + (a - a0) * (r - r0) + (r - r0) ** 2


def _saddle(slope):
    """Indefinite ``-log L = 2a² + 3a(r-1) - (r-1)²/2 + slope (r-1)``."""
    return lambda a, r: (
        2 * a**2 + 3 * a * (r - 1) - 0.5 * (r - 1) ** 2 + slope * (r - 1)
    )


# (nll, a, r, variances, held), for a prior r >= 1. Each nll is stationary
# in a at (a, r); r is held when -log L keeps falling past r = 1 (KKT).
_BOUND_CASES = {
    # an interior maximum just inside the bound: free, with its evidence
    "interior": (_quadratic(0.3, 1.0005), 0.3, 1.0005, (2 / 7, 4 / 7), False),
    # a convex active bound (minimum at r = 0.9): the full Hessian is
    # positive definite, but its inverse would let a use excursions to r < 1
    "convex-active": (_quadratic(0.3, 0.9), 0.275, 1.0, (0.25,), True),
    # the same, stopped just inside the bound as fit does
    "convex-active-inside": (
        _quadratic(0.3, 0.9),
        0.3 - 0.1005 / 4,
        1.0005,
        (0.25,),
        True,
    ),
    # an indefinite active bound, as on the golden disk
    "indefinite-active": (_saddle(1.0), 0.0, 1.0, (0.25,), True),
    # an interior saddle: not a maximum, so no widths at all
    "saddle": (_saddle(0.0), 0.0, 1.0, (None, None), False),
}


@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize("case", list(_BOUND_CASES))
def test_a_parameter_near_a_bound_is_held_only_where_the_bound_is_active(
    monkeypatch, case
):
    import numpyro.distributions as dist

    nll, a, r, variances, held = _BOUND_CASES[case]

    def loglike(z, params, model, data, **options):
        v = model(**dict(zip(params, z)))
        return -nll(v["a"], v["r"])

    # the real (jax) Hessian and gradient of an analytic -log L
    for where in ("virgil.inference.loglike", "virgil.likelihood.loglike"):
        monkeypatch.setattr(where, loglike)
    monkeypatch.setattr(disk, "_builder", lambda ctx, shape: lambda **v: v)
    monkeypatch.setattr(
        disk,
        "_ring_priors",
        lambda ctx, shape: {"r": dist.LogUniform(1.0, 10.0)},
    )
    sd, cov = disk._laplace(
        None, None, ["a", "r"], {"a": a, "r": r}, None, near=["r"]
    )

    names = ["a"] if held else ["a", "r"]
    assert sd == {
        k: None if v is None else pytest.approx(v**0.5, rel=1e-6)
        for k, v in zip(names, variances)
    }
    # no evidence at an active bound, nor at a saddle
    assert (cov is not None) == (case == "interior")


def test_a_ring_fit_never_starts_on_the_r_in_bound():
    from virgil.pipeline import disk

    ctx = types.SimpleNamespace(r_in=1.0, r_out=6.0, halffringe=1.0)
    # the grids' first node is r_in: started there, the flat fit cannot leave
    assert disk._radius_start(ctx, 1.0) == 1.5
    assert disk._radius_start(ctx, 3.0) == 3.0
    # a prior narrower than a half-fringe starts at its middle
    narrow = types.SimpleNamespace(r_in=1.0, r_out=1.6, halffringe=1.0)
    assert disk._radius_start(narrow, 1.0) == pytest.approx(1.3)


@pytest.mark.parametrize("model", ["gp", "rings"])
def test_a_geometry_bound_is_reported_by_at_bound_not_laplace_pd(model):
    # The geometry ring on its r_in bound has no width (it is held fixed):
    # at_bound names it and laplace_pd, which counts the free widths,
    # passes. A free width that is missing still fails.
    settings = dict(DiskPipeline._DEFAULTS)
    entry = disk.models()[model]
    for sd, status in (
        ({"pa": 5.0, "inc": 2.0}, "pass"),
        ({"pa": None, "inc": 2.0}, "fail"),
    ):
        overview, geometry, compare = _synthetic_compare(model, sd)
        geometry["at_bound"] = ["r1"]
        checks = {
            c.name: c
            for c in disk._fit_checks(
                entry, settings, overview, geometry, compare
            )
        }
        assert checks["at_bound"].status == "warn"
        assert checks["at_bound"].value == ["geometry.r1"]
        # the geometry seed's own wording: it does not advise widening r_in
        assert "geometry fit" in checks["at_bound"].message
        assert "Widen the prior" not in checks["at_bound"].message
        assert checks["laplace_pd"].status == status


@pytest.mark.parametrize("missing", ["report", "factor", "list"])
def test_a_rescale_run_without_its_profile_scale_raises(
    tiny, tmp_path, missing
):
    # error_scale="auto" is the rescale for the GP: a missing or unusable
    # profile report must not fall back to the quoted errors (factor 1.0).
    pipeline = DiskPipeline(tiny, "gp", output=tmp_path / "run", **_TINY)
    if missing != "report":
        folder = pipeline.output / "stages" / "profile"
        folder.mkdir(parents=True)
        text = {"factor": '{"error_scale_factor": null}', "list": "[1, 2]"}
        (folder / "report.json").write_text(text[missing])
    with pytest.raises(RuntimeError, match="rerun the profile stage"):
        pipeline._rescale_factor()


def test_a_quoted_error_run_needs_no_profile_scale(tiny, tmp_path):
    pipeline = DiskPipeline(tiny, "rings", output=tmp_path / "run", **_TINY)
    assert pipeline._rescale_factor() == 1.0


@pytest.mark.parametrize(
    "error, raises",
    [(FloatingPointError, False), (TypeError, True)],
)
def test_the_evidence_failure_is_narrow(monkeypatch, error, raises):
    # A numerical failure loses that one evidence (with a warning); a bug is
    # not turned into a warning.
    fit = types.SimpleNamespace(
        model=None, chi2=10.0, n_free=3, info={"converged": True, "steps": 5}
    )
    pipe = types.SimpleNamespace(
        output=pathlib.Path("unused"),
        processed=types.SimpleNamespace(n_independent=10),
        _ctx=lambda: types.SimpleNamespace(halffringe=2.0),
        _rescale_factor=lambda: 1.0,
    )
    monkeypatch.setattr(disk, "_gp_fit", lambda *a, **k: (fit, {}))
    monkeypatch.setattr(disk, "_save_fit", lambda *a, **k: None)

    def evidence(*a, **k):
        raise error("x")

    monkeypatch.setattr("virgil.imaging.log_evidence", evidence)
    if raises:
        with pytest.raises(error):
            disk._score_ell(pipe, 1.0, None, None, 0)
    else:
        with pytest.warns(RuntimeWarning, match="evidence"):
            row = disk._score_ell(pipe, 1.0, None, None, 0)
        assert row["log_evidence"] is None


def test_auto_error_scale_falls_back_to_quoted_with_gains(data, tmp_path):
    gained = data.with_gains(telescope=0.05)
    pipeline = DiskPipeline(gained, "gp", output=tmp_path / "run", **_TINY)
    with pytest.warns(UserWarning, match="falls back to 'quoted'.*gains"):
        assert pipeline.error_mode == "quoted"
    plain = DiskPipeline(data, "gp", output=tmp_path / "plain", **_TINY)
    assert plain.error_mode == "rescale"
    # An explicit request is not overridden.
    explicit = DiskPipeline(
        gained,
        "gp",
        output=tmp_path / "explicit",
        **{**_TINY, "error_scale": "rescale"},
    )
    assert explicit.error_mode == "rescale"


# The three folds before CS-F4a, kept verbatim as the reference for the one fold.
def _old_fold_fit_values(values, n, degree):
    pa = float(onp.asarray(values["pa"]))
    if 0.0 <= pa < 180.0:
        return values
    out = dict(values)
    folded = pa % 180.0
    out["pa"] = onp.asarray(folded)
    if "pa_vec" in out:
        angle = math.radians(folded)
        out["pa_vec"] = onp.asarray([math.cos(angle), math.sin(angle)])
    if (pa % 360.0) >= 180.0:
        for i in range(1, n + 1):
            for j in range(1, degree + 1):
                for part in ("re", "im"):
                    key = f"h{i}_{part}{j}"
                    out[key] = onp.asarray(out[key]) * (-1.0) ** j
    return out


def _old_fold_gp_values(values, degree):
    pa = float(onp.asarray(values["disk.pa"]))
    if 0.0 <= pa < 180.0:
        return values
    out = dict(values)
    folded = pa % 180.0
    out["disk.pa"] = onp.asarray(folded)
    if "disk.pa_vec" in out:
        angle = math.radians(folded)
        out["disk.pa_vec"] = onp.asarray([math.cos(angle), math.sin(angle)])
    site = "disk.harmonics.z"
    if degree and (pa % 360.0) >= 180.0 and site in out:
        orders = onp.arange(1, degree + 1, dtype=float)
        out[site] = onp.asarray(out[site]) * ((-1.0) ** orders)[None, :, None]
    return out


def _old_fold_pa(samples, pa_site, parity, centre):
    pa = onp.asarray(samples[pa_site], dtype=float)
    turns = onp.floor((pa - centre + 90.0) / 180.0)
    flip = (turns % 2.0) == 1.0
    out = dict(samples)
    out[pa_site] = pa - 180.0 * turns
    for site, sign in parity.items():
        x = onp.asarray(samples[site], dtype=float)
        f = flip.reshape(flip.shape + (1,) * (x.ndim - flip.ndim))
        out[site] = onp.where(f, x * onp.asarray(sign, dtype=float), x)
    return out


def _fold_boundary_angles():
    # every multiple of 180° (and of 360°) with its neighbours a few ulps either side
    pts = [-1e-300, 1e-300, -5e-324, 5e-324]
    for k in range(-6, 7):
        x = 180.0 * k
        pts += [x, onp.nextafter(x, onp.inf), onp.nextafter(x, -onp.inf)]
        for _ in range(3):
            pts += [
                onp.nextafter(pts[-2], onp.inf),
                onp.nextafter(pts[-1], -onp.inf),
            ]
    pts += list(onp.random.default_rng(3).uniform(-900.0, 900.0, 400))
    return [float(x) for x in pts]


def _same_values(a, b):
    assert a.keys() == b.keys()
    for k in a:
        xa, xb = onp.asarray(a[k]), onp.asarray(b[k])
        assert xa.dtype == xb.dtype and xa.shape == xb.shape, k
        onp.testing.assert_array_equal(xa, xb, err_msg=k)


def test_one_fold_reproduces_the_fit_folds_including_pa_vec():
    # Fixed window [0, 180): ring and GP fits, at and beside every boundary.
    n, degree = 2, 2
    ring_parity = disk._ring_parity(n, degree)
    gp_parity = disk._gp_parity(degree)
    for pa in _fold_boundary_angles():
        ring = {
            "pa": onp.asarray(pa),
            "pa_vec": onp.array(
                [onp.cos(onp.radians(pa)), onp.sin(onp.radians(pa))]
            ),
            "inc": onp.asarray(40.0),
            **{
                k: onp.asarray(0.3 + 0.01 * i, dtype="float32")
                for i, k in enumerate(ring_parity)
            },
        }
        _same_values(
            disk._fold_pa(ring, "pa", ring_parity, vec_site="pa_vec"),
            _old_fold_fit_values(ring, n, degree),
        )
        gp = {
            "disk.pa": onp.asarray(pa),
            "disk.pa_vec": onp.array([0.6, 0.8]),
            "disk.harmonics.z": onp.linspace(
                -1.0, 1.0, 12, dtype="float32"
            ).reshape(2, 2, 3),
        }
        _same_values(
            disk._fold_pa(gp, "disk.pa", gp_parity, vec_site="disk.pa_vec"),
            _old_fold_gp_values(gp, degree),
        )
        # no latents (degree 0), and a vector-free fit
        bare = {"disk.pa": onp.asarray(pa)}
        _same_values(
            disk._fold_pa(
                bare, "disk.pa", disk._gp_parity(0), vec_site="disk.pa_vec"
            ),
            _old_fold_gp_values(bare, 0),
        )


def test_one_fold_reproduces_the_posterior_fold_and_turns_pa_vec():
    # About a centre: pa_vec turns with pa, else the chains disagree on it.
    rng = onp.random.default_rng(1)
    pa = onp.concatenate(
        [rng.uniform(-900.0, 900.0, 300), onp.array(_fold_boundary_angles())]
    )
    pa = pa[: pa.size // 2 * 2]
    samples = {
        "pa": pa.reshape(2, -1),
        "pa_vec": rng.normal(size=(2, pa.size // 2, 2)),
        "h1_re1": rng.normal(size=(2, pa.size // 2)),
        "z": rng.normal(size=(2, pa.size // 2, 2, 3)),
    }
    parity = {"h1_re1": -1.0, "z": onp.array([-1.0, 1.0])[None, :, None]}
    # the fold is by 180° turns, so a centre exactly on a boundary is its own check
    for centre in (0.0, 2.0, 90.0, 180.0, 359.5, -45.0):
        for dtype in ("float64", "float32"):
            # float32 draws too: the old fold cast the sampled sites to float64
            sub = {k: v.astype(dtype) for k, v in samples.items()}
            new = disk._fold_pa(sub, "pa", parity, centre, vec_site="pa_vec")
            old = _old_fold_pa(sub, "pa", parity, centre)
            vec = new.pop("pa_vec")
            turns = onp.floor((sub["pa"].astype(float) - centre + 90) / 180.0)
            sign = onp.where(turns % 2 == 1, -1.0, 1.0)[..., None]
            onp.testing.assert_array_equal(vec, sign * sub["pa_vec"])
            old.pop("pa_vec")
            _same_values(new, old)


def test_one_fold_keeps_the_dtype_of_a_fitted_point():
    # An unflipped fit keeps its harmonics as they were; a flipped one keeps their dtype.
    parity = disk._ring_parity(1, 1)
    base = {k: onp.asarray(0.5, dtype="float32") for k in parity}
    for pa in (-30.0, 200.0, 30.0 + 360.0):
        out = disk._fold_pa({**base, "pa": onp.asarray(pa)}, "pa", parity)
        assert all(out[k].dtype == onp.float32 for k in parity)
    outside = {**base, "pa": onp.asarray(100.0)}
    assert disk._fold_pa(outside, "pa", parity) is outside


def test_new_ring_defaults_have_one_source(monkeypatch):
    plain = _context()
    coloured = dataclasses.replace(
        plain, colour=True, degree=2, law="blackbody"
    )
    held = {
        "inc": 50.0,
        "pa": 20.0,
        "pa_vec": onp.array([1.0, 0.0]),
        "r1": 4.0,
        "s1": 1.0,
        "f1": 0.2,
    }
    for ctx in (plain, coloured):
        placeholder = disk._fill_new(ctx, held, 2)
        start = disk._ring_start(ctx, held, 2, {"r": 6.0, "f": 0.1})
        shape = disk._Shape(2, ctx.colour, ctx.degree, False)
        # ring 2 of the base carries stale values: the scan resets them
        stale = {**placeholder, "a2": 9.0, "h2_re1": 0.5, "h2_im1": -0.5}
        seen = {}
        monkeypatch.setattr(
            disk, "_ring_scene", lambda c, sh, v: seen.update(v) or v
        )
        disk._scan_model(ctx, shape, stale, rnew=6.0, fnew=0.1)
        monkeypatch.undo()
        assert (seen["r2"], seen["f2"]) == (6.0, 0.1)
        defaults2 = disk._ring_defaults(ctx, 2, ctx.colour, ctx.degree)
        assert defaults2.items() <= seen.items()
        for ring in (1, 2):
            expect = (
                {f"a{ring}": disk._colour_start(ctx)} if ctx.colour else {}
            ) | {
                f"h{ring}_{part}{j}": 0.0
                for j in range(1, ctx.degree + 1)
                for part in ("re", "im")
            }
            assert (
                disk._ring_defaults(ctx, ring, ctx.colour, ctx.degree)
                == expect
            )
            assert expect.items() <= placeholder.items()
            assert expect.items() <= start.items()
        assert (placeholder["r2"], placeholder["f2"]) == (ctx.r_in, 0.01)
        assert (start["r2"], start["f2"]) == (6.0, 0.1)


def test_gp_fit_folds_the_released_geometry(monkeypatch):
    # The synthetic truth has pa = 30 deg, so only a stubbed fit reaches the fold.
    import virgil.fitting

    data = vlti_oidata(
        wavelengths_m=onp.array([2.0e-6]),
        hour_angles_h=(-1.0, 1.0),
        sigma_v2=0.01,
        sigma_cp_deg=3.0,
    )

    def fake_fit(model, priors, data, **kw):
        values = {
            k: onp.full(onp.shape(model.get(k)), 0.1)
            for k in priors
            if k not in ("disk.pa", "disk.inc")
        }
        if "disk.pa" in priors:
            values["disk.pa"] = onp.asarray(210.0)
            values["disk.pa_vec"] = onp.array([-0.866, -0.5])
            values["disk.inc"] = onp.asarray(50.0)
        return types.SimpleNamespace(values=values, info={}, model=model)

    monkeypatch.setattr(virgil.fitting, "fit", fake_fit)
    ctx = _context()
    p = types.SimpleNamespace(
        _ctx=lambda: ctx, processed=data, _progress_kw={}
    )
    geo = {"gp_sigma": 1.0, "inc": 50.0, "pa": 30.0, "f1": 0.4}
    fit, _ = disk._gp_fit(p, 1.7, None, geo, degree=2, release=True)
    assert float(fit.values["disk.pa"]) == pytest.approx(30.0)
    onp.testing.assert_allclose(
        fit.values["disk.pa_vec"], [onp.cos(onp.pi / 6), 0.5]
    )
    z = fit.values["disk.harmonics.z"]
    assert onp.all(z[:, 0] == -0.1) and onp.all(z[:, 1] == 0.1)


def test_new_ring_defaults_never_replace_held_values(monkeypatch):
    ctx = dataclasses.replace(
        _context(), colour=True, degree=2, law="blackbody"
    )
    held = {
        "inc": 50.0,
        "pa": 20.0,
        "r1": 4.0,
        "s1": 1.0,
        "f1": 0.2,
        "a1": -1.5,
        "h1_re1": 0.3,
    }
    new = {"r": 6.0, "f": 0.1}
    for v in (
        disk._fill_new(ctx, held, 2),
        disk._ring_start(ctx, held, 2, new),
    ):
        assert held.items() <= v.items()
    monkeypatch.setattr(disk, "_ring_scene", lambda ctx, shape, v: v)
    shape = disk._Shape(2, True, 2, False)
    v = disk._scan_model(
        ctx, shape, {**held, "a2": 9.0, "h2_im2": 9.0}, rnew=6.0, fnew=0.1
    )
    assert v == {
        **held,
        "r2": 6.0,
        "s2": 1.0,
        "f2": 0.1,
        "a2": disk._colour_start(ctx),
        "h2_re1": 0.0,
        "h2_im1": 0.0,
        "h2_re2": 0.0,
        "h2_im2": 0.0,
    }


def _ring_point():
    ctx, shape = _context(), disk._Shape(1, False, 1, False)
    priors = disk._ring_priors(ctx, shape)
    values = {"inc": 55.0, "pa": 30.0, "r1": 5.0, "s1": 1.0, "f1": 0.4}
    values |= {"h1_re1": 0.3, "h1_im1": 0.1}
    data = vlti_oidata(
        wavelengths_m=onp.linspace(1.6e-6, 2.4e-6, 3),
        hour_angles_h=(-2.0, 0.0, 2.0),
        sigma_v2=0.01,
        sigma_cp_deg=3.0,
    ).with_model(disk._ring_scene(ctx, shape, values))
    return ctx, shape, priors, values, data


def test_ring_widths_follow_the_fitted_error_scales():
    ctx, shape, priors, values, data = _ring_point()
    names = list(priors)
    scaled = {**values, "noise.vis_scale": 4.0, "noise.phi_scale": 4.0}
    sd, _ = disk._laplace(ctx, shape, names, values, data)
    wide, _ = disk._laplace(ctx, shape, names, scaled, data)
    assert wide == pytest.approx({k: 4.0 * v for k, v in sd.items()}, rel=1e-4)


def test_ring_evidence_counts_normalizers_priors_and_orderings(monkeypatch):
    from virgil.inference import loglike

    ctx, shape, _, values, data = _ring_point()
    shape = disk._Shape(2, False, 1, False)
    values |= {"r2": 8.0, "s2": 1.0, "f2": 0.1, "h2_re1": 0.0, "h2_im1": 0.0}
    priors = disk._ring_priors(ctx, shape)
    names = list(priors)
    var = 0.04  # the likelihood-only covariance is var * identity
    cov = var * onp.eye(len(names))
    monkeypatch.setattr(disk, "_laplace", lambda *a, **k: ({"pa": 1.0}, cov))
    scene = disk._ring_scene(ctx, shape, values)
    monkeypatch.setattr(disk, "_load_candidate", lambda p, n: (values, scene))
    monkeypatch.setattr(disk, "_save_best", lambda p, n: (values, scene))
    monkeypatch.setattr(disk, "_residual_search", lambda p, model: None)
    monkeypatch.setattr(disk, "_companion_report", lambda p, x: None)
    monkeypatch.setattr(disk, "_plot_summary_file", lambda p, model: None)
    monkeypatch.setattr(disk, "_common_compare", lambda p, m, c, extra: extra)
    row = {"n": 2, "name": "rings_2", "planet": False, "bic": 0.0}
    p = types.SimpleNamespace(
        _ctx=lambda: ctx,
        processed=data,
        error_mode="quoted",
        _report=lambda stage: {"candidates": [{**row, "chi2": 1.0}]},
    )
    got = disk._compare_rings(p)["rows"][0]["log_evidence"]

    lnl = loglike(
        onp.array([values[k] for k in names]),
        names,
        lambda **v: disk._ring_scene(ctx, shape, v),
        data,
    )
    log_prior = -math.log(360.0) + sum(
        float(priors[k].log_prob(values[k])) for k in names if k != "pa"
    )
    # posterior precision: 1/var, plus 1/sd^2 for each Gaussian harmonic
    harmonic = 1.0 / var + disk._HARMONIC_SCALE**-2
    n_harm = sum(k.startswith("h") for k in names)
    logdet = -n_harm * math.log(harmonic) + (len(names) - n_harm) * math.log(
        var
    )
    expected = (
        float(lnl)
        + log_prior
        + math.log(2.0)  # two rings, sorted by radius
        + 0.5 * len(names) * math.log(2.0 * math.pi)
        + 0.5 * logdet
    )
    assert got == pytest.approx(expected, abs=1e-3)


@pytest.mark.integration
@pytest.mark.parametrize("run", ["gp_run", "rings_run"])
def test_a_chosen_fit_that_did_not_converge_fails(run, request):
    pipeline, _ = request.getfixturevalue(run)
    reports = {
        s: pipeline._report(s)
        for s in ("load", "overview", "geometry", "profile", "compare")
    }
    compare = reports["compare"]
    for converged, statuses in ((False, ["fail"]), (True, [])):
        rows = [
            r
            | {
                "converged": converged
                if r is disk._best_row(compare)
                else False
            }
            for r in compare["rows"]
        ]
        _, checks = pipeline._summarize(
            reports | {"compare": compare | {"rows": rows}}
        )
        assert [c.status for c in checks if c.name == "converged"] == statuses
