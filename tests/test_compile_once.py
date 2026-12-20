"""A repeated call on same-shaped inputs compiles its kernels only once.

Guards the jit-recompile audit: `fit(progress=True)` (the chunked loop) and
`imaging.diagnose` must not rebuild a kernel per call.
"""

import warnings

import jax
import numpyro.distributions as dist
import pytest

import virgil.fitting
from virgil.coverage import ami_grid_record
from virgil.fitting import fit
from virgil.imaging import diagnose
from virgil.models import BinaryModelCartesian, Image, PointSource, System
from virgil.oidata import OIData
from virgil.scenes import gaussian_blob

from ._compiles import count_compiles

PRIORS = {
    "dra": dist.Uniform(-400.0, 400.0),
    "ddec": dist.Uniform(-400.0, 400.0),
    "flux": dist.Uniform(0.0, 0.5),
}


@pytest.mark.parametrize("method", ["lm", "lbfgs", "adam"])
def test_fit_with_progress_compiles_once(method, monkeypatch):
    # Tiny chunks so that each method runs several chunk-to-chunk rounds.
    monkeypatch.setattr(virgil.fitting, "_LM_CHUNK", 2)
    monkeypatch.setattr(virgil.fitting, "_LBFGS_CHUNK", 3)
    monkeypatch.setattr(virgil.fitting, "_ADAM_CHUNK", 3)
    data = OIData(ami_grid_record(pitch_m=0.5)).with_model(
        BinaryModelCartesian(150.0, -80.0, 0.02), key=jax.random.PRNGKey(0)
    )
    start = BinaryModelCartesian(60.0, -20.0, 0.005)
    reports = []
    options = {"max_steps": 10} if method == "adam" else {}
    # new numbers (limits, rates, budget) must not recompile
    later = (
        {
            "max_steps": 7,
            "learning_rate": 0.5,
            "adam_eps": 1e-6,
            "time_limit": 1e6,
        }
        if method == "adam"
        else {}
    )
    fit(start, PRIORS, data, method=method, progress=reports.append, **options)
    assert len(reports) > 1  # several chunks ran
    with count_compiles() as compiles:
        fit(
            start,
            PRIORS,
            data,
            method=method,
            progress=reports.append,
            **later,
        )
    assert compiles == []


@pytest.mark.parametrize("method", ["lbfgs", "adam"])
def test_a_bar_with_varying_chunk_lengths_compiles_no_more(
    method, fake_tqdm, monkeypatch
):
    # The chunk length is a traced bound: one step a chunk, doubling to the
    # cap, a shorter last chunk and a new max_steps all share the kernels.
    monkeypatch.setattr(virgil.fitting, "_LBFGS_CHUNK", 5)
    monkeypatch.setattr(virgil.fitting, "_ADAM_CHUNK", 5)
    data = OIData(ami_grid_record(pitch_m=0.5)).with_model(
        BinaryModelCartesian(150.0, -80.0, 0.02), key=jax.random.PRNGKey(0)
    )
    start = BinaryModelCartesian(60.0, -20.0, 0.005)
    options = {"max_steps": 12, "gtol": 1e-30}  # never converges early
    kwargs = {"method": method, "progress": True}

    def run(**changes):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return fit(start, PRIORS, data, **kwargs, **(options | changes))

    # Pure doubling (1, 2, 4, 5, ...) for the warm-up, so it does not depend
    # on the clock: a build that recompiled per length would still compile
    # the lengths below (L-BFGS bounds 3, 5, 6, ...; Adam's 5 steps) afresh.
    monkeypatch.setattr(virgil.fitting, "_BAR_CHUNK_SECONDS", 1e9)
    run()
    assert fake_tqdm.made[0].n == 12
    with count_compiles() as compiles:
        monkeypatch.setattr(virgil.fitting, "_BAR_CHUNK_SECONDS", 1e-9)  # 1
        run()
        if method == "adam":  # a 5-step chunk the warm-up never ran; a
            monkeypatch.setattr(virgil.fitting, "_BAR_CHUNK_SECONDS", 1e9)
            run(max_steps=20)  # longer L-BFGS run would stall, compiling
    assert compiles == []


def test_diagnose_compiles_once():
    blob = gaussian_blob(16, 60.0, 100.0, 150.0, -100.0)
    model = System(
        star=PointSource(), env=Image.from_brightness(blob, 60.0, flux=0.1)
    )
    data = OIData(ami_grid_record(pitch_m=0.5)).with_model(
        model, key=jax.random.PRNGKey(3)
    )
    diagnose(model, data)  # warm up
    with count_compiles() as compiles:
        diagnose(model, data)
    assert compiles == []
