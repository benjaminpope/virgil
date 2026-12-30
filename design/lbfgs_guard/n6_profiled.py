"""The 20 profiled-error-scale fits the fault was first seen on.

The set-up of the diagnosis of virgil-validation's N6 check 5 (2026-12-24):
seeds 5, 164, 175, 0 and 3, the 19 flux ratios started at 0.7, 1.0 and 5.0
with gtol 1e-7, and at 0.7 with gtol 1e-4. Committed before being run on
either side. Run from a virgil-validation checkout at d370c7fc, which holds
the data generator, with the virgil to test on ``PYTHONPATH``::

    python n6_profiled.py out.json
"""

import json
import sys
import warnings

import jax
import numpy as onp
import numpyro.distributions as dist
import yaml

import virgil.models as vm
from crosscheck import noise_radio as nr
from virgil.fitting import fit
from virgil.radio import CalibrationNuisance, ComplexVisData
from virgil_bridge.noise_radio import flux_start

jax.config.update("jax_enable_x64", True)
warnings.simplefilter("ignore")

with open("design/n6_noise_criteria.yml") as f:
    crit = yaml.safe_load(f)
cfg = crit["check5_cv"]["data"]
scene = nr.linear_scene(crit["generator"])
positions = list(zip(scene["east"].tolist(), scene["north"].tolist()))
ratios = [f"ratio{i}" for i in range(1, 20)]


def model(**v):
    return vm.System(
        **{
            f"s{i}": vm.PointSource(
                flux=v[f"ratio{i}"] if i else 1.0, dra=e, ddec=n
            )
            for i, (e, n) in enumerate(positions)
        }
    )


out = {}
for seed in (5, 164, 175, 0, 3):
    vis = nr.linear_draw(cfg, scene, key=[crit["seeds"]["root"], 5, 0, seed])
    data = ComplexVisData.from_arrays(
        scene["u"],
        scene["v"],
        vis,
        1 / cfg["quoted_sigma_jy"] ** 2,
        scene["freq"],
    )
    nu = CalibrationNuisance(data, sigmas="profile", alpha=False)
    priors = {**nu.priors(), **{r: dist.Uniform(0.0, 10.0) for r in ratios}}
    term = data.term(
        lambda v: model(**v), nu, mask=scene["fold"] != 0, chi2="direct"
    )
    for start, gtol in ((0.7, 1e-7), (1.0, 1e-7), (5.0, 1e-7), (0.7, 1e-4)):
        init = {
            **nu.defaults(),
            "cal.flux": flux_start(scene, vis),
            **{r: start for r in ratios},
        }
        info = fit(
            model, priors, (), likelihoods=[term], init=init, gtol=gtol
        ).info
        name = f"seed {seed}, start {start}, gtol {gtol:g}"
        out[name] = {
            k: info[k] for k in ("method", "converged", "stop", "steps")
        } | {
            "loss": info["loss"],
            "at_bound": len(info["at_bound"]),
            "tol": gtol * sum(info["ndata"]),
        }
        print(name, out[name], flush=True)
        with open(sys.argv[1], "w") as f:
            json.dump(out, f)
