"""How much the two flagged fits' final loss depends on rounding.

The comparison flagged ``radio_image_free_flux`` and ``mem_disc_float32``.
Here each is run from its own start (seed 0) and from seven starts moved by
1e-6 in ``log_brightness`` (seeds 1 to 7), with the virgil on ``PYTHONPATH``.
The seeds and the size were fixed before any run::

    PYTHONPATH=src python design/lbfgs_guard/spread.py out.json
"""

import json
import sys
import warnings

import numpy as onp

import compare

NAMES = ("radio_image_free_flux", "mem_disc_float32")
SIDE = {"radio_image_free_flux": 16, "mem_disc_float32": 32}

warnings.simplefilter("ignore")
real = compare.fit
out = {}
for name in NAMES:
    for seed in range(8):
        shape = (SIDE[name],) * 2
        nudge = 1e-6 * onp.random.default_rng(seed).standard_normal(shape)
        nudge *= seed > 0

        def nudged(*args, **kwargs):
            init = {**kwargs.get("init", {}), "log_brightness": nudge}
            return real(*args, **{**kwargs, "init": init})

        compare.fit = nudged
        info = compare.FITS[name]().info
        out[f"{name} {seed}"] = {
            k: info[k] for k in ("converged", "steps", "loss")
        }
        print(name, seed, out[f"{name} {seed}"], flush=True)
        with open(sys.argv[1], "w") as f:
            json.dump(out, f)
