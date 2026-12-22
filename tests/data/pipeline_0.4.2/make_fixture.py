"""Write the 0.4.2 run folders of ``tests/data/pipeline_0.4.2``.

Run once from a checkout of the ``v0.4.2`` tag, as
``PYTHONPATH=.:src python make_fixture.py OUT``: tiny sampler settings on the
simulated data of the pipeline tests, each pipeline built with ``from_oifits``
so that a later run can rebuild the same data. ``OUT/<name>/run`` is the run
folder. ``OUT/<name>/input/*.oifits`` is kept only for the orbit; for the
others ``run/data/processed.oifits`` holds the same arrays.

Every dataset has three telescopes, hence no ``cp_noise``. For four or more
the closure-phase covariance comes from an SVD whose basis differs between
LAPACKs, and the data hash covers it; with three the hash is the same on every
platform.

PNGs and notebooks are empty placeholders (resume checks only that they
exist). The ``run.json`` file digests are recomputed after that. The orbit's
band checkpoints (pickles, not outputs of any stage) are dropped and its alias
table is written without posterior draws.
"""

import hashlib
import json
import shutil
import sys
from pathlib import Path

import jax
import numpy as onp

from tests import _orbit_pipeline as to
from tests import _shared
from tests import test_pipeline_binary as tb
from tests import test_pipeline_disk as td
from tests import test_pipeline_image as ti
from tests import test_pipeline_star as ts
from virgil import coverage
from virgil.aliases import AliasResult
from virgil.coverage import vlti_oidata
from virgil.oifits import write_oifits
from virgil.pipeline import (
    BinaryPipeline,
    DiskPipeline,
    ImagingPipeline,
    OrbitPipeline,
    StarPipeline,
)

out = Path(sys.argv[1])
shutil.rmtree(out, ignore_errors=True)
EMPTY_NOTEBOOK = (
    '{"cells": [], "metadata": {}, "nbformat": 4, "nbformat_minor": 5}\n'
)
QL = {"quicklook_execute": False}
# Three telescopes: the simulators below read these defaults and globals.
UTS = coverage.VLTI_UTS[:3]
coverage.vlti_oidata.__defaults__ = (
    UTS,
    *coverage.vlti_oidata.__defaults__[1:],
)
_shared.STATIONS = _shared.STATIONS[:3]
_shared.PAIRS = onp.array([[1, 2], [1, 3], [2, 3]])
_shared.TRIANGLES = onp.array([[1, 2, 3]])
# Three telescopes see little: more frames per night and a fourth night.
to._night = lambda mjd, rotation: _shared.vlti_night(
    mjd, 6, rotation, d_phi=0.02, stations=True
)
SHORT = onp.array([[0.0, 0.0], [3.5, 0.5], [1.5, 3.0]])  # metres, as a mask
KEY = jax.random.PRNGKey(3)


def inputs(name, data):
    """Write ``data`` (an OIData, or a dict of them) under ``name/input``."""
    folder = out / name / "input"
    folder.mkdir(parents=True)
    data = data if isinstance(data, dict) else {name: data}
    paths = []
    for key, one in data.items():
        write_oifits(one, folder / f"{key}.oifits")
        paths.append(folder / f"{key}.oifits")
    return paths


b = vlti_oidata(
    stations=SHORT,
    wavelengths_m=onp.linspace(4.6e-6, 5.0e-6, 3),
    hour_angles_h=(-1.0, 0.0, 1.0),
    sigma_v2=0.01,
    sigma_cp_deg=1.0,
).with_model(tb.TRUTH, key=KEY)
BinaryPipeline.from_oifits(
    inputs("binary", b), output=out / "binary" / "run", **QL, **tb.TINY
).run()
s = vlti_oidata(
    wavelengths_m=onp.linspace(1.6e-6, 2.4e-6, 3),
    hour_angles_h=(-2.5, 0.0, 2.5),
    sigma_v2=0.01,
    sigma_cp_deg=15.0,
).with_model(ts.TRUTH, key=KEY)
StarPipeline.from_oifits(
    inputs("star", s), output=out / "star" / "run", **QL, **ts.TINY
).run()
d = vlti_oidata(
    wavelengths_m=onp.linspace(1.6e-6, 2.4e-6, 5),
    hour_angles_h=(-2.0, 0.0, 2.0),
    sigma_v2=0.01,
    sigma_cp_deg=3.0,
).with_model(td.TRUTH, key=KEY)
DiskPipeline.from_oifits(
    inputs("disk_gp", d), output=out / "disk_gp" / "run", **td.SMALL
).run()
DiskPipeline.from_oifits(
    inputs("disk_rings", d),
    "rings",
    output=out / "disk_rings" / "run",
    **td.SMALL,
    **td.TINY_NUTS,
).run()
ImagingPipeline.from_oifits(
    inputs("image", ti._simulate(ti.TRUTH)),
    output=out / "image" / "run",
    **ti.SMALL,
).run()
OrbitPipeline.from_oifits(
    inputs("orbit", to._simulate(to.SEASONS[:4])),
    output=out / "orbit" / "run",
    max_sep_mas=14.0,
    max_grid=25,
    n_candidates=10,
    n_refine=2,
    n_is=200,
    num_warmup=60,
    num_samples=60,
    num_chains=2,
    **QL,
).run()

# The orbit's alias table without its posterior draws (most of the file).
aliases = out / "orbit" / "run" / "stages" / "search" / "aliases.json"
AliasResult.load(aliases).to_json(aliases)
# Their data are in run/data/processed.oifits, the same arrays: no copy.
for name in ("binary", "star", "disk_gp", "disk_rings", "image"):
    shutil.rmtree(out / name / "input")

for f in sorted(out.rglob("*")):
    if f.is_file() and "input" not in f.parts:
        if f.suffix == ".png":
            f.write_bytes(b"")
        elif f.suffix == ".ipynb":
            f.write_text(EMPTY_NOTEBOOK)

for run in sorted(out.glob("*/run")):
    shutil.rmtree(
        run / "stages" / "search" / "bands", ignore_errors=True
    )  # checkpoints
    record = json.loads((run / "run.json").read_text())
    for entry in record["inputs"]["files"]:  # keep no machine-local paths
        entry["path"] = "input/" + Path(entry["path"]).name
    record["files"] = {
        str(p.relative_to(run)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(run.rglob("*"))
        if p.is_file() and p.name != "run.json" and not p.name.startswith(".")
    }
    (run / "run.json").write_text(json.dumps(record, indent=2) + "\n")
