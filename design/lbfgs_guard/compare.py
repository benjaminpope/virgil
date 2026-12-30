"""Before and after comparison of L-BFGS fits for the curvature guard.

The list and the criteria were committed before either run. Run on each
checkout, then ``python compare.py table before.json after.json``::

    PYTHONPATH=src python design/lbfgs_guard/compare.py run before.json

A finding is a fit that converged before and does not after, or whose total
loss rises by more than ``gtol`` times its number of data (the per-datum
tolerance summed over the data).
"""

import json
import sys
import warnings

import jax
import numpy as onp
import numpyro.distributions as dist

import virgil.models as vm
from virgil.coverage import ami_grid_record, nrm_oidata
from virgil.fitting import fit
from virgil.imaging import TSV, TV, MaxEntropy, image_priors
from virgil.oidata import OIData
from virgil.radio import CalibrationNuisance, ComplexVisData

MAS = onp.pi / 180 / 3600e3
GTOL = 1e-4  # fit's default


def pixels(n, ring=False):
    yy, xx = onp.mgrid[:n, :n] - (n - 1) / 2
    r = onp.hypot(xx, yy)
    on = (r > n / 8) & (r < n / 4) if ring else r < n / 8
    return on.astype(float) / on.sum()


def softmax_fit(reg, n=32, scale=7.5, noise=0.0, ring=False, **kw):
    data = OIData(ami_grid_record(pitch_m=1.0))
    truth = vm.Image(onp.log(pixels(n, ring) + 1e-3), scale)
    data = data.with_model(truth, key=jax.random.PRNGKey(2), noise_scale=noise)
    start = vm.Image(onp.zeros((n, n)), scale)
    return fit(start, image_priors(start), data, [reg], **kw)


def linear_fit(reg, method="lbfgs", unit=False, n=16, **kw):
    # Plain L-BFGS has no bounds, so it fits the square roots of the pixels.
    root = method == "lbfgs"

    def scene(p):
        if root:
            p, extra["parametrization"] = onp.sqrt(p), "sqrt"
        env = vm.LinearImage(
            p, 40.0, reference_flux=1.0 if unit else 0.5, **extra
        )
        return env if unit else vm.System(star=vm.PointSource(), env=env)

    extra = {"regularize_unit_sum": True} if unit else {}
    total = 1.0 if unit else 0.5
    data = nrm_oidata().with_model(
        scene(pixels(n) * total), key=jax.random.PRNGKey(1), noise_scale=1.0
    )
    start = scene(onp.full((n, n), total / n**2))
    return fit(start, image_priors(start), data, [reg], method=method, **kw)


def binary_fit(noise=None):
    data = nrm_oidata().with_model(
        vm.BinaryModelCartesian(80.0, 40.0, 0.05),
        key=jax.random.PRNGKey(0),
        noise_scale=2.0 if noise else 1.0,
    )
    priors = {
        "dra": dist.Uniform(-200.0, 200.0),
        "ddec": dist.Uniform(-200.0, 200.0),
        "flux": dist.LogUniform(1e-3, 1.0),
    }
    start = vm.BinaryModelCartesian(70.0, 50.0, 0.02)
    return fit(start, priors, data, method="lbfgs", noise=noise)


def profiled_fit(seed, **kw):
    """20 point sources, profiled error scale, total flux started 10x low."""
    east, north = (
        a.ravel() * 40.0
        for a in onp.meshgrid(onp.arange(5) - 2.0, onp.arange(4) - 1.5)
    )
    rng = onp.random.default_rng(seed)
    u, v = rng.uniform(-4e6, 4e6, (2, 450))
    phase = onp.outer(u, east) + onp.outer(v, north)
    noise = rng.standard_normal(450) + 1j * rng.standard_normal(450)
    vis = onp.exp(-2j * onp.pi * MAS * phase) @ onp.full(20, 0.5) + 0.5 * noise
    data = ComplexVisData.from_arrays(u, v, vis, 4.0, onp.full(450, 230e9))
    nu = CalibrationNuisance(data, sigmas="profile", alpha=False)
    names = [f"ratio{i}" for i in range(1, 20)]

    def model(**p):
        return vm.System(
            **{
                f"s{i}": vm.PointSource(
                    flux=p[names[i - 1]] if i else 1.0, dra=e, ddec=n
                )
                for i, (e, n) in enumerate(zip(east, north))
            }
        )

    priors = {**nu.priors(), **{r: dist.Uniform(0.0, 10.0) for r in names}}
    init = {**nu.defaults(), "cal.flux": 1.0, **{r: 0.7 for r in names}}
    term = data.term(lambda v: model(**v), nu, chi2="direct")
    return fit(model, priors, (), likelihoods=[term], init=init, **kw)


def radio_image_fit():
    """A maximum-entropy radio image with a free total flux."""
    pixel, npix = 0.1, 16
    rng = onp.random.default_rng(0)
    q = 0.4 / (2.0 * MAS * pixel) * onp.sqrt(rng.uniform(0, 1, 300))
    phi = rng.uniform(0, 2 * onp.pi, 300)
    u, v = q * onp.cos(phi), q * onp.sin(phi)
    freq = onp.full(300, 230e9)
    nothing = ComplexVisData.from_arrays(u, v, u * 0j, 400.0, freq)
    nu = CalibrationNuisance(
        nothing, gains=False, offsets=False, alpha=False, sigmas=False
    )
    start = vm.Image(onp.zeros((npix, npix)), pixel, ft="dft")
    phase = -2j * onp.pi * MAS
    yy, xx = onp.mgrid[:npix, :npix]
    east = (npix - 1) / 2 - xx  # column 0 is East
    north = (npix - 1) / 2 - yy
    flux = pixels(npix)
    vis = onp.exp(
        phase
        * pixel
        * (onp.outer(u, east.ravel()) + onp.outer(v, north.ravel()))
    ) @ (2.0 * flux.ravel() / flux.sum())
    vis = vis + 0.05 * (
        rng.standard_normal(300) + 1j * rng.standard_normal(300)
    )
    data = ComplexVisData.from_arrays(u, v, vis, 400.0, freq)

    def scene(**values):
        return start.set("log_brightness", values["log_brightness"])

    priors = {
        "log_brightness": image_priors(start)["log_brightness"],
        **nu.priors(),
    }
    init = {"log_brightness": onp.zeros((npix, npix)), **nu.defaults()}
    term = data.term(lambda v: scene(**v), nu, chi2="direct")
    return fit(
        scene,
        priors,
        (),
        [MaxEntropy(10.0)],
        likelihoods=[term],
        init=init,
        method="lbfgs",
    )


FITS = {
    "mem_disc": lambda: softmax_fit(
        MaxEntropy(30.0), method="lbfgs", gtol=1e-6
    ),
    "mem_disc_10mas": lambda: softmax_fit(MaxEntropy(30.0), scale=10.0),
    "mem_ring": lambda: softmax_fit(MaxEntropy(30.0), ring=True, noise=1.0),
    "tv_softmax": lambda: softmax_fit(TV(30.0, beam_mas=7.5), n=24, noise=1.0),
    "tsv_softmax": lambda: softmax_fit(
        TSV(300.0, beam_mas=7.5), n=24, noise=1.0
    ),
    "tv_linear": lambda: linear_fit(TV(10.0, path="env", beam_mas=100.0)),
    "tsv_linear_precond": lambda: linear_fit(
        TSV(10.0, path="env", beam_mas=100.0), precondition="diag"
    ),
    "unit_total_lbfgsb": lambda: linear_fit(
        TSV(10.0, beam_mas=100.0), method="lbfgsb", unit=True
    ),
    "radio_image_free_flux": radio_image_fit,
    "profiled_scale_0": lambda: profiled_fit(0),
    "profiled_scale_1": lambda: profiled_fit(1),
    "binary_free_flux": binary_fit,
    "binary_error_scale": lambda: binary_fit(
        {"vis_scale": dist.LogUniform(0.1, 10.0)}
    ),
    "mem_disc_float32": lambda: softmax_fit(
        MaxEntropy(30.0), method="lbfgs", dtype="float32"
    ),
    "tv_linear_float32": lambda: linear_fit(
        TV(10.0, path="env", beam_mas=100.0), dtype="float32"
    ),
}


def run(path):
    warnings.simplefilter("ignore")
    out = {}
    for name, make in FITS.items():
        info = make().info
        out[name] = {
            k: info[k] for k in ("converged", "stop", "steps", "loss")
        } | {"ndata": sum(info["ndata"])}
        print(name, out[name], flush=True)
        with open(path, "w") as f:
            json.dump(out, f)


def table(before, after):
    a, b = (json.load(open(p)) for p in (before, after))
    print("| fit | steps | stop | loss before | loss after | finding |")
    print("| --- | --- | --- | --- | --- | --- |")
    for name, x in a.items():
        y = b[name]
        gtol = 1e-6 if name == "mem_disc" else GTOL
        lost = x["converged"] and not y["converged"]
        worse = y["loss"] - x["loss"] > gtol * x["ndata"]
        print(
            f"| {name} | {x['steps']} → {y['steps']} "
            f"| {x['stop'] or 'converged'} → {y['stop'] or 'converged'} "
            f"| {x['loss']:.6f} | {y['loss']:.6f} "
            f"| {'LOST ' * lost}{'WORSE' * worse} |"
        )


if __name__ == "__main__":
    {"run": run, "table": table}[sys.argv[1]](*sys.argv[2:])
