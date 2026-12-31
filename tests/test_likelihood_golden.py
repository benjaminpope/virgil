"""Refactor pin, not evidence of correctness: the order of the likelihood's rows.

``tests/data/likelihood_golden.npz`` holds virgil's own output at commit
97a6523c9149a379f10e84edaabb180df0ac6ee8. Independent tests of the same
quantities: ``test_closure``, ``test_likelihood``, ``test_closure_offsets``
and ``test_noise_scale``. Delete this file and the data after the 0.5.0
release. Regenerate with ``python -m tests.test_likelihood_golden``, only at
that commit.

The five cases with ``T3AMP`` were regenerated when its likelihood changed
(correlated triangles, noise bias): they pin the output of that change.

Correlated closure phases, triple amplitudes and differential phases are written in an SVD basis,
whose signs and rotations differ between linear algebra libraries. For those
blocks the pin holds what no basis changes (the block's χ² and its penalty
rows), and the curvature is pinned as JᵀJ. It is float64 only: float32 values
differ between JAX versions, and other tests compare the two precisions.
"""

from pathlib import Path

import jax
import numpy as onp
import pytest

from virgil._precision import run_in
from virgil.epochs import _Surface, _blocks
from virgil.likelihood import _curvature_rows, model_loglike
from virgil.likelihood import whitened_residuals
from virgil.models import GaussianDisk, PointSource, System
from virgil.oidata import OIData
from virgil.oifits import build_hdulist, read_oifits
from tests.test_noise_scale import FIXTURES, _vlti
from tests.test_observables import LINE, _scene, _tables


pytestmark = pytest.mark.filterwarnings("ignore")
GOLDEN = Path(__file__).parent / "data" / "likelihood_golden.npz"
RTOL = 1e-12


def _disk(dra, flux):
    return System(
        star=PointSource(), env=GaussianDisk(3.0, flux=flux, dra=dra)
    )


def _extras(extras):
    return OIData(read_oifits(build_hdulist(_tables()), extras=extras))


DISK = (_disk, (0.0, 0.4), (1.0, 0.3))
SCENE = (_scene, (0.5, 0.2), (0.9, 0.4))
ERRORS = {"vis_scale": 1.3, "phi_scale": 0.9, "phi_error": 0.01}
OFFSETS = {"phi_offset_triangle": 0.02}
GAINS = {"vis_gain_telescope": 0.02}
# name -> (data, (model, truth, evaluated), noise terms)
CASES = {
    "vis": (lambda: _vlti(3).select(observables="vis"), DISK, {}),
    "phi3": (lambda: _vlti(3).select(observables="phi"), DISK, {}),
    "phi4": (lambda: _vlti(4).select(observables="phi"), DISK, {}),
    "3T": (FIXTURES["3T"], DISK, {}),
    "4T": (FIXTURES["4T"], DISK, {}),
    "4T noise": (FIXTURES["4T"], DISK, ERRORS),
    "gains": (FIXTURES["gains"], DISK, {}),
    "gains noise": (FIXTURES["gains"], DISK, ERRORS | GAINS),
    "offsets": (FIXTURES["offsets"], DISK, {}),
    "offsets noise": (FIXTURES["offsets"], DISK, ERRORS | OFFSETS),
    "t3amp": (lambda: _extras(("t3amp",)), SCENE, {}),
    "t3amp gains": (
        lambda: _extras(("t3amp",)).with_gains(telescope=0.03),
        SCENE,
        {},
    ),
    "extras": (
        lambda: _extras(("t3amp", "visamp", "visphi")).with_continuum(
            lines=[LINE]
        ),
        SCENE,
        {},
    ),
    "extras flux scale": (FIXTURES["extras"], SCENE, ERRORS),
    "extras gains": (FIXTURES["extras+gains"], SCENE, {}),
}


def _pinned_rows(residuals, data):
    """The residuals block by block, without what depends on an SVD basis."""
    out = {}
    for name, start, stop, nu, _ in _blocks(data):
        rows = residuals[start:stop]
        extra = data.extras[int(name[6:-1])] if name[0] == "e" else None
        if (
            (name == "phi" and data.cp_noise is not None)
            or hasattr(extra, "q")
            or getattr(extra, "noise", None) is not None
        ):
            out[f"chi2 {name}"] = jax.numpy.sum(rows[:nu] ** 2)
            out[f"penalty {name}"] = rows[nu:]
        else:
            out[f"rows {name}"] = rows
    return out


def _compute(name):
    make, (model, truth, at), noise = CASES[name]
    with run_in("float64"):
        data = make().with_model(model(*truth), key=jax.random.PRNGKey(5))
        here = model(*at)

        def loglike(x):
            terms = dict(zip(noise, x[len(at) :]))
            return model_loglike(model(*x[: len(at)]), data, **terms)

        def curvature(x):
            terms = dict(zip(noise, x[len(at) :]))
            return _curvature_rows(model(*x[: len(at)]), data, terms)

        x = jax.numpy.asarray([*at, *noise.values()])
        value, gradient = jax.value_and_grad(loglike)(x)
        jacobian = jax.jacfwd(curvature)(x)
        out = {
            **_pinned_rows(whitened_residuals(here, data, **noise), data),
            "loglike": value,
            "gradient": gradient,
            "JtJ": jacobian.T @ jacobian,
        }
        # The surface fits its own scales, so takes no scale terms. It
        # refuses some data (model-dependent covariance, spanning gains).
        terms = {k: v for k, v in noise.items() if "scale" not in k}
        try:
            surface = _Surface(data, 10.0)
        except NotImplementedError:
            pass
        else:
            chi2 = surface.chi2(here, data, terms, 1.0)
            out["surface"] = surface.score(chi2, 1.0, data)
        return {key: onp.asarray(v) for key, v in out.items()}


@pytest.mark.parametrize("name", CASES)
def test_likelihood_is_unchanged(name):
    got = _compute(name)
    with onp.load(GOLDEN) as golden:
        prefix = f"{name}/"
        keys = [k for k in golden.files if k.startswith(prefix)]
        assert sorted(keys) == sorted(prefix + k for k in got)
        for key, value in got.items():
            expected = golden[prefix + key]
            assert value.shape == expected.shape, key
            assert value.dtype == expected.dtype, key
            scale = max(float(onp.max(onp.abs(expected), initial=0.0)), 1.0)
            worst = float(onp.max(onp.abs(value - expected), initial=0.0))
            # limit: rounding: float64 sums of at most a few hundred terms
            assert worst <= RTOL * scale, (key, worst / scale)


if __name__ == "__main__":
    onp.savez_compressed(
        GOLDEN,
        **{
            f"{name}/{key}": value
            for name in CASES
            for key, value in _compute(name).items()
        },
    )
