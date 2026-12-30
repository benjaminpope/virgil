"""Refactor pin for the order of the likelihood's rows.

``tests/data/likelihood_golden.npz`` holds virgil's own output at commit
97a6523c9149a379f10e84edaabb180df0ac6ee8: a pin that a refactor changes no number, not evidence that the
numbers are right. Delete this file and the data after the 0.5.0 release.
Regenerate with ``python -m tests.test_likelihood_golden``, only at that
commit.

Correlated rows are written in an SVD basis, whose signs and rotations differ
between linear algebra libraries. The test therefore replays the bases of the
machine that wrote the golden values (``likelihood_golden_bases.npz``).
"""

from pathlib import Path

import jax
import numpy as onp
import pytest

from virgil._precision import run_in
from virgil.epochs import _Surface
from virgil.likelihood import _curvature_rows, model_loglike
from virgil.likelihood import whitened_residuals
from virgil.models import GaussianDisk, PointSource, System
from virgil.oidata import OIData
from virgil.oifits import build_hdulist, read_oifits
from tests.test_noise_scale import FIXTURES, _vlti
from tests.test_observables import LINE, _scene, _tables


pytestmark = pytest.mark.filterwarnings("ignore")
GOLDEN = Path(__file__).parent / "data" / "likelihood_golden.npz"
BASES = GOLDEN.with_name("likelihood_golden_bases.npz")
RTOL = {"float64": 1e-12, "float32": 1e-5}


@pytest.fixture(autouse=True)
def _stored_bases(monkeypatch):
    with onp.load(BASES) as stored:
        n = len(stored.files) // 4
        table = [[stored[f"{i}/{part}"] for part in "ausv"] for i in range(n)]

    def svd(a, full_matrices=True, **kwargs):
        assert not full_matrices and not kwargs
        for known, u, s, vt in table:
            if known.shape == a.shape and onp.allclose(a, known, atol=1e-8):
                return u, s, vt
        raise AssertionError(f"no stored basis for a {a.shape} matrix")

    monkeypatch.setattr(onp.linalg, "svd", svd)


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


def _compute(name, dtype):
    make, (model, truth, at), noise = CASES[name]
    with run_in(dtype):
        data = make().with_model(model(*truth), key=jax.random.PRNGKey(5))
        here = model(*at)

        def loglike(x):
            terms = dict(zip(noise, x[len(at) :]))
            return model_loglike(model(*x[: len(at)]), data, **terms)

        x = jax.numpy.asarray([*at, *noise.values()])
        value, gradient = jax.value_and_grad(loglike)(x)
        out = {
            "residuals": whitened_residuals(here, data, **noise),
            "loglike": value,
            "gradient": gradient,
            "curvature": _curvature_rows(here, data, noise),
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


@pytest.mark.parametrize("dtype", RTOL)
@pytest.mark.parametrize("name", CASES)
def test_likelihood_is_unchanged(name, dtype):
    got = _compute(name, dtype)
    with onp.load(GOLDEN) as golden:
        prefix = f"{name}/{dtype}/"
        keys = [k for k in golden.files if k.startswith(prefix)]
        assert sorted(keys) == sorted(prefix + k for k in got)
        for key, value in got.items():
            expected = golden[prefix + key]
            assert value.shape == expected.shape, key
            assert value.dtype == expected.dtype, key
            scale = max(float(onp.max(onp.abs(expected))), 1.0)
            worst = float(onp.max(onp.abs(value - expected)))
            assert worst <= RTOL[dtype] * scale, (key, worst / scale)


if __name__ == "__main__":
    onp.savez_compressed(
        GOLDEN,
        **{
            f"{name}/{dtype}/{key}": value
            for name in CASES
            for dtype in RTOL
            for key, value in _compute(name, dtype).items()
        },
    )
