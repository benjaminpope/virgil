"""Noise groups and the white problem (design D-N §1.2, case A13)."""

import jax
import jax.numpy as np
import numpy as onp
import pytest
from scipy.optimize import minimize_scalar

from virgil._linear import arrow_at
from virgil._noise_scale import NoiseGroups, white_problem
from virgil.coverage import VLTI_UTS, vlti_oidata
from virgil.epochs import _blocks
from virgil.imaging import _observable_blocks
from virgil.models import GaussianDisk, PointSource, System
from virgil.observables import FluxSpectrum
from virgil.oidata import OIData
from virgil.oifits import build_hdulist, read_oifits
from tests.test_observables import ALL, LINE, SCALE_PRIOR, _scene, _tables


def _vlti(n_telescopes, **kw):
    return vlti_oidata(
        stations=VLTI_UTS[:n_telescopes],
        hour_angles_h=(-2.0, 0.0, 2.0),
        wavelengths_m=[3.5e-6, 3.7e-6],
        **kw,
    )


def _extras_data():
    return (
        OIData(read_oifits(build_hdulist(_tables()), extras=ALL))
        .with_continuum(lines=[LINE])
        .with_flux_scale(scale=SCALE_PRIOR)
    )


FIXTURES = {
    "3T": lambda: _vlti(3),
    "4T": lambda: _vlti(4),
    "gains": lambda: _vlti(3).with_gains(telescope=0.01),
    "offsets": lambda: _vlti(4).with_closure_offsets(triangle=0.01),
    "extras": _extras_data,
}


@pytest.mark.parametrize("name", FIXTURES)
def test_noise_groups_match_the_observable_blocks(name):
    data = FIXTURES[name]()
    groups = data.noise_groups("kind")
    rows, counts = _observable_blocks([data])
    assert list(groups.labels) == list(rows)
    assert dict(zip(groups.labels, groups.n)) == counts
    assert groups.total == data.n_independent
    # penalty rows are not data rows: the group sizes are the blocks' nu
    nu = [b[3] for b in _blocks(data)]
    assert sum(groups.n) == sum(nu)
    assert dict(zip(groups.labels, groups.n))["vis"] == data.vis.size
    # the groups of a list pool as the blocks do
    pooled = NoiseGroups.pooled([groups, groups])
    _, counts2 = _observable_blocks([data, data])
    assert dict(zip(pooled.labels, pooled.n)) == counts2
    one = data.noise_groups(None)
    assert one.labels == ("all",) and one.n == (data.n_independent,)


def test_noise_groups_refuse_a_group_that_does_not_partition():
    bad = NoiseGroups(("a", "b"), (onp.arange(3), onp.arange(2, 5)), (3, 3))
    with pytest.raises(RuntimeError, match="partition"):
        bad.check()
    with pytest.raises(ValueError, match="kind"):
        _vlti(3).noise_groups("baseline")


def test_white_problem_rows_and_nuisance():
    model = System(star=PointSource(), env=GaussianDisk(3.0, flux=0.4))
    for name in ("3T", "gains", "offsets", "extras"):
        data = FIXTURES[name]()
        m = _scene() if name == "extras" else model
        wp = white_problem(m, data)
        assert wp.x.shape == (data.n_independent,)
        assert wp.groups.total == wp.x.shape[0]
    assert "gains" in white_problem(model, FIXTURES["gains"]()).nuisance
    assert "phi" in white_problem(model, FIXTURES["offsets"]()).nuisance


def _flux_problem(modes=None):
    n = 9
    wavel = onp.linspace(2.0e-6, 2.4e-6, n)
    rng = onp.random.default_rng(3)
    frame = onp.repeat([0, 1, 2], 3)
    block = FluxSpectrum.build(
        "flux",
        2.0 + 0.3 * rng.standard_normal(n),
        0.1 * (1 + rng.random(n)),
        wavel,
        row=onp.zeros(n),
        frame=frame,
        station=onp.zeros(n),
        scale=(2.0, 0.5),
        per="frame",
        poly_order=1,
        modes=modes,
    )

    class Flat:
        def total_spectrum(self, w):
            return np.ones_like(w)

    pred = block.predict(Flat(), None)
    return block, pred, block.values, block.errors


def _dense_columns(block, pred, errors):
    """The component's own columns as a dense (n, K) matrix, by group."""
    cols = onp.asarray(block._columns(pred, errors))
    n = cols.shape[0]
    members = onp.asarray(block.members)
    out = []
    for g in range(members.shape[0]):
        idx = members[g][members[g] < n]
        for j in range(cols.shape[1]):
            c = onp.zeros(n)
            c[idx] = cols[idx, j]
            out.append(c)
    if block.modes is not None:
        out += list((onp.asarray(pred / errors)[:, None] * block.modes.T).T)
    return onp.stack(out, axis=1)


def _dense_nll(x, u, s):
    """-ln N(x; 0, s² I + UUᵀ) up to constants."""
    c = s**2 * onp.eye(x.size) + u @ u.T
    _, logdet = onp.linalg.slogdet(c)
    return 0.5 * (x @ onp.linalg.solve(c, x) + logdet)


@pytest.mark.parametrize("modes", [None, "modes"])
def test_flux_spectrum_marginal_problem_is_its_dense_covariance(modes):
    """A13: χ², log det and ŝ equal the dense values from the own columns."""
    with jax.enable_x64(True):
        if modes == "modes":
            modes = onp.random.default_rng(1).standard_normal((2, 9)) * 0.1
        block, pred, values, errors = _flux_problem(modes)
        problem = block.marginal_problem(pred, values, errors)
        x = onp.asarray(problem.x, float)
        onp.testing.assert_allclose(x, (pred - values) / errors)
        u = _dense_columns(block, pred, errors)
        chi2, norm, _ = arrow_at(problem, 1.0)
        c = onp.eye(x.size) + u @ u.T
        onp.testing.assert_allclose(
            chi2, x @ onp.linalg.solve(c, x), rtol=1e-10
        )
        onp.testing.assert_allclose(
            norm, 0.5 * onp.linalg.slogdet(c)[1], rtol=1e-10
        )

        def nll_arrow(ln_s):
            s2 = float(onp.exp(2 * ln_s))
            c2, n2, _ = arrow_at(problem, s2)
            return float(0.5 * c2 + x.size * ln_s + n2)

        opts = {
            "method": "bounded",
            "bounds": (-3, 3),
            "options": {"xatol": 1e-12},
        }
        s_arrow = onp.exp(minimize_scalar(nll_arrow, **opts).x)
        s_dense = onp.exp(
            minimize_scalar(lambda t: _dense_nll(x, u, onp.exp(t)), **opts).x
        )
        onp.testing.assert_allclose(s_arrow, s_dense, rtol=1e-8)
        # a wrong column (one dropped, or transposed rows) must fail
        for bad in (u[:, 1:], u[::-1]):
            c_bad = onp.eye(x.size) + bad @ bad.T
            assert not onp.isclose(
                chi2, x @ onp.linalg.solve(c_bad, x), rtol=1e-6
            )
