"""Noise groups and the white problem (design D-N §1.2, case A13)."""

import jax
import numpy as onp
import pytest
from scipy.optimize import brentq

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


def _corrflux_gains():
    tables = _tables(amptyp="correlated flux")
    raw = OIData(read_oifits(build_hdulist(tables), extras=("visamp",)))
    data = raw.with_flux_scale(scale=SCALE_PRIOR, per="frame")
    return data.with_gains(telescope=0.04)


WHITE_FIXTURES = {
    "3T": (FIXTURES["3T"], None),
    "gains": (FIXTURES["gains"], None),
    "offsets": (FIXTURES["offsets"], None),
    "extras": (FIXTURES["extras"], _scene),
    "corrflux+gains": (_corrflux_gains, _scene),
    "corrflux+gains, vis only": (
        lambda: _corrflux_gains().with_gains(
            telescope=0.04, include_extras=False
        ),
        _scene,
    ),
}


def _data_rows(data):
    """Positions of the data rows in whitened_residuals (penalty rows out)."""
    n_vis, n_phi = int(data.vis.size), int(data.phi.size)
    nu = n_phi if data.cp_noise is None else int(data.cp_noise.size)
    n_extra = sum(b.n_independent for b in data.extras)
    first = n_vis + nu
    gap = n_phi if data.cp_noise is not None else 0
    return onp.concatenate(
        [onp.arange(first), first + gap + onp.arange(n_extra)]
    )


@pytest.mark.parametrize("name", WHITE_FIXTURES)
def test_white_problem_reproduces_the_likelihood_covariance(name):
    """At s = 1 the white residual plus each nuisance's marginal χ² is the
    likelihood's Σ r² over the data rows, so no nuisance is counted twice."""
    from virgil.likelihood import whitened_residuals

    make, scene = WHITE_FIXTURES[name]
    with jax.enable_x64(True):
        data = make()
        model = (
            scene
            or (
                lambda: System(
                    star=PointSource(), env=GaussianDisk(3.0, flux=0.4)
                )
            )
        )()
        wp = white_problem(model, data)
        assert wp.x.shape == (data.n_independent,)
        assert wp.groups.total == wp.x.shape[0]
        r = onp.asarray(whitened_residuals(model, data))
        expected = float(onp.sum(r[_data_rows(data)] ** 2))
        x = onp.asarray(wp.x, float)
        covered = onp.zeros(x.size, bool)
        total = 0.0
        for key, problem in wp.nuisance.items():
            total += float(arrow_at(problem, 1.0)[0])
            onp.testing.assert_allclose(x[wp.rows[key]], problem.x, atol=1e-12)
            assert not covered[wp.rows[key]].any()
            covered[wp.rows[key]] = True
        total += float(onp.sum(x[~covered] ** 2))
        onp.testing.assert_allclose(total, expected, rtol=1e-8)
    assert ("gains" in wp.nuisance) == (data.gains is not None)
    assert ("phi" in wp.nuisance) == (data.phase_offsets is not None)
    if name.startswith("corrflux+gains,"):
        assert "corrflux" in wp.nuisance
    elif name.startswith("corrflux"):
        assert "corrflux" not in wp.nuisance


def _flux_problem(modes=None):
    n = 9
    wavel = onp.linspace(2.0e-6, 2.4e-6, n)
    rng = onp.random.default_rng(3)
    frame = onp.array([0, 0, 1, 1, 1, 2, 2, 2, 2])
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
        poly_width=0.3,
        modes=modes,
    )

    class Flat:
        def total_spectrum(self, w):
            return 1.0 + 0.5 * (w - 2.0e-6) / 4.0e-7

    pred = block.predict(Flat(), None)
    return block, pred, block.values, block.errors, wavel, frame


def _dense_columns(pred, errors, wavel, frame, modes):
    """The prior N((mu, 0), diag(0.5/2, 0.3)^2 mu) on w, written out from the
    docstring: column (g, j) is mu t_i x_i^j width_j / sigma_i on group g's rows."""
    cols = []
    for g in onp.unique(frame):
        idx = frame == g
        lo, hi = wavel[idx].min(), wavel[idx].max()
        x = onp.zeros(wavel.size)
        x[idx] = (wavel[idx] - 0.5 * (lo + hi)) / (0.5 * (hi - lo))
        for j, width in enumerate((0.5 / 2.0, 0.3)):
            cols.append(onp.where(idx, pred * width * x**j / errors, 0.0))
    if modes is not None:
        cols += [(pred / errors) * m for m in modes]
    return onp.stack(cols, axis=1)


def _dense_score(x, u, ln_s):
    """d(-ln N(x; 0, s² I + UUᵀ))/d ln s."""
    s2 = onp.exp(2 * ln_s)
    inv = onp.linalg.inv(s2 * onp.eye(x.size) + u @ u.T)
    return s2 * (onp.trace(inv) - x @ inv @ inv @ x)


@pytest.mark.parametrize("modes", [None, "modes"])
def test_flux_spectrum_marginal_problem_is_its_dense_covariance(modes):
    """A13: χ², log det and ŝ equal the dense values from the own columns."""
    with jax.enable_x64(True):
        if modes == "modes":
            modes = onp.random.default_rng(1).standard_normal((2, 9)) * 0.1
            modes[0, 2:] = 0.0  # one mode in frame 0 only, one spanning
        block, pred, values, errors, wavel, frame = _flux_problem(modes)
        problem = block.marginal_problem(pred, values, errors)
        assert (block.local_modes is not None) == (modes is not None)
        assert (block.spanning_modes is not None) == (modes is not None)
        x = onp.asarray(problem.x, float)
        onp.testing.assert_allclose(x, (pred - values) / errors)
        u = _dense_columns(
            onp.asarray(pred, float),
            onp.asarray(errors, float),
            wavel,
            frame,
            modes,
        )
        chi2, norm, _ = arrow_at(problem, 1.0)
        c = onp.eye(x.size) + u @ u.T
        onp.testing.assert_allclose(
            chi2, x @ onp.linalg.solve(c, x), rtol=1e-10
        )
        onp.testing.assert_allclose(
            norm, 0.5 * onp.linalg.slogdet(c)[1], rtol=1e-10
        )

        white, out = block.whiten(pred, values, errors)
        onp.testing.assert_allclose(chi2, onp.sum(white**2), rtol=1e-10)
        onp.testing.assert_allclose(
            norm, onp.sum(onp.log(out / errors)), rtol=1e-10
        )

        def score_arrow(ln_s):
            s2 = float(onp.exp(2 * ln_s))
            _, _, r2, tr = arrow_at(problem, s2, trace=True)
            # padded (all-zero) block columns count in tr and in K alike
            n_col = problem.gram_bb.shape[0] * problem.gram_bb.shape[1]
            n_col += problem.gram_out.shape[0]
            return float(-r2 / s2 + x.size + s2 * tr - n_col)

        s_arrow = onp.exp(brentq(score_arrow, -3, 3, xtol=1e-14, rtol=1e-14))
        s_dense = onp.exp(
            brentq(
                lambda t: _dense_score(x, u, t), -3, 3, xtol=1e-14, rtol=1e-14
            )
        )
        onp.testing.assert_allclose(s_arrow, s_dense, rtol=1e-8)
        # a wrong column (one dropped, or transposed rows) must fail
        for bad in (u[:, 1:], u[::-1]):
            c_bad = onp.eye(x.size) + bad @ bad.T
            assert not onp.isclose(
                chi2, x @ onp.linalg.solve(c_bad, x), rtol=1e-6
            )


def test_an_empty_flux_block_has_an_empty_problem():
    block, pred, values, errors, *_ = _flux_problem()
    empty = block.rebuild(keep=onp.zeros(values.size, bool))
    problem = empty.marginal_problem(pred[:0], values[:0], errors[:0])
    assert problem.x.shape == (0,)


def test_noise_groups_refuse_duplicate_labels_and_ragged_fields():
    rows = (onp.arange(2), onp.arange(2, 4))
    with pytest.raises(RuntimeError, match="Duplicate"):
        NoiseGroups(("a", "a"), rows, (2, 2)).check()
    with pytest.raises(RuntimeError, match="differ"):
        NoiseGroups(("a", "b"), rows, (2,)).check()
