"""Noise groups, the white problem and group_scales (design D-N §1.2-1.4)."""

import equinox as eqx
import jax
import numpy as onp
import pytest
from scipy.optimize import brentq

from virgil._linear import arrow_at
from virgil._residuals import layout
from virgil._noise_scale import NoiseGroups, white_problem
from virgil.coverage import VLTI_UTS, vlti_oidata
from virgil.epochs import _blocks
from virgil._residuals import rows_by_kind as _observable_blocks
from virgil.models import GaussianDisk, PointSource, System
from virgil.observables import FluxSpectrum
from virgil.oidata import OIData
from virgil.oifits import build_hdulist, read_oifits
from tests._shared import triangle_correlation
from tests.test_observables import ALL, LINE, SCALE_PRIOR, _scene, _tables


pytestmark = pytest.mark.filterwarnings("ignore:Noise scale s")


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


def _diffphase_prior():
    return _extras_data().with_continuum(
        lines=[LINE], order=1, prior_width=(0.2, 0.1)
    )


FIXTURES = {
    "3T": lambda: _vlti(3),
    "4T": lambda: _vlti(4),
    "gains": lambda: _vlti(3).with_gains(telescope=0.01),
    "offsets": lambda: _vlti(4).with_closure_offsets(triangle=0.01),
    "extras": _extras_data,
    "extras+gains": lambda: _extras_data().with_gains(telescope=0.03),
    "diffphase prior": _diffphase_prior,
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
    # the rows, not only the counts: the data rows are the residual rows
    # without the periodic penalty rows, which `_observable_blocks` lists
    dr = _data_rows(data)
    for g_rows, label in zip(groups.rows, groups.labels):
        listed = onp.intersect1d(rows[label], dr)
        onp.testing.assert_array_equal(onp.sort(dr[g_rows]), listed)
    shift = data.n_residuals
    dr2 = onp.concatenate([dr, shift + dr])
    rows2, _ = _observable_blocks([data, data])
    for g_rows, label in zip(pooled.rows, pooled.labels):
        listed = onp.intersect1d(rows2[label], dr2)
        onp.testing.assert_array_equal(onp.sort(dr2[g_rows]), listed)
        # dataset 1's rows come first within a pooled group
        assert onp.all(onp.diff(g_rows) > 0)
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


def _disk(dra):
    return System(star=PointSource(), env=GaussianDisk(3.0, flux=0.4, dra=dra))


# name -> (data, the truth the data are simulated from, the model evaluated)
WHITE_FIXTURES = {
    "3T": (FIXTURES["3T"], _disk(0.0), _disk(1.0)),
    "gains": (FIXTURES["gains"], _disk(0.0), _disk(1.0)),
    "offsets": (FIXTURES["offsets"], _disk(0.0), _disk(1.0)),
    "extras": (FIXTURES["extras"], _scene(), _scene(0.9, 0.4)),
    "extras+gains": (FIXTURES["extras+gains"], _scene(), _scene(0.9, 0.4)),
    "diffphase prior": (
        FIXTURES["diffphase prior"],
        _scene(),
        _scene(0.9, 0.4),
    ),
    "corrflux+gains": (_corrflux_gains, _scene(), _scene(0.9, 0.4)),
    "corrflux+gains, vis only": (
        lambda: _corrflux_gains().with_gains(
            telescope=0.04, include_extras=False
        ),
        _scene(),
        _scene(0.9, 0.4),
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


def _check_white_residual(wp, data, model):
    """wp.x against (model - data)/sigma written out here, by row."""
    from virgil.observables import DifferentialPhase, TripleAmplitude

    pred = onp.asarray(data.model(model), float)
    values, errors = (onp.asarray(a, float) for a in data.flatten_data())
    r = pred - values
    n_vis, n_phi = int(data.vis.size), int(data.phi.size)
    phase = r[n_vis : n_vis + n_phi]
    err = errors[n_vis : n_vis + n_phi]
    if not data._phases_wrap:
        x_phi = phase / err
    elif data.cp_noise is None:
        x_phi = 2 * onp.sin(phase / 2) / err
    else:
        x_phi = onp.asarray(data.cp_noise.whiten(onp.sin(phase), err)[0])
    expected = onp.concatenate(
        [
            r[:n_vis] / errors[:n_vis],
            x_phi,
            r[n_vis + n_phi :] / errors[n_vis + n_phi :],
        ]
    )
    skip = onp.zeros(expected.size, bool)
    for label, g_rows in zip(wp.groups.labels, wp.groups.rows):
        kinds = {b.kind: b for b in data.extras}
        if isinstance(kinds.get(label), DifferentialPhase):
            skip[g_rows] = True  # a projection: checked through its problem
    # the white residual is in data-row order (no penalty rows)
    r_full_rows = onp.concatenate(
        [
            onp.arange(n_vis + x_phi.size),
            n_vis + n_phi + onp.arange(r.size - n_vis - n_phi),
        ]
    )
    got = onp.asarray(wp.x, float)
    offset = n_vis + x_phi.size
    for block in data.extras:
        rows = slice(offset, offset + block.n_independent)
        offset += block.n_independent
        if not isinstance(block, TripleAmplitude):
            continue
        # Noise-biased mean and correlated triangles, written out densely:
        # the basis of the whitened rows is free, so compare chi-squared.
        first = n_vis + n_phi
        start = first + sum(
            int(b.data().size) for b in data.extras[: data.extras.index(block)]
        )
        sl = slice(start, start + block.values.size)
        sig = errors[sl]
        model_amp = pred[sl]
        res = onp.hypot(model_amp, sig) - values[sl]
        cov = triangle_correlation(data, block) * onp.outer(sig, sig)
        chi2 = res @ onp.linalg.pinv(cov, rtol=1e-10) @ res
        onp.testing.assert_allclose(onp.sum(got[rows] ** 2), chi2, rtol=1e-9)
        skip[rows] = True
    onp.testing.assert_allclose(
        got[~skip], expected[~skip], rtol=1e-9, atol=1e-12
    )
    assert r_full_rows.size == got.size


@pytest.mark.parametrize("name", WHITE_FIXTURES)
def test_white_problem_reproduces_the_likelihood_covariance(name):
    """At s = 1 the white residual plus each nuisance's marginal χ² is the
    likelihood's Σ r² over the data rows, so no nuisance is counted twice."""
    from virgil.likelihood import whitened_residuals

    from virgil.likelihood import _whitened_errors_and_log_norm

    make, truth, model = WHITE_FIXTURES[name]
    with jax.enable_x64(True):
        data = make().with_model(truth, key=jax.random.PRNGKey(5))
        wp = white_problem(model, data)
        assert wp.x.shape == (data.n_independent,)
        assert wp.groups.total == wp.x.shape[0]
        _check_white_residual(wp, data, model)
        r = onp.asarray(whitened_residuals(model, data))
        expected = float(onp.sum(r[_data_rows(data)] ** 2))
        x = onp.asarray(wp.x, float)
        covered = onp.zeros(x.size, bool)
        total, log_norm = 0.0, 0.0
        for key, problem in wp.nuisance.items():
            chi2_k, norm_k, _ = arrow_at(problem, 1.0)
            total += float(chi2_k)
            log_norm += float(norm_k)
            onp.testing.assert_allclose(x[wp.rows[key]], problem.x, atol=1e-12)
            assert not covered[wp.rows[key]].any()
            covered[wp.rows[key]] = True
        total += float(onp.sum(x[~covered] ** 2))
        onp.testing.assert_allclose(total, expected, rtol=1e-8)
        # the marginalized part of the log normalizer is the nuisances' ½ log det
        onp.testing.assert_allclose(
            log_norm,
            float(_whitened_errors_and_log_norm(model, data, {})[2]),
            rtol=1e-8,
            atol=1e-10,
        )
        assert onp.abs(x).max() > 0.5  # generic residuals, not all zero
    assert ("gains" in wp.nuisance) == (data.gains is not None)
    assert ("phi" in wp.nuisance) == (data.phase_offsets is not None)
    if name == "diffphase prior":
        assert "visphi" in wp.nuisance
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


def test_gain_rows_map_onto_the_data_rows():
    """The gain problem holds V², then each amplitude extra: its rows in x
    skip phi and the flux block."""
    data = FIXTURES["extras+gains"]()
    wp = white_problem(_scene(0.9, 0.4), data.with_model(_scene()))
    by = dict(zip(wp.groups.labels, wp.groups.rows))
    expected = onp.concatenate(
        [by["vis"]] + [by[b.kind] for b in data.extras if b.gain_legs()]
    )
    onp.testing.assert_array_equal(wp.rows["gains"], expected)
    assert wp.rows["gains"].size == wp.nuisance["gains"].x.shape[0]
    skipped = {b.kind for b in data.extras if not b.gain_legs()} | {"phi"}
    assert not set(wp.rows["gains"]) & {i for k in skipped for i in by[k]}


def test_a_block_that_misreports_its_rows_raises():
    """A block whose n_independent is below its data size misassigns every
    later row; noise_groups and white_problem refuse it, as the observable
    blocks do."""
    import dataclasses

    import equinox as eqx

    data = FIXTURES["extras"]()
    k = next(i for i, b in enumerate(data.extras) if b.kind == "visamp")
    block = data.extras[k]

    class Short(type(block)):
        @property
        def n_independent(self):
            return int(self.values.size) - 4

    bad = Short(
        **{f.name: getattr(block, f.name) for f in dataclasses.fields(block)}
    )
    extras = tuple(bad if i == k else b for i, b in enumerate(data.extras))
    broken = eqx.tree_at(lambda d: d.extras, data, extras)
    with pytest.raises(RuntimeError, match="noise groups have"):
        broken.noise_groups("kind")
    with pytest.raises(RuntimeError):
        _observable_blocks([broken])


# ---- group_scales (N1b): A1-A7, A9, A10, A15, A18 against dense oracles ----

from scipy.linalg import eigh, null_space  # noqa: E402
from scipy.optimize import root  # noqa: E402

from virgil._linear import arrow_problem  # noqa: E402
from virgil._noise_scale import WhiteProblem, group_scales  # noqa: E402


def _s(rep):
    return onp.array([g["s"] for g in rep["groups"].values()])


def _dense_columns_of(problem, n):
    """Ũ (n, K) written out from an arrow problem's own columns."""
    rows, local = onp.asarray(problem.rows), onp.asarray(problem.local)
    cols = []
    for b in range(rows.shape[0]):
        ok = rows[b] < n
        for m in range(local.shape[2]):
            c = onp.zeros(n)
            c[rows[b][ok]] = local[b][ok, m]
            cols.append(c)
    cols += list(onp.asarray(problem.spanning).T)
    return onp.stack(cols, 1) if cols else onp.zeros((n, 0))


def _oracle(x, u, gidx, q=None, near=None):
    """The root in s of the dense ML (or REML on col(q)) score: the covariance
    ``diag(s_g²) + u uᵀ`` written out, never the arrow code. ``near`` is only
    a starting guess, moved off by 10% in ln s; the root is the oracle's."""
    k = int(gidx.max()) + 1

    def grad(t):
        s2 = onp.exp(2 * t)[gidx]
        c = onp.diag(s2) + u @ u.T
        p = (
            onp.linalg.inv(c)
            if q is None
            else q @ onp.linalg.inv(q.T @ c @ q) @ q.T
        )
        px = p @ x
        d, e = onp.diag(p), px**2
        return onp.array(
            [
                2
                * s2[gidx == j][0]
                * (d[gidx == j].sum() - e[gidx == j].sum())
                for j in range(k)
            ]
        )

    ms = onp.array([onp.mean(x[gidx == j] ** 2) for j in range(k)])
    t0 = 0.5 * onp.log(ms) if near is None else onp.log(near) + 0.1
    sol = root(grad, t0, method="hybr", tol=1e-14)
    scale = 2 * onp.bincount(gidx, minlength=k) * onp.exp(2 * sol.x)
    assert onp.abs(grad(sol.x) / scale).max() < 1e-9
    return onp.exp(sol.x)


def _synthetic(sizes, seed, scale=1.0):
    rng = onp.random.default_rng(seed)
    gidx = onp.repeat(onp.arange(len(sizes)), sizes)
    labels = tuple(f"g{j}" for j in range(len(sizes)))
    groups = NoiseGroups(
        labels,
        tuple(onp.flatnonzero(gidx == j) for j in range(len(sizes))),
        tuple(sizes),
    )
    return rng, gidx, groups, scale * rng.standard_normal(gidx.size)


def _plain(x, groups, nuisance=None, rows=None):
    return WhiteProblem(
        jax.numpy.asarray(x), nuisance or {}, rows or {}, groups
    )


def test_a1_a15_linear_model_and_the_uncertainty():
    """χ²/(N − p) with ``flat=F``, χ²/N without; se from the dense REML
    curvature in ln s (autodiff of the dense formula)."""
    with jax.enable_x64(True):
        rng, gidx, groups, _ = _synthetic([50], 1)
        f = rng.standard_normal((50, 4))
        eps = 0.8 * rng.standard_normal(50)
        x = eps - f @ onp.linalg.solve(f.T @ f, f.T @ eps)  # the LS fit
        wp = _plain(x, groups)
        flat = group_scales(wp, flat=f)
        plain = group_scales(wp)
        chi2 = float(x @ x)
        g = flat["groups"]["g0"]
        onp.testing.assert_allclose(g["s"] ** 2, chi2 / 46, rtol=1e-10)
        onp.testing.assert_allclose(
            plain["groups"]["g0"]["s"] ** 2, chi2 / 50, rtol=1e-10
        )
        assert flat["n_flat"] == 4 and flat["converged"]
        assert flat["chi2_total"] == pytest.approx(chi2)
        assert (flat["n_total"], g["n"]) == (50, 50)
        onp.testing.assert_allclose(g["gamma"], 4.0, rtol=1e-12)
        # A15: dense log-REML, C = e^{2t} I on null(Fᵀ)
        q = jax.numpy.asarray(null_space(f.T))
        xj = jax.numpy.asarray(x)

        def nll(t):
            y = q.T @ xj
            c = jax.numpy.exp(2 * t) * jax.numpy.eye(q.shape[1])
            return 0.5 * (
                jax.numpy.linalg.slogdet(c)[1]
                + y @ jax.numpy.linalg.solve(c, y)
            )

        curv = float(jax.hessian(nll)(jax.numpy.log(g["s"])))
        onp.testing.assert_allclose(
            g["s_se"], g["s"] / onp.sqrt(curv), rtol=1e-10
        )
        onp.testing.assert_allclose(
            g["s_se"], g["s"] / onp.sqrt(2 * 46), rtol=1e-10
        )


def _gains_problem(t, k=6, nf=8, seed=2):
    rng, gidx, groups, x = _synthetic([k * nf], seed, scale=1.3)
    rows = onp.arange(k * nf).reshape(k, nf)
    local = t * onp.ones((k, nf, 1))
    nuis = arrow_problem(x, rows, local)
    return x, gidx, groups, nuis, rows


@pytest.mark.parametrize("t", [0.7, 3.0])
def test_a3_gains_without_latents_is_the_exact_ml(t):
    with jax.enable_x64(True):
        x, gidx, groups, nuis, _ = _gains_problem(t)
        wp = _plain(x, groups, {"gains": nuis}, {"gains": onp.arange(x.size)})
        rep = group_scales(wp)
        u = _dense_columns_of(nuis, x.size)
        assert rep["converged"] and rep["residual"] < 1e-13
        onp.testing.assert_allclose(_s(rep), _oracle(x, u, gidx), rtol=1e-10)


def test_a3_limits_are_the_anova_and_the_plain_mean_square():
    with jax.enable_x64(True):
        x, gidx, groups, nuis, rows = _gains_problem(1e6)
        within = sum(((x[r] - x[r].mean()) ** 2).sum() for r in rows)
        wp = _plain(x, groups, {"gains": nuis}, {"gains": onp.arange(x.size)})
        s = _s(group_scales(wp))[0]
        onp.testing.assert_allclose(s**2, within / (x.size - 6), rtol=1e-6)
        x, gidx, groups, nuis, _ = _gains_problem(1e-6)
        wp = _plain(x, groups, {"gains": nuis}, {"gains": onp.arange(x.size)})
        s = _s(group_scales(wp))[0]
        onp.testing.assert_allclose(s**2, x @ x / x.size, rtol=1e-6)


def _fixture_problem(name):
    make, truth, model = WHITE_FIXTURES[name]
    data = make().with_model(truth, key=jax.random.PRNGKey(5))
    return data, model, white_problem(model, data)


def _chi2_by_group_from_wp(wp):
    """``‖(C⁻¹x)_g‖²`` with ``C = I + ŨŨᵀ``, written out densely."""
    u, _ = _dense_u(wp)
    x = onp.asarray(wp.x, float)
    px = onp.linalg.solve(onp.eye(x.size) + u @ u.T, x)
    return onp.array([(px[onp.asarray(r)] ** 2).sum() for r in wp.groups.rows])


def _oracle_from_wp(wp, near):
    u, gidx = _dense_u(wp)
    return _oracle(onp.asarray(wp.x, float), u, gidx, near=near)


def _dense_u(wp):
    n = int(wp.x.shape[0])
    u = onp.zeros((n, 0))
    for key, p in wp.nuisance.items():
        part = _dense_columns_of(p, p.x.shape[0])
        full = onp.zeros((n, part.shape[1]))
        full[onp.asarray(wp.rows[key])] = part
        u = onp.concatenate([u, full], 1)
    gidx = onp.empty(n, int)
    for j, r in enumerate(wp.groups.rows):
        gidx[onp.asarray(r)] = j
    return u, gidx


def test_a4_closure_offsets_on_four_telescopes():
    with jax.enable_x64(True):
        _, _, wp = _fixture_problem("offsets")
        assert "phi" in wp.nuisance
        rep = group_scales(wp)
        assert rep["converged"]
        onp.testing.assert_allclose(
            _s(rep), _oracle_from_wp(wp, _s(rep)), rtol=1e-9
        )
        # the correlated closure phases count cp_noise.size, no penalty rows
        data = FIXTURES["offsets"]()
        assert rep["groups"]["phi"]["n"] == data.cp_noise.size


@pytest.mark.parametrize("name", ["extras+gains", "gains"])
def test_a5_gains_coupling_two_groups(name):
    with jax.enable_x64(True):
        _, _, wp = _fixture_problem(name)
        assert len(wp.groups.labels) >= 2
        rep = group_scales(wp)
        assert rep["converged"]
        onp.testing.assert_allclose(
            _s(rep), _oracle_from_wp(wp, _s(rep)), rtol=1e-8
        )
        # a group's chi2 is ‖(C⁻¹x)_g‖² at s = 1 (nuisances fitted out)
        chi2 = [g["chi2"] for g in rep["groups"].values()]
        onp.testing.assert_allclose(
            chi2, _chi2_by_group_from_wp(wp), rtol=1e-9
        )


def test_a5_vanishing_gain_widths_give_each_groups_a1_value():
    with jax.enable_x64(True):
        data = _vlti(3).with_gains(telescope=1e-9)
        data = data.with_model(_disk(0.0), key=jax.random.PRNGKey(5))
        wp = white_problem(_disk(1.0), data)
        rep = group_scales(wp)
        x = onp.asarray(wp.x, float)
        for label, rows in zip(wp.groups.labels, wp.groups.rows):
            g = rep["groups"][label]
            onp.testing.assert_allclose(
                g["s"] ** 2, (x[rows] ** 2).sum() / g["n"], rtol=1e-6
            )


def _a6_problem(seed=0):
    """N = 40 + 30, p = 5, s0 = 0.7 and 2.0; x at the OLS (β = 1) fit."""
    rng, gidx, groups, _ = _synthetic([40, 30], seed)
    f = rng.standard_normal((70, 5))
    f[40:] *= 3.0  # the second group carries most of the leverage
    eps = onp.where(gidx == 0, 0.7, 2.0) * rng.standard_normal(70)
    x = eps - f @ onp.linalg.solve(f.T @ f, f.T @ eps)
    return x, f, gidx, groups


def test_a6_shared_flat_columns_reach_the_reml_in_one_call():
    with jax.enable_x64(True):
        x, f, gidx, groups = _a6_problem()
        rep = group_scales(_plain(x, groups), flat=f)
        s_reml = _oracle(x, onp.zeros((70, 0)), gidx, null_space(f.T))
        onp.testing.assert_allclose(_s(rep), s_reml, rtol=1e-8)
        gam = [g["gamma"] for g in rep["groups"].values()]
        onp.testing.assert_allclose(sum(gam), 5.0, rtol=1e-12)

        # The flat coefficients frozen at the β = 1 fit (δ = 0) are off by
        # percent: the oracle sees it, so this test would too.
        def frozen(t):
            b = onp.exp(-2 * t)[gidx]
            inv = onp.linalg.inv(f.T @ (b[:, None] * f))
            gam = [
                onp.exp(-2 * t[j])
                * onp.trace(inv @ f[gidx == j].T @ f[gidx == j])
                for j in range(2)
            ]
            r2 = [x[gidx == j] @ x[gidx == j] for j in range(2)]
            return onp.array(
                [
                    onp.exp(-2 * t[j]) * r2[j] + gam[j] - groups.n[j]
                    for j in range(2)
                ]
            )

        s_frozen = onp.exp(root(frozen, onp.zeros(2), tol=1e-14).x)
        assert onp.abs(s_frozen / s_reml - 1).max() > 0.01


def test_a7_four_telescope_closure_ignores_the_penalty_rows():
    with jax.enable_x64(True):
        scales = {}
        for penalty in (True, False):
            data = _vlti(4).with_closure_offsets(
                triangle=0.05, scale_penalty=penalty
            )
            data = data.with_model(_disk(0.0), key=jax.random.PRNGKey(5))
            # a far model: residuals near π put weight on the penalty rows
            wp = white_problem(_disk(40.0), data)
            rep = group_scales(wp)
            scales[penalty] = _s(rep)
            assert rep["groups"]["phi"]["n"] == data.cp_noise.size
            assert wp.x.shape[0] == data.n_independent
        onp.testing.assert_allclose(scales[True], scales[False], rtol=1e-12)


def test_a9_equivariance_under_a_per_group_error_scale():
    with jax.enable_x64(True):
        data, model, wp = _fixture_problem("extras+gains")
        base = group_scales(wp)
        c = {"vis": 1.7, "phi": 0.6, "visamp": 1.3}
        scaled = white_problem(model, data.with_error_scale(c))
        rep = group_scales(scaled)
        for label, g in base["groups"].items():
            onp.testing.assert_allclose(
                rep["groups"][label]["s"],
                g["s"] / c.get(label, 1.0),
                rtol=1e-12,
            )


def test_a10_idempotence_after_applying_the_scales():
    with jax.enable_x64(True):
        data, model, wp = _fixture_problem("extras+gains")
        rep = group_scales(wp)
        factors = {k: g["s"] for k, g in rep["groups"].items()}
        again = group_scales(
            white_problem(model, data.with_error_scale(factors))
        )
        onp.testing.assert_allclose(_s(again), 1.0, rtol=1e-10)


def test_a2_a17_latents_follow_the_mackay_fixed_point():
    with jax.enable_x64(True):
        rng, gidx, groups, x0 = _synthetic([40], 4)
        a = rng.standard_normal((40, 3))
        for reg in (None, rng.standard_normal((5, 3))):
            pi = onp.eye(3) + (0 if reg is None else reg.T @ reg)
            z = onp.linalg.solve(pi + a.T @ a, a.T @ x0)  # the MAP
            x = x0 - a @ z
            lam = eigh(a.T @ a, pi, eigvals_only=True)

            def h(lnb):
                b = onp.exp(lnb)
                return b * (x @ x) + (b * lam / (1 + b * lam)).sum() - 40

            from scipy.optimize import brentq

            b = onp.exp(brentq(h, -10, 10, xtol=1e-15, rtol=1e-15))
            rep = group_scales(_plain(x, groups), dense=a, prior=reg)
            onp.testing.assert_allclose(
                _s(rep)[0], 1 / onp.sqrt(b), rtol=1e-10
            )


def test_a18_safeguards():
    with jax.enable_x64(True):
        x, f, gidx, groups = _a6_problem()
        base = group_scales(_plain(x, groups), flat=f)
        dup = group_scales(_plain(x, groups), flat=onp.hstack([f, f[:, :1]]))
        onp.testing.assert_allclose(_s(dup), _s(base), rtol=1e-10)
        assert (dup["n_flat"], base["n_flat"]) == (5, 5)
        less = group_scales(_plain(x, groups), flat=f[:, :4])
        assert less["n_flat"] == 4
        xz = x.copy()
        xz[gidx == 1] = 0.0
        with pytest.raises(ValueError, match="g1"):
            group_scales(_plain(xz, groups))
        with pytest.warns(UserWarning, match="did not converge"):
            rep = group_scales(_plain(xz, groups), flat=f)  # no NaN SVD
        assert not rep["converged"]
        with pytest.raises(ValueError, match="prior must have shape"):
            group_scales(_plain(x, groups), dense=f[:, :2], prior=onp.ones(2))
        bad = NoiseGroups(
            ("a", "b"), (onp.arange(40), onp.arange(39, 70)), (40, 31)
        )
        with pytest.raises(RuntimeError, match="partition"):
            group_scales(_plain(x, groups), bad)


def test_a16_a_large_scale_warns_with_the_raw_chi2():
    with jax.enable_x64(True):
        rng, gidx, groups, x = _synthetic([60], 6, scale=2.5)
        with pytest.warns(UserWarning, match=r"raw chi2/N = "):
            group_scales(_plain(x, groups))
        rng, gidx, groups, x = _synthetic([60], 6, scale=1.9)
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            group_scales(_plain(x, groups))


def test_white_problem_refuses_rows_that_the_groups_do_not_cover(monkeypatch):
    data = FIXTURES["3T"]().with_model(_disk(0.0), key=jax.random.PRNGKey(1))
    real = OIData.noise_groups

    def long(self, by="kind"):
        g = real(self, by)
        return NoiseGroups(
            g.labels + ("extra",),
            g.rows + (onp.array([g.total]),),
            g.n + (1,),
        )

    monkeypatch.setattr(OIData, "noise_groups", long)
    with pytest.raises(RuntimeError, match="noise groups cover"):
        white_problem(_disk(1.0), data)


def test_modes_only_differential_phase_is_a_nuisance():
    """The ``modes is not None`` half of the DifferentialPhase branch."""
    data = _extras_data()
    n = int(onp.size(data.u))
    modes = onp.random.default_rng(0).standard_normal((2, n)) * 0.05
    with_modes = data.with_continuum(lines=[LINE], order=1, modes=modes)
    block = next(b for b in with_modes.extras if b.kind == "visphi")
    assert block.prior_width is None and block.modes is not None
    assert "visphi" not in white_problem(_scene(0.9, 0.4), data).nuisance
    wp = white_problem(_scene(0.9, 0.4), with_modes)
    assert "visphi" in wp.nuisance
    onp.testing.assert_allclose(
        onp.asarray(wp.x)[wp.rows["visphi"]],
        wp.nuisance["visphi"].x,
        atol=1e-12,
    )


def test_a5_spanning_columns_across_blocks_and_groups():
    """Block modes plus spanning columns that cross every block and both
    groups (the coupling of gains across V² and T3AMP), rows interleaved."""
    with jax.enable_x64(True):
        rng = onp.random.default_rng(8)
        n = 60
        gidx = (onp.arange(n) % 3 == 0).astype(int)
        groups = NoiseGroups(
            ("a", "b"),
            tuple(onp.flatnonzero(gidx == j) for j in range(2)),
            (int((gidx == 0).sum()), int((gidx == 1).sum())),
        )
        x = 1.4 * rng.standard_normal(n)
        rows = onp.arange(54).reshape(9, 6)  # rows 54-59 outside the blocks
        local = 0.8 * rng.standard_normal((9, 6, 2))
        span = 0.6 * rng.standard_normal((n, 2))
        nuis = arrow_problem(x, rows, local, jax.numpy.asarray(span))
        wp = _plain(x, groups, {"g": nuis}, {"g": onp.arange(n)})
        rep = group_scales(wp)
        u = _dense_columns_of(nuis, n)
        assert u.shape[1] == 9 * 2 + 2
        assert rep["converged"]
        onp.testing.assert_allclose(
            _s(rep), _oracle(x, u, gidx, near=_s(rep)), rtol=1e-9
        )


def _one_gain_per_row(x, width):
    rows = onp.arange(x.size)[:, None]
    return arrow_problem(x, rows, width * onp.ones((x.size, 1, 1)))


def test_the_maximum_at_zero_scale_inside_the_gain_width_is_exact():
    """One gain per row, equal |x|: s = sqrt(x² − t²) while x² > t²."""
    with jax.enable_x64(True):
        n = 64  # N − γ = n (1 − t²/x²) = 1.8: at least one degree of freedom
        x = onp.full(n, 0.7)
        groups = NoiseGroups(("g",), (onp.arange(n),), (n,))
        nuis = _one_gain_per_row(x, 0.69)
        wp = _plain(x, groups, {"n": nuis}, {"n": onp.arange(n)})
        rep = group_scales(wp)
        assert rep["converged"]
        onp.testing.assert_allclose(
            rep["groups"]["g"]["s"], onp.sqrt(0.7**2 - 0.69**2), rtol=1e-9
        )


def test_a_boundary_group_beside_a_plain_group_warns_instead_of_crashing():
    """Twelve gains, one row each, scatter 0.3 of the width: the maximum is
    at s = 0. Seeds 1-4 raised a LinAlgError before; now one warning, that
    group held at 1, and the plain group still fitted."""
    with jax.enable_x64(True):
        rng, gidx, groups, x = _synthetic([12, 30], 1)
        x[:12] *= 0.3
        nuis = _one_gain_per_row(x[:12], 1.0)
        wp = _plain(x, groups, {"n": nuis}, {"n": onp.arange(12)})
        with pytest.warns(UserWarning, match="under one effective degree"):
            rep = group_scales(wp)
        assert rep["converged"]
        s = _s(rep)
        assert s[0] == 1.0 and onp.isnan(rep["groups"]["g0"]["s_se"])
        assert 0.5 < s[1] < 2  # the plain group: s² near χ²/N


def test_a_non_finite_newton_step_falls_back_to_em(monkeypatch):
    with jax.enable_x64(True):
        x, gidx, groups, nuis, _ = _gains_problem(0.7)
        wp = _plain(x, groups, {"gains": nuis}, {"gains": onp.arange(x.size)})
        want = _s(group_scales(wp))
        real, calls = onp.linalg.solve, []

        def nan_once(a, b):
            calls.append(1)
            return real(a, b) * onp.nan if len(calls) == 1 else real(a, b)

        monkeypatch.setattr(onp.linalg, "solve", nan_once)
        rep = group_scales(wp)
        monkeypatch.undo()
        assert calls and rep["converged"]
        onp.testing.assert_allclose(_s(rep), want, rtol=1e-12)


def _latent_case(kind):
    """d = J z + F θ + Ũ w + noise in two interleaved groups, and its pieces."""
    rng = onp.random.default_rng(12)
    n = 36
    gidx = (onp.arange(n) % 3 == 0).astype(int)
    j = 0.9 * rng.standard_normal((n, 4))
    f = rng.standard_normal((n, 3)) if "flat" in kind else None
    reg = 0.5 * rng.standard_normal((3, 4)) if "reg" in kind else None
    rows = onp.arange(n).reshape(9, 4)
    local = 0.6 * rng.standard_normal((9, 4, 1)) if "nuis" in kind else None
    span = 0.4 * rng.standard_normal((n, 1)) if "nuis" in kind else None
    d = (
        j @ rng.standard_normal(4)
        + (0 if f is None else f @ rng.standard_normal(3))
        + onp.where(gidx == 0, 0.5, 1.3) * rng.standard_normal(n)
    )
    if local is not None:
        d = d + _dense_columns_of(
            arrow_problem(d, rows, local, jax.numpy.asarray(span)), n
        ) @ (rng.standard_normal(10))
    return n, gidx, d, j, f, reg, rows, local, span


@pytest.mark.parametrize(
    "kind",
    ["dense", "dense+reg", "dense+flat", "dense+nuis", "dense+flat+nuis+reg"],
)
def test_a2_a6b_the_refit_loop_reaches_the_dense_maximum(kind):
    """Latents stay at their MAP in one call (2-45% off the evidence maximum);
    refitting at ŝ until it settles reaches the dense ML/REML of
    ``diag(s²) + J Π⁻¹ Jᵀ + ŨŨᵀ`` (REML on null(Fᵀ) with flat columns)."""
    with jax.enable_x64(True):
        n, gidx, d, j, f, reg, rows, local, span = _latent_case(kind)
        groups = NoiseGroups(
            ("a", "b"),
            tuple(onp.flatnonzero(gidx == g) for g in range(2)),
            (int((gidx == 0).sum()), int((gidx == 1).sum())),
        )
        pi = onp.eye(4) + (0 if reg is None else reg.T @ reg)
        design = j if f is None else onp.hstack([j, f])
        prior_prec = onp.zeros((design.shape[1],) * 2)
        prior_prec[:4, :4] = pi
        nuis = (
            None
            if local is None
            else arrow_problem(d, rows, local, jax.numpy.asarray(span))
        )
        u = onp.zeros((n, 0)) if nuis is None else _dense_columns_of(nuis, n)
        s = onp.ones(2)
        for _ in range(300):
            b = (1 / s**2)[gidx]
            m = onp.diag(b) - (b[:, None] * u) @ onp.linalg.solve(
                onp.eye(u.shape[1]) + u.T @ (b[:, None] * u),
                (b[:, None] * u).T,
            )
            coef = onp.linalg.solve(
                design.T @ m @ design + prior_prec, design.T @ m @ d
            )
            x = d - design @ coef
            problem = (
                {}
                if nuis is None
                else {
                    "n": arrow_problem(x, rows, local, jax.numpy.asarray(span))
                }
            )
            wp = _plain(
                x, groups, problem, {"n": onp.arange(n)} if problem else {}
            )
            rep = group_scales(wp, dense=j, flat=f, prior=reg)
            new = _s(rep)
            done = onp.abs(new / s - 1).max() < 1e-12
            s = new
            if done:
                break
        assert done
        l_chol = onp.linalg.cholesky(pi)
        u_all = onp.hstack([u, j @ onp.linalg.inv(l_chol).T])
        q = None if f is None else null_space(f.T)
        onp.testing.assert_allclose(
            s, _oracle(d, u_all, gidx, q, near=s), rtol=1e-8
        )


def test_a_problem_built_in_float32_gives_the_float64_answer():
    """``group_scales`` casts the problem to float64 on entry."""
    x, gidx, groups, nuis, _ = _gains_problem(0.7)
    wp32 = _plain(x, groups, {"gains": nuis}, {"gains": onp.arange(x.size)})
    s32 = _s(group_scales(wp32))
    with jax.enable_x64(True):
        x, gidx, groups, nuis, _ = _gains_problem(0.7)
        wp = _plain(x, groups, {"gains": nuis}, {"gains": onp.arange(x.size)})
        s64 = _s(group_scales(wp))
    onp.testing.assert_allclose(s32, s64, rtol=1e-5)


def test_flat_columns_in_very_different_units_are_all_counted():
    rng = onp.random.default_rng(0)
    x, a, b, noise = rng.normal(size=(4, 20))
    groups = NoiseGroups(("all",), (onp.arange(20),), (20,))
    problem = WhiteProblem(x, {}, {}, groups)
    # The third column is rounding noise: a parameter the data cannot see.
    flat = onp.stack([1e13 * a, b, 1e-16 * noise], axis=1)
    report = group_scales(problem, flat=flat)
    columns = onp.stack([a, b], axis=1)
    rest = x - columns @ onp.linalg.lstsq(columns, x, rcond=None)[0]
    assert report["n_flat"] == 2
    s = report["groups"]["all"]["s"]
    assert s == pytest.approx(onp.sqrt(rest @ rest / 18), rel=1e-10)


def _null_crossing_problem(slope):
    """A latent Jacobian with two closure rows near a visibility null: they
    share a baseline, so both are ``slope`` times one direction."""
    rng, gidx, groups, x = _synthetic([16, 8], 3, scale=2.0)
    j = rng.standard_normal((24, 30)) * 10 ** rng.uniform(-3, 1, 30)
    row = rng.standard_normal(30)
    j[18], j[21] = slope * row, -0.8 * slope * row
    return x, j, row, gidx, groups


@pytest.mark.parametrize("pooled", [True, False])
@pytest.mark.parametrize("slope", [1e4, 1e6, 1e11])
def test_a_very_steep_latent_direction_does_not_stop_the_scales(slope, pooled):
    """The steep direction takes one datum's worth of freedom, whatever its
    size: rotate the two rows, and the answer is the one with it projected
    out, up to 1/slope². Before, 1e4 stalled and 1e11 gave NaN."""
    with jax.enable_x64(True):
        x, j, _, gidx, groups = _null_crossing_problem(slope)
        if pooled:
            gidx = 0 * gidx
            groups = NoiseGroups(("all",), (onp.arange(24),), (24,))
        rep = group_scales(_plain(x, groups), dense=j)
        assert rep["converged"]
        s = _s(rep)
        # γ_g by the data-space formula with the steep direction q removed:
        # P = C⁻¹ - C⁻¹q(qᵀC⁻¹q)⁻¹qᵀC⁻¹, C = diag(s²) + J₀J₀ᵀ, N_g - γ_g =
        # s_g² tr_g P.
        q = onp.zeros((24, 1))
        q[18], q[21] = 1.0, -0.8
        j0 = j.copy()
        j0[[18, 21]] = 0.0
        # Remove the part of the other rows along the steep latent direction.
        unit = j[18] / onp.linalg.norm(j[18])
        j0 -= onp.outer(j0 @ unit, unit)
        p = onp.linalg.inv(onp.diag(s[gidx] ** 2) + j0 @ j0.T)
        p -= p @ q @ onp.linalg.inv(q.T @ p @ q) @ q.T @ p
        dof = s**2 * onp.bincount(gidx, onp.diag(p))
        want = onp.sqrt(onp.bincount(gidx, x**2) / dof)
        onp.testing.assert_allclose(s, want, rtol=1e-6)


def _steep_limit(s2, a, steep, precision):
    """``P`` of the restricted likelihood of ``d = a c + n`` when the rows
    ``steep`` (zero outside the steep ones) are infinitely larger than ``a``:
    ``steep c = 0``, and the data say nothing along col(steep)."""
    c = null_space(steep) if steep.any() else onp.eye(a.shape[1])
    q = null_space(steep.T) if steep.any() else onp.eye(a.shape[0])
    m = q @ onp.linalg.inv(q.T @ (s2[:, None] * q)) @ q.T
    a = a @ c
    inner = a.T @ m @ a + c.T @ precision @ c
    return m - m @ a @ onp.linalg.solve(inner, a.T @ m)


def _assert_solves_the_steep_limit(s, x, gidx, parts, steep):
    """``s`` against ``s_g² = r2_g / (N_g - γ_g)``, with ``r2`` after the flat
    columns' refit alone and ``N_g - γ_g = s_g² tr_g P``. ``parts`` and
    ``steep`` are the ``(latent, flat)`` columns away from the null, and at it
    in units of the slope."""
    s2 = s[gidx] ** 2
    n_z = parts[0].shape[1]
    precision = onp.zeros((n_z + parts[1].shape[1],) * 2)
    precision[:n_z, :n_z] = onp.eye(n_z)
    p = _steep_limit(s2, onp.hstack(parts), onp.hstack(steep), precision)
    p_flat = _steep_limit(s2, parts[1], steep[1], precision[n_z:, n_z:])
    r2 = onp.bincount(gidx, (s2 * (p_flat @ x)) ** 2)
    dof = onp.bincount(gidx, s2 * onp.diag(p))
    onp.testing.assert_allclose(s, onp.sqrt(r2 / dof), rtol=1e-6)


def test_a_flat_column_along_the_steep_direction_is_counted_once():
    with jax.enable_x64(True):
        slope = 1e8
        x, j, row, gidx, groups = _null_crossing_problem(slope)
        f = j @ row[:, None]  # moves the visibility at the null as z does
        rep = group_scales(_plain(x, groups), dense=j, flat=f)
        assert rep["converged"] and rep["n_flat"] == 1
        null = onp.isin(onp.arange(24), [18, 21])[:, None]
        _assert_solves_the_steep_limit(
            _s(rep),
            x,
            gidx,
            (j * ~null, f * ~null),
            (j * null / slope, f * null / slope),
        )


@pytest.mark.parametrize("flat_slope", [0.0, 1.0])
@pytest.mark.parametrize("slope", [1e8, 1e10])
def test_a_visibility_null_hides_no_free_parameter(
    monkeypatch, slope, flat_slope
):
    """Two steep rows in ``error_scale``'s Jacobian: the three free parameters
    are counted, whether they too are steep there or not, and a column of
    rounding noise, as large as the slope makes it, is not."""
    from virgil import imaging
    from virgil.fields import GaussianField
    from virgil.models import Image, System

    from .test_flat_rank import _vlti

    x, j, _, gidx, groups = _null_crossing_problem(1.0)
    rng = onp.random.default_rng(5)
    f = rng.standard_normal((24, 3))
    null = onp.isin(onp.arange(24), [18, 21])[:, None]
    j[21] = rng.standard_normal(30)  # two baselines, each at its own null
    dense = onp.where(null, slope, 1.0) * j
    flat = onp.where(null, slope * flat_slope or 1.0, 1.0) * f
    noise = 1e-9 * rng.standard_normal((24, 1))
    noise = noise * onp.linalg.norm(dense, axis=1)[:, None]
    jac = onp.hstack([dense, flat, noise])

    def white(model, datasets, by_observable):
        return _plain(x, groups)

    def jacobian(model, datasets, paths, regularizers):
        return jax.numpy.asarray(jac)

    monkeypatch.setattr(imaging, "_pooled_white_problem", white)
    monkeypatch.setattr(imaging, "_jitted_white_jacobian", jacobian)
    latent = onp.zeros((5, 6))
    env = Image(GaussianField(latent, 1.0, 2.0), 0.6, flux=0.3)
    s, report = imaging.error_scale(
        System(env=env),
        _vlti(3),
        priors=["env.flux", "env.dra", "env.ddec", "env.pa"],
        by_observable=True,
        full=True,
    )
    assert report["converged"] and report["n_flat"] == 3
    _assert_solves_the_steep_limit(
        onp.array(list(s.values())),
        x,
        gidx,
        (j * ~null, f * (~null | (flat_slope == 0))),
        (j * null, f * null * flat_slope),
    )


def test_layout_puts_the_penalty_rows_after_the_closure_phases():
    data = FIXTURES["4T"]()
    n_vis, n_phi, nu = data.vis.size, data.phi.size, data.cp_noise.size
    assert layout(data)[1].penalty == (n_vis + nu, n_vis + nu + n_phi)
    # Phases that cannot wrap (projected) have no penalty rows.
    projected = eqx.tree_at(
        lambda d: d.phi_mat, data, onp.eye(n_phi), is_leaf=lambda x: x is None
    )
    assert layout(projected)[1].penalty is None


def test_a_group_with_under_one_degree_of_freedom_is_left_as_quoted():
    """One datum and one gain in group "a": N − γ = s²/(s² + t²) < 1."""
    with jax.enable_x64(True):
        x = onp.random.default_rng(0).normal(size=21)
        x[0] = 0.7
        groups = NoiseGroups(
            ("a", "b"), (onp.arange(1), onp.arange(1, 21)), (1, 20)
        )
        nuis = _one_gain_per_row(x[:1], 0.69)
        wp = _plain(x, groups, {"n": nuis}, {"n": onp.arange(1)})
        with pytest.warns(UserWarning, match="'a' has under one effective"):
            rep = group_scales(wp)
        assert rep["groups"]["a"]["s"] == 1.0
        # limit: rounding: the plain group's REML scale is its rms
        assert rep["groups"]["b"]["s"] == pytest.approx(
            onp.sqrt(onp.mean(x[1:] ** 2)), rel=1e-10
        )
