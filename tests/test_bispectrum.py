"""The opt-in bispectrum likelihood (``OIData.with_bispectrum``).

Expected values come from dense NumPy written out here: the binary's
visibility, the derivative of the triple products by automatic
differentiation, and one covariance matrix per frame and channel.
"""

import itertools

import equinox as eqx
import jax
import jax.numpy as np
import numpy as onp
import pytest

from virgil._linear import arrow_at
from virgil.bispectrum import _channels
from virgil.detection import injection_recovery, rescale_errors
from virgil.epochs import marginal_loglike
from virgil.likelihood import model_loglike, whitened_residuals
from virgil.limits import injection_limits
from virgil.models import BinaryModelCartesian, PointSource, System
from virgil.oidata import OIData
from virgil.pipeline import BinaryPipeline

DRA, DDEC, FLUX = 7.0, -4.0, 0.3
MAS = onp.pi / 180 / 3600 / 1000
MODEL = BinaryModelCartesian(DRA, DDEC, FLUX)
D_PHI, D_AMP = 0.07, 0.05


@pytest.fixture
def x64():
    """Double precision, for comparisons with dense matrices."""
    before = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    yield
    jax.config.update("jax_enable_x64", before)


def binary_vis(u, v, wavel, flux=FLUX):
    """V of a star and a companion, by hand (East and North positive)."""
    phase = -2j * onp.pi * (u * DRA + v * DDEC) * MAS / wavel
    return (1 + flux * onp.exp(phase)) / (1 + flux)


def geometry(n_tel, n_frame, n_wave=1, seed=1, reverse=False):
    """Samples and triangles; ``reverse`` lists the first triangle of each
    frame and channel as (b, a, c), on a reversed copy of baseline (a, b)."""
    pairs = list(itertools.combinations(range(n_tel), 2))
    triangles = list(itertools.combinations(range(n_tel), 3))
    rng = onp.random.default_rng(seed)
    u, v, wavel, legs, stations, frames = [], [], [], [], [], []
    for frame in range(n_frame):
        xy = rng.uniform(-60, 60, (n_tel, 2))
        for channel in range(n_wave):
            start = len(u)
            samples = list(pairs) + ([(1, 0)] if reverse else [])
            for a, b in samples:
                u.append(xy[b, 0] - xy[a, 0])
                v.append(xy[b, 1] - xy[a, 1])
                wavel.append(2.0e-6 + 2e-7 * channel)
                stations.append((a + 1, b + 1))
                frames.append(frame)
            for k, (a, b, c) in enumerate(triangles):
                order = [(a, b), (b, c), (a, c)]
                if reverse and k == 0:
                    order = [(b, a), (a, c), (b, c)]
                legs.append([start + samples.index(p) for p in order])
    return (
        onp.array(u),
        onp.array(v),
        onp.array(wavel),
        onp.array(legs),
        onp.array(stations),
        onp.array(frames),
    )


def triple(cvis, legs):
    return cvis[legs[:, 0]] * cvis[legs[:, 1]] * onp.conj(cvis[legs[:, 2]])


def record(geom, amp, phi, d_amp, d_phi, **entries):
    u, v, wavel, legs, stations, frame = geom
    out = {
        "u": u,
        "v": v,
        "wavel": wavel,
        "vis": onp.abs(binary_vis(u, v, wavel)) ** 2,
        "d_vis": onp.full(u.size, 0.02),
        "phi": phi,
        "d_phi": d_phi,
        "i_cps1": legs[:, 0],
        "i_cps2": legs[:, 1],
        "i_cps3": legs[:, 2],
        "stations": stations,
        "frame": frame,
        "mjd": 60000.0 + 2.0 * frame,
        "t3amp": {"value": amp, "error": d_amp},
    }
    out.update(entries)
    return OIData(out)


def closure_data(n_tel=4, n_frame=2, n_wave=2, reverse=False, **entries):
    """A record near the binary, with T3AMP, not yet a bispectrum."""
    geom = geometry(n_tel, n_frame, n_wave, reverse=reverse)
    u, v, wavel, legs, _, _ = geom
    b = triple(binary_vis(u, v, wavel), legs)
    n = len(legs)
    rng = onp.random.default_rng(2)
    amp = 0.8 * onp.abs(b) * (1 + 0.05 * rng.standard_normal(n))
    phi = onp.angle(b) + 0.05 * rng.standard_normal(n)
    errors = onp.full(n, D_AMP), onp.full(n, D_PHI)
    return record(geom, amp, phi, *errors, **entries)


def bispectrum(n_tel=4, **kw):
    return closure_data(n_tel, **kw).with_bispectrum(vis="drop")


def dense_group(v, legs, baseline, flip, d_amp, d_across, scale, q):
    """C of one frame and channel, with J by automatic differentiation."""
    n, n_base = len(legs), baseline.max() + 1
    base_v = onp.zeros(n_base, complex)
    for sample in onp.unique(legs):
        base_v[baseline[sample]] = (
            v[sample].conj() if flip[sample] else v[sample]
        )

    def products(x):
        z = x[:n_base] + 1j * x[n_base:]
        z = z[baseline[legs]]
        z = np.where(np.asarray(flip[legs]), np.conj(z), z)
        b = z[:, 0] * z[:, 1] * np.conj(z[:, 2])
        return np.concatenate([b.real, b.imag])

    x = np.concatenate([np.asarray(base_v.real), np.asarray(base_v.imag)])
    J = onp.array(jax.jacfwd(products)(x))
    p = q * onp.mean(onp.abs(base_v) ** 2)
    a = onp.abs(v[legs]) ** 2
    size = (
        a[:, 1] * a[:, 2] + a[:, 0] * a[:, 2] + a[:, 0] * a[:, 1]
    ) + p * a.sum(1)
    J /= onp.tile(onp.sqrt(size + p**2), 2)[:, None]
    R = J @ J.T
    R[onp.diag_indices(2 * n)] = 1.0

    b = scale * triple(v, legs)
    W = onp.zeros((2 * n, 2 * n))
    for k in range(n):
        m2, along = abs(b[k]) ** 2, d_amp[k]
        across = d_across[k]
        sigma = onp.sqrt(
            along**2
            + (across**2 - along**2)
            * m2
            * (m2 + 2 * along**2)
            / (m2 + along**2) ** 2
        )
        c, s = onp.cos(onp.angle(b[k])), onp.sin(onp.angle(b[k]))
        rotation = onp.array([[c, -s], [s, c]])
        W[onp.ix_([k, n + k], [k, n + k])] = (
            rotation @ onp.diag([along, sigma]) @ rotation.T
        )
    return W @ R @ W.T


def smooth(variance, v, legs, baseline, group, exposure, channel, q):
    """The errors of a complete grid, smoothed: the size of additive noise
    at ``v`` times the mean of variance/size over the exposure, over the
    channel and over the triangle, over the overall mean squared."""
    size = onp.zeros(len(legs))
    for g in onp.unique(group):
        rows = onp.flatnonzero(group == g)
        samples = onp.unique(legs[rows])
        samples = samples[onp.unique(baseline[samples], return_index=True)[1]]
        p = q * onp.mean(onp.abs(v[samples]) ** 2)
        a = onp.abs(v[legs[rows]]) ** 2
        pairs = a[:, 1] * a[:, 2] + a[:, 0] * a[:, 2] + a[:, 0] * a[:, 1]
        size[rows] = pairs + p * a.sum(1) + p**2
    n_tri = int(onp.sum(group == group[0]))
    ratio = (variance / size).reshape(len(set(exposure)), -1, n_tri)
    factors = (
        ratio.mean((1, 2), keepdims=True)
        * ratio.mean((0, 2), keepdims=True)
        * ratio.mean((0, 1), keepdims=True)
    )
    return onp.sqrt(size * (factors / ratio.mean() ** 2).reshape(-1))


def dense(data, geom, reference, scale_sd, q=0.3, factor=1.0):
    """Log-likelihood of ``data``'s amplitudes and phases about MODEL, by
    dense matrices: the reference's scales, then each exposure's marginal by
    quadrature over its scale."""
    u, v, wavel, legs, stations, frame = geom
    cvis = (
        onp.ones(u.size, complex)
        if reference is None
        else binary_vis(u, v, wavel)
    )
    amp, phase, d_amp, d_phi = (
        onp.asarray(x) for x in data.extras[-1].closure_data()
    )
    y = amp * onp.exp(1j * phase)
    model = triple(binary_vis(u, v, wavel), legs)
    baseline = onp.zeros(u.size, int)
    flip = onp.zeros(u.size, bool)
    for k in range(u.size):
        a, b = sorted(stations[k])
        baseline[k] = 10 * a + b
        flip[k] = stations[k][0] > stations[k][1]
    group = frame[legs[:, 0]] * 1000 + onp.round(wavel[legs[:, 0]] * 1e9)

    def split(z, rows):
        return onp.concatenate([z[rows].real, z[rows].imag])

    exposure, channel = frame[legs[:, 0]], wavel[legs[:, 0]]
    d_along, d_across = (
        smooth(s**2, cvis, legs, baseline, group, exposure, channel, q)
        for s in (d_amp, amp * d_phi)
    )
    total = 0.0
    for f in onp.unique(frame):
        keys = onp.unique(group[frame[legs[:, 0]] == f])
        rows = [onp.flatnonzero(group == key) for key in keys]
        scale = 1.0
        for _ in range(3 if scale_sd else 1):
            covs = []
            for r in rows:
                samples = onp.unique(legs[r])
                index = onp.zeros(u.size, int)
                index[samples] = onp.unique(
                    baseline[samples], return_inverse=True
                )[1]
                covs.append(
                    dense_group(
                        cvis,
                        legs[r],
                        index,
                        flip,
                        d_along[r],
                        d_across[r],
                        scale,
                        q,
                    )
                )
            if not scale_sd:
                break
            top, bottom = 1 / scale_sd**2, 1 / scale_sd**2
            for r, C in zip(rows, covs):
                ref = split(triple(cvis, legs), r)
                top += ref @ onp.linalg.solve(C, split(y, r))
                bottom += ref @ onp.linalg.solve(C, ref)
            used, scale = scale, abs(top / bottom)
            if _ == 2:
                scale = used
        # virgil leaves the marginal's determinant at factor 1 out
        determinant = 0.0
        if scale_sd:
            power = sum(
                split(model, r) @ onp.linalg.solve(C, split(model, r))
                for r, C in zip(rows, covs)
            )
            determinant = 0.5 * onp.log1p(scale_sd**2 * power)
        covs = [factor**2 * C for C in covs]
        s = onp.linspace(-4, 6, 20001) if scale_sd else onp.array([1.0])
        log_p = onp.zeros(s.size)
        for r, C in zip(rows, covs):
            x = split(y, r)[:, None] - s * split(model, r)[:, None]
            log_p += -0.5 * onp.sum(x * onp.linalg.solve(C, x), axis=0)
            log_p += -0.5 * onp.linalg.slogdet(2 * onp.pi * C)[1]
        if scale_sd:
            log_p += -0.5 * ((s - 1) / scale_sd) ** 2
            log_p -= onp.log(scale_sd * onp.sqrt(2 * onp.pi))
            peak = log_p.max()
            log_p = onp.log(onp.trapezoid(onp.exp(log_p - peak), s)) + peak
        total += float(onp.sum(log_p) + determinant)
    return total


@pytest.mark.parametrize(
    "n_tel, reverse, scale_sd, binary, factor",
    [
        (4, False, 0.5, True, 1.0),
        (4, True, 0.5, True, 1.5),  # a reversed baseline; scaled errors
        (4, False, None, True, 1.0),
        (6, False, 0.5, False, 1.0),  # the point-source reference
    ],
)
def test_matches_the_dense_covariance(
    n_tel, reverse, scale_sd, binary, factor, x64
):
    # built here, in double precision
    model = BinaryModelCartesian(DRA, DDEC, FLUX)
    reference = model if binary else None
    kw = dict(n_tel=n_tel, n_frame=2, n_wave=2, reverse=reverse)
    data = closure_data(**kw).with_bispectrum(
        reference, vis="drop", scale_sd=scale_sd
    )
    expected = dense(data, geometry(**kw), reference, scale_sd, factor=factor)
    if factor != 1.0:
        unscaled, data = (
            data,
            data.with_error_scale({"bispectrum": factor}),
        )
        # the same from the marginal at any error factor, as the noise-scale
        # fits evaluate it
        block = unscaled.extras[-1]
        problem = block.marginal_problem(
            block.predict(model, unscaled._cvis(model)), block.values
        )
        (chi2_1, norm_1, _), (chi2_f, norm_f, _) = (
            arrow_at(problem, s**2) for s in (1.0, factor)
        )
        change = -0.5 * (chi2_f - chi2_1) - (norm_f - norm_1)
        change -= block.values.size * onp.log(factor)
        assert change == pytest.approx(
            float(model_loglike(model, data) - model_loglike(model, unscaled)),
            rel=1e-8,
        )
    assert model_loglike(model, data) == pytest.approx(expected, rel=1e-8)
    assert data.has_model_covariance == (scale_sd is not None)


@pytest.mark.parametrize("scale_sd", [None, 0.5])
def test_rescale_errors_recovers_underquoted_errors(scale_sd):
    """Noise 1.5 times the quoted errors: each of 5 draws of 640 rows fixes
    the factor to about 0.04, so their mean to 0.02 (limit: 3 of those)."""
    data = closure_data(4, 4, 20).with_bispectrum(
        MODEL, vis="drop", scale_sd=scale_sd
    )
    factors = []
    for k in range(5):
        sim = data.with_model(MODEL, key=jax.random.key(k), noise_scale=1.5)
        out, found = rescale_errors(MODEL, sim)
        factors.append(found["bispectrum"])
    assert onp.mean(factors) == pytest.approx(1.5, abs=0.06)
    onp.testing.assert_allclose(
        out.extras[-1].errors,
        found["bispectrum"] * sim.extras[-1].errors,
        rtol=1e-5,
    )


def test_finite_gradient_at_a_null(x64):
    """A symmetric binary of equal stars has V = 0 where u x = λ/2."""
    wavel = 2.2e-6
    sep = 4.0
    u = onp.array([wavel / (2 * sep * MAS), 20.0, 0.0])
    u[2] = u[0] + u[1]
    legs = onp.array([[0, 1, 2]])
    geom = (
        u,
        onp.zeros(3),
        onp.full(3, wavel),
        legs,
        onp.array([(1, 2), (2, 3), (1, 3)]),
        onp.zeros(3, int),
    )
    data = record(
        geom, [0.01], [0.3], [D_AMP], [D_PHI], vis=onp.ones(3)
    ).with_bispectrum(vis="drop")
    # also a reference with exactly zero bispectrum: a zero-flux legs' B
    data_at_null = data.with_bispectrum(BinaryModelCartesian(sep, 0.0, 1.0))

    def loglike(theta, data):
        return model_loglike(
            BinaryModelCartesian(theta[0], 0.0, theta[1]), data
        )

    theta = np.array([sep, 1.0])
    for d in (data, data_at_null):
        gradient = jax.grad(loglike)(theta, d)
        step = 1e-5
        numeric = [
            (loglike(theta + step * e, d) - loglike(theta - step * e, d))
            / (2 * step)
            for e in np.eye(2)
        ]
        assert onp.all(onp.isfinite(gradient))
        onp.testing.assert_allclose(gradient, numeric, rtol=1e-4, atol=1e-6)


def averaged(geom, flux, frames, noise, rng):
    """Amplitudes, phases and errors of bispectra averaged over ``frames``
    noisy frames, estimated as a pipeline would."""
    u, v, wavel, legs, _, _ = geom
    cvis = binary_vis(u, v, wavel, flux)
    shape = (frames, u.size)
    n = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    z = cvis + noise * n / onp.sqrt(2)
    b = z[:, legs[:, 0]] * z[:, legs[:, 1]] * onp.conj(z[:, legs[:, 2]])
    mean = b.mean(0)
    rotated = b * onp.exp(-1j * onp.angle(mean))
    d_amp = rotated.real.std(0, ddof=1) / onp.sqrt(frames)
    d_phi = rotated.imag.std(0, ddof=1) / onp.sqrt(frames) / onp.abs(mean)
    return onp.abs(mean), onp.angle(mean), d_amp, d_phi


@pytest.mark.parametrize("reverse", [False, True])
def test_covariance_matches_the_scatter_of_noisy_frames(reverse, x64):
    """Circular noise on each baseline, frame by frame: C of the true model,
    with q that noise relative to |V|², is the covariance of the mean
    bispectrum. Nothing here uses virgil's formulae. 200 000 frames give each
    correlation to 0.0022."""
    geom = geometry(4, 1, 1, reverse=reverse)
    u, v, wavel, legs, _, _ = geom
    cvis = binary_vis(u, v, wavel)
    noise, frames = 0.7, 200_000
    rng = onp.random.default_rng(31)
    shape = (frames, u.size)
    n = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    z = cvis + noise * n / onp.sqrt(2)
    if reverse:  # sample 6 is sample 0 seen from the other end
        z[:, 6] = z[:, 0].conj()
    b = z[:, legs[:, 0]] * z[:, legs[:, 1]] * onp.conj(z[:, legs[:, 2]])
    mean = b.mean(0)
    rotated = b * onp.exp(-1j * onp.angle(mean))
    scatter = onp.cov(onp.hstack([b.real, b.imag]).T) / frames
    d_amp = rotated.real.std(0) / onp.sqrt(frames)
    d_phi = rotated.imag.std(0) / onp.sqrt(frames) / onp.abs(mean)
    q = noise**2 / onp.mean(onp.abs(cvis[:6]) ** 2)
    data = record(
        geom, onp.abs(mean), onp.angle(mean), d_amp, d_phi
    ).with_bispectrum(
        BinaryModelCartesian(DRA, DDEC, FLUX),
        q=q,
        vis="drop",
        scale_sd=None,
    )
    block = data.extras[-1]
    rows = onp.asarray(block.rows)[0]
    chol = onp.asarray(block.chol)[0]
    C = onp.zeros((8, 8))
    C[onp.ix_(rows, rows)] = chol @ chol.T
    sd = onp.sqrt(onp.diag(scatter))
    onp.testing.assert_allclose(onp.sqrt(onp.diag(C)), sd, rtol=0.02)
    onp.testing.assert_allclose(
        C / onp.outer(sd, sd), scatter / onp.outer(sd, sd), atol=0.02
    )


def test_smoothing_is_exact_for_separable_errors_with_flags():
    """Errors that are the size of additive noise times a factor per
    exposure, channel and triangle come back unchanged, also when triangles
    are flagged."""
    u, v, wavel, legs, stations, frame = geometry(4, 3, 3)
    kept = onp.ones(len(legs), bool)
    kept[[0, 5, 6, 17, 30]] = False
    exposure = onp.repeat(onp.arange(3), 12)
    channel = onp.tile(onp.repeat(onp.arange(3), 4), 3)
    triangle = onp.tile(onp.arange(4), 9)
    size = 3.0  # |V| = 1 at every baseline of the point-source reference
    size = size + 0.3 * 3 + 0.3**2
    factor = onp.array([1.0, 2.0, 0.5])[exposure]
    factor = factor * onp.array([1.0, 3.0, 1.5])[channel]
    factor = factor * onp.array([0.7, 1.0, 1.3, 2.0])[triangle]
    along = 0.02 * onp.sqrt(size * factor)
    across = 0.03 * onp.sqrt(size * factor[::-1])
    amp = 0.4 + 0.01 * onp.arange(len(legs))
    geom = (u, v, wavel, legs[kept], stations, frame)
    data = record(
        geom,
        amp[kept],
        onp.zeros(kept.sum()),
        along[kept],
        across[kept] / amp[kept],
    ).with_bispectrum(vis="drop")
    block = data.extras[-1]
    onp.testing.assert_allclose(block.sigma_along, along[kept], rtol=1e-6)
    onp.testing.assert_allclose(block.sigma_across, across[kept], rtol=1e-6)


def test_exposures_with_slightly_shifted_grids_share_channels():
    u, v, wavel, legs, stations, frame = geometry(4, 4, 5)
    z = onp.random.default_rng(13).standard_normal((2, len(legs)))
    errors = D_AMP * onp.exp(0.3 * z[0]), D_PHI * onp.exp(0.3 * z[1])
    smoothed = []
    for shift in (0.0, 1e-4):
        geom = (u, v, wavel * (1 + shift * frame), legs, stations, frame)
        data = record(geom, onp.full(len(legs), 0.3), 0 * z[0], *errors)
        block = data.with_bispectrum(vis="drop").extras[-1]
        smoothed.append((block.sigma_along, block.sigma_across))
    onp.testing.assert_allclose(smoothed[1], smoothed[0], rtol=1e-6)


def test_bands_and_resolutions_are_not_pooled():
    h = onp.array([1.6, 1.7, 1.8]) * 1e-6
    k = onp.array([2.1, 2.2, 2.3]) * 1e-6
    low = onp.array([1.62, 1.86]) * 1e-6  # within the range of h
    grids = [h, h * 1.0001, k, k * 0.9999, low]
    exposure = onp.repeat(onp.arange(5), [3, 3, 3, 3, 2])
    labels = _channels(onp.concatenate(grids), exposure)
    for a, b in ((0, 1), (2, 3)):
        onp.testing.assert_array_equal(
            labels[exposure == a], labels[exposure == b]
        )
    groups = [set(labels[exposure == e]) for e in (0, 2, 4)]
    assert [len(g) for g in groups] == [3, 3, 2]
    assert len(set.union(*groups)) == 8
    # single-channel exposures: a wavelength drift, then another filter
    single = _channels(onp.array([2.12, 2.1202, 2.17]) * 1e-6, onp.arange(3))
    assert single[0] == single[1] != single[2]


def test_injection_recovery_draws_under_jit():
    grid = {
        "dra": np.linspace(-8, 8, 5),
        "ddec": np.linspace(-8, 8, 5),
        "flux": np.array([0.1, 0.3]),
    }
    null = PointSource(1.0)
    result = injection_recovery(
        BinaryModelCartesian,
        null,
        bispectrum(),
        grid,
        jax.random.key(0),
        n_null=3,
        injections={"dra": [DRA], "ddec": [DDEC], "flux": [FLUX]},
        progress=False,
    )
    for part in (result.null, result.injected):
        assert onp.all(onp.isfinite(onp.asarray(part["delta_chi2"])))


def test_error_rescale_does_not_recompile():
    traces = []

    @eqx.filter_jit
    def loglike(data):
        traces.append(None)
        return model_loglike(MODEL, data)

    data = bispectrum()
    values = [loglike(data.with_error_scale(f)) for f in (1.3, 1.7)]
    assert len(traces) == 1 and values[0] != values[1]


def test_companion_flux_is_unbiased_with_honest_errors():
    """Averaged noisy bispectra of many channels, lowest S/N about 2, with
    errors estimated from the same 50 frames: fit with a point-source
    reference, refit once. 100 draws, so the pull's mean has a standard error of 0.1 and the 68 %
    coverage one of 0.047; the limits are three of those."""
    geom = geometry(4, 4, 20)
    flux = onp.linspace(0.15, 0.45, 241)
    loglikes = jax.jit(
        lambda data: jax.lax.map(
            lambda f: model_loglike(BinaryModelCartesian(DRA, DDEC, f), data),
            np.asarray(flux),
            batch_size=16,
        )
    )

    def posterior(data):
        log_p = onp.asarray(loglikes(data))
        p = onp.exp(log_p - log_p.max())
        p /= p.sum()
        mean = p @ flux
        return mean, onp.sqrt(p @ (flux - mean) ** 2)

    rng = onp.random.default_rng(20311)
    pulls = []
    for _ in range(100):
        data = record(geom, *averaged(geom, FLUX, 50, 0.7, rng))
        data = data.with_bispectrum(vis="drop")
        first, _ = posterior(data)
        refit = data.with_bispectrum(BinaryModelCartesian(DRA, DDEC, first))
        mean, sd = posterior(refit)
        pulls.append((mean - FLUX) / sd)
    pulls = onp.array(pulls)
    bias, coverage = pulls.mean(), onp.mean(onp.abs(pulls) < 1)
    print(
        f"bias {bias:+.2f}, width {pulls.std():.2f}, coverage {coverage:.2f}"
    )
    assert abs(bias) < 0.3
    assert 0.54 < coverage < 0.82


def test_refitting_settles():
    geom = geometry(4, 4, 8)
    rng = onp.random.default_rng(11)
    data = record(geom, *averaged(geom, FLUX, 100, 0.5, rng))
    data = data.with_bispectrum(vis="drop")
    flux = onp.linspace(0.2, 0.4, 401)
    estimates = []
    for _ in range(3):
        log_p = [
            model_loglike(BinaryModelCartesian(DRA, DDEC, f), data)
            for f in flux
        ]
        p = onp.exp(onp.array(log_p) - max(log_p))
        estimates.append(float(p @ flux / p.sum()))
        sd = onp.sqrt(p @ (flux - estimates[-1]) ** 2 / p.sum())
        data = data.with_bispectrum(
            BinaryModelCartesian(DRA, DDEC, estimates[-1])
        )
    assert abs(estimates[2] - estimates[1]) < 0.1 * sd

    scaled = data.with_bispectrum(scale_sd=None).with_error_scale(2.0)
    refit = scaled.with_bispectrum()
    assert refit.extras[-1].scale_sd is None
    onp.testing.assert_allclose(
        refit.extras[-1].errors, scaled.extras[-1].errors, rtol=1e-6
    )


def test_refusals(tmp_path):
    n = len(geometry(4, 2, 2)[3])
    drop = dict(vis="drop")
    for given in (closure_data(), closure_data(vis_is="corrflux")):
        with pytest.raises(ValueError, match="vis='drop'"):
            given.with_bispectrum()
    with pytest.raises(ValueError, match="None or 'drop'"):
        closure_data().with_bispectrum(vis="independent")
    zero = {"value": onp.zeros(n), "error": onp.full(n, D_AMP)}
    with pytest.raises(ValueError, match="T3AMP is zero.*closure phases"):
        closure_data(t3amp=zero).with_bispectrum(**drop)
    for bad in (0.0, onp.nan):
        error = onp.full(n, D_AMP)
        error[0] = bad
        with pytest.raises(ValueError, match="closure phases"):
            closure_data(
                t3amp={"value": onp.ones(n), "error": error}
            ).with_bispectrum(**drop)
    with pytest.raises(ValueError, match="needs T3AMP"):
        closure_data(t3amp=None).with_bispectrum(**drop)
    for kw in (dict(q=0.0), dict(scale_sd=0.0), dict(scale_sd=onp.inf)):
        with pytest.raises(ValueError, match="must be positive"):
            closure_data().with_bispectrum(**drop, **kw)

    where = lambda d: (d.i_cps1, d.i_cps2, d.i_cps3)  # noqa: E731
    given = closure_data()
    repeated = tuple(leg.at[1].set(leg[0]) for leg in where(given))
    with pytest.raises(ValueError, match="reference.*not finite"):
        closure_data().with_bispectrum(
            BinaryModelCartesian(onp.nan, DDEC, FLUX), **drop
        )
    with pytest.raises(ValueError, match="T3PHI repeats a triangle"):
        eqx.tree_at(where, given, repeated).with_bispectrum(**drop)

    data = bispectrum()
    assert data.has_phases and data.vis.size == 0 and data.phi.size == 0
    assert [b.kind for b in data.extras] == ["bispectrum"]
    with pytest.raises(ValueError, match="do not support bispectrum"):
        BinaryPipeline(data, output=tmp_path)
    with pytest.raises(ValueError, match="bispectrum"):
        data.with_error_floor(absolute={"bispectrum": 0.1})
    with pytest.raises(ValueError, match="bispectrum"):
        data.with_closure_offsets(0.1)
    with pytest.raises(ValueError, match="bispectrum"):
        data.with_gains(0.1)


def test_limits_follow_the_fitted_scale():
    """Amplitudes and their errors all times 0.7 are a fitted scale of 0.7:
    the contrast limit must not change, which holds only if the injected
    companion is scaled too."""
    template = System(star=PointSource(1.0), comp=PointSource(0.01))
    grid = {
        "comp.dra": np.linspace(-8, 8, 3),
        "comp.ddec": np.linspace(-8, 8, 3),
        "comp.flux": np.array([0.01]),
    }
    geom = geometry(4, 3, 4)
    n = len(geom[3])
    z = onp.random.default_rng(5).standard_normal((2, n))
    limits = []
    for gain in (1.0, 0.7):
        data = record(
            geom,
            gain * (1 + D_AMP * z[1]),
            D_PHI * z[0],
            onp.full(n, gain * D_AMP),
            onp.full(n, D_PHI),
        ).with_bispectrum(vis="drop")
        limits.append(onp.asarray(injection_limits(template, data, grid, 3.0)))
    assert onp.all(limits[0] > 0)
    onp.testing.assert_allclose(limits[1], limits[0], rtol=0.05)
    assert onp.isfinite(marginal_loglike(MODEL, data))


def test_simulated_data_have_unit_reduced_chi2():
    data = closure_data(6, 3, 8).with_bispectrum(MODEL, vis="drop")
    n = data.extras[-1].values.size
    chi2 = [
        float(
            np.sum(
                whitened_residuals(
                    MODEL, data.with_model(MODEL, key=jax.random.key(k))
                )
                ** 2
            )
        )
        for k in range(20)
    ]
    # the marginal χ² has n degrees of freedom: 3 standard errors of the mean
    assert onp.mean(chi2) == pytest.approx(n, abs=3 * onp.sqrt(2 * n / 20))
    # a wide prior still draws no negative scale
    wide = closure_data(4, 50, 1).with_bispectrum(vis="drop", scale_sd=10.0)
    block = wide.with_model(MODEL, key=jax.random.key(3)).extras[-1]
    amplitude, phase = block.closure_data()[:2]
    clean = wide.with_model(MODEL).extras[-1].closure_data()[1]
    bright = onp.asarray(amplitude) > 0.5
    turn = onp.angle(onp.exp(1j * onp.asarray(phase - clean)))
    assert bright.sum() > 100 and onp.all(onp.abs(turn[bright]) < 1.0)

    noiseless = data.with_model(MODEL)
    assert np.sum(whitened_residuals(MODEL, noiseless) ** 2) < 1e-6 * n


def test_splits_keep_triangles_whole_and_rebuild_the_covariance():
    data = bispectrum(n_frame=3)
    frame = onp.asarray(data.frame)
    parts = [data._subset(frame == f) for f in range(3)]
    assert sum(p.extras[-1].values.size for p in parts) == (
        data.extras[-1].values.size
    )
    total = sum(model_loglike(MODEL, p) for p in parts)
    assert total == pytest.approx(float(model_loglike(MODEL, data)), rel=1e-5)
    split = onp.ones(frame.size, bool)
    split[0] = False
    with pytest.raises(ValueError, match="split"):
        data._subset(split)


def test_jit_and_float32():
    before = jax.config.jax_enable_x64
    try:
        jax.config.update("jax_enable_x64", True)
        expected = float(model_loglike(MODEL, bispectrum()))
        jax.config.update("jax_enable_x64", False)
        data = bispectrum()
        value, gradient = jax.jit(
            jax.value_and_grad(
                lambda f: model_loglike(
                    BinaryModelCartesian(DRA, DDEC, f), data
                )
            )
        )(FLUX)
    finally:
        jax.config.update("jax_enable_x64", before)
    assert value.dtype == np.float32 and onp.isfinite(gradient)
    assert value == pytest.approx(expected, rel=1e-4)


def test_plot_data_shows_the_bispectrum_phase():
    plt = pytest.importorskip("matplotlib.pyplot")
    from virgil.plotting import plot_oidata_overview

    data = bispectrum()
    _, (_, _, ax_phi) = plot_oidata_overview(data)
    plotted = ax_phi.containers[0].lines[0].get_ydata()
    onp.testing.assert_allclose(
        plotted, onp.rad2deg(closure_data().phi), atol=1e-4
    )
    plt.close("all")
