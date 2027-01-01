"""Constants and helpers several test modules used to copy."""

import json
import os
from pathlib import Path

import jax
import numpy as onp

from numpyro.diagnostics import effective_sample_size

from virgil.oidata import OIData, cp_indices


def nufft_problem(shape, n=200, seed=0, max_freq=2e6):
    """A random unit-flux image of ``shape`` and ``n`` random uv points."""
    rng = onp.random.default_rng(seed)
    image = rng.uniform(0.0, 1.0, shape)
    image /= image.sum()
    uu, vv = rng.uniform(-max_freq, max_freq, (2, n))
    return image, uu, vv


PAIRS = onp.array([[1, 2], [1, 3], [1, 4], [2, 3], [2, 4], [3, 4]])
TRIANGLES = onp.array([[1, 2, 3], [1, 2, 4], [1, 3, 4], [2, 3, 4]])

STATIONS = onp.array([[0.0, 0.0], [60.0, 5.0], [25.0, 70.0], [-40.0, 45.0]])

CALIBRATED_VISIBILITY = (
    Path(__file__).resolve().parents[1] / "data" / "calibrated_visibility.npy"
)

_H, _C, _K = 6.62607015e-34, 299792458.0, 1.380649e-23


def planck(wavel, temperature):
    """Unnormalized Planck B_λ, written from scratch."""
    return wavel**-5.0 / onp.expm1(_H * _C / (wavel * _K * temperature))


def float_leaves(grads):
    """The floating-point leaves of a gradient tree."""
    return [
        leaf
        for leaf in jax.tree_util.tree_leaves(grads)
        if hasattr(leaf, "dtype") and onp.issubdtype(leaf.dtype, onp.floating)
    ]


def vlti_night(
    mjd, frames=1, rotation=0.0, d_vis=0.01, d_phi=0.5, stations=False
):
    """VLTI-like data: ``frames`` four-telescope snapshots 1 h apart.

    ``stations=True`` records the station pair of every sample, which writing
    the data as OIFITS needs."""
    delta = STATIONS[PAIRS[:, 1] - 1] - STATIONS[PAIRS[:, 0] - 1]
    i1, i2, i3 = cp_indices(PAIRS, TRIANGLES)
    n = len(PAIRS)
    angles = onp.deg2rad(rotation + 15.0 * onp.arange(frames))
    u = onp.concatenate(
        [delta[:, 0] * onp.cos(a) - delta[:, 1] * onp.sin(a) for a in angles]
    )
    v = onp.concatenate(
        [delta[:, 0] * onp.sin(a) + delta[:, 1] * onp.cos(a) for a in angles]
    )
    shift = lambda i: onp.concatenate([i + k * n for k in range(frames)])  # noqa: E731
    extra = {"stations": onp.tile(PAIRS, (frames, 1))} if stations else {}
    return OIData(
        {
            **extra,
            "u": u,
            "v": v,
            "wavel": 2.2e-6,
            "vis": onp.ones(u.size),
            "d_vis": onp.full(u.size, d_vis),
            "phi": onp.zeros(len(i1) * frames),
            "d_phi": onp.full(len(i1) * frames, d_phi),
            "i_cps1": shift(i1),
            "i_cps2": shift(i2),
            "i_cps3": shift(i3),
            "mjd": onp.repeat(mjd + onp.arange(frames) / 24.0, n),
        }
    )


def checks_by_name(res):
    return {c.name: c for c in res.checks}


def stage_outputs(pipeline, stage):
    return {s.name: s.outputs for s in pipeline._stages()}[stage]


def started_times(pipeline):
    run = json.loads((pipeline.output / "run.json").read_text())
    return {name: s.get("started") for name, s in run["stages"].items()}


def executed_quicklook(folder, images):
    """Execute the quicklook notebook of the run in ``folder``; check it.

    The run fixtures are built with ``quicklook_execute=False`` (a kernel
    start is the slowest part of a run and only this check needs it); the
    folder is left untouched. The
    cell structure is common to every pipeline: prose before each code
    cell, one output per code cell, none an error, ``images`` figures.
    Returns ``(cells, code)``: the cells and the indices of the code cells.
    """
    from virgil.pipeline import _quicklook

    # In memory: the run folder (module-scoped, hashed into run.json) must
    # stay as the run left it, or a later `validate` would report a change.
    nb = _quicklook.execute_notebook(_quicklook.build_notebook(folder), folder)
    cells = nb["cells"]
    assert (
        cells[0]["cell_type"] == "markdown"
        and cells[-1]["cell_type"] == "markdown"
    )
    code = [i for i, c in enumerate(cells) if c["cell_type"] == "code"]
    for i in code:
        assert cells[i - 1]["cell_type"] == "markdown"  # prose before code
        assert len(cells[i]["outputs"]) == 1, cells[i]["source"]  # one output
        assert cells[i]["outputs"][0]["output_type"] != "error"
    n_images = sum(
        "image/png" in o.get("data", {})
        for i in code
        for o in cells[i]["outputs"]
    )
    assert n_images == images
    return cells, code


def thinned(draws):
    """``draws`` thinned to about their effective sample size.

    NUTS draws are autocorrelated, and KS assumes independent ones: keep
    every ``n / ESS``-th draw (numpyro's ESS of the single chain).
    """
    draws = onp.asarray(draws, float)
    ess = float(effective_sample_size(draws[None]))
    step = max(1, int(onp.ceil(len(draws) / max(ess, 1.0))))
    return draws[::step]


def limit_significances(template, data, grid, limits, kind):
    """Significance of the companion at each limit, from the public likelihood.

    ``kind="absil"``: the model at the limit flux against the no-companion
    model, both on ``data`` (the definition of ``absil_limits``).
    ``kind="injection"``: the companion's signal added block by block to
    ``data`` (V2/vis, phases and every extra), the no-companion model against
    the companion model on that injected data (``injection_limits``).
    Both return ``nsigma`` of the chi-squared ratio, one value per
    ``(coordinate point)`` of the leading axes of ``limits``.
    """
    import equinox as eqx
    import jax
    import jax.numpy as np

    from virgil.observables import FluxSpectrum
    from virgil.likelihood import (
        build_model,
        flux_scale_posterior,
        whitened_residuals,
    )
    from scipy import stats

    keys = list(grid)
    flux_axis = next(i for i, k in enumerate(keys) if "flux" in k)
    coords = [k for i, k in enumerate(keys) if i != flux_axis]
    ndof = data.n_independent
    out = onp.zeros(limits.shape)
    for index in onp.ndindex(*limits.shape):
        values = [None] * len(keys)
        for axis, key in zip(index, coords):
            values[keys.index(key)] = float(grid[key][axis])
        flux = float(limits[index])
        null_values = list(values)
        null_values[flux_axis] = 0.0
        values[flux_axis] = flux
        null = build_model(template, keys, null_values)
        companion = build_model(template, keys, values)
        target = data
        if kind == "injection":
            # The data are k t for the grey scale k fitted under the null
            # (public posterior); a model predicts mu t. Injected block =
            # data + (companion - null) * k / mu (noise-free data of each
            # model differ by the signal only), and both models are then
            # scored under the user's stated prior (mu, sd), never a prior
            # restated at k.
            # Assumes one scale group (extras[0]) and no gain coupling.
            spectra = flux_scale_posterior(null, data, kinds="flux")
            k = float(spectra["flux"]["mean"][0, 0]) if spectra else 1.0
            mu = float(data.extras[0].scale[0]) if spectra else 1.0

            def inject(d, c, n, f=1.0):
                if hasattr(d, "dtype") and onp.issubdtype(
                    d.dtype, onp.inexact
                ):
                    return d + f * (c - n)
                return d

            dc = data.with_model(companion, noise_scale=0.0)
            dn = data.with_model(null, noise_scale=0.0)
            target = jax.tree_util.tree_map(inject, data, dc, dn)
            extras = tuple(
                jax.tree_util.tree_map(
                    lambda x,
                    y,
                    z,
                    f=(k / mu if isinstance(d, FluxSpectrum) else 1.0): inject(
                        x, y, z, f
                    ),
                    d,
                    c,
                    n,
                )
                for d, c, n in zip(data.extras, dc.extras, dn.extras)
            )
            target = eqx.tree_at(lambda t: t.extras, target, extras)
        chi2 = [
            float(np.sum(whitened_residuals(m, target) ** 2)) / ndof
            for m in (null, companion)
        ]
        pair = chi2 if kind == "injection" else chi2[::-1]
        # Independent of virgil.limits.nsigma, which the limits solve against.
        tail = stats.chi2.sf(ndof * pair[0] / pair[1], ndof)
        out[index] = float(stats.norm.isf(0.5 * tail))
    return out


def brute_dirty_image(u, v, values, weights, npix, scale_mas):
    """Direct-sum dirty image ``Σ w Re[V e^{+2πi(uX+vY)}] / Σ w``.

    ``X``, ``Y`` are the pixel offsets in radians, East (+x) to the left of
    column 0; written from the definition, with no NUFFT.
    """
    from virgil._utils import mas2rad

    c = 0.5 * (npix - 1)
    x = (c - onp.arange(npix)) * scale_mas * mas2rad
    X, Y = onp.meshgrid(x, x, indexing="xy")
    u, v = onp.asarray(u)[:, None, None], onp.asarray(v)[:, None, None]
    w = onp.asarray(weights)[:, None, None]
    z = onp.asarray(values)[:, None, None]
    ph = 2 * onp.pi * (u * X + v * Y)
    return (w * (z.real * onp.cos(ph) - z.imag * onp.sin(ph))).sum(0) / w.sum()


def dense_closure(data, delta):
    """χ², ½ ln pdet C and rank of the closure phases' covariance, built densely in
    float64 from the triangle indices and errors alone (not from ``cp_noise``).

    C = diag(σ) (T Tᵀ / 3) diag(σ), Kammerer et al. (2020), with T the
    triangle-by-baseline matrix; ``delta`` is each closure phase's chord ``sin Δ``.
    χ² is Δᵀ C⁻ Δ with C⁻ = diag(1/σ) R⁺ diag(1/σ), R = T Tᵀ / 3: a
    generalized inverse of C, not pinv(C) unless σ is uniform.
    """
    legs = [onp.asarray(i) for i in (data.i_cps1, data.i_cps2, data.i_cps3)]
    t = onp.zeros((legs[0].size, onp.asarray(data.u).size))
    for row, (a, b, c) in enumerate(zip(*legs)):
        t[row, a] += 1.0
        t[row, b] += 1.0
        t[row, c] -= 1.0
    sigma = onp.asarray(data.d_phi, float)
    eig, vec = onp.linalg.eigh(t @ t.T / 3.0)
    keep = eig > 1e-9 * eig.max()
    eig, q = eig[keep], vec[:, keep]
    y = q.T @ (onp.asarray(delta, float) / sigma)
    half_logdet = 0.5 * (
        onp.sum(onp.log(eig)) + onp.linalg.slogdet(q.T * sigma**2 @ q)[1]
    )
    return onp.sum(y**2 / eig), half_logdet, int(keep.sum())


def dense_loglike(data, prediction):
    """The log likelihood of ``prediction`` for split visibilities and correlated
    closure phases, from :func:`dense_closure`."""
    n_vis = data.vis.size
    observed = onp.r_[
        onp.asarray(data.vis, float), onp.asarray(data.phi, float)
    ]
    delta = onp.asarray(prediction, float) - observed
    d_vis = onp.asarray(data.d_vis, float)
    chi2_cp, half_logdet, rank = dense_closure(data, onp.sin(delta[n_vis:]))
    penalty = 2.0 * onp.sin(0.5 * delta[n_vis:]) ** 2 / onp.asarray(data.d_phi)
    chi2 = (
        onp.sum((delta[:n_vis] / d_vis) ** 2) + chi2_cp + onp.sum(penalty**2)
    )
    return (
        -0.5 * chi2
        - onp.sum(onp.log(d_vis))
        - half_logdet
        - 0.5 * (n_vis + rank) * onp.log(2.0 * onp.pi)
    )


EPS32 = float(onp.finfo(onp.float32).eps)

# The precision this CI job asks for. Read from the environment, not from
# jax.config, so that a test leaking the global x64 flag cannot move it.
X64 = os.environ.get("JAX_ENABLE_X64", "").lower() in (
    ("y", "yes", "t", "true", "on", "1")
)
FLOAT = onp.float64 if X64 else onp.float32
COMPLEX = onp.complex128 if X64 else onp.complex64


def tol(float64, float32):
    """The tolerance for the precision the tests run in."""
    return float64 if X64 else float32


def triangle_correlation(data, block):
    """|T||T|ᵀ/3 between a t3amp block's triangles of one frame and channel,
    written out from the stations, without virgil's `ClosureNoise`."""
    legs = onp.stack([block.i1, block.i2, block.i3], axis=1)
    frame = onp.asarray(data.frame)[legs[:, 0]]
    wavel = onp.broadcast_to(onp.asarray(data.wavel), onp.shape(data.u))
    wavel = wavel[legs[:, 0]]
    pairs = onp.sort(onp.asarray(data.stations), axis=1)
    edges = [{tuple(pairs[k]) for k in row} for row in legs]
    return onp.array(
        [
            [
                len(a & b)
                / 3
                * (frame[i] == frame[j])
                * (wavel[i] == wavel[j])
                for j, b in enumerate(edges)
            ]
            for i, a in enumerate(edges)
        ]
    )
