"""Helpers shared by the pipelines: χ² and −2 log L (with error scales
profiled over a grid), residual moments, geometry of the data and figure
saving. The NUTS driver and chain summaries are in ``virgil._sampling``."""

from __future__ import annotations

import numbers

import equinox as eqx
import jax
import jax.numpy as np
import numpy as onp
from scipy import stats

from .._grid import batch_size_or_default
from .._precision import cast_tree, in_float64, run_in
from .._sampling import _draws, _run_chains
from ..likelihood import model_loglike
from . import _checks, _io


# Summary keys, in report order: the data section of an OIFITS pipeline and
# the sampler tail of a posterior section.
_BASE_DATA_KEYS = (
    "n_vis",
    "n_phi",
    "n_independent",
    "closure_phases",
    "wavel_min_m",
    "wavel_max_m",
    "baseline_min_m",
    "baseline_max_m",
    "resolution_mas",
    "fov_mas",
)
_SAMPLER_KEYS = (
    "num_chains",
    "num_samples",
    "num_warmup",
    "r_hat_max",
    "ess_bulk_min",
    "divergence_fraction",
)
_SAMPLER_DEFAULTS = {
    "num_warmup": 1000,
    "num_samples": 1000,
    "num_chains": 4,
    "chain_method": "vectorized",
}

# Files the stages write, as ``Stage`` outputs.
_OVERVIEW_OUTPUTS = ("plots/overview_data.png", "plots/overview_uv.png")
_POSTERIOR_OUTPUTS = (
    "samples.h5",
    "plots/posterior_corner.png",
    "plots/posterior_trace.png",
)


def _model_files(name):
    """The files ``_save_fit`` writes for the model ``models/<name>``."""
    return tuple(
        f"models/{name}/{f}"
        for f in ("manifest.json", "values.npz", "info.json")
    )


def _save(fig, path):
    with _io.atomic_path(path) as tmp:
        fig.savefig(tmp, dpi=110, bbox_inches="tight")
    import matplotlib.pyplot as plt

    plt.close(fig)


def _geometry(data):
    """Baseline and resolution figures of ``data`` (metres, mas).

    Only the unflagged samples count (``OIData.unflagged``): a flagged
    sample keeps its baseline in the data but measures nothing.
    """
    from .._geometry import unflagged_samples, fringe_scales

    baseline, wavel, _ = unflagged_samples(data)
    finest, coarsest = fringe_scales(data)
    return {
        "baseline_min_m": float(baseline.min()),
        "baseline_max_m": float(baseline.max()),
        "wavel_min_m": float(wavel.min()),
        "wavel_max_m": float(wavel.max()),
        # Half of the finest λ/B: inside it, separation and flux are
        # degenerate.
        "resolution_mas": float(0.5 * finest),
        # The coarsest λ/B: the field over which the coverage is
        # unambiguous.
        "fov_mas": float(coarsest),
        "lambda_over_b_mas": float(finest),
    }


def _load_report(p, **extra):
    """The ``load`` stage: the data's summary report, and its OIFITS copy.

    ``extra`` entries are added to the report after the geometry. A stale
    ``processed.oifits`` of an earlier run is removed when the data cannot
    be written (``oidata_tables`` returns no tables).
    """
    from ..oifits import oidata_tables, write_oifits

    data = p.processed
    tables, reason = oidata_tables(data)
    report = {
        "n_vis": int(onp.asarray(data.vis).size),
        "n_phi": int(onp.asarray(data.phi).size),
        "n_independent": int(data.n_independent),
        "closure_phases": bool(data.cp_flag),
        **_geometry(data),
        **extra,
        "data_sha256": _io.data_fingerprint(data),
        "processed_oifits_skipped": reason,
    }
    path = p.output / "data" / "processed.oifits"
    if tables is None:
        path.unlink(missing_ok=True)  # not an earlier run's data
    else:
        with _io.atomic_path(path) as tmp:
            write_oifits(tables, tmp)
    return report


def _chi2(model, data, **noise):
    from ..likelihood import whitened_residuals

    r = onp.asarray(whitened_residuals(model, data, **noise), dtype=float)
    return float(onp.sum(r**2)), r


def _overview_plots(p, data):
    """Save the overview of ``data`` and its (u, v) coverage."""
    from ..plotting import plot_oidata_overview, plot_uv_coverage

    fig, _ = plot_oidata_overview(data)
    _save(fig, p.output / "plots" / "overview_data.png")
    fig, _ = plot_uv_coverage(data)
    _save(fig, p.output / "plots" / "overview_uv.png")


def _overview(p):
    _overview_plots(p, p.processed)
    return {}


def _quicklook(p):
    from . import _quicklook as ql

    ql.write_quicklook(p.output, execute=p.settings["quicklook_execute"])
    return {"executed": bool(p.settings["quicklook_execute"])}


def _scales_of(values):
    """The fitted error scales among a fit's ``values``, by name."""
    return {
        k.split(".", 1)[1]: float(v)
        for k, v in values.items()
        if k.startswith("noise.")
    }


@in_float64
def _chi2_64(model, data, **noise):
    return _chi2(model, data, **noise)


@in_float64
def _m2loglike_64(model, data, **noise):
    """−2 log L of ``model``, including the error terms' normalization.

    This is the score for comparing models and lobes when error scales are
    fitted: at each candidate's own scales χ²/N is 1 by construction, but
    −2 log L keeps the −N log s term that penalizes inflated errors. On
    the quoted errors it differs from χ² by a constant.
    """
    return -2.0 * float(model_loglike(model, data, **noise))


def _scale_blocks(data, noise):
    """Where each fitted error scale applies: ``((key, start, n, low, high),
    ...)``, with the scale's name, the first row and number of independent
    rows of its block of ``whitened_residuals``, and its prior range.

    Concrete (hashable, so a jitted function can take it as static).
    """
    from ..epochs import _blocks

    ranges = {
        k: (float(d.low), float(d.high)) for k, d in (noise or {}).items()
    }
    return tuple(
        (f"{name}_scale", start, nu, *ranges[f"{name}_scale"])
        for name, start, _, nu, _ in _blocks(data)
        if f"{name}_scale" in ranges
    )


_GOLDEN_STEPS = (
    48  # golden-section steps in ln s: a bracket of 1e-10 of ln(100)
)


def _golden_max(f, lo, hi, steps=_GOLDEN_STEPS):
    """The maximum of a unimodal ``f`` on ``[lo, hi]`` by golden section
    (traceable; ``steps`` fixed)."""
    g = 0.5 * (np.sqrt(5.0) - 1.0)

    def step(_, bracket):
        a, b = bracket
        c, d = b - g * (b - a), a + g * (b - a)
        left = f(c) >= f(d)
        return np.where(left, a, c), np.where(left, d, b)

    a, b = jax.lax.fori_loop(0, steps, step, (lo, hi))
    return 0.5 * (a + b)


def _profiled_m2loglike(build, start, data, diam, blocks):
    """``(−2 log L, scales)`` of ``build({**start, "diam": diam})`` at its
    profiled error scales. Traceable.

    The profiled scales are the ones that maximize the likelihood of the
    model. Each scale multiplies the errors of one block of ``_scale_blocks``
    and enters only that block's terms of ``model_loglike``, so each is
    maximized on its own, in ln s over its prior range. The block's log
    likelihood is unimodal in ln s: ``-χ²/(2s²) - N ln s`` for Gaussian
    blocks, and concave in the concentration κ = 1/(sσ)² for von Mises
    phases, whose maximum is not at ``sqrt(χ²/N)``.
    """
    from ..likelihood import whitened_residuals

    model = build({**start, "diam": diam})
    r = whitened_residuals(model, data)
    scales = {
        key: np.clip(np.sqrt(np.sum(r[i : i + n] ** 2) / n), low, high)
        for key, i, n, low, high in blocks
    }
    for key, _, _, low, high in blocks:

        def loglike(log_s, key=key):
            return model_loglike(model, data, **{**scales, key: np.exp(log_s)})

        bounds = np.log(np.asarray([low, high], r.dtype))
        scales[key] = np.exp(_golden_max(loglike, bounds[0], bounds[1]))
    return -2.0 * model_loglike(model, data, **scales), scales


@eqx.filter_jit
def _m2loglike_grid_jit(build, start, data, diams, blocks, batch_size):
    def one(diam):
        return _profiled_m2loglike(build, start, data, diam, blocks)

    return jax.lax.map(one, diams, batch_size=batch_size)


@eqx.filter_jit
def _refine_diameter_jit(build, start, data, low, high, blocks):
    def loglike(log_diam):
        m2, _ = _profiled_m2loglike(
            build, start, data, np.exp(log_diam), blocks
        )
        return -0.5 * m2

    diam = np.exp(_golden_max(loglike, np.log(low), np.log(high)))
    return diam, *_profiled_m2loglike(build, start, data, diam, blocks)


def _m2loglike_grid(  # deliberate: float64 wrapper of the jit entry, test seam
    build, start, data, diams, noise=None, batch_size=None
):
    """−2 log L of ``build({**start, "diam": d})`` over the diameters ``d``.

    One batched, jitted evaluation in float64. With ``noise`` (the
    pipeline's error-scale priors) the scales are profiled at every
    diameter (``_profiled_m2loglike``) and the likelihood is evaluated at
    them. ``build`` should be a module-level function, so that the compiled
    function is reused between calls; ``start`` holds the other parameters.

    Returns
    -------
    tuple
        ``(m2loglike, scales)``: an array over the diameters and a dict of
        arrays by scale name (empty without ``noise``).
    """
    with run_in("float64"):
        data = cast_tree(data, "float64")
        m2, scales = _m2loglike_grid_jit(
            build,
            {k: np.asarray(v) for k, v in start.items()},
            data,
            np.asarray(diams),
            _scale_blocks(data, noise),
            batch_size_or_default(batch_size, data),
        )
        return onp.asarray(m2), {k: onp.asarray(v) for k, v in scales.items()}


def _refine_diameter(
    build, start, data, low, high, noise
):  # deliberate: float64 wrapper of the jit entry
    """The diameter in ``[low, high]`` of least profiled −2 log L.

    Golden-section search in ln θ (the profiled likelihood is unimodal on
    a bracket this narrow), with the error scales of ``noise`` re-profiled
    at every trial diameter. ``build`` and ``start`` are as for
    ``_m2loglike_grid``.

    Returns
    -------
    tuple
        ``(diam, m2loglike, scales)``: floats and a dict of floats.
    """
    with run_in("float64"):
        data = cast_tree(data, "float64")
        diam, m2, scales = _refine_diameter_jit(
            build,
            {k: np.asarray(v) for k, v in start.items()},
            data,
            np.asarray(low),
            np.asarray(high),
            _scale_blocks(data, noise),
        )
        return (
            float(diam),
            float(m2),
            {k: float(v) for k, v in scales.items()},
        )


# Settings recorded as attributes of samples.h5.
_SAMPLER_SETTINGS = (
    "num_warmup",
    "num_samples",
    "num_chains",
    "chain_method",
    "seed",
)


def _nuts(p, model, data, priors, start, *, dense_mass, **model_kw):
    """NUTS of pipeline ``p`` on ``model`` and ``data`` from ``start``:
    ``(samples, stats)``. The caller casts ``data`` (star: ``in_float64``)."""
    from ..likelihood import numpyro_model

    posterior = numpyro_model(
        model, priors, data, noise=p._noise(), **model_kw
    )
    mcmc = _run_chains(
        posterior, p.settings, start, dense_mass=dense_mass, priors=priors
    )
    return _draws(mcmc)


# deliberate: constant-residual fallback (scipy gives NaN), pinned by test_moments_of_constant_residuals_are_finite
def _moments(r):
    r = onp.asarray(r, dtype=float)
    if r.std() <= 1e-12 * max(abs(r.mean()), 1.0):
        return 0.0, -3.0  # scipy gives NaN for (near-)constant residuals
    return float(stats.skew(r)), float(stats.kurtosis(r))


# === POSTERIOR SCAFFOLDING ===
# The posterior stages differ in what they sample but not in how they report
# it: draws by site, chain health, a sampler block, one samples.h5 and a
# corner and trace figure.


def _load_start(folder, priors):
    """The saved model's values for the sampled ``priors``: a start per site."""
    return {
        k: onp.asarray(v)
        for k, v in _io.load_model_values(folder).items()
        if k in priors
    }


def _write_samples(p, groups, **attrs):
    """Write ``samples.h5``: ``groups`` with the schema, ``attrs`` and the
    sampler settings as root attributes."""
    sampler = {k: p.settings[k] for k in _SAMPLER_SETTINGS}
    _io.write_h5(
        p.output / "samples.h5",
        groups,
        attrs={"/": {"schema": _io.SCHEMA, **attrs, "sampler": sampler}},
    )


def _corner_trace(output, samples, columns):
    """Save ``plots/posterior_corner.png`` and ``posterior_trace.png`` for
    the ``columns`` of ``samples`` (each ``(chain, draw)``)."""
    import pandas as pd

    from ..plotting import plot_chainconsumer_diagnostics

    flat = {k: onp.asarray(samples[k], dtype=float).ravel() for k in columns}
    try:
        _, corner, walks = plot_chainconsumer_diagnostics(
            {"posterior": pd.DataFrame(flat)}, columns=list(columns)
        )
    except ValueError as err:
        # Chains that never moved have zero-width draws, which chainconsumer
        # cannot lay out; the R-hat and ESS checks report the failure.
        import warnings

        import matplotlib.pyplot as plt

        warnings.warn(
            f"posterior figures not drawn ({err}); the draws may not vary",
            RuntimeWarning,
            stacklevel=2,
        )
        corner, walks = (plt.figure(figsize=(4, 1)) for _ in range(2))
        for fig in (corner, walks):
            fig.text(0.5, 0.5, "draws do not vary", ha="center", va="center")
    _save(corner, output / "plots" / "posterior_corner.png")
    _save(walks, output / "plots" / "posterior_trace.png")


def _sampler_checks(post, *, bounds=None, walls=None):
    """The four sampler checks, in order: prior bounds, R-hat, ESS and
    divergences. ``bounds`` replaces ``post["prior_bound_fraction"]`` and
    ``walls`` is the wall probe of the worst model."""
    return [
        _checks.prior_bound(
            post["prior_bound_fraction"] if bounds is None else bounds
        ),
        _checks.r_hat(post["r_hat_max"], ess=post["ess_bulk_min"]),
        _checks.ess(post["ess_bulk_min"]),
        _checks.divergences(post["divergence_fraction"], walls=walls),
    ]


def _save_fit(folder, fit, params):
    """Save a ``FitResult`` to ``folder``: the model, its values for
    ``params`` and ``info.json``."""
    _io.save_model(folder, fit.model, fit.values, params)
    _io.write_json(folder / "info.json", fit.info)


def _save_map_correlation(p, model, values, params, data=None):
    """Save ``plots/fit_correlation.png``: ``model`` at the MAP ``values``
    of ``params`` against ``data`` (by default ``p.processed``)."""
    from ..likelihood import posterior_predictive_summary
    from ..plotting import plot_data_model_correlation

    data = p.processed if data is None else data
    one = {k: onp.asarray([float(onp.asarray(values[k]))]) for k in params}
    pred = posterior_predictive_summary(one, model, data, params)
    fig, _ = plot_data_model_correlation(data, {"MAP fit": pred})
    _save(fig, p.output / "plots" / "fit_correlation.png")


def _pick(report, keys, *, strict=True):
    """The ``keys`` of ``report``; with ``strict=False`` those it has."""
    return {k: report[k] for k in keys if strict or k in report}


def _prior_repr(prior):
    """``prior`` as ``"LogUniform(low=1e-05, high=0.5)"``: its class and
    parameters, without the memory address of numpyro's ``repr``."""
    args = ", ".join(
        f"{k}={onp.asarray(getattr(prior, k)).tolist()}"
        for k in getattr(prior, "arg_constraints", ())
        if hasattr(prior, k)
    )
    return f"{type(prior).__name__}({args})"


# === SETTINGS VALIDATION ===
# Shared checks of the settings dict ``s``; the messages are the contract of
# the tests, so a pipeline keeps its own for anything it checks itself.


def _positive(s, name):
    if not (isinstance(s[name], numbers.Real) and s[name] > 0):
        raise ValueError(f"{name} must be positive; got {s[name]!r}.")


def _integer(s, name, minimum):
    if not (isinstance(s[name], int) and s[name] >= minimum):
        raise ValueError(f"{name} must be an integer >= {minimum}.")


def _pair(s, name, low=0):
    """``name`` is ``[min, max]`` with ``low < min < max``."""
    pair = s[name]
    if len(pair) != 2 or not low < pair[0] < pair[1]:
        raise ValueError(f"{name} must satisfy {low} < min < max.")


def _validate_sampler(s):
    """The NUTS settings every pipeline has."""
    _integer(s, "num_samples", 1)
    _integer(s, "num_chains", 1)
    _integer(s, "num_warmup", 0)
    if s["chain_method"] not in ("vectorized", "sequential", "parallel"):
        raise ValueError(
            'chain_method must be "vectorized", "sequential" or "parallel".'
        )


def _validate_data_settings(s):
    """The data selection settings of the pipelines that read OIFITS data."""
    if s["wavel_range"] is not None and len(s["wavel_range"]) != 2:
        raise ValueError("wavel_range must be [min, max] in metres.")
    if s["error_floor"] is not None and not isinstance(s["error_floor"], dict):
        raise ValueError("error_floor must be a dict of absolute floors.")


def _validate_common(s):
    """The sampler and data settings of the pipelines that read OIFITS data."""
    _validate_sampler(s)
    _validate_data_settings(s)
    if s["batch_size"] is not None:
        _positive(s, "batch_size")
