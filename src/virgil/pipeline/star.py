"""`StarPipeline`: stellar angular diameter and limb darkening."""

from __future__ import annotations

import dataclasses
import itertools
import math
import warnings
from typing import Callable

import numpy as onp

from .._precision import in_float64, run_in
from .._sampling import (
    _chain_health,
    _noise_quantiles,
    _prior_bounds,
    _sampler_report,
    _site_diagnostics,
    _site_summary,
)
from .._utils import rad2mas
from . import _checks, _checks_star, _io
from ._common import (
    _BASE_DATA_KEYS,
    _OVERVIEW_OUTPUTS,
    _POSTERIOR_OUTPUTS,
    _SAMPLER_DEFAULTS,
    _SAMPLER_KEYS,
    _chi2,
    _chi2_64,
    _corner_trace,
    _geometry,
    _integer,
    _load_report,
    _load_start,
    _m2loglike_64,
    _m2loglike_grid,
    _model_files,
    _nuts as _common_nuts,
    _overview,
    _pair,
    _pick,
    _prior_repr,
    _quicklook,
    _refine_diameter,
    _sampler_checks,
    _save,
    _save_fit,
    _save_map_correlation,
    _scales_of,
    _validate_common,
    _write_samples,
)
from ._core import Stage, _Pipeline

# Points of the grid that refines a lobe's diameter, ±1 coarse step.
_REFINE_POINTS = 201
# Points and span (fractions of the lobe's diameter) of the grid whose best
# diameter starts a second fit, and on which a uniform disk's error scales
# are profiled.
_START_POINTS = 201
_START_SPAN = (0.75, 1.25)
# Quantiles of each other prior for the extra start: the mid-points of three
# equal thirds.
_START_QUANTILES = (1 / 6, 1 / 2, 5 / 6)
# Fractional separation within which a scan point must be the lowest to be
# a lobe's minimum.
_LOBE_SEPARATION = 0.05
# The default diameter prior spans these multiples of the finest and the
# coarsest λ/B: well inside the unresolved regime, beyond the first null of
# the shortest baseline.
_DIAM_LOW_FACTOR = 0.1
_DIAM_HIGH_FACTOR = 4.0
# Δ(−2 log L) of a closure-phase flip at the data's precision.
_WALL_JUMP = 1000.0
# Posterior draws probed for hard walls, and the step in posterior sds.
_WALL_DRAWS = 40
_WALL_RADIUS = 2.0
# Points of the grid of θf (θ the diameter, f = B/λ) searched for a null,
# and its extent: the uniform disk's first null is at 1.22.
_NULL_POINTS = 4000
_NULL_REACH = 4.0


# === THE MODEL REGISTRY ===


@dataclasses.dataclass(frozen=True)
class StarModel:
    """A model ``StarPipeline`` can fit, registered under a short name.

    A new model is a new entry in ``models()``.

    Attributes
    ----------
    name, label : str
        Short name of ``StarPipeline(model=...)`` (also its folder under
        ``models/``) and a human-readable name.
    classes : tuple of type
        Virgil classes recognized as templates, so an instance can be passed.
    build : callable
        ``build(values) -> model`` for a dict of parameter values.
    params : tuple of str
        Fitted parameter paths; the first is the angular diameter.
    start : dict
        Starting values of the parameters other than the diameter.
    priors : callable
        ``priors(diam_lo, diam_hi) -> dict`` of group-invariant priors.
    scan : bool
        Fit by a scan of the diameter alone, not by gradients.
    shape : tuple of str
        Parameters other than the diameter whose posterior widths are
        compared with their prior widths.
    derived : callable or None
        ``derived(samples) -> dict`` of extra reported quantities.
    parent : str or None
        The simpler model this one contains, for the comparison.
    check_stem : str or None
        Stem of the model's check names (default ``name``).
    """

    name: str
    label: str
    classes: tuple
    build: Callable
    params: tuple
    start: dict
    priors: Callable
    scan: bool = False
    shape: tuple = ()
    derived: Callable | None = None
    parent: str | None = None
    check_stem: str | None = None

    @property
    def n_params(self):
        return len(self.params)

    @property
    def gain_check(self):
        return f"{self.check_stem or self.name}_gain"

    @property
    def constrained_check(self):
        return f"{self.check_stem or self.name}_constrained"


def _quadratic_disk(values):
    from ..models import QuadraticLimbDarkenedDisk

    return QuadraticLimbDarkenedDisk(
        values["diam"], q1=values["q1"], q2=values["q2"]
    )


def _uniform_priors(lo, hi):
    import numpyro.distributions as dist

    return {"diam": dist.LogUniform(lo, hi)}


_MODELS = None


def models():
    """The registry of short names to [`StarModel`][virgil.pipeline.star.StarModel]."""
    global _MODELS
    if _MODELS is None:
        import numpyro.distributions as dist

        from ..models import QuadraticLimbDarkenedDisk, UniformDisk

        entries = (
            StarModel(
                name="uniform",
                label="uniform disk",
                classes=(UniformDisk,),
                build=lambda values: UniformDisk(values["diam"]),
                params=("diam",),
                start={},
                priors=_uniform_priors,
                scan=True,
            ),
            StarModel(
                name="limb_darkened",
                label="limb-darkened disk",
                classes=(QuadraticLimbDarkenedDisk,),
                build=_quadratic_disk,
                params=("diam", "q1", "q2"),
                start={"q1": 0.5, "q2": 0.5},
                priors=lambda lo, hi: {
                    **_uniform_priors(lo, hi),
                    "q1": dist.Uniform(0.0, 1.0),
                    "q2": dist.Uniform(0.0, 1.0),
                },
                shape=("q1", "q2"),
                derived=lambda samples: {
                    k: onp.asarray(getattr(_quadratic_disk(samples), k))
                    for k in ("u1", "u2")
                },
                parent="uniform",
                check_stem="limb_darkening",
            ),
        )
        _MODELS = {e.name: e for e in entries}
    return _MODELS


# The models fitted and compared when ``model`` is not given.
DEFAULT_MODELS = ("uniform", "limb_darkened")


# === THE PIPELINE ===


class StarPipeline(_Pipeline):
    """Measure a star's angular diameter, with and without limb darkening.

    !!! warning "Provisional"
        May change in any 0.4.x release without a deprecation cycle.

    Stages: ``load``, ``overview``, ``fit`` (a scan of the uniform-disk
    diameter, then [`fit`][virgil.fitting.fit] of each other model from the
    scanned diameter), ``posterior`` (NUTS) and ``quicklook``. The default
    models are compared on −2 log L against a BIC penalty.
    ``res.summary["star"]["diam_mas"]`` is the preferred model's. All settings:
    [pipeline settings](../pipeline.md#starpipeline-settings).

    Parameters
    ----------
    data : OIData
        The data.
    model : str or SourceModel, optional
        ``"uniform"`` ([`UniformDisk`][virgil.models.UniformDisk]) or
        ``"limb_darkened"``
        ([`QuadraticLimbDarkenedDisk`][virgil.models.QuadraticLimbDarkenedDisk]),
        or an instance of one (its ``q1`` and ``q2`` start the fit). Default:
        both, compared.
    output : str or os.PathLike, optional
        Run folder (default ``"run"``).
    **settings
        Overrides of ``StarPipeline.defaults()``, e.g. ``diam_range_mas``
        (``[min, max]`` in mas, the log-uniform diameter prior; default a
        tenth of the finest λ/B to four times the coarsest), ``n_scan``,
        ``max_lobes``, ``error_scale`` (``"quoted"`` or ``"fit"``).
        Priors and errors: [conventions](../conventions.md).

    Examples
    --------
    >>> import virgil as vg  # doctest: +SKIP
    >>> from virgil.pipeline import StarPipeline  # doctest: +SKIP
    >>> res = StarPipeline(vg.OIData("star.oifits"), output="runs/star").run()  # doctest: +SKIP
    >>> res.summary["star"]["diam_mas"]  # doctest: +SKIP
    """

    NAME = "star"
    STABILITY = "provisional"
    STAGES = ("load", "overview", "fit", "posterior", "quicklook")
    _DEFAULTS = {
        "diam_range_mas": None,
        "n_scan": 2000,
        "max_lobes": 5,
        "wavel_range": None,
        "error_floor": None,
        "error_scale": "quoted",
        **_SAMPLER_DEFAULTS,
        "seed": 0,
        "batch_size": None,
        "quicklook_execute": True,
    }

    def __init__(self, data, model=None, *, output="run", **settings):
        registry = models()
        starts = {}
        if model is None:
            names = list(DEFAULT_MODELS)
            template = None
        elif isinstance(model, str):
            if model not in registry:
                raise ValueError(
                    f"model must be one of {sorted(registry)} or a model "
                    f"instance; got {model!r}."
                )
            names = [model]
            template = None
        else:
            entry = next(
                (e for e in registry.values() if type(model) in e.classes),
                None,
            )
            if entry is None:
                raise TypeError(
                    f"StarPipeline has no model for a {type(model).__name__}; "
                    f"pass one of the names {sorted(registry)} or a template "
                    "of the classes "
                    + ", ".join(
                        sorted(
                            c.__name__
                            for e in registry.values()
                            for c in e.classes
                        )
                    )
                    + "."
                )
            names = [entry.name]
            template = model
            starts[entry.name] = {
                k: float(onp.asarray(getattr(model, k)))
                for k in entry.params
                if k != "diam"
            }
        self.names = names
        self._starts = {
            n: {**registry[n].start, **starts.get(n, {})} for n in names
        }
        if template is None:
            template = registry[names[-1]].build(
                {"diam": 1.0, **self._starts[names[-1]]}
            )
        super().__init__(data, template, output=output, **settings)

    @classmethod
    def _validate(cls, s):
        if s["diam_range_mas"] is not None:
            _pair(s, "diam_range_mas")
        _integer(s, "n_scan", 20)
        _integer(s, "max_lobes", 1)
        if s["error_scale"] not in ("quoted", "fit"):
            raise ValueError('error_scale must be "quoted" or "fit".')
        _validate_common(s)

    def _model_digest(self):
        record = super()._model_digest()
        record["models"] = list(self.names)
        return record

    def _diam_range(self):
        """Bounds of the log-uniform diameter prior (mas)."""
        given = self.settings["diam_range_mas"]
        if given is not None:
            return float(given[0]), float(given[1])
        geo = _geometry(self.processed)
        return (
            _DIAM_LOW_FACTOR * geo["lambda_over_b_mas"],
            _DIAM_HIGH_FACTOR * geo["fov_mas"],
        )

    def _stages(self):
        fit_outputs = [
            "grids.h5",
            *_model_files("best"),
            "plots/fit_correlation.png",
            "plots/fit_v2.png",
        ]
        for name in self.names:
            fit_outputs += _model_files(name)
        return (
            Stage("load", _load_star, ("stages/load/report.json",)),
            Stage("overview", _overview, _OVERVIEW_OUTPUTS),
            Stage("fit", _fit, tuple(fit_outputs)),
            Stage("posterior", _posterior, _POSTERIOR_OUTPUTS),
            Stage("quicklook", _quicklook, ("quicklook.ipynb",)),
        )

    def _summarize(self, reports):
        registry = models()
        sections, checks = {}, []
        load, fit, post = (
            reports.get("load"),
            reports.get("fit"),
            reports.get("posterior"),
        )
        if load:
            sections["data"] = _pick(load, _DATA_KEYS)
        if not fit:
            return sections, checks

        names = fit["names"]
        sections["chi2"] = {
            "n_independent": fit["n_independent"],
            "error_scale": self.settings["error_scale"],
            "reduced": {k: fit["models"][k]["chi2_reduced"] for k in names},
            "error_scales": {
                k: fit["models"][k]["error_scales"] for k in names
            },
        }
        sections["fit"] = {
            "best": fit["best"],
            "scan_diam_mas": fit["scan_diam_mas"],
            "diam_bounds_mas": fit["diam_bounds_mas"],
            "rivals": fit["rivals"],
            "models": {
                k: {f: fit["models"][k][f] for f in _FIT_KEYS} for k in names
            },
        }
        if fit["comparison"]:
            sections["comparison"] = dict(fit["comparison"])
            sections["comparisons"] = [dict(c) for c in fit["comparisons"]]
        checks += _fit_checks(fit, registry)
        best = fit["best"]
        if post:  # the star's diameter: from the posterior if there is one
            row = post["models"][best]["params"]["diam"]
            diam, diam_err = row["median"], 0.5 * (row["q84"] - row["q16"])
        else:
            diam, diam_err = fit["models"][best]["params"]["diam"], None
        sections["star"] = {
            "model": best,
            "source": "posterior" if post else "fit",
            "diam_mas": diam,
            "diam_err_mas": diam_err,
        }
        if load:
            null = fit["models"][best]["first_null"]
            check = _checks_star.resolution_regime(
                diam, load["freq_max_per_rad"], first_null=null
            )
            sections["resolution"] = {
                "diam_mas": diam,
                "freq_max_per_rad": load["freq_max_per_rad"],
                "first_null": null,
                "first_null_fraction": check.value,
            }
            checks.append(check)
        checks.append(_checks_star.multimodal(fit["models"][best]["lobes"]))
        if post:
            entry = registry[best]
            if entry.shape:  # the posterior's width against the prior's
                rows = {
                    k: post["models"][best]["params"][k] for k in entry.shape
                }
                prior_std = fit["models"][best]["prior_std"]
                ratios = {
                    k: rows[k]["std"] / prior_std[k] for k in entry.shape
                }
                sections["shape"] = {
                    "model": best,
                    "params": {
                        k: {
                            "median": rows[k]["median"],
                            "posterior_std": rows[k]["std"],
                            "prior_std": prior_std[k],
                            "ratio": ratios[k],
                        }
                        for k in entry.shape
                    },
                }
                checks.append(
                    _checks_star.prior_constrained(
                        entry.constrained_check, ratios
                    )
                )
            sections["posterior"] = _pick(post, _POSTERIOR_KEYS)
            checks += _model_sampler_checks(post["models"], best)
        return sections, checks


# === PLOTS ===


def plot_v2_models(data, fitted, ax=None, curves=400):
    """The squared visibilities against spatial frequency, with model curves.

    Parameters
    ----------
    data : OIData
        The data (its ``vis`` are plotted with their errors).
    fitted : dict[str, SourceModel]
        Models to draw, by label, as curves over the data's range of
        spatial frequency.
    ax : matplotlib axis, optional
    curves : int, optional
        Points of each curve.

    Returns
    -------
    matplotlib.figure.Figure
    """
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4))
    u = onp.asarray(data.u, dtype=float)
    wavel = onp.broadcast_to(onp.asarray(data.wavel, dtype=float), u.shape)
    all_freq = onp.hypot(u, onp.asarray(data.v, dtype=float)) / wavel
    # `vis` holds only the unflagged samples; `vis_index` says which rows of
    # u, v and wavel they are (None: all).
    freq = (
        all_freq
        if data.vis_index is None
        else all_freq[onp.asarray(data.vis_index)]
    )
    vis = onp.asarray(data.vis)
    power = 2 if data.v2_flag else 1
    # Projected outputs (vis_mat) have no baseline of their own.
    plotted = data.vis_mat is None and vis.size > 0
    if plotted:
        ax.errorbar(
            freq / 1e6,
            vis,
            onp.asarray(data.d_vis),
            fmt=".",
            color="0.4",
            label="data",
        )
    # Curves span every unflagged sample (closure phases too), not just V².
    used = all_freq[onp.asarray(data.unflagged, dtype=bool)]
    top = (used if used.size else all_freq).max()
    grid = onp.linspace(1e-3, 1.05 * top, curves)
    for label, model in fitted.items():
        mid = float(onp.median(wavel))
        curve = model.model(grid * mid, 0.0 * grid, mid)
        curve = onp.abs(onp.asarray(curve))
        ax.plot(grid / 1e6, curve**power, label=label)
    positive = vis[vis > 0] if plotted else vis[:0]
    floor = min(1e-4, float(positive.min()) / 3.0) if positive.size else 1e-4
    ax.set(
        yscale="log",
        ylim=(floor, 1.5),
        xlabel="Spatial frequency (Mλ)",
        ylabel="$V^2$" if data.v2_flag else "$|V|$",
    )
    ax.legend()
    return ax.figure


# === STAGES ===


# deliberate: first visibility sign change of a model; test_resolution_uses_the_fitted_models_first_null checks it against the disk
def _first_null(model, diam_mas, n=_NULL_POINTS, wavel=1.0):
    """θB/λ at the model's first visibility sign change (else uniform-disk),
    at ``wavel`` metres (which matters for chromatic models)."""
    scale = float(rad2mas) / float(diam_mas)  # f for θf = 1
    grid = onp.linspace(1e-3, _NULL_REACH, n) * scale
    vis = model.model(grid * wavel, 0.0 * grid, wavel)
    vis = onp.real(onp.asarray(vis))
    flips = onp.flatnonzero(onp.sign(vis[1:]) * onp.sign(vis[:-1]) < 0)
    if not flips.size:
        return _checks_star.FIRST_NULL
    i = int(flips[0])
    frac = vis[i] / (vis[i] - vis[i + 1])
    return float((grid[i] + frac * (grid[i + 1] - grid[i])) / scale)


def _load_star(p):
    from .._geometry import fringe_scales

    # The longest spatial frequency B/λ in the data (cycles per radian).
    freq_max = float(rad2mas) / fringe_scales(p.processed)[0]
    return _load_report(p, freq_max_per_rad=freq_max)


# --- the diameter scan and its lobes ---

# A closure phase flips by 180 degrees where a model's visibility changes
# sign, so a χ² evaluated in float32 near a null can jump by orders of
# magnitude; ``fit`` and the grid tools are float64 inside, and so are the
# numbers this pipeline reports.


def _uniform_loglike(data, diameters, batch_size):
    """The uniform-disk log likelihood at each of ``diameters``."""
    import jax.numpy as np

    from ..grid_fit import likelihood_grid
    from ..models import UniformDisk

    return onp.asarray(
        likelihood_grid(
            UniformDisk,
            data=data,
            grid={"diam": np.asarray(diameters)},
            batch_size=batch_size,
        )
    )


@in_float64
def _scan(data, lo, hi, n_scan, batch_size):  # deliberate: float64 boundary
    """Uniform-disk scan: ``(axis, delta)``, the diameters and Δ(−2 log L)."""
    axis = onp.geomspace(lo, hi, n_scan)
    ll = _uniform_loglike(data, axis, batch_size)
    return axis, 2.0 * (onp.nanmax(ll) - ll)


def _find_lobes(
    axis, delta, lo, hi, cap, *, separation=_LOBE_SEPARATION
):  # deliberate: test seam
    """The ``cap`` lowest separate minima of the scan, as lobe dicts.

    Raises ``RuntimeError`` if the scan is not finite anywhere.
    """
    if not onp.isfinite(delta).any():
        raise RuntimeError(
            "The uniform-disk scan is not finite at any diameter in "
            f"[{lo:.4g}, {hi:.4g}] mas; check the data and diam_range_mas."
        )
    n = axis.size
    dlog = math.log(axis[-1] / axis[0]) / (n - 1)
    half = max(1, int(round(separation / dlog)))
    delta = onp.where(onp.isfinite(delta), delta, onp.inf)
    minima = []
    for i in range(n):
        window = delta[max(0, i - half) : i + half + 1]
        if onp.isfinite(delta[i]) and delta[i] <= window.min():
            if not minima or i - minima[-1] > half:
                minima.append(i)
            elif delta[i] < delta[minima[-1]]:
                minima[-1] = i
    keep = sorted(sorted(minima, key=lambda i: delta[i])[:cap])
    centres = [float(axis[i]) for i in keep]
    edges = [lo] + [math.sqrt(a * b) for a, b in zip(centres, centres[1:])]
    edges.append(hi)
    return [
        {
            "diam": c,
            "scan_delta_chi2": float(delta[i]),
            "bounds": (float(edges[k]), float(edges[k + 1])),
        }
        for k, (c, i) in enumerate(zip(centres, keep))
    ]


@in_float64
def _refine(
    data, centre, lo, hi, step, batch_size
):  # deliberate: float64 boundary
    """The uniform-disk diameter of best likelihood within one coarse step."""
    fine = onp.geomspace(
        max(lo, centre / step), min(hi, centre * step), _REFINE_POINTS
    )
    ll = _uniform_loglike(data, fine, batch_size)
    return float(fine[int(onp.nanargmax(ll))])


def _scan_lobes(
    data, lo, hi, n_scan, max_lobes, batch_size
):  # deliberate: test seam
    """Scan, find and refine the lobes: ``(axis, delta, lobes)``."""
    axis, delta = _scan(data, lo, hi, n_scan, batch_size)
    lobes = _find_lobes(axis, delta, lo, hi, max_lobes)
    step = (hi / lo) ** (1.0 / (n_scan - 1))
    for lobe in lobes:
        lobe["diam"] = _refine(data, lobe["diam"], lo, hi, step, batch_size)
    return axis, delta, lobes


# --- fitting one model in one lobe ---


@dataclasses.dataclass(frozen=True)
class LobeFit:
    """A model fitted in one diameter lobe.

    Attributes
    ----------
    model : SourceModel
        The fitted model.
    values, scales : dict
        Fitted values by path, and the fitted error scales (empty on the
        quoted errors).
    info : dict
        The fit's diagnostics.
    chi2, chi2_fitted : float
        χ² on the quoted errors, and at the fitted scales (N by
        construction; a diagnostic, not a score).
    m2loglike : float
        −2 log L at the fitted scales, the score that compares lobes and
        models.
    priors, lobe : dict
        The priors, and the lobe (``diam``, ``bounds``) it was fitted in.
    warnings : list
        Warnings the fit raised.
    """

    model: object
    values: dict
    info: dict
    chi2: float
    chi2_fitted: float
    m2loglike: float
    scales: dict
    priors: dict
    lobe: dict
    warnings: list


# deliberate: scan-model fit by golden-section diameter refinement; test_scanned_fit_refines_the_diameter_between_grid_points
def _fit_scanned(p, entry, start, grid, noise):
    """A scan model's fit: the lobe's diameter (scales profiled)."""
    info = {
        "method": "scan",
        "converged": True,
        "n_scan": p.settings["n_scan"],
    }
    if noise is None:
        return entry.build(start), {"diam": onp.asarray(start["diam"])}, info
    data = p.processed
    m2loglike, grid_scales = _m2loglike_grid(
        entry.build, start, data, grid, noise, p.settings["batch_size"]
    )
    best = int(onp.nanargmin(m2loglike))
    low = grid[max(best - 1, 0)]
    high = grid[min(best + 1, grid.size - 1)]
    # Refine between grid neighbours rather than a gradient fit, which would
    # stall on the non-smooth chi-squared.
    diam, m2, scales = _refine_diameter(
        entry.build, start, data, low, high, noise
    )
    if not m2 <= m2loglike[best]:  # not unimodal between the neighbours
        diam = float(grid[best])
        scales = {k: float(v[best]) for k, v in grid_scales.items()}
    values = {"diam": onp.asarray(diam)}
    values.update({f"noise.{k}": v for k, v in scales.items()})
    model = entry.build({**start, "diam": diam})
    return model, values, {**info, "scales": "profiled"}


def _grid_start(entry, priors, data, start, grid, batch_size):
    """``start`` moved to the best point of the diameter ``grid`` crossed with
    three quantiles of each shape prior. None for a model with no shape
    parameter, a prior without quantiles or no finite value."""
    names = entry.shape
    if not names:
        return None
    try:
        levels = [
            [float(priors[k].icdf(q)) for q in _START_QUANTILES] for k in names
        ]
    except NotImplementedError:
        return None
    best = None
    for values in itertools.product(*levels):
        trial = {**start, **dict(zip(names, values))}
        m2, _ = _m2loglike_grid(
            entry.build, trial, data, grid, None, batch_size
        )
        m2 = onp.where(onp.isfinite(m2), m2, onp.inf)
        i = int(onp.argmin(m2))
        if onp.isfinite(m2[i]) and (best is None or m2[i] < best[0]):
            best = (m2[i], {**trial, "diam": float(grid[i])})
    return None if best is None else best[1]


def _fit_lobe(p, entry, lobe, noise):
    """Fit ``entry`` in ``lobe`` and score it: a ``LobeFit``."""
    from ..fitting import fit

    data = p.processed
    priors = entry.priors(*lobe["bounds"])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        best_diam = lobe["diam"]
        start = {"diam": best_diam, **p._starts[entry.name]}
        low, high = float(priors["diam"].low), float(priors["diam"].high)
        grid = onp.geomspace(
            max(low, _START_SPAN[0] * best_diam),
            min(high, _START_SPAN[1] * best_diam),
            _START_POINTS,
        )  # diameters around the best one, within the prior
        if entry.scan:
            model, values, info = _fit_scanned(p, entry, start, grid, noise)
        else:
            # A gradient fit from the lobe's diameter and the grid's best.
            m2loglike, _ = _m2loglike_grid(
                entry.build, start, data, grid, None, p.settings["batch_size"]
            )
            # Several starts: past a null chi-squared is a union of thin
            # slivers, and a local fit started on the wrong one stalls.  Two
            # are at the model's own shape; the third also searches the shape.
            starts = [
                {**start, "diam": start["diam"]},
                {**start, "diam": float(grid[int(onp.nanargmin(m2loglike))])},
                _grid_start(
                    entry, priors, data, start, grid, p.settings["batch_size"]
                ),
            ]
            starts = [
                {**s, "diam": _inside(s["diam"], low, high)}
                for s in starts
                if s is not None
            ]
            best = None
            for i, values in enumerate(starts):
                if values in starts[:i]:
                    continue
                template = entry.build(values)
                # deliberate: fit returns its caller's precision, and in
                # float32 a stop on a visibility null can round across it
                with warnings.catch_warnings(record=True) as fit_caught:
                    warnings.simplefilter("always")
                    with run_in("float64"):
                        result = fit(
                            template,
                            priors,
                            data,
                            noise=noise,
                            **p._progress_kw,
                        )
                score = _m2loglike_64(
                    result.model, data, **_scales_of(result.values)
                )
                if best is None or score < best[0]:
                    best = (score, result, fit_caught)
            _, result, fit_caught = best
            _rewarn(fit_caught)
            model = result.model
            values = {k: onp.asarray(v) for k, v in result.values.items()}
            info = _io.clean_json(dict(result.info))
    if (
        info.get("method") == "scan"
    ):  # no fit problem to ask: test the diameter
        from ..fitting import _AT_BOUND, _bound_fraction

        edge = _bound_fraction(priors["diam"], values["diam"])
        if edge is not None and not _AT_BOUND < edge < 1 - _AT_BOUND:
            info = {**info, "at_bound": ("diam",)}
    chi2, _ = _chi2_64(model, data)
    scales = _scales_of(values)
    chi2_fitted = _chi2_64(model, data, **scales)[0] if scales else chi2
    return LobeFit(
        model=model,
        values=values,
        info=info,
        chi2=float(chi2),
        chi2_fitted=float(chi2_fitted),
        m2loglike=float(_m2loglike_64(model, data, **scales)),
        scales=scales,
        priors=priors,
        lobe=lobe,
        warnings=caught,
    )


def _inside(diam, low, high):
    """``diam`` at least the at-bound fraction of the log range off either
    bound: ``fit`` maps a bound of the diameter prior to an infinite
    coordinate, so a start on it is NaN."""
    from ..fitting import _AT_BOUND

    lo, hi = math.log(low), math.log(high)
    pad = _AT_BOUND * (hi - lo)
    return math.exp(min(max(math.log(diam), lo + pad), hi - pad))


def _finite_or(value, default):
    return value if math.isfinite(value) else default


# deliberate: per-model loop body of _fit (best lobe, report dict); runs once per registry model
def _fit_in_lobes(p, entry, lobes, noise):
    """Fit ``entry`` in every lobe: ``(best LobeFit, report)``."""
    n = int(p.processed.n_independent)
    fits = [_fit_lobe(p, entry, lobe, noise) for lobe in lobes]
    best = min(fits, key=lambda f: _finite_or(f.m2loglike, math.inf))
    # Only the best lobe's fit warns: a fit that stalls in an alias lobe,
    # whose χ² is thousands above the best, is not a problem.
    _rewarn(best.warnings)
    # One row per lobe, with its −2 log L above the best lobe's.
    table = [
        {
            "diam_bounds_mas": list(f.lobe["bounds"]),
            "diam_mas": float(onp.asarray(f.values["diam"])),
            "chi2": f.chi2,
            "chi2_reduced": f.chi2 / n,
            "m2loglike": f.m2loglike,
            "delta_m2loglike": f.m2loglike - best.m2loglike,
            "delta_chi2": f.m2loglike - best.m2loglike,
        }
        for f in fits
    ]
    params = {k: float(onp.asarray(best.values[k])) for k in entry.params}
    if entry.derived:
        derived = entry.derived(
            {k: onp.asarray(best.values[k]) for k in entry.params}
        )
        params.update({k: float(v) for k, v in derived.items()})
    return best, {
        "params": params,
        "converged": best.info.get("converged"),
        "chi2": best.chi2,
        "chi2_fitted": best.chi2_fitted,
        "m2loglike": best.m2loglike,
        "first_null": _first_null(
            best.model,
            float(best.values["diam"]),
            wavel=float(onp.median(onp.asarray(p.processed.wavel))),
        ),
        "diam_bounds_mas": list(best.lobe["bounds"]),
        "lobes": table,
        "chi2_reduced": best.chi2 / n,
        "error_scales": best.scales or None,
        "at_bound": list(best.info.get("at_bound", []) or []),
        "priors": {k: _prior_repr(v) for k, v in best.priors.items()},
        "prior_std": {
            k: float(onp.sqrt(best.priors[k].variance)) for k in entry.shape
        },
    }


# --- choosing between models ---


def _compare(registry, reports, child, n):
    """A model against its parent: likelihood gain against BIC penalty.

    Source: Chernoff (1954), Self & Liang (1987) ([references](../../references.md#chernoff1954), [Self & Liang](../../references.md#selfliang1987)).
    """
    parent = registry[child].parent
    gain = reports[parent]["m2loglike"] - reports[child]["m2loglike"]
    n_extra = registry[child].n_params - registry[parent].n_params
    penalty = _checks_star.bic_penalty(n_extra, n)
    # Unidentified: the parent's diameter is on the lower edge of the whole
    # range (an unresolved star), where the likelihood-ratio regularity
    # conditions fail and the child's shape parameters are unidentified, so the
    # parent is kept. The upper edge (an over-resolved star) and the inner lobe
    # edges are not boundaries of the parameter space and do not count.
    lobes = reports[parent].get("lobes")
    unidentified = False
    if "diam" in (reports[parent].get("at_bound") or ()) and lobes:
        low = min(row["diam_bounds_mas"][0] for row in lobes)
        lobe_low, lobe_high = reports[parent]["diam_bounds_mas"]
        lobe_diam = reports[parent]["params"]["diam"]
        unidentified = lobe_low == low and math.log(
            lobe_diam / lobe_low
        ) < math.log(lobe_high / lobe_diam)
    # The expected shape_ratio (`_shape_ratios`) does not change the preference, which the gain
    # decides; but a child the data cannot constrain is not sampled when it is
    # not selected: "constrained" is false when any ratio is at or above
    # `_checks_star.PRIOR_DOMINATES` (or not finite).
    ratios = reports[child].get("shape_ratio") or {}
    return {
        "simple": parent,
        "complex": child,
        "delta_m2loglike": gain,
        "delta_chi2": gain,
        "n_extra_params": n_extra,
        "bic_penalty": penalty,
        "unidentified": unidentified,
        "shape_ratio": ratios,
        "constrained": all(
            math.isfinite(r) and r < _checks_star.PRIOR_DOMINATES
            for r in ratios.values()
        ),
        "preferred": child if gain > penalty and not unidentified else parent,
    }


@in_float64
def _shape_ratios(data, entry, diam, prior_std):
    """Expected σ_posterior/σ_prior of a model's shape parameters, predicted before
    sampling: the linear Fisher information of V² at the parent's diameter and
    the prior centre, marginalized over the diameter, plus the prior's precision.
    Run in float64: the information matrix is nearly singular along the ridge
    of the diameter with the shape (marginal σ_L ~ 80 σ_prior when the data do
    not constrain it), so a float32 Jacobian moved the ratios by 1.6 % on one
    platform and 2.5 % on another.
    """
    import jax
    import jax.numpy as np

    n = data.vis.size
    names = ("diam", *entry.shape)
    centre = np.asarray([diam, *(entry.start[k] for k in entry.shape)])

    def v2(theta):
        values = dict(zip(names, theta))
        return data.model(entry.build(values))[:n]

    # The ratio the posterior's ``*_constrained`` check measures after
    # sampling, predicted from the data before it. Moving a shape parameter by
    # one prior standard deviation changes the V² by ΔV²_i at each sample; the
    # expected Δχ² is Σ (ΔV²_i / σ_i)² (the UD/LD difference over the quoted
    # error), after the diameter has absorbed what it can. Its linear form is
    # the Fisher information JᵀJ, J = ∂V²/∂θ / σ (the closure phase of a
    # centrosymmetric disk is 0 or π and carries no shape), with 1 / σ_prior²
    # added to the shape block (a Gaussian stand-in for the uniform prior). A
    # ratio near 1 means the likelihood adds nothing to
    # the prior; at `_checks_star.PRIOR_DOMINATES` = 0.8 the likelihood alone has
    # σ_L = 1.33 σ_prior, so a prior-sized change of the shape moves χ² by
    # 1 / 1.33² = 0.56: not detectable. Below it the shape is measured; far
    # above (the 4 mas star observed with 3 wavelengths × 3 hour angles at
    # σ(V²) = 0.01: 0.92 and 0.88, the marginal σ_L being about 80 σ_prior) it
    # lies on a thin ridge with the diameter that NUTS cannot sample.
    # Limitation: the matrix is linear at the prior centre, so it can mis-call
    # a curved ridge or a shape constrained only away from the centre, and it
    # ignores the closure phases and the error-scale nuisance. It gates
    # sampling an unselected model; it is not an estimate of the posterior width.
    jac = jax.jacfwd(v2)(centre) / np.asarray(data.d_vis)[:, None]
    precision = onp.asarray(jac.T @ jac) + onp.diag(
        [0.0, *(1.0 / prior_std[k] ** 2 for k in entry.shape)]
    )
    sd = onp.sqrt(onp.diag(onp.linalg.pinv(precision)))
    return {
        k: float(sd[i + 1] / prior_std[k]) for i, k in enumerate(entry.shape)
    }


# deliberate: walks the parent chain of models; test_model_choice_walks_the_chain_of_parents feeds it canned reports
def _choose_model(reports, registry, n):
    """Walk down the chain of parents to ``(best, decisive, comparisons)``."""
    comparisons = [
        _compare(registry, reports, name, n)
        for name in reports
        if registry[name].parent in reports
    ]
    roots = [k for k in reports if registry[k].parent not in reports]
    best = min(
        roots, key=lambda k: _finite_or(reports[k]["m2loglike"], math.inf)
    )
    decisive = None
    # Deliberate: a deeper model is reached only through a preferred
    # intermediate, never compared with the root directly.
    while True:
        children = [c for c in comparisons if c["simple"] == best]
        if not children:
            return best, decisive, comparisons
        decisive = max(
            children, key=lambda c: _finite_or(c["delta_m2loglike"], -math.inf)
        )
        if decisive["preferred"] == best:
            return best, decisive, comparisons
        best = decisive["complex"]


# --- the fit stage ---


def _fit(p):
    data, s = p.processed, p.settings
    lo, hi = p._diam_range()
    registry = models()
    axis, delta, lobes = _scan_lobes(
        data, lo, hi, s["n_scan"], s["max_lobes"], s["batch_size"]
    )
    _io.write_h5(
        p.output / "grids.h5",
        {
            "axes": {"diam": (axis, {"units": "mas"})},
            "scan": {"delta_chi2": delta},
        },
        attrs={"/": {"axis_order": ["diam"], "schema": _io.SCHEMA}},
    )

    # Each lobe is fitted for each model; the best lobe gives the model's
    # fit and (in the posterior) its bounded, group-invariant log-uniform
    # diameter prior. The lobe table is recorded in the summary.
    noise = p._noise()
    fits, reports = {}, {}

    for name in p.names:
        fits[name], reports[name] = _fit_in_lobes(
            p, registry[name], lobes, noise
        )
        _save_fit(
            p.output / "models" / name, fits[name], list(registry[name].params)
        )
    n = int(data.n_independent)
    for name in p.names:
        parent = registry[name].parent
        if parent in reports:
            reports[name]["shape_ratio"] = _shape_ratios(
                data,
                registry[name],
                reports[parent]["params"]["diam"],
                reports[name]["prior_std"],
            )
    best, decisive, comparisons = _choose_model(reports, registry, n)
    _save_fit(
        p.output / "models" / "best", fits[best], list(registry[best].params)
    )
    # deliberate: in float32 a fit on a visibility null can flip a phase
    in_float64(_save_map_correlation)(
        p,
        fits[best].model,
        fits[best].values,
        list(registry[best].params),
        data=p.processed,
    )
    fig = plot_v2_models(
        p.processed, {registry[n].label: fits[n].model for n in p.names}
    )
    _save(fig, p.output / "plots" / "fit_v2.png")
    scan_best = min(lobes, key=lambda lobe: lobe["scan_delta_chi2"])
    return {
        "names": list(p.names),
        "best": best,
        "n_independent": n,
        "diam_range_mas": [lo, hi],
        "diam_bounds_mas": reports[best]["diam_bounds_mas"],
        "rivals": [
            [row["diam_mas"], row["delta_chi2"]]
            for row in reports[best]["lobes"]
            if 0 < row["delta_chi2"] <= _checks.RIVAL_DELTA_CHI2
        ],
        "scan_diam_mas": scan_best["diam"],
        "models": reports,
        "comparison": decisive,
        "comparisons": comparisons,
    }


# deliberate: excludes shape priors from the bound check; test_prior_bound_ignores_shape_parameters
def _bound_fractions(entry, priors, noise, samples):
    """Fraction of samples within 1% of either prior bound."""
    # Shape priors are meant to matter; the ``constrained`` check judges them.
    sampled = {k: v for k, v in priors.items() if k not in entry.shape}
    sampled.update({f"noise.{k}": v for k, v in (noise or {}).items()})
    return _prior_bounds(sampled, samples)


def _rewarn(caught):
    """Re-raise the recorded warnings of the fit that was kept."""
    for w in caught:
        warnings.warn_explicit(
            w.message, w.category, w.filename, w.lineno, source=w.source
        )


# deliberate: random-step chi2-wall probe, run under in_float64 by test_wall_probe_separates_narrow_from_wide_posteriors
def _wall_probe(
    entry, data, samples, priors, n=_WALL_DRAWS, radius=_WALL_RADIUS, seed=0
):
    """Fraction of random steps of ``radius`` posterior sd that hit a χ² wall.

    Returns ``{"radius_sd", "n", "exposed"}``; a hit is χ² rising > ``_WALL_JUMP``.
    """
    names = list(entry.params)
    flat = {k: onp.asarray(samples[k], dtype=float).ravel() for k in names}
    sd = onp.array([flat[k].std() for k in names])
    rng = onp.random.default_rng(seed)
    draws = rng.choice(flat[names[0]].size, size=n, replace=True)
    hits = valid = 0
    for i in draws:
        base = onp.array([flat[k][i] for k in names])
        direction = rng.normal(size=len(names))
        trial = base + radius * sd * direction / onp.linalg.norm(direction)
        inside = all(
            float(priors[k].low) < v < float(priors[k].high)
            for k, v in zip(names, trial)
            if hasattr(priors.get(k), "low")
        )
        if not inside:
            continue
        chi0 = _chi2(entry.build(dict(zip(names, base))), data)[0]
        chi1 = _chi2(entry.build(dict(zip(names, trial))), data)[0]
        valid += 1
        hits += bool(float(chi1 - chi0) > _WALL_JUMP)
    return {
        "radius_sd": radius,
        "n": valid,
        "exposed": hits / valid if valid else 0.0,
    }


@in_float64
def _nuts(model, data, p, name, priors, start):  # deliberate: float64 boundary
    """NUTS for one fitted model: ``(samples, stats, summary)``."""
    entry = models()[name]
    noise = p._noise()
    samples, stats = _common_nuts(
        p, model, data, priors, start, dense_mass=True
    )
    diagnostics = _site_diagnostics(samples)
    if entry.derived:
        samples.update(entry.derived(samples))
    reported = list(entry.params) + list(
        k
        for k in samples
        if k not in entry.params and not k.startswith("noise.")
    )
    summary = {
        k: _site_summary(samples[k], diagnostics.get(k, {})) for k in reported
    }
    return (
        samples,
        stats,
        {
            "params": summary,
            "noise": _noise_quantiles(samples),
            **_chain_health(diagnostics, stats),
            "wall_probe": _wall_probe(entry, data, samples, priors),
            "prior_bound_fraction": _bound_fractions(
                entry, priors, noise, samples
            ),
        },
    )


def _posterior(p):
    fit_report = p._report("fit")
    best = fit_report["best"]
    groups, per_model, params_attr = {}, {}, {}
    # A child whose shape the data cannot constrain is a thin curved ridge
    # NUTS does not mix on (virgil#580): it is fitted, compared and reported
    # (the ``*_unconstrained`` check) but not sampled unless selected.
    skipped = {
        c["complex"]
        for c in fit_report["comparisons"]
        if not c["constrained"] and c["complex"] != best
    }
    names = [k for k in p.names if k not in skipped]
    for name in names:
        folder = p.output / "models" / name
        priors = models()[name].priors(
            *fit_report["models"][name]["diam_bounds_mas"]
        )
        samples, stats, summary = _nuts(
            _io.load_model(folder),
            p.processed,
            p,
            name,
            priors,
            _load_start(folder, priors),
        )
        groups[f"posterior_{name}"] = samples
        groups[f"sample_stats_{name}"] = stats
        per_model[name] = summary
        params_attr[name] = list(summary["params"])
        if name == best:
            groups["posterior"], groups["sample_stats"] = samples, stats
    _write_samples(
        p,
        groups,
        best=best,
        params=params_attr,
        priors={n: fit_report["models"][n]["priors"] for n in names},
    )
    sampled = list(models()[best].params)
    _corner_trace(p.output, groups["posterior"], sampled)
    return {
        "models": per_model,
        "best": best,
        "sampled": sampled,
        **_sampler_report(p.settings, per_model.values()),
    }


# === SUMMARY AND CHECKS ===

_DATA_KEYS = (*_BASE_DATA_KEYS, "freq_max_per_rad")


_FIT_KEYS = (
    "params",
    "converged",
    "chi2",
    "chi2_fitted",
    "m2loglike",
    "chi2_reduced",
    "diam_bounds_mas",
    "lobes",
    "at_bound",
)
_POSTERIOR_KEYS = ("models", "best", "sampled", *_SAMPLER_KEYS)


# deliberate: sampler checks; inlined they take _summarize past MAX_FUNC_LINES (120)
def _model_sampler_checks(models, best):
    """The sampler checks of the selected model ``best``, each replaced by a
    worse one of a model that was not selected. S6 (Ben, 2026-11-19,
    confirmed 2026-11-20): such a model's failure is a warning."""

    def run(name, report):
        return _sampler_checks(
            report,
            bounds={
                f"{name}.{k}": v
                for k, v in report["prior_bound_fraction"].items()
            },
            walls=report.get("wall_probe"),
        )

    checks = run(best, models[best])
    own = [c.status for c in checks]
    raw = list(own)
    for name, other in models.items():
        if name == best:
            continue
        # A rival's trouble never replaces the selected model's own words.
        # Compare on the raw status, then show a rival's failure as a warning
        # (it must not be hidden by an earlier rival's milder one).
        for i, oc in enumerate(run(name, other)):
            if own[i] == "pass" and _checks.STATUSES.index(
                oc.status
            ) > _checks.STATUSES.index(raw[i]):
                raw[i] = oc.status
                checks[i] = dataclasses.replace(
                    oc,
                    status="warn" if oc.status == "fail" else oc.status,
                    message=f"{name} (not selected): {oc.message}",
                )
    return checks


# deliberate: fit-stage checks; inlined they take _summarize past MAX_FUNC_LINES (120)
def _fit_checks(fit, registry):
    """Checks on the fits: χ²/N, model gains and the fitted error scales."""
    reports = fit["models"]
    checks = [
        _checks.chi2_reduced(
            f"chi2_{k}",
            reports[k]["chi2_reduced"],
            label=f"the {registry[k].label}",
            n=fit["n_independent"],
            n_params=registry[k].n_params
            + len(reports[k]["error_scales"] or {}),
        )
        for k in fit["names"]
    ]
    # A model that was not selected: a failure is a warning (S6, Ben,
    # 2026-11-19, confirmed 2026-11-20; sampler checks likewise).
    checks = [
        c
        if k == fit["best"]
        else dataclasses.replace(
            c,
            status="warn" if c.status == "fail" else c.status,
            message=f"{k} (not selected): {c.message}",
        )
        for k, c in zip(fit["names"], checks)
    ]
    for comparison in fit["comparisons"]:
        simple, complex_ = comparison["simple"], comparison["complex"]
        checks.append(
            _checks_star.model_gain(
                registry[complex_].gain_check,
                reports[simple]["m2loglike"],
                reports[complex_]["m2loglike"],
                fit["n_independent"],
                n_extra=comparison["n_extra_params"],
                simple=registry[simple].label,
                complex_=registry[complex_].label,
                unidentified=comparison.get("unidentified", False),
            )
        )
        if not comparison["constrained"] and complex_ != fit["best"]:
            ratios = comparison["shape_ratio"]
            listing = ", ".join(f"{k} {v:.3g}" for k, v in ratios.items())
            checks.append(
                _checks.Check(
                    f"{registry[complex_].check_stem or complex_}_not_sampled",
                    "warn",
                    max(ratios.values(), default=0.0),
                    _checks_star.PRIOR_DOMINATES,
                    f"The {registry[complex_].label} is not sampled: the "
                    "data cannot constrain its shape (expected "
                    f"σ_posterior/σ_prior: {listing}), so it lies on a thin "
                    f"ridge with the diameter; the {registry[simple].label} "
                    "is used.",
                )
            )

    def scales(names):
        return {
            f"{k}.{kk}": v
            for k in names
            for kk, v in (reports[k]["error_scales"] or {}).items()
        }

    # The selected model's scales decide the check; a rival's failure is a
    # warning (S6), shown when it is worse than the selected model's status.
    best_scales = scales([fit["best"]])
    verdict = (
        _checks.error_scale(best_scales, n=fit["n_independent"])
        if best_scales
        else None
    )
    rivals = scales([k for k in fit["names"] if k != fit["best"]])
    if rivals:
        other = _checks.error_scale(rivals, n=fit["n_independent"])
        if verdict is None or (
            verdict.status == "pass" and other.status != "pass"
        ):
            verdict = dataclasses.replace(
                other,
                status="warn" if other.status == "fail" else other.status,
                message=f"(not selected) {other.message}",
            )
    if verdict is not None:
        checks.append(verdict)
    at_bound = [
        f"{k}.{site}" for k in fit["names"] for site in reports[k]["at_bound"]
    ]
    if at_bound:
        checks.append(_checks.at_bound(at_bound, start=True))
    return checks + _checks.unconverged(reports[fit["best"]].get("converged"))
