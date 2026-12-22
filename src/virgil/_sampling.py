"""The NUTS driver and chain summaries: starts inside the prior bounds,
chain diagnostics, quantiles and prior-bound fractions."""

from __future__ import annotations

import math
import time

import jax
import jax.numpy as np
import numpy as onp


# Fraction of a prior's range, at either end, counted as "at the bound" for a
# posterior sample. Deliberately wider than fitting._AT_BOUND (1e-3), which tests
# one MAP point: a sample band must be wide enough to hold several draws.
_BOUND_FRACTION = 0.01


def _bound_samples(prior, samples):
    """Fraction of ``samples`` in the outer ``_BOUND_FRACTION`` of the
    prior's finite range at either end, or ``None`` if it has no edges.

    The range is the one ``fit`` reports (``fitting._bound_fraction``): a
    LogUniform's in log x, an interval support's, and none for tied terms,
    angle vectors, or priors with a flat coordinate (their ends are poles).
    """
    from .fitting import _bound_fraction

    x = onp.asarray(samples, dtype=float).ravel()
    fraction = _bound_fraction(prior, x)
    if fraction is None:
        return None
    return float(
        onp.mean(
            (fraction < _BOUND_FRACTION) | (fraction > 1 - _BOUND_FRACTION)
        )
    )


# Per-transition NUTS diagnostics kept in samples.h5.
_NUTS_FIELDS = (
    "diverging",
    "accept_prob",
    "adapt_state.step_size",
    "num_steps",
    "potential_energy",
)


# How far inside its prior a NUTS start is pulled, as a fraction of the
# prior's width, measured as ``fit`` measures ``at_bound`` (in log x for a
# LogUniform). A start exactly on a bound has an infinite unconstrained
# value. Inside, it stays finite in float32 and float64 but its size depends
# on the sampler's coordinate: about -7 (``logit(1e-3)``) in the flat
# coordinates, and about ``logit(inset ln(R) / R)`` for a LogUniform with
# R = high / low in numpyro's linear interval (about -15 for R = 5e4).
_START_INSET = 1e-3


def _interior_start(priors, start, inset=_START_INSET):
    """``start`` with every value pulled at least ``inset`` of its prior's
    width inside the prior's finite bounds, as ``fit`` measures them.

    The fit's best values sit on a bound when the data cannot constrain a
    parameter (a companion's flux in a non-detection, the diameter of an
    unresolved star), and numpyro cannot start there: the unconstrained
    value is infinite. Values already inside, and parameters without
    finite bounds, are returned as they were.
    """
    from ._flat import _base, _flat_coordinate
    from .fitting import _bound_fraction

    out = dict(start)
    for name, value in start.items():
        prior = priors.get(name)
        fraction = None if prior is None else _bound_fraction(prior, value)
        if fraction is None or not onp.any(
            (fraction < inset) | (fraction > 1.0 - inset)
        ):
            continue
        flat = _flat_coordinate(prior)
        if flat is not None:
            _, from_flat, low, high = flat
        else:
            support = _base(prior).support
            low, high = support.lower_bound, support.upper_bound
            from_flat = lambda x: x  # noqa: E731
        low, high = onp.asarray(low, float), onp.asarray(high, float)
        inside = onp.clip(fraction, inset, 1.0 - inset)
        out[name] = onp.asarray(
            from_flat(low + inside * (high - low)),
            dtype=onp.asarray(value).dtype,
        )
    return out


# Redraws of a jittered chain start whose log-density is not finite.
_JITTER_TRIES = 20


def _run_chains(
    posterior,
    settings,
    start,
    *,
    dense_mass,
    priors=None,
    inverse_mass=None,
    jitter=None,
    max_tree_depth=10,
    adapt_mass=True,
):
    """Run NUTS from ``start`` (one start per chain); the finished MCMC.

    With ``priors`` (by sample site), the start is first pulled just inside
    any bound it sits on (``_interior_start``). If numpyro still finds no
    finite log-density at the start, a ``ValueError`` says which values sit
    on a bound, instead of numpyro's own message.

    ``inverse_mass`` is the initial dense inverse mass matrix, in numpyro's
    order of the unconstrained sites (``ravel_pytree``: sorted by name);
    ``adapt_mass=False`` keeps it fixed (warm-up windows of a few hundred
    draws estimate a worse matrix than a Laplace one). ``jitter`` (a matrix ``L`` in the same order) starts
    chain ``k > 0`` at ``0.3 L ε`` from the start, ``ε`` standard normal,
    redrawn until the log-density is finite there (a ``ValueError`` after
    ``_JITTER_TRIES`` draws, never a copy of another chain's start); chain 0 starts at ``start``.
    """
    import jax
    from jax.flatten_util import ravel_pytree
    from numpyro.infer import MCMC, NUTS
    from numpyro.infer.util import potential_energy

    from .likelihood import chain_init_params

    if priors is not None:
        start = _interior_start(priors, start)
    init_key, run_key = jax.random.split(jax.random.PRNGKey(settings["seed"]))
    try:
        init = chain_init_params(
            posterior, [start] * settings["num_chains"], key=init_key
        )
    except RuntimeError as error:
        if "valid initial parameters" not in str(error):
            raise
        raise ValueError(
            "NUTS cannot start from the best fit: the log-posterior or its "
            "gradient is not finite there. Start values: "
            + ", ".join(
                f"{k}={onp.asarray(v).tolist()}" for k, v in start.items()
            )
            + ". Check that the fitted model and its priors agree."
        ) from error
    n = settings["num_chains"]
    if jitter is not None and n > 1:
        z0 = jax.tree_util.tree_map(lambda a: a[0], init)
        flat, unravel = ravel_pytree(z0)
        rng = onp.random.default_rng(settings["seed"])
        scale = 0.3 * np.asarray(jitter)
        # deliberate: the first row of the old (n, d) draw, unused there, so
        # chain k's first try is the old chain k's start.
        rng.standard_normal(len(flat))
        chains = [z0]
        for k in range(1, n):
            # Redraw until the log-density is finite, so no chain copies
            # another's start.
            for _ in range(_JITTER_TRIES):
                z = unravel(flat + scale @ rng.standard_normal(len(flat)))
                if onp.isfinite(float(potential_energy(posterior, (), {}, z))):
                    chains.append(z)
                    break
            else:
                raise ValueError(
                    f"No jittered start for chain {k} has a finite "
                    f"log-density in {_JITTER_TRIES} draws: the jitter is "
                    "too wide for the posterior, or the mode sits on a wall."
                )
        init = jax.tree_util.tree_map(lambda *a: np.stack(a), *chains)
    kwargs = (
        {} if inverse_mass is None else {"inverse_mass_matrix": inverse_mass}
    )
    mcmc = MCMC(
        NUTS(
            posterior,
            dense_mass=dense_mass,
            max_tree_depth=max_tree_depth,
            adapt_mass_matrix=adapt_mass,
            **kwargs,
        ),
        num_warmup=settings["num_warmup"],
        num_samples=settings["num_samples"],
        num_chains=settings["num_chains"],
        chain_method=settings["chain_method"],
        progress_bar=False,
    )
    mcmc.run(run_key, init_params=init, extra_fields=_NUTS_FIELDS)
    return mcmc


def _deadline_factor(deadline, x):
    """A log-density term: 0 until ``time.monotonic()`` passes ``deadline``,
    then ``-inf``, so that every NUTS transition diverges at once and a
    stalled run drains in moments. ``x`` (not differentiated) keeps the
    clock read inside the compiled function, once per gradient."""
    # pure_callback: an io_callback cannot sit in a while_loop under vmap.
    expired = jax.pure_callback(
        lambda _: onp.asarray(time.monotonic() > deadline),
        jax.ShapeDtypeStruct((), bool),
        jax.lax.stop_gradient(x),
        vmap_method="sequential",
    )
    return np.where(expired, -np.inf, 0.0)


def _diagnostics(arrays):
    """Worst split R-hat and bulk ESS of ``arrays`` (each ``(chain, draw)``
    or ``(chain, draw, k)``). A NaN anywhere, such as the 0/0 R-hat of a
    stuck element, makes the worst value NaN, which the checks fail."""
    from numpyro.diagnostics import effective_sample_size, split_gelman_rubin

    return {
        "r_hat": float(
            onp.max([onp.max(split_gelman_rubin(x)) for x in arrays])
        ),
        "ess_bulk": float(
            onp.min([onp.min(effective_sample_size(x)) for x in arrays])
        ),
    }


def _site_diagnostics(samples):
    """``_diagnostics`` for each site array of ``samples`` (chain, draw, ...)."""
    return {k: _diagnostics([x]) for k, x in samples.items()}


def _noise_quantiles(samples):
    noise = {
        k.split(".", 1)[1]: _quantiles(samples[k])
        for k in samples
        if k.startswith("noise.")
    }
    return noise or None


def _quantiles(x, angle=False, period=360.0):
    """Median, 16th and 84th percentiles; angles about their mean direction.

    ``period`` is the angle's period in degrees (180 for an axis, a position
    angle without a sense).
    """
    x = onp.asarray(x, dtype=float).ravel()
    if angle:
        scale = 360.0 / period
        x = x * scale
        mean = math.degrees(
            math.atan2(
                onp.mean(onp.sin(onp.radians(x))),
                onp.mean(onp.cos(onp.radians(x))),
            )
        )
        dev = (x - mean + 180.0) % 360.0 - 180.0
        q = onp.percentile(dev, [50, 16, 84])
        median = float((q[0] + mean + 360.0) % 360.0)
        q = (
            onp.array([median, median + q[1] - q[0], median + q[2] - q[0]])
            / scale
        )
    else:
        q = onp.percentile(x, [50, 16, 84])
    return {"median": float(q[0]), "q16": float(q[1]), "q84": float(q[2])}


def _draws(mcmc):
    """``(samples, stats)`` of a finished run: draws by site and the NUTS
    statistics, each ``(chain, draw)``."""
    samples = {
        k: onp.asarray(v)
        for k, v in mcmc.get_samples(group_by_chain=True).items()
    }
    extra = mcmc.get_extra_fields(group_by_chain=True)
    stats = {
        ("step_size" if k == "adapt_state.step_size" else k): onp.asarray(v)
        for k, v in extra.items()
    }
    return samples, stats


def _chain_health(diagnostics, stats):
    """Worst R-hat, smallest ESS and divergence fraction of one run, from
    its per-site ``_diagnostics`` and NUTS ``stats``. A NaN at any site makes
    the worst value NaN, which the R-hat and ESS checks fail."""
    return {
        "r_hat_max": float(
            onp.max([d["r_hat"] for d in diagnostics.values()])
        ),
        "ess_bulk_min": float(
            onp.min([d["ess_bulk"] for d in diagnostics.values()])
        ),
        "divergence_fraction": float(onp.mean(stats["diverging"])),
    }


def _sampler_report(settings, parts):
    """The sampler block of a posterior report: the settings and the worst
    ``_chain_health`` of ``parts`` (one per model, band or run)."""
    parts = list(parts)
    return {
        "num_chains": settings["num_chains"],
        "num_samples": settings["num_samples"],
        "num_warmup": settings["num_warmup"],
        "r_hat_max": float(onp.max([m["r_hat_max"] for m in parts])),
        "ess_bulk_min": float(onp.min([m["ess_bulk_min"] for m in parts])),
        "divergence_fraction": float(
            onp.max([m["divergence_fraction"] for m in parts])
        ),
    }


def _site_summary(x, diagnostics=None, *, std=True, **angle):
    """Median and 1σ interval (``angle=True``, ``period=`` for an angle),
    the standard deviation unless ``std=False``, then the diagnostics."""
    x = onp.asarray(x, dtype=float).ravel()
    out = _quantiles(x, **angle)
    if std:
        out["std"] = float(onp.std(x))
    return {**out, **(diagnostics or {})}


def _prior_bounds(priors, samples):
    """Fraction of samples at a prior bound, for the priors that have edges."""
    fractions = {k: _bound_samples(priors[k], samples[k]) for k in priors}
    return {k: f for k, f in fractions.items() if f is not None}
