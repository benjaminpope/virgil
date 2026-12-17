"""The structure of the noise-scale model: noise groups and the white problem.

Each dataset's covariance is ``Σ_g s_g² W_g`` (the *white part*, in noise
groups g) plus Gaussian nuisance components with stated widths, which never
scale. This module holds the groups (`NoiseGroups`) and splits a model's
residuals into the white residual and the nuisance columns (`white_problem`).
"""

from typing import NamedTuple

import jax
import jax.numpy as np
import numpy as onp

from .likelihood import (
    _gain_inputs,
    _prediction_and_errors,
    _whiten_phases,
)
from .observables import FluxSpectrum


class NoiseGroups(NamedTuple):
    """Noise groups over the data rows of a white residual vector.

    ``labels`` name the groups (never positions), ``rows[g]`` are group g's
    indices into the data rows (periodic-penalty rows are not data rows), and
    ``n[g]`` is its number of independent data. A group is a union of whole
    correlation units. They partition ``range(total)``.
    """

    labels: tuple
    rows: tuple
    n: tuple

    @property
    def total(self):
        """The number of data rows."""
        return int(sum(len(r) for r in self.rows))

    def check(self):
        """Raise a RuntimeError unless the groups partition the data rows
        and have unique labels."""
        if not len(self.labels) == len(self.rows) == len(self.n):
            raise RuntimeError("The noise groups' labels, rows and n differ.")
        if len(set(self.labels)) != len(self.labels):
            raise RuntimeError(f"Duplicate noise group labels {self.labels}.")
        rows = (
            onp.concatenate([onp.asarray(r, int) for r in self.rows])
            if self.rows
            else onp.zeros(0, int)
        )
        if not onp.array_equal(onp.sort(rows), onp.arange(rows.size)):
            raise RuntimeError(
                "The noise groups do not partition the data rows: "
                f"{rows.size} indices, {onp.unique(rows).size} distinct."
            )
        return self

    @classmethod
    def pooled(cls, groups):
        """One `NoiseGroups` over the concatenated data rows of several
        datasets: groups of the same label are joined."""
        merged, start = {}, 0
        for g in groups:
            g.check()
            for label, rows, n in zip(g.labels, g.rows, g.n, strict=True):
                rows_, n_ = merged.setdefault(label, ([], 0))
                rows_.append(onp.asarray(rows, int) + start)
                merged[label] = (rows_, n_ + n)
            start += g.total
        return cls(
            tuple(merged),
            tuple(onp.concatenate(r) for r, _ in merged.values()),
            tuple(n for _, n in merged.values()),
        ).check()


class WhiteProblem(NamedTuple):
    """``x`` is the white residual on the data rows at ``s = 1``. ``nuisance``
    maps a name to the `ArrowProblem` of a Gaussian component: ``"gains"``
    (which may span groups; its ``x`` covers the gain rows), ``"phi"`` (closure
    offsets) or an extras kind (a `FluxSpectrum` or `DifferentialPhase`).
    ``rows`` maps each name to its indices into ``x`` (``x[rows[k]]`` is
    ``nuisance[k].x``). ``groups`` is ``data.noise_groups("kind")``.
    """

    x: jax.Array
    nuisance: dict
    rows: dict
    groups: NoiseGroups


def white_problem(model, data, **noise):
    """Split ``model``'s residuals on one ``OIData`` into the white part and
    the Gaussian nuisance columns, as `NoiseGroups` and `ArrowProblem`s.

    ``**noise`` are the error terms of
    [`whitened_residuals`][virgil.likelihood.whitened_residuals].
    """
    prediction, errors, values, gain_terms, offset_terms = (
        _prediction_and_errors(model, data, noise)
    )
    resid = prediction - values
    n_vis = int(onp.size(data.vis))
    n_phi = int(onp.size(data.phi))
    nuisance, parts = {}, []
    if data.gains is not None:
        x_g, jac_g = _gain_inputs(data, prediction, resid, errors)
        gains = data.gains
        nuisance["gains"] = gains.marginal_problem(
            x_g, jac_g, gains.widths_for(gain_terms)
        )
    rows, pos = {}, 0

    def add(part):
        nonlocal pos
        parts.append(part)
        out = onp.arange(pos, pos + part.shape[0])
        pos += part.shape[0]
        return out

    vis_rows = add(resid[:n_vis] / errors[:n_vis])
    r, e = resid[n_vis : n_vis + n_phi], errors[n_vis : n_vis + n_phi]
    if data._phases_wrap and data.cp_noise is not None:
        x_phi = data.cp_noise.whiten(np.sin(r), e)[0]
        phi_rows = add(x_phi)
        if data.phase_offsets is not None:
            widths = data.phase_offsets.widths_for(offset_terms)
            nuisance["phi"] = data.phase_offsets.marginal_problem(
                data.cp_noise, x_phi, e, widths
            )
            rows["phi"] = phi_rows
    else:
        add(_whiten_phases(data, r, e)[0] if n_phi else r)
    gain_rows = [vis_rows]
    start = n_vis + n_phi
    for k, block in enumerate(data.extras):
        stop = start + int(onp.size(block.data()))
        if stop == start:
            continue
        if (
            data.gains is not None
            and data.gains.n_vis != n_vis
            and block.gain_legs()
        ):
            # The gains' columns (with the flux scale folded in) cover
            # these rows; the block's own would count them twice.
            gain_rows.append(add(resid[start:stop] / errors[start:stop]))
            start = stop
            continue
        args = (prediction[start:stop], values[start:stop])
        flux = isinstance(block, FluxSpectrum)
        if flux or (
            getattr(block, "prior_width", None) is not None
            or getattr(block, "modes", None) is not None
        ):
            if flux:
                args += (errors[start:stop],)
            problem = block.marginal_problem(*args)
            key = (
                block.kind
                if block.kind not in nuisance
                else f"{block.kind}#{k}"
            )
            nuisance[key] = problem
            rows[key] = add(problem.x)
        else:
            add(block.whiten(*args, errors[start:stop])[0])
        start = stop
    if "gains" in nuisance:
        rows["gains"] = onp.concatenate(gain_rows)
    x, groups = np.concatenate(parts), data.noise_groups("kind")
    if x.shape[0] != groups.total:
        raise RuntimeError(
            f"The white residual has {x.shape[0]} rows, but the noise groups "
            f"cover {groups.total}."
        )
    return WhiteProblem(x, nuisance, rows, groups)
