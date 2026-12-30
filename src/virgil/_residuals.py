"""The likelihood's rows, their order and whitening, written once (private)."""

from typing import NamedTuple

import jax
import jax.numpy as np
import numpy as onp


class BlockRows(NamedTuple):
    """Where one observable block sits; each pair is a ``(start, stop)``."""

    name: str  # "vis", "phi" or "extra[k]"
    kind: str  # "vis", "phi" or the extra block's kind
    data: tuple  # in the prediction and data vectors
    white: tuple  # in the white residual (no penalty rows)
    rows: tuple  # in whitened_residuals
    penalty: tuple | None  # the periodic penalty rows, part of ``rows``
    n_independent: int
    von_mises: bool  # uncorrelated wrapping phases


def layout(data):
    """A `BlockRows` for the visibilities, the phases and each extra block of
    ``data``, in order, empty blocks included. Static under ``jax.jit``."""
    n_vis, n_phi = int(onp.size(data.vis)), int(onp.size(data.phi))
    # Correlated closure phases: ``cp_noise.size`` independent combinations,
    # then one penalty row per phase.
    cp = data.cp_noise if data._phases_wrap else None
    n_cp = n_phi if cp is None else int(cp.size)
    # (name, kind, data rows, white rows, independent data)
    parts = [("vis", "vis", n_vis, n_vis, n_vis)]
    parts.append(("phi", "phi", n_phi, n_cp, n_cp))
    for k, block in enumerate(data.extras):
        n, nu = block.n_data, int(block.n_independent)
        parts.append((f"extra[{k}]", block.kind, n, n, nu))

    out, d, w, r = [], 0, 0, 0
    for name, kind, n_data, n_white, nu in parts:
        phase = name == "phi"
        n_penalty = n_phi if phase and cp is not None else 0
        stop = r + n_white + n_penalty
        out.append(
            BlockRows(
                name=name,
                kind=kind,
                data=(d, d + n_data),
                white=(w, w + n_white),
                rows=(r, stop),
                penalty=(r + n_white, stop) if n_penalty else None,
                n_independent=nu,
                von_mises=bool(
                    phase and n_phi and cp is None and data._phases_wrap
                ),
            )
        )
        d, w, r = d + n_data, w + n_white, stop
    return tuple(out)


def rows_by_kind(datasets, field="rows"):
    """``(rows, counts)``: dicts from each kind to its row indices, over
    ``datasets``, and to its number of independent data. ``field`` is
    ``"rows"`` (``whitened_residuals``) or ``"white"`` (no penalty rows)."""
    rows, counts, start = {}, {}, 0
    for data in datasets:
        table = layout(data)
        for block in table:
            a, b = getattr(block, field)
            if b > a:
                index = onp.arange(start + a, start + b)
                rows.setdefault(block.kind, []).append(index)
                counts[block.kind] = (
                    counts.get(block.kind, 0) + block.n_independent
                )
        stop = getattr(table[-1], field)[1]
        expected = data.n_residuals if field == "rows" else data.n_independent
        if stop != expected:
            what = "observable blocks" if field == "rows" else "noise groups"
            raise RuntimeError(
                f"The {what} have {stop} rows, but the data have {expected}."
            )
        start += stop
    return {k: onp.concatenate(v) for k, v in rows.items()}, counts


class Nuisance(NamedTuple):
    """A marginalized Gaussian nuisance: the blocks ``members``, whose white
    rows joined are ``x``, and the arguments of ``_linear.whiten_blocks``."""

    members: tuple
    x: jax.Array
    rows: jax.Array
    local: jax.Array
    spanning: jax.Array | None


class WhiteBlock(NamedTuple):
    """One block's data rows, whitened before any nuisance."""

    x: jax.Array
    errors: jax.Array  # Gaussian errors of ``x``
    penalty: tuple | None = None  # (2 sin²(Δ/2), σ, offset width or None)


def gain_jacobian(data, vis_prediction):
    """dObs/dlog|V| of the model's visibility observables."""
    if data.vis_mode == "v2":
        return 2.0 * vis_prediction
    if data.vis_mode == "amp":
        return vis_prediction
    return np.ones_like(vis_prediction)


def gain_inputs(data, prediction, resid, errors):
    """``(members, x, jacobian)``: the blocks ``data.gains`` couples, their
    normalized residuals and error-scaled Jacobians."""
    table = layout(data)
    n_vis = table[0].data[1]
    members, xs, jacs = [], [], []
    for k, block in enumerate(table):
        a, b = block.data
        if k == 0:
            jac = gain_jacobian(data, prediction[a:b])
        elif (
            k > 1
            and data.gains.n_vis != n_vis
            and b > a
            and data.extras[k - 2].gain_legs()
        ):
            jac = prediction[a:b]
        else:
            continue
        members.append(block.name)
        xs.append(resid[a:b] / errors[a:b])
        jacs.append(jac / errors[a:b])
    return tuple(members), np.concatenate(xs), np.concatenate(jacs)


def phase_block(data, resid, errors):
    """The `WhiteBlock` of the phase residuals ``resid``."""
    if not data._phases_wrap:
        return WhiteBlock(resid / errors, errors)
    if data.cp_noise is None:
        return WhiteBlock(2.0 * np.sin(0.5 * resid) / errors, errors)
    # Correlated closure phases mix their residuals, so each sign matters,
    # and a chord's sign flips under 2π. Whiten the (smooth, periodic) sines
    # and append the periodic penalty 2 sin²(Δ/2)/σ = (1 - cos Δ)/σ, which
    # removes the false minimum at Δ = π.
    x, white_errors = data.cp_noise.whiten(np.sin(resid), errors)
    offsets, width = data.phase_offsets, None
    if offsets is not None and offsets.scale_penalty:
        # Nominal widths keep the penalty's σ fixed when fitting
        # phi_offset_*.
        width = offsets.marginal_std(offsets.widths)
    penalty = (2.0 * np.sin(0.5 * resid) ** 2, errors, width)
    return WhiteBlock(x, white_errors, penalty)


def penalty_rows(penalty):
    """The periodic-penalty rows of ``WhiteBlock.penalty``."""
    chord2, sigma, width = penalty
    return chord2 / (sigma if width is None else np.hypot(sigma, width))


def white_blocks(
    data,
    prediction,
    reference,
    errors,
    gain_terms=None,
    offset_terms=None,
    whiten_extra=None,
):
    """``(blocks, nuisances)``: a `WhiteBlock` per block of `layout`, by name,
    and the `Nuisance` of the ``"gains"`` and of the closure offsets
    (``"phi"``), where ``data`` has them.

    ``whiten_extra(name, block, prediction, reference, errors)`` returns
    ``(x, errors)`` of an extra block the gains do not couple; by default the
    block's ``whiten``.
    """
    prediction, errors = np.asarray(prediction), np.asarray(errors)
    reference = np.asarray(reference)
    resid = prediction - reference
    table = layout(data)
    nuisances, coupled = {}, ()
    if data.gains is not None:
        gains = data.gains
        coupled, x, jac = gain_inputs(data, prediction, resid, errors)
        local, spanning = gains._columns(jac, gains.widths_for(gain_terms))
        nuisances["gains"] = Nuisance(coupled, x, gains.rows, local, spanning)

    blocks = {}
    for k, block in enumerate(table):
        a, b = block.data
        if block.name == "phi":
            blocks["phi"] = phase_block(data, resid[a:b], errors[a:b])
        elif k == 0 or block.name in coupled:
            blocks[block.name] = WhiteBlock(
                resid[a:b] / errors[a:b], errors[a:b]
            )
        else:
            extra = data.extras[k - 2]
            args = (prediction[a:b], reference[a:b], errors[a:b])
            white = (
                extra.whiten(*args)
                if whiten_extra is None
                else whiten_extra(block.name, extra, *args)
            )
            blocks[block.name] = WhiteBlock(*white)

    if table[1].penalty is not None and data.phase_offsets is not None:
        offsets, (a, b) = data.phase_offsets, table[1].data
        widths = offsets.widths_for(offset_terms)
        local, spanning = offsets._columns(data.cp_noise, errors[a:b], widths)
        nuisances["phi"] = Nuisance(
            ("phi",),
            blocks["phi"].x,
            np.asarray(offsets.rows),
            local,
            spanning,
        )
    return blocks, nuisances
