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
        parts.append((f"extra[{k}]", block.kind, n, int(block.n_white), nu))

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
    penalty: jax.Array | None = None  # periodic-penalty rows, after the data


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
        x = resid[a:b] / errors[a:b]
        if k == 0:
            jac = gain_jacobian(data, prediction[a:b])
        elif (
            k > 1
            and data.gains.n_vis != n_vis
            and b > a
            and data.extras[k - 2].gain_legs()
        ):
            extra = data.extras[k - 2]
            jac = extra.gain_jacobian(prediction[a:b])
            if getattr(extra, "noise", None) is not None:
                reference = prediction[a:b] - resid[a:b]
                x = extra.whiten(prediction[a:b], reference, errors[a:b])[0]
        else:
            continue
        members.append(block.name)
        xs.append(x)
        jacs.append(jac / errors[a:b])
    return tuple(members), np.concatenate(xs), np.concatenate(jacs)


def gain_columns(data, jacobian, widths):
    """``(rows, local, spanning)`` of ``data.gains`` on `gain_inputs`' ``x``.

    A correlated block's columns are whitened as its residuals are, and its
    rows shrink to its independent combinations.
    """
    gains = data.gains
    local, spanning = gains._columns(jacobian, widths)
    n_vis, n_amp = layout(data)[0].data[1], gains.n_vis
    coupled = [
        b
        for b in data.extras
        if n_amp != n_vis and b.gain_legs() and b.data().size
    ]
    if all(getattr(b, "noise", None) is None for b in coupled):
        return gains.rows, local, spanning

    flat = local.reshape(-1, local.shape[-1])
    slot = np.arange(flat.shape[0])
    position = np.full(n_amp + 1, flat.shape[0]).at[gains.rows.reshape(-1)]
    position = position.set(slot)
    kept, start = [np.arange(n_vis)], n_vis
    for block in coupled:
        stop = start + block.data().size
        noise = getattr(block, "noise", None)
        if noise is None:
            kept.append(np.arange(start, stop))
        else:
            at = position[start:stop]
            own = flat.at[at].get(mode="fill", fill_value=0)
            flat = flat.at[at].set(noise.rotate(own), mode="drop")
            if spanning is not None:
                own = noise.rotate(spanning[start:stop])
                spanning = spanning.at[start:stop].set(own)
            kept.append(start + np.asarray(noise.slots))
        start = stop
    kept = np.concatenate(kept)
    new = np.full(n_amp + 1, kept.size).at[kept].set(np.arange(kept.size))
    spanning = None if spanning is None else spanning[kept]
    return new[gains.rows], flat.reshape(local.shape), spanning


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
    offsets, sigma = data.phase_offsets, errors
    if offsets is not None and offsets.scale_penalty:
        # Nominal widths keep the penalty's σ fixed when fitting
        # phi_offset_*.
        sigma = np.hypot(errors, offsets.marginal_std(offsets.widths))
    return WhiteBlock(x, white_errors, 2.0 * np.sin(0.5 * resid) ** 2 / sigma)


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
        columns = gain_columns(data, jac, gains.widths_for(gain_terms))
        nuisances["gains"] = Nuisance(coupled, x, *columns)

    blocks = {}
    for k, block in enumerate(table):
        a, b = block.data
        if block.name == "phi":
            blocks["phi"] = phase_block(data, resid[a:b], errors[a:b])
        # A coupled block is not marginalized here: the gains' columns (with
        # the flux scale folded in) cover its rows, and its own would count
        # them twice.
        elif k == 0 or (
            block.name in coupled
            and getattr(data.extras[k - 2], "noise", None) is None
        ):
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
