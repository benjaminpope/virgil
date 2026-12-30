"""The order of the likelihood's rows, written down once (private)."""

from typing import NamedTuple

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
        n, nu = int(onp.size(block.data())), int(block.n_independent)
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
