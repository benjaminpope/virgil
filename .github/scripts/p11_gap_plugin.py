"""P1.1 arm T only: print the best-versus-mirror ln Z gap of every
``aliases._labels_free`` call (pytest plugin, loaded with ``-p``). Wraps the
function from outside; no change to src/ or the tests."""

import sys

import numpy as onp

from virgil import aliases

_orig = aliases._labels_free


def _wrapped(result, settings, times, nats=aliases.LABELS_FREE_NATS):
    out = _orig(result, settings, times, nats)
    try:
        tol = (
            settings.min_distance_mas
            if settings.resolution_mas is None
            else aliases._LABELS_FREE_RES_FRACTION * settings.resolution_mas
        )
        live = [m for m in result.modes if onp.isfinite(m["log_z"])]
        live.sort(key=lambda m: -m["log_z"])
        best = aliases._track(onp.array(live[0]["x"]), settings.t_ref, times)
        rows = []
        for m in live[1:]:
            other = aliases._track(onp.array(m["x"]), settings.t_ref, times)
            d = float(onp.max(onp.hypot(*(best + other).T)))
            rows.append((live[0]["log_z"] - m["log_z"], d))
        mirrors = [g for g, d in rows if d <= tol]
        gap = min(mirrors) if mirrors else float("nan")
        print(
            f"TWINGAP verdict={out} gap_best_minus_mirror={gap:.4f} "
            f"limit={nats} n_modes={len(live)} mirror_found={bool(mirrors)} "
            f"tol_mas={tol:.4f} "
            f"all_gap_dist={[(round(g, 3), round(d, 3)) for g, d in rows]}",
            file=sys.stderr,
            flush=True,
        )
    except Exception as exc:  # never alter the run
        print(f"TWINGAP error {exc!r}", file=sys.stderr, flush=True)
    return out


aliases._labels_free = _wrapped
