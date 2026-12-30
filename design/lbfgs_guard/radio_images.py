"""How far apart the two sides' ``radio_image_free_flux`` images are.

Saves the fit's info and fitted values, with the virgil on ``PYTHONPATH``::

    PYTHONPATH=src python design/lbfgs_guard/radio_images.py out.npz
    python design/lbfgs_guard/radio_images.py diff before.npz after.npz
"""

import sys
import warnings

import numpy as onp


def run(path):
    import compare

    warnings.simplefilter("ignore")
    result = compare.FITS["radio_image_free_flux"]()
    info = result.info
    print({k: info[k] for k in ("converged", "steps", "loss", "grad_norm")})
    print("ndata", sum(info["ndata"]), "gtol", compare.GTOL)
    onp.savez(path, **{k: onp.asarray(v) for k, v in result.values.items()})


def diff(before, after):
    a, b = onp.load(before), onp.load(after)
    for key in a.files:
        x, y = a[key], b[key]
        if x.ndim:  # log pixels: compare the sky they give
            x, y = (onp.exp(v) / onp.exp(v).sum() for v in (x, y))
        d = onp.abs(y - x)
        print(
            f"{key}: largest difference {d.max():.3g} of peak {x.max():.3g}; "
            f"summed |difference| / summed {d.sum() / onp.abs(x).sum():.3g}"
        )


if __name__ == "__main__":
    diff(*sys.argv[2:]) if sys.argv[1] == "diff" else run(sys.argv[1])
