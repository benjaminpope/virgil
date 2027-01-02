"""Regularizers and helpers for image reconstruction.

An image fit is a call to [`fit`][virgil.fitting.fit] whose model contains an
[`Image`][virgil.models.Image], with a prior on its ``log_brightness``
(see :func:`image_priors`) and usually a regularizer, which adds a penalty
on the pixel fluxes ``b`` to the loss:

| Regularizer | Penalty | Least squares (LM)? | A prior density? |
| --- | --- | --- | --- |
| [`TSV`][virgil.imaging.TSV] | ``w Σ (Δx b)² + (Δy b)²`` | yes | no |
| [`TV`][virgil.imaging.TV] | ``w Σ √((Δx b)² + (Δy b)² + ε²)`` | no | no |
| [`MaxEntropy`][virgil.imaging.MaxEntropy] | ``w Σ b log(b / q)`` | no | no |
| [`Laplacian`][virgil.imaging.Laplacian] | ``w Σ (∇²b)²`` | yes | no |
| [`StarletL1`][virgil.imaging.StarletL1] | ``w Σ √(s² + ε²)`` over starlet details ``s`` | no | no |
| [`LogSum`][virgil.imaging.LogSum] | ``w Σ log(1 + b / (ε b̄))`` | no | no |
| [`Centroid`][virgil.imaging.Centroid] | ``½ |centroid / σ|²`` | yes | yes |

Differences ``Δ`` are between neighbouring pixels, with zeros beyond the
edges. TSV and the Laplacian favour smooth images, TV piecewise-flat ones,
maximum entropy images close to a default ``q``; ``StarletL1`` (an L1 norm
of the starlet coefficients; an L1 norm of the pixels is constant, since
they sum to one) and ``LogSum`` favour sparse ones, and ``LogSum`` is not
convex, so start it from a [`clean`][virgil.imaging.clean] model.
[`l_curve`][virgil.imaging.l_curve] sweeps the weight ``w``.

Regularizers cannot be combined with a model function that returns one
model per dataset: that raises a ``ValueError``. Put the penalty in the
priors, or fit with a single model.

Closure, kernel and DISCO phases do not fix an image's position: something
must (an analytic star at the origin, a [`Centroid`][virgil.imaging.Centroid]
prior, or a centred prior mean). [`diagnose`][virgil.imaging.diagnose]
checks a fit for this and other common pitfalls.
"""

import dataclasses
from functools import partial, reduce
import time
import types
import warnings

import equinox as eqx
import jax
import jax.numpy as np
import numpy as onp
import scipy.linalg
from jax.scipy.signal import fftconvolve
from jax.scipy.special import xlogy

from ._geometry import (
    fringe_scales,
    gaussian_smooth,
    pixel_offsets,
    rotate,
    smearing_scale,
)
from ._utils import FWHM_PER_SIGMA, _per_dataset, _reference, mas2rad
from ._deprecate import external_stacklevel
from ._precision import (
    cast_tree,
    off_limited_device,
    run_in,
    commit_float64,
    uncommit_limited,
)
from ._flat import _base, _flat_coordinate
from .angles import is_angle_vector
from .fitting import (
    _DIAG_PROBES,
    _EXACT_DIAG,
    _forward_summary,
    FitResult,
    _box,
    _float32_warned_once,
    _gn_diagonal,
    _gn_params_diagonal,
    _hessian_diagonal,
    _interval,
    NoLeastSquaresForm,
    _Objective,
    _projected_norm,
    _scalar,
    fit,
)
from .newton_cg import cg_solve_scaled, decrement_bounds, newton_cg
from ._residuals import rows_by_kind
from .spectra import Scaled, flux_at
from ._noise_scale import (
    NoiseGroups,
    WhiteProblem,
    closed_triangles,
    flat_basis,
    group_scales,
    warn_flipped_phases,
    white_problem,
)
from .likelihood import (
    noise_for,
    _whitened_errors_and_log_norm,
    build_model,
    whitened_residuals,
)
from .models import (
    _scene_images,
    Image,
    LinearImage,
    PointSource,
    Blurred,
    Rotated,
    SourceModel,
    System,
    _pixel_visibilities,
    circular_support,
    smeared_model,
)

__provisional__ = (
    "clean",
    "CleanResult",
    "DofDiscrepancy",
    "evidence_weights",
    "kkt_report",
    "newton_polish",
)

_HIGHEST = jax.lax.Precision.HIGHEST


def _as_list(data):
    return list(data) if isinstance(data, (list, tuple)) else [data]


class _ImageRegulariser(eqx.Module):
    """A penalty on the pixels of one Image, found at ``path`` in the model."""

    weight: float
    path: str | None = eqx.field(static=True)
    smoothed: bool = eqx.field(static=True, default=False)

    def pixels(self, model):
        """The pixels penalized: the raw ``brightness``, or, with the
        ``smoothed`` option, the Image's ``smoothed()`` pixels (MPoL's
        convention), floored at the smallest positive float: FFT round-off
        leaves tiny negatives, and an exact zero would give NaN gradients in
        ``xlogy``."""
        image = self.image(model)
        linear = isinstance(image, LinearImage)
        if not self.smoothed:
            return image.regularized_pixels if linear else image.brightness
        if image.blur_fwhm_mas is not None:
            warnings.warn(
                "smoothed=True penalizes the blurred image, so the base "
                "image is unregularized unless another regularizer "
                "penalizes the raw pixels (MPoL's convention).",
                UserWarning,
                stacklevel=external_stacklevel(),
            )
        if linear:
            b = image.regularized_pixels
            if image.blur_fwhm_mas is not None:
                b = gaussian_smooth(
                    b, image.blur_fwhm_mas / image.pixel_scale_mas
                )
        else:
            b = image.smoothed()
        return np.maximum(b, np.finfo(b.dtype).tiny)

    def image(self, model):
        """The regularized [`Image`][virgil.models.Image] in ``model``."""
        model = model.resolved()
        image = model if self.path is None else model.get(self.path)
        if not isinstance(image, (Image, LinearImage)):
            raise TypeError(
                f"{type(self).__name__}(path={self.path!r}) found a "
                f"{type(image).__name__}, not an Image or LinearImage."
            )
        return image

    probabilistic = False

    def certify(self, problem, z):
        """The Level 1 verdict at ``z``, the hook ``fit`` calls at the end of a
        round (see `kkt_report`); ``None`` where the problem has no image."""
        return _certificate(problem, z)

    beam_mas: float = eqx.field(static=True, default=None)

    def _scale(self, model, b):
        """``p / B`` and the flux ``Σ b``, for the normalized penalties."""
        image = self.image(model)
        # The reference flux is fixed, so the penalty stays convex in a
        # linear image: ``b`` is already in units of it.
        flux = 1.0 if isinstance(image, LinearImage) else np.sum(b)
        return image.pixel_scale_mas / self.beam_mas, flux


def _differences(b):
    """Steps between neighbouring pixels along rows and columns.

    The image is padded with a ring of zeros, so the steps into and out of
    the image at every edge count. Both arrays have shape ``(N + 1, M + 1)``
    and line up, pixel by pixel, for total variation.
    """
    padded = np.pad(b, 1)
    dx = padded[:-1, 1:] - padded[:-1, :-1]
    dy = padded[1:, :-1] - padded[:-1, :-1]
    return dx, dy


class TSV(_ImageRegulariser):
    """Total squared variation: ``weight * Σ((Δx b)² + (Δy b)²) / (F² (p/B)⁴)``.

    A quadratic smoothness penalty, so it can be fitted by Levenberg–Marquardt
    (Kuramochi et al. 2018, ApJ 858, 56). ``F`` is the image's flux (1), ``p``
    its pixel scale and ``B`` the beam, so the weight is dimensionless and the
    same at any grid size or flux. Source: eht-imaging ``stv2`` (Chael et al.
    2018), ``norm_reg=True``.

    Parameters
    ----------
    weight : float
        Strength of the penalty, relative to a unit-sum image over ``B``.
    path : str, optional
        Path of the Image in the model (e.g. ``"env"``); ``None`` if the model
        is the Image itself.
    smoothed : bool, optional
        Penalize the Image's ``smoothed()`` pixels (see ``blur_fwhm_mas``)
        instead of the raw ones. Default ``False``.
    beam_mas : float
        The beam ``B`` in mas, a fixed angular scale (eht-imaging's
        ``beam_size``); required. ``B = p`` gives the old unnormalized weight.
    n_data : float, optional
        Multiplies the weight (default 1). eht-imaging's data terms are means,
        ``χ²/N`` (``chisq_vis``, imager_utils.py:453), virgil's ½χ² is a sum,
        so eht-imaging's weight ``β`` with data weight ``α`` is
        ``weight=β, n_data=N/(2α)`` for ``N`` real data.
    """

    def __init__(
        self, weight, path=None, smoothed=False, *, beam_mas, n_data=1.0
    ):
        self.weight = np.asarray(weight * n_data, dtype=float)
        self.path = path
        self.smoothed = bool(smoothed)
        self.beam_mas = beam_mas

    def residuals(self, model):
        b = self.pixels(model)
        ratio, flux = self._scale(model, b)
        dx, dy = _differences(b)
        norm = flux**2 * ratio**4
        return np.sqrt(2.0 * self.weight / norm) * np.concatenate(
            [np.ravel(dx), np.ravel(dy)]
        )

    def value(self, model):
        return 0.5 * np.sum(self.residuals(model) ** 2)


class TV(_ImageRegulariser):
    """Total variation: ``weight * Σ √((Δx b)² + (Δy b)² + ε²) / (F p/B)``.

    Favours piecewise-flat images with sharp edges (Rudin, Osher & Fatemi 1992,
    Physica D 60, 259). ``ε`` makes it differentiable where the image is flat.
    It is averaged over the four flips of the image, so it does not depend on
    which neighbour each forward difference pairs a pixel with. It is not
    isotropic: a sharp edge along a diagonal costs about a fifth more per unit
    length than one along a pixel axis. ``F``, ``p`` and ``B`` are the flux,
    pixel scale and beam, so the weight is dimensionless and independent of
    grid size and flux. Source: eht-imaging ``stv`` (Chael et al. 2018),
    ``norm_reg=True``.

    Parameters
    ----------
    weight : float
        Strength of the penalty, relative to a unit-sum image over ``B``.
    epsilon : float, optional
        Smoothing scale, as a fraction of the mean pixel flux (default 1e-2).
    path : str, optional
        Path of the Image in the model.
    smoothed : bool, optional
        Penalize the Image's ``smoothed()`` pixels instead of the raw ones
        (default ``False``).
    beam_mas : float
        The beam ``B`` in mas, a fixed angular scale (eht-imaging's
        ``beam_size``); required. ``B = p`` gives the old unnormalized weight.
    n_data : float, optional
        Multiplies the weight (default 1). eht-imaging's data terms are means,
        ``χ²/N`` (``chisq_vis``, imager_utils.py:453), virgil's ½χ² is a sum,
        so eht-imaging's weight ``β`` with data weight ``α`` is
        ``weight=β, n_data=N/(2α)`` for ``N`` real data.
    """

    epsilon: float

    def __init__(
        self,
        weight,
        epsilon=1e-2,
        path=None,
        smoothed=False,
        *,
        beam_mas,
        n_data=1.0,
    ):
        self.weight = np.asarray(weight * n_data, dtype=float)
        self.epsilon = np.asarray(epsilon, dtype=float)
        self.path = path
        self.smoothed = bool(smoothed)
        self.beam_mas = beam_mas

    def value(self, model):
        b = self.pixels(model)
        ratio, flux = self._scale(model, b)
        eps = self.epsilon * flux / b.size

        def total(image):
            dx, dy = _differences(image)
            return np.sum(np.sqrt(dx**2 + dy**2 + eps**2))

        # Forward differences pair each step with a preferred neighbour;
        # averaging over the four flips of the image removes that bias.
        flips = [b, b[::-1], b[:, ::-1], b[::-1, ::-1]]
        return (
            self.weight * sum(total(f) for f in flips) / 4.0 / (flux * ratio)
        )


class MaxEntropy(_ImageRegulariser):
    """Maximum entropy: ``weight * Σ b log(b / q)``, with ``b`` and ``q`` unit-sum.

    The relative entropy of the image with respect to a default image ``q``
    (Skilling & Bryan 1984, MNRAS 211, 111; BSMEM, Baron & Young 2008). On a
    [`LinearImage`][virgil.models.LinearImage], ``b`` is in units of its
    reference flux and the penalty is Skilling's ``Σ b log(b / q) - b + q``.
    Source: Skilling (1989), [references](../references.md#skilling1989).

    Parameters
    ----------
    weight : float
        Strength of the penalty.
    prior : array-like, optional
        The default image ``q``, with the image's shape and positive where the
        image's support is; normalized here. Default: flat over the support.
    path : str, optional
        Path of the Image in the model.
    smoothed : bool, optional
        Penalize the Image's ``smoothed()`` pixels instead of the raw ones
        (default ``False``).
    """

    prior: object
    prefers_lbfgs = True  # LM converges in float64 only: see ``fit``

    def __init__(self, weight, prior=None, path=None, smoothed=False):
        self.weight = np.asarray(weight, dtype=float)
        self.prior = None if prior is None else np.asarray(prior)
        self.path = path
        self.smoothed = bool(smoothed)

    def _brightness_and_default(self, model):
        """The unit-sum image ``b`` and the default ``q`` (0 outside a support)."""
        image = self.image(model)
        if isinstance(image, LinearImage) and image.parametrization != "sqrt":
            raise TypeError(
                "MaxEntropy on a linear LinearImage needs a positive lower "
                "bound on the pixels; use parametrization='sqrt'."
            )
        b = self.pixels(model)
        if self.prior is None:
            # Smoothing spreads flux beyond the support: flat over all pixels.
            inside = (
                np.ones(b.shape, bool)
                if image.support is None or self.smoothed
                else image.support
            )
            q = inside / np.sum(inside)
        else:
            q = np.asarray(self.prior) / np.sum(self.prior)
        return b, q

    def check_start(self, model, priors):
        """Refuse a fit that starts with a square-root pixel at exactly 0: its
        gradient is 0 there, so the fit cannot move it. Not checked where the
        start is traced (``fit`` under ``jit`` or ``vmap``)."""
        image = self.image(model)
        name = f"{self.path}.pixels" if self.path else "pixels"
        if (
            not isinstance(image, LinearImage)
            or image.parametrization != "sqrt"
            or name not in priors
            or isinstance(image.pixels, jax.core.Tracer)
        ):
            return
        empty = onp.asarray(image.pixels) == 0.0
        if image.support is not None:
            empty &= onp.asarray(image.support, bool)
        if self.prior is not None:
            empty &= onp.asarray(self.prior) > 0.0
        if empty.any():
            raise ValueError(
                f"{name!r} starts with {empty.sum()} empty pixel(s): at zero "
                "flux a square-root pixel has no gradient, so the fit cannot "
                "move it. Start from a small positive value, or leave the "
                "pixel out with a support."
            )

    def value(self, model):
        b, q = self._brightness_and_default(model)
        # 0 ln 0 = 0, and an empty pixel passes no gradient (ln 0 gives NaN)
        inside = b > 0.0
        safe = np.where(inside, b, 1.0)
        value = np.sum(xlogy(b, safe) - xlogy(b, np.where(inside, q, 1.0)))
        if isinstance(self.image(model), LinearImage):
            # Skilling's form, ``Σ b ln(b/q) - b + q``, for unnormalized b
            # (reference-flux units, ``q`` unit-sum).
            value = value + 1.0 - np.sum(b)
        return self.weight * value

    def residuals(self, model):
        """Residuals ``r`` with ``value = 0.5 Σ r²`` (``b`` and ``q`` sum to 1):
        ``r = t √(2 w q φ(t))`` for ``t = (b - q) / q`` and
        ``φ(t) = ((1 + t) ln(1 + t) - t) / t²``, so that the entropy can be
        fitted by Levenberg–Marquardt. Where ``b`` is 0, the limit
        ``-√(2 w q)``."""
        b, q = self._brightness_and_default(model)
        inside = b > 0.0
        # the limit at b = 0; none where the default is 0 too (off the support)
        lit = np.where(q > 0.0, q, 1.0)
        empty = np.where(q > 0.0, -np.sqrt(2.0 * self.weight * lit), 0.0)
        q = np.where(inside, q, 1.0)
        t = np.where(inside, (b - q) / q, 0.5)
        small = np.abs(t) < 1e-2
        ts = np.where(small, 1.0, t)  # the series covers the small ones
        phi = np.where(
            small,
            0.5 - t / 6.0 + t**2 / 12.0 - t**3 / 20.0,
            ((1.0 + ts) * np.log1p(ts) - ts) / ts**2,
        )
        r = t * np.sqrt(2.0 * self.weight * q * phi)
        return np.ravel(np.where(inside, r, empty))

    def metric_rows(self, model):
        """Rows whose JᵀJ is the curvature ``w b`` of the entropy in
        ``ln b`` (the Skilling–Bryan metric): a positive Gauss–Newton form.
        In the Image's softmax logits its diagonal is ``w b (1 - b)``."""
        b = self.pixels(model)
        return np.ravel(2.0 * np.sqrt(self.weight * np.maximum(b, 1e-30)))


class Laplacian(_ImageRegulariser):
    """Squared Laplacian: ``weight * Σ (∇²b)²``.

    ``∇²b`` is the five-point Laplacian, with zeros beyond the edges. A
    quadratic penalty on curvature, smoother than TSV, so it can be fitted by
    Levenberg–Marquardt (Thiébaut & Young 2017).

    Parameters
    ----------
    weight : float
        Strength of the penalty.
    path : str, optional
        Path of the Image in the model.
    smoothed : bool, optional
        Penalize the Image's ``smoothed()`` pixels instead of the raw ones
        (default ``False``).
    """

    def __init__(self, weight, path=None, smoothed=False):
        self.weight = np.asarray(weight, dtype=float)
        self.path = path
        self.smoothed = bool(smoothed)

    def residuals(self, model):
        padded = np.pad(self.pixels(model), 2)
        laplacian = (
            padded[:-2, 1:-1]
            + padded[2:, 1:-1]
            + padded[1:-1, :-2]
            + padded[1:-1, 2:]
            - 4.0 * padded[1:-1, 1:-1]
        )
        return np.sqrt(2.0 * self.weight) * np.ravel(laplacian)

    def value(self, model):
        return 0.5 * np.sum(self.residuals(model) ** 2)


_B3_SPLINE = (1 / 16, 4 / 16, 6 / 16, 4 / 16, 1 / 16)


def starlet(image, scales=4):
    """The starlet (isotropic undecimated wavelet) transform of an image.

    The à-trous algorithm with a B3-spline kernel (Starck, Murtagh & Fadili
    2010): the image is smoothed ``scales`` times with the kernel's taps twice
    as far apart each time, and each detail plane is the difference between
    successive smoothings. Plane ``j`` holds structure about ``2**j`` pixels
    across. Beyond the edges the image is zero.

    Parameters
    ----------
    image : array-like, shape (ny, nx)
        The image.
    scales : int, optional
        Number of detail planes (default 4).

    Returns
    -------
    details : jax.Array, shape (scales, ny, nx)
        The detail planes, finest first.
    coarse : jax.Array, shape (ny, nx)
        What is left after the last smoothing; ``details.sum(0) + coarse`` is
        the image.
    """
    if int(scales) != scales or scales < 1:
        raise ValueError(f"scales must be a positive integer, not {scales}.")
    smooth = np.asarray(image)
    details = []
    for j in range(int(scales)):
        # B3-spline smoothing with the taps 2**j pixels apart, one axis at a time.
        step = 2**j
        smoother = smooth
        for axis in (0, 1):
            n = smoother.shape[axis]
            width = [(0, 0), (0, 0)]
            width[axis] = (2 * step, 2 * step)
            padded = np.pad(smoother, width)
            smoother = sum(
                tap
                * jax.lax.slice_in_dim(padded, k * step, k * step + n, 1, axis)
                for k, tap in enumerate(_B3_SPLINE)
            )
        details.append(smooth - smoother)
        smooth = smoother
    return np.stack(details), smooth


class StarletL1(_ImageRegulariser):
    """L1 norm of the starlet details: ``weight * Σ √(s² + ε²)``.

    ``s`` are the detail coefficients of [`starlet`][virgil.imaging.starlet] at
    every scale. An L1 norm favours few non-zero coefficients, so the image is
    built from few compact structures of any size (Honma et al. 2014, PASJ 66,
    95). The coarse plane, which carries the flux, is not penalized.

    Parameters
    ----------
    weight : float
        Strength of the penalty.
    scales : int, optional
        Number of detail planes (default 4); the largest holds structure about
        ``2**(scales - 1)`` pixels across.
    epsilon : float, optional
        Smoothing scale, as a fraction of the mean pixel flux (default 1e-2).
    path : str, optional
        Path of the Image in the model.
    smoothed : bool, optional
        Penalize the Image's ``smoothed()`` pixels instead of the raw ones
        (default ``False``).
    """

    scales: int = eqx.field(static=True)
    epsilon: float

    def __init__(
        self, weight, scales=4, epsilon=1e-2, path=None, smoothed=False
    ):
        if int(scales) != scales or scales < 1:
            raise ValueError(
                f"scales must be a positive integer, not {scales}."
            )
        self.weight = np.asarray(weight, dtype=float)
        self.scales = int(scales)
        self.epsilon = np.asarray(epsilon, dtype=float)
        self.path = path
        self.smoothed = bool(smoothed)

    def value(self, model):
        b = self.pixels(model)
        details, _ = starlet(b, self.scales)
        eps = self.epsilon / b.size
        return self.weight * np.sum(np.sqrt(details**2 + eps**2))


class LogSum(_ImageRegulariser):
    """Log-sum sparsity: ``weight * Σ log(1 + b / (ε b̄))``.

    ``b̄`` is the mean pixel flux over the support. As ``ε → 0`` the penalty
    counts the bright pixels: a smooth surrogate for the L0 "norm" of SQUEEZE
    (Candès, Wakin & Boyd 2008; Baron, Monnier & Kloppenburg 2010). It is not
    convex, so start the fit from a good image, and sweep its weight with
    ``l_curve(..., warm_start=False)``: pixels a strong weight has driven dark
    cannot recover in the weaker fits that follow.

    Parameters
    ----------
    weight : float
        Strength of the penalty.
    epsilon : float, optional
        The flux, as a fraction of the mean pixel flux, at which a pixel starts
        to count (default 1e-2).
    path : str, optional
        Path of the Image in the model.
    smoothed : bool, optional
        Penalize the Image's ``smoothed()`` pixels instead of the raw ones
        (default ``False``).
    """

    epsilon: float

    def __init__(self, weight, epsilon=1e-2, path=None, smoothed=False):
        self.weight = np.asarray(weight, dtype=float)
        self.epsilon = np.asarray(epsilon, dtype=float)
        self.path = path
        self.smoothed = bool(smoothed)

    def value(self, model):
        image = self.image(model)
        b = self.pixels(model)
        n = (
            b.size
            if image.support is None or self.smoothed
            else np.sum(image.support)
        )
        return self.weight * np.sum(np.log1p(b * n / self.epsilon))


class Centroid(_ImageRegulariser):
    """A Gaussian prior centring an Image's flux on the origin.

    The penalty is ``½ |c / sigma_mas|²``, where ``c`` is the flux-weighted
    centroid of the Image on the sky, including its ``dra``/``ddec``. This
    is a genuine prior density, so it may be used when sampling.

    Parameters
    ----------
    sigma_mas : float
        Standard deviation of the centroid, in milliarcseconds.
    path : str, optional
        Path of the Image in the model.
    """

    sigma_mas: float
    probabilistic = True

    def __init__(self, sigma_mas, path=None):
        self.weight = 1.0
        self.sigma_mas = np.asarray(sigma_mas, dtype=float)
        self.path = path

    def centroid(self, model, grid=None):
        """The Image's flux-weighted centroid ``(dra, ddec)`` in mas.

        ``grid`` is the angle an Image with ``rotation_deg="grid"`` takes.
        """
        image = self.image(model)
        b = image.brightness
        nrow, ncol = b.shape
        x = np.matmul(
            np.sum(b, axis=0),
            pixel_offsets(ncol, image.pixel_scale_mas),
            precision=_HIGHEST,
        )
        y = np.matmul(
            np.sum(b, axis=1),
            pixel_offsets(nrow, image.pixel_scale_mas),
            precision=_HIGHEST,
        )
        frame = image._numeric_frame() if grid is None else image.rotation_deg
        x, y = rotate(x, y, grid if frame == "grid" else frame)
        return np.stack([x + image.dra, y + image.ddec])

    def residuals(self, model):
        return self.centroid(model) / self.sigma_mas

    def value(self, model):
        return 0.5 * np.sum(self.residuals(model) ** 2)


def image_priors(scene):
    """Priors on the log-brightness of every Image in a scene.

    A [`LinearImage`][virgil.models.LinearImage] gets a flat prior on its
    ``pixels`` instead; linear ones need ``fit(method="lbfgsb")``, which
    bounds them at zero.

    Returns a priors dict for [`fit`][virgil.fitting.fit]. An Image with
    a plain log-brightness array gets a flat prior,
    ``{"env.log_brightness": ImproperUniform(...)}``, so that its pixels are
    constrained only by the data and the regularizers. An Image with a
    [`GaussianField`][virgil.fields.GaussianField] gets standard-normal
    priors on the field's latents, ``{"env.log_brightness.latent":
    Normal(0, 1)}``: the Gaussian-process prior, which needs no regularizer.
    A scene with several such Images (a compact and an extended component,
    say) gets one prior per Image.
    Add priors for any other free parameters (fluxes, offsets) to the dict.
    """
    import numpyro.distributions as dist

    priors = {}
    for prefix, image in _scene_images(scene, kinds=(Image, LinearImage)):
        if isinstance(image, LinearImage):
            priors[prefix + "pixels"] = dist.ImproperUniform(
                dist.constraints.real, (), event_shape=image.pixels.shape
            )
            continue
        shape = image.log_brightness.shape
        if _whitened_field(image.log_brightness):
            priors[prefix + "log_brightness.latent"] = dist.Normal(
                np.zeros(shape), 1.0
            ).to_event(len(shape))
        else:
            priors[prefix + "log_brightness"] = dist.ImproperUniform(
                dist.constraints.real, (), event_shape=shape
            )
    if not priors:
        raise ValueError("The scene contains no Image.")
    return priors


def nyquist_pixel_scale(data):
    """The largest pixel scale (mas) that samples the data's finest fringes.

    That is λ / (2 B) for the longest baseline B in units of wavelength,
    over the unflagged samples of ``data`` (an OIData or a sequence of
    them; see [`OIData.unflagged`][virgil.oidata.OIData.unflagged]). A
    flagged sample carries no signal, so its baseline does not count.
    Reconstructions normally use pixels 2–4 times smaller.
    """
    return 0.5 * fringe_scales(data)[0]


def field_of_view(data, largest_mas=500.0, *, aperture_mas=None):
    """The largest field of view (mas) that the data measure.

    The smallest of ``largest_mas`` (a cap you choose, 500 by default); the
    interferometric field, the largest λ / B over the unflagged samples with a
    non-zero baseline B (structure larger than that is not measured, and on a
    uv lattice a larger field would alias); the bandwidth-smearing field
    R λ / B_max, when the data carry channel widths (see
    [`smeared_model`][virgil.models.smeared_model]); and ``aperture_mas``, if
    given, the field of a single telescope, about λ / D. A ceiling, not a
    recommended size: [`image_field`][virgil.imaging.image_field] sizes an
    image from the data and uses it as the limit. Flagged samples are left out
    (see [`OIData.unflagged`][virgil.oidata.OIData.unflagged]).
    """
    ceiling = min(float(largest_mas), fringe_scales(data)[1])
    ceiling = min(ceiling, smearing_scale(data))
    if aperture_mas is not None:
        ceiling = min(ceiling, float(aperture_mas))
    return ceiling


def second_moment_fwhm(data, v2_min=0.3):
    """The FWHM (mas) of the Gaussian that the short baselines see.

    A circular Gaussian of FWHM θ has ``-ln V² = π² θ² ρ² / (2 ln 2)`` (ρ = B /
    λ, cycles per radian), and any normalized source has this form to second
    order in ρ. It is fitted by weighted least squares on the unflagged samples
    with ``V² ≥ v2_min``, needing no image and no fit. It is the rms width of
    the whole source, a star included, so it is meaningless when a bright
    unresolved component (flux fraction above about 0.55) keeps V² above
    ``v2_min`` on every baseline: use
    [`envelope_fwhm`][virgil.imaging.envelope_fwhm] there.

    Parameters
    ----------
    data : OIData or sequence of OIData
        Data with visibility amplitudes (V², |V| or log |V|); projected
        (kernel, DISCO) observables and phase-only data have none.
    v2_min : float, optional
        The smallest V² to use, 0.3 by default.

    Returns
    -------
    float or None
        The FWHM in mas: zero if V² does not fall with ρ (an unresolved
        source), and ``None`` if fewer than two unflagged samples have
        ``V² ≥ v2_min``.
    """
    observations = _as_list(data)
    parts = []
    for d in observations:
        # Spatial frequency (cycles per radian), V² and error of the
        # unflagged visibilities; nothing for data without amplitudes of
        # their own.
        if (
            d.vis_encoding != "split"
            or d.vis_mat is not None
            or d.uv_grid is not None
            or onp.size(d.vis) == 0
        ):
            continue
        amplitude = onp.asarray(d.vis, float)
        error = onp.asarray(d.d_vis, float)
        if d.vis_mode == "v2":
            part_v2, part_sigma = amplitude, error
        elif d.vis_mode == "logamp":
            part_v2 = onp.exp(2.0 * amplitude)
            part_sigma = 2.0 * part_v2 * error
        else:
            part_v2 = amplitude**2
            part_sigma = 2.0 * onp.abs(amplitude) * error
        u = onp.ravel(onp.asarray(d.u, float))
        v = onp.ravel(onp.asarray(d.v, float))
        wavel = onp.broadcast_to(
            onp.ravel(onp.asarray(d.wavel, float)), u.shape
        )
        part_rho = onp.hypot(u, v) / wavel
        if d.vis_index is not None:
            part_rho = part_rho[onp.asarray(d.vis_index)]
        parts.append((part_rho, part_v2, part_sigma))
    if not parts:
        return None
    rho, v2, sigma = (onp.concatenate(x) for x in zip(*parts))
    use = onp.isfinite(v2) & onp.isfinite(sigma) & (v2 >= v2_min) & (rho > 0)
    if use.sum() < 2:
        return None
    rho, v2, sigma = rho[use], v2[use], sigma[use]
    y = -onp.log(v2)
    weight = (v2 / onp.maximum(sigma, 1e-12)) ** 2
    slope = onp.sum(weight * rho**2 * y) / onp.sum(weight * rho**4)
    if not slope > 0:
        return 0.0
    theta = onp.sqrt(2.0 * onp.log(2.0) * slope) / onp.pi
    return float(theta / mas2rad)


def image_field(
    data,
    fwhm_mas=None,
    *,
    field_fwhms=6.0,
    inner_elements=4.0,
    aperture_mas=None,
    largest_mas=500.0,
):
    """The width (mas) of an image field that suits the data.

    The field is ``field_fwhms × fwhm_mas`` (without ``fwhm_mas``, the
    [`second_moment_fwhm`][virgil.imaging.second_moment_fwhm]; with no
    visibility amplitudes to measure it, the ceiling), clipped to a floor of
    ``inner_elements × λ / (2 B_max)`` and a ceiling of
    [`field_of_view`][virgil.imaging.field_of_view] on the unflagged baselines
    (the ceiling wins if they cross).

    Parameters
    ----------
    data : OIData or sequence of OIData
        The data.
    fwhm_mas : float, optional
        The FWHM of the source in mas, to override the one from the
        visibilities.
    field_fwhms : float, optional
        The field in FWHMs of the source (6 by default; 3 to 8 are reasonable).
        A larger field spends pixels on empty sky, where flux can scatter in
        islands.
    inner_elements : float, optional
        The floor, in resolution elements λ / (2 B_max) (4 by default).
    aperture_mas : float, optional
        A telescope's field of view, as a further ceiling.
    largest_mas : float, optional
        A cap on the ceiling (500 by default, as for ``field_of_view``).

    Returns
    -------
    float
        The field in mas.
    """
    ceiling = field_of_view(
        data, largest_mas=largest_mas, aperture_mas=aperture_mas
    )
    if fwhm_mas is None:
        fwhm_mas = second_moment_fwhm(data)
    wanted = ceiling if fwhm_mas is None else field_fwhms * float(fwhm_mas)
    floor = inner_elements * nyquist_pixel_scale(data)
    return float(min(ceiling, max(floor, wanted)))


# Samples per chunk in ``dirty_image``: ~16 MB per complex128 phase matrix at
# npix = 256.
_DIRTY_BATCH = 4096


def _grid_rotation(observations, rotation_deg="grid"):
    """The pixel grid's rotation: ``rotation_deg``, or for ``"grid"`` that of
    the data's uv lattice (0 when they have none, or lattices that differ).
    """
    if not isinstance(rotation_deg, str):
        return float(rotation_deg)
    if rotation_deg != "grid":
        raise ValueError(
            f"rotation_deg must be a number or 'grid', not {rotation_deg!r}."
        )
    angles = [
        float(d.uv_grid.rotation_deg)
        for d in observations
        if getattr(d, "uv_grid", None) is not None
    ]
    if angles and max(angles) - min(angles) < 1e-9:
        return angles[0]
    return 0.0


def _complex_visibilities(d):
    """Whether ``d`` has complex visibilities: AMIGO DISCO data, or amplitudes
    with absolute phases for every sample (linear in the image's flux)."""
    return d.vis_encoding == "mixed_log_complex" or (
        d.vis_encoding == "split"
        and not d.cp_flag
        and d.phi_mat is None
        and d.vis_mat is None
        and d.vis_index is None
        and d.phi_index is None
    )


def dirty_image(
    data, npix, pixel_scale_mas, flux_ratio=None, rotation_deg=0.0
):
    """The dirty image: direct synthesis of the visibilities, unregularized.

    ``I(x) = Σ_k w_k Re[V_k exp(+2πi u_k · x)] / Σ_k w_k``, with uniform weights
    on the informed samples: the image convolved with the dirty beam, plus
    noise; it peaks at one for a lone point source. For AMIGO DISCO data the
    visibilities are the least-squares estimate from the modes, with |V| = 1 on
    average on the shortest baselines (the modes are blind to the total flux).

    Parameters
    ----------
    data : OIData or sequence of OIData
        The data; closure phases alone cannot make a dirty image
        (``ValueError``).
    npix : int
        Number of pixels on a side.
    pixel_scale_mas : float
        Pixel size in mas.
    flux_ratio : float, optional
        Flux of extended emission relative to a star at the origin: the
        best-fitting point source at the origin is subtracted and the image
        scaled by ``(1 + flux_ratio) / flux_ratio``, so the map shows the
        emission alone.
    rotation_deg : float or "grid", optional
        Position angle of the grid's "up" axis (default 0, North up), as for
        [`Image`][virgil.models.Image]; ``"grid"`` takes the data's uv lattice.

    Returns
    -------
    jax.Array, shape (npix, npix)
        In the orientation of [`render`][virgil.models.SourceModel.render]
        (East left, North up) turned by ``rotation_deg``: the pixel grid's
        frame. It has negative sidelobes.
    """
    observations = _as_list(data)
    rotation_deg = _grid_rotation(observations, rotation_deg)
    offsets = onp.asarray(pixel_offsets(int(npix), float(pixel_scale_mas)))
    image, total = onp.zeros((int(npix), int(npix))), 0.0
    for d in observations:
        # Visibility estimates at the uv samples and their 0/1 weights: the
        # least-squares estimate from the modes for DISCO data, the
        # visibilities themselves for amplitudes with absolute phases.
        if d.vis_encoding == "mixed_log_complex":
            sigma = onp.asarray(d.d_vis)[:, None]
            operator = onp.concatenate(
                [onp.asarray(d.vis_mat), onp.asarray(d.phi_mat)], axis=1
            )
            logv = onp.linalg.lstsq(
                operator / sigma, onp.asarray(d.vis) / sigma[:, 0], rcond=1e-8
            )[0]
            n = operator.shape[1] // 2
            information = onp.sum((operator / sigma) ** 2, axis=0)
            informed = (
                information[:n] + information[n:]
            ) > 1e-3 * information.max()
            # The modes are blind to the total flux, so the log-amplitudes
            # have an arbitrary offset: fix it so that |V| = 1 on average on
            # the shortest informed baselines, as for any normalized source.
            rho = onp.hypot(onp.asarray(d.u), onp.asarray(d.v))[informed]
            shortest = rho <= onp.quantile(rho, 0.1)
            logv[:n] -= onp.mean(logv[:n][informed][shortest])
            vis = onp.exp(logv[:n] + 1j * logv[n:])
            weight = informed.astype(float)
        elif _complex_visibilities(d):
            amplitude = onp.asarray(d.vis)
            if d.vis_mode == "v2":
                amplitude = onp.sqrt(onp.maximum(amplitude, 0.0))
            elif d.vis_mode == "logamp":
                amplitude = onp.exp(amplitude)
            vis = amplitude * onp.exp(1j * onp.asarray(d.phi))
            weight = onp.ones(vis.size)
        else:
            raise ValueError(
                "A dirty image needs complex visibilities: AMIGO DISCO data, "
                "or amplitudes with absolute phases for every sample (closure "
                "phases do not give the phases, and visibility-only data have "
                "none)."
            )
        if flux_ratio is not None:
            star = onp.sum(weight * onp.real(vis)) / onp.sum(weight)
            vis = (vis - star) * (1.0 + flux_ratio) / flux_ratio
        fu = onp.ravel(onp.asarray(d.u / d.wavel) * mas2rad)
        fv = onp.ravel(onp.asarray(d.v / d.wavel) * mas2rad)
        if rotation_deg != 0.0:
            fu, fv = rotate(fu, fv, -rotation_deg)
        # In chunks of samples: all k at once is hundreds of GB for DISCO
        # data (k ~ 1e5, npix ~ 256).
        wv = weight * vis
        for lo in range(0, fu.size, _DIRTY_BATCH):
            sl = slice(lo, lo + _DIRTY_BATCH)
            cols = onp.exp(2j * onp.pi * onp.outer(fu[sl], offsets))
            rows = onp.exp(2j * onp.pi * onp.outer(fv[sl], offsets))
            image += onp.real((rows * wv[sl, None]).T @ cols)  # (row, col)
        total += weight.sum()
    return np.asarray(image / total)


def _envelope_fit(data, star, aperture_mas):
    """The fitted envelope and the FWHM (mas) that sizes the image field: the
    envelope's or, if larger, the second-moment FWHM, which guards against a
    fit that collapsed onto the star.
    """
    import numpyro.distributions as dist

    from .models import GaussianDisk

    resolution = beam(data).major_mas
    widest = field_of_view(
        data, largest_mas=onp.inf, aperture_mas=aperture_mas
    )
    best = None
    for width in (0.25 * resolution, resolution, 4.0 * resolution):
        sigma = min(width, widest / 6.0) / FWHM_PER_SIGMA
        if star:
            model = System(
                star=PointSource(), env=GaussianDisk(sigma, flux=0.1)
            )
            priors = {
                "env.sigma": dist.LogUniform(1e-3 * resolution, widest),
                "env.flux": dist.LogUniform(1e-4, 100.0),
            }
        else:
            model = GaussianDisk(sigma)
            priors = {"sigma": dist.LogUniform(1e-3 * resolution, widest)}
        result = fit(model, priors, data)
        if best is None or sum(result.info["chi2"]) < sum(best.info["chi2"]):
            best = result
    envelope = best.model.env if star else best.model
    fwhm = FWHM_PER_SIGMA * float(envelope.sigma)
    moment = second_moment_fwhm(data)
    return envelope, fwhm if moment is None else max(fwhm, moment)


def envelope_fwhm(data, star=True, aperture_mas=None):
    """The FWHM (mas) of the source's envelope, from a quick parametric fit.

    This is the width that [`starting_image`][virgil.imaging.starting_image]
    sizes its field from: a star (if ``star``) plus a Gaussian envelope is
    fitted, and the FWHM is the envelope's or, if larger, the one the short
    baselines see. Unlike
    [`second_moment_fwhm`][virgil.imaging.second_moment_fwhm] alone it is
    not diluted by a bright star. Pass it to
    [`image_field`][virgil.imaging.image_field].
    """
    return _envelope_fit(data, star, aperture_mas)[1]


def _pad_brightness(brightness, npix):
    """``brightness`` zero-padded symmetrically to ``npix`` x ``npix`` (the
    difference from its own size must be even, to keep the centre pixel)."""
    margin = (npix - brightness.shape[0]) // 2
    return np.pad(brightness, margin)


def starting_image(
    data,
    *,
    star=True,
    oversample=4.0,
    largest_mas=None,
    start="moments",
    hole_mas=None,
    field_fwhms=6.0,
    inner_elements=4.0,
    aperture_mas=None,
    pad_to_mas=None,
    rotation_deg=0.0,
):
    """A starting model for an image fit, sized from the data.

    Fits an analytic star (if ``star``) plus a circular Gaussian envelope to the
    data, then builds an image of ``field_fwhms`` envelope FWHMs (capped by
    ``largest_mas`` and [`field_of_view`][virgil.imaging.field_of_view]), with
    pixels ``oversample`` times finer than Nyquist. Fit it with
    ``fit(start, image_priors(start), data, regularizers)``; see
    [imaging with regularizers](../imaging_rml.md). With ``star=True`` the
    envelope's flux ratio is fixed unless you add a prior on ``"env.flux"`` to
    ``image_priors(start)`` (a lone Image is normalized, so has no flux).

    Parameters
    ----------
    data : OIData or sequence of OIData
        The data.
    star : bool, optional
        Whether an unresolved star at the origin is in the scene (it fixes the
        position; otherwise use a [`Centroid`][virgil.imaging.Centroid] prior).
    oversample : float, optional
        Pixels per Nyquist pixel.
    largest_mas : float, optional
        Cap on the data-sized field, which never exceeds λ / B_min.
    start : {"moments", "dirty", "flat"}, optional
        Starting pixels: the fitted Gaussian, the positive part of the
        [`dirty_image`][virgil.imaging.dirty_image] minus the star, or (provisional)
        a flat image, the default of a maximum-entropy fit
        (Skilling & Bryan 1984; Cornwell & Evans 1985). ``"flat"`` needs
        complex visibilities, as ``dirty_image`` does: ``ValueError`` otherwise,
        for with V² or closure phases a flat image is a stationary point.
    hole_mas : float, optional
        Radius of a hole in the support under the star
        (``0.5 * beam(data).minor_mas`` works well).
    field_fwhms, inner_elements : float, optional
        Field in envelope FWHMs; least field in resolution elements λ / (2 B_max).
    aperture_mas : float, optional
        A telescope's field of view, as a ceiling on field and envelope width.
    pad_to_mas : float, optional
        Least grid width (mas), padded with empty pixels; may exceed λ / B_min,
        but beyond it the data do not constrain the flux, so pair a large field
        with a support or priors.
    rotation_deg : float or "grid", optional
        Position angle of the pixel grid (default 0, North up). ``"grid"``
        (provisional) takes the data's uv lattice, ``data.uv_grid.rotation_deg``,
        so that fits take the exact fast matrix transform (North up without a
        lattice); North up too when the datasets' lattices differ, without a warning.

    Returns
    -------
    SourceModel
        ``System(star=PointSource(), env=Image(...))``, or the Image alone. Its
        pixel array is in the grid's frame: render it with
        [`plot_model`][virgil.plotting.plot_model], and give any image built
        from its pixels the same ``rotation_deg``.
    """
    from .models import GaussianDisk

    if start == "flat" and not all(
        _complex_visibilities(d) for d in _as_list(data)
    ):
        raise ValueError(
            "start='flat' needs complex visibilities (as dirty_image does): "
            "with V² or closure phases a flat image is a stationary point of "
            "the fit. Use 'moments'."
        )
    envelope, fwhm = _envelope_fit(data, star, aperture_mas)
    fov = image_field(
        data,
        fwhm_mas=fwhm,
        field_fwhms=field_fwhms,
        inner_elements=inner_elements,
        aperture_mas=aperture_mas,
        largest_mas=onp.inf if largest_mas is None else largest_mas,
    )
    if largest_mas is not None:
        limit = field_of_view(
            data, largest_mas=onp.inf, aperture_mas=aperture_mas
        )
        if largest_mas > limit and fov >= limit * (1.0 - 1e-9):
            warnings.warn(
                f"largest_mas={largest_mas:g} is a cap and cannot raise the "
                f"field above the data's field of view, field_of_view(data) "
                f"= {limit:.4g} mas (the smallest of λ/B_min, the bandwidth-"
                "smearing field and aperture_mas), which limits the field "
                "here. Pass pad_to_mas to pad the start image to a larger "
                "grid; the data do not constrain flux beyond that field.",
                UserWarning,
                stacklevel=external_stacklevel(),
            )
    scale = nyquist_pixel_scale(data) / float(oversample)
    natural = int(onp.ceil(fov / scale))
    npix = natural
    if pad_to_mas is not None and pad_to_mas > natural * scale:
        npix = int(onp.ceil(pad_to_mas / scale))
        npix += (npix - natural) % 2
    support = None
    if hole_mas is not None:
        support = circular_support(npix, scale, npix * scale, hole_mas)
    rotation = _grid_rotation(_as_list(data), rotation_deg)
    options = dict(flux=envelope.flux, support=support, rotation_deg=rotation)
    if start == "moments":
        # An unresolved envelope drives sigma to its lower bound, and a
        # Gaussian narrower than a pixel samples to zeros: start one pixel wide.
        model = GaussianDisk(max(float(envelope.sigma), scale))
        # On the larger grid the Gaussian simply continues to its (tiny) tails.
        image = Image.from_model(model, npix, scale, **options)
    elif start == "dirty":
        ratio = float(envelope.flux) if star else None
        dirty = dirty_image(
            data, natural, scale, flux_ratio=ratio, rotation_deg=rotation
        )
        positive = _pad_brightness(np.maximum(dirty, 0.0), npix)
        image = Image.from_brightness(positive, scale, floor=1e-3, **options)
    elif start == "flat":
        image = Image.from_brightness(np.ones((npix, npix)), scale, **options)
    else:
        raise ValueError(
            f"start must be 'moments', 'dirty' or 'flat', not {start!r}."
        )
    return System(star=PointSource(), env=image) if star else image


@dataclasses.dataclass(frozen=True)
class Beam:
    """A Gaussian approximation to the core of the dirty beam.

    Attributes
    ----------
    major_mas, minor_mas : float
        Full widths at half maximum along the major and minor axes, in mas.
    pa_deg : float
        Position angle of the major axis, North to East, in degrees.
    """

    major_mas: float
    minor_mas: float
    pa_deg: float


def beam(data):
    """The resolution of a dataset: the FWHM ellipse of its beam's core.

    The dirty beam falls off near its peak as ``1 - 2π² xᵀ M x``, with ``M`` the
    weighted mean of ``u uᵀ`` over the samples; this matches a Gaussian of
    covariance ``M⁻¹ / 4π²``, whose FWHM ellipse is the usual "beam", roughly
    λ/B and elongated where the coverage is. Every informative sample has equal
    weight ("uniform weighting"): in AMIGO DISCO data, the uv points where the
    modes have weight (at least 1e-3 of the largest); otherwise the unflagged
    samples (see [`OIData.unflagged`][virgil.oidata.OIData.unflagged]), since a
    flagged sample measures nothing and counting it would claim a resolution
    the data do not have.

    Parameters
    ----------
    data : OIData or sequence of OIData
        The data.

    Returns
    -------
    Beam
    """
    observations = _as_list(data)
    u, v, w = [], [], []
    for d in observations:
        fu = onp.ravel(onp.asarray(d.u / d.wavel) * mas2rad)
        fv = onp.ravel(onp.asarray(d.v / d.wavel) * mas2rad)
        weight = onp.asarray(d.unflagged, dtype=float)
        if d.vis_encoding == "mixed_log_complex":
            sigma = onp.asarray(d.d_vis)[:, None]
            information = onp.sum(
                (onp.asarray(d.vis_mat) ** 2 + onp.asarray(d.phi_mat) ** 2)
                / sigma**2,
                axis=0,
            )
            weight = (information > 1e-3 * information.max()).astype(float)
        u.append(fu), v.append(fv), w.append(weight)
    u, v, w = (onp.concatenate(x) for x in (u, v, w))
    if not onp.sum(w) > 0:
        raise ValueError("beam needs at least one sample that is used.")
    m = onp.array([[w @ (u * u), w @ (u * v)], [w @ (u * v), w @ (v * v)]])
    covariance = onp.linalg.inv(m / onp.sum(w)) / (4 * onp.pi**2)
    variance, axes = onp.linalg.eigh(covariance)
    fwhm = FWHM_PER_SIGMA * onp.sqrt(variance)
    x, y = axes[:, 1]  # the major axis, in (East, North)
    pa = onp.degrees(onp.arctan2(x, y)) % 180.0
    return Beam(float(fwhm[1]), float(fwhm[0]), float(pa))


def convolve_beam(image, pixel_scale_mas, beam):
    """An image convolved with a Gaussian beam: the image at the data's resolution.

    The "restored" image of radio astronomy: it shows only what the data
    resolve, so convolve both reconstructions to compare them. The kernel is
    an elliptical Gaussian with the beam's FWHMs and position angle (North to
    East), normalized to unit sum on an odd grid centred on a pixel. Flux
    beyond the edge is taken to be zero, so structure within about a beam of
    the edge is dimmed.

    Parameters
    ----------
    image : array-like, shape (ny, nx)
        The image, in the orientation of
        [`render`][virgil.models.SourceModel.render] (East left, North up).
    pixel_scale_mas : float
        Pixel size in milliarcseconds.
    beam : Beam
        The beam (FWHMs in mas, position angle in degrees), usually
        [`beam(data)`][virgil.imaging.beam].

    Returns
    -------
    jax.Array, shape (ny, nx)
        The convolved image.
    """
    image = np.asarray(image)
    image = image.astype(np.promote_types(image.dtype, np.float32))
    if image.ndim != 2:
        raise ValueError(f"image must be 2D, not of shape {image.shape}.")
    pixel_scale_mas = float(pixel_scale_mas)
    if not (onp.isfinite(pixel_scale_mas) and pixel_scale_mas > 0):
        raise ValueError(
            f"pixel_scale_mas must be finite and positive, not "
            f"{pixel_scale_mas}."
        )
    widths = onp.array([beam.major_mas, beam.minor_mas], dtype=float)
    if not (onp.all(onp.isfinite(widths)) and onp.all(widths > 0)):
        raise ValueError(
            f"The beam's FWHMs must be finite and positive: {beam}."
        )
    if not onp.isfinite(beam.pa_deg):
        raise ValueError(f"The beam's PA must be finite: {beam}.")
    ny, nx = image.shape
    x = pixel_offsets(nx + 1 - nx % 2, pixel_scale_mas)[None, :]  # East
    y = pixel_offsets(ny + 1 - ny % 2, pixel_scale_mas)[:, None]  # North
    pa = np.deg2rad(beam.pa_deg)
    along = x * np.sin(pa) + y * np.cos(pa)  # the major axis is (sin, cos)
    across = x * np.cos(pa) - y * np.sin(pa)
    kernel = np.exp(
        -0.5
        * (
            (along * FWHM_PER_SIGMA / beam.major_mas) ** 2
            + (across * FWHM_PER_SIGMA / beam.minor_mas) ** 2
        )
    ).astype(image.dtype)
    return fftconvolve(image, kernel / np.sum(kernel), mode="same")


class _CleanScene(SourceModel):
    """A fixed base scene plus point components on a pixel grid, with
    ``V = (w V_base + s Σ c_p e_p) / (w + s Σ c_p)``: ``w`` the base's weight, ``c``
    the fluxes, ``s`` the spectrum's shape and ``e_p`` a point's visibility. Without
    a base, ``V = Σ c_p e_p / Σ c_p``.
    """

    base: object
    fluxes: jax.Array
    pixel_scale_mas: float = eqx.field(static=True)
    rotation_deg: float = eqx.field(static=True)
    spectrum: object = None

    def model(self, u, v, wavel):
        return self.model_on_grid(u, v, wavel, None)

    def model_on_grid(self, u, v, wavel, grid):
        pixels = _pixel_visibilities(
            self.fluxes,
            self.pixel_scale_mas,
            self.rotation_deg,
            u,
            v,
            wavel,
            grid,
        )
        total = np.sum(self.fluxes)
        if self.base is None:
            return pixels / total
        if grid is None:
            base = self.base.model(u, v, wavel)
        else:
            base = self.base.model_on_grid(u, v, wavel, grid)
        # The flux the components are measured against (a System's total),
        # and their spectrum, 1 at its reference (``None``: grey).
        if isinstance(self.base, System):
            weight = sum(part._weight(wavel) for part in self.base.parts)
        else:
            weight = self.base._weight(wavel)
        if self.spectrum is None:
            shape = 1.0
        else:
            shape = self.spectrum(wavel) / self.spectrum(None)
        return (weight * base + shape * pixels) / (weight + shape * total)


def _scale_shapes(scales_mas, support, pixel_scale_mas):
    """The component shapes of multi-scale CLEAN, one per scale: ``None`` for a
    point, else ``(kernel, weight, mask)``, the 1-D Gaussian of the scale on the
    pixel grid (the 2-D shape is separable) and the weight that confines each
    component to ``support`` with unit flux.
    """
    mask = onp.asarray(support, float)
    offsets = onp.arange(mask.shape[0], dtype=float)
    shapes = []
    for s in scales_mas:
        if s == 0.0:
            shapes.append(None)
            continue
        sigma = s / (FWHM_PER_SIGMA * pixel_scale_mas)
        kernel = onp.exp(
            -0.5 * ((offsets[:, None] - offsets[None, :]) / sigma) ** 2
        )
        inside = kernel @ mask @ kernel  # the kernel is symmetric
        weight = onp.where(support, 1.0 / onp.where(support, inside, 1), 0)
        shapes.append((kernel, weight, mask))
    return tuple(shapes)


def _sky(fluxes, shapes):
    """The image ``Σ_s G_s * F_s`` of fluxes of shape (n_scales, n, n)."""
    images = []
    for f, shape in zip(fluxes, shapes):
        if shape is None:
            images.append(f)
            continue
        kernel, weight, mask = shape
        smooth = np.matmul(
            np.matmul(kernel, f * weight, precision=_HIGHEST),
            kernel,
            precision=_HIGHEST,
        )
        images.append(mask * smooth)
    sky = images[0]
    for image in images[1:]:
        sky = sky + image
    return sky


def _clean_residuals(parts, observations, scale, rotation):
    """Whitened residuals of all the data as a function of the fluxes;
    ``parts`` is ``(base, spectrum, shapes)``.
    """
    base, spectrum, shapes = parts

    def residuals(fluxes):
        sky = _sky(fluxes, shapes)
        scene = _CleanScene(base, sky, scale, rotation, spectrum)
        return np.concatenate(
            [np.ravel(whitened_residuals(scene, d)) for d in observations]
        )

    return residuals


@eqx.filter_jit
def _atom_norms(parts, observations, fluxes, scale, rotation):
    """``|J e_p|²`` for every component ``p``, one Jacobian–vector product at a
    time (a row of pixels per step), so the Jacobian is never held whole.
    """
    residuals = _clean_residuals(parts, observations, scale, rotation)
    ncol = fluxes.shape[-1]
    nrow = fluxes.size // ncol

    def row(i):
        def pixel(j):
            e = np.zeros((nrow, ncol), fluxes.dtype).at[i, j].set(1.0)
            e = e.reshape(fluxes.shape)
            return np.sum(jax.jvp(residuals, (fluxes,), (e,))[1] ** 2)

        return jax.vmap(pixel)(np.arange(ncol))

    return jax.lax.map(row, np.arange(nrow)).reshape(fluxes.shape)


@eqx.filter_jit
def _clean_step(
    parts, observations, fluxes, scores, scale, rotation
):  # deliberate: jit boundary
    """χ², and the best pixel and Gauss–Newton step of one CLEAN iteration: the
    largest ``g_p² / |J e_p|²`` with ``g_p < 0`` (``scores`` is ``1 / |J e_p|²``,
    zero outside the support).
    """
    residuals = _clean_residuals(parts, observations, scale, rotation)
    r, vjp = jax.vjp(residuals, fluxes)
    (gradient,) = vjp(2.0 * r)
    gradient = gradient.ravel()
    gain = np.where(gradient < 0.0, gradient**2 * scores.ravel(), 0.0)
    p = np.argmax(gain)
    direction = np.zeros(fluxes.size, fluxes.dtype).at[p].set(1.0)
    _, change = jax.jvp(
        residuals, (fluxes,), (direction.reshape(fluxes.shape),)
    )
    curvature = 2.0 * np.sum(change**2)
    return np.sum(r**2), p, gain[p], -gradient[p] / curvature


@eqx.filter_jit
def _clean_chi2(parts, observations, fluxes, scale, rotation):
    residuals = _clean_residuals(parts, observations, scale, rotation)
    return np.sum(residuals(fluxes) ** 2)


@eqx.filter_jit
def _clean_columns(
    parts, observations, fluxes, indices, scale, rotation
):  # deliberate: jit boundary
    """The residuals, and their derivatives by the fluxes at ``indices``."""
    residuals = _clean_residuals(parts, observations, scale, rotation)

    def column(k):
        e = np.zeros(fluxes.size, fluxes.dtype).at[k].set(1.0)
        return jax.jvp(residuals, (fluxes,), (e.reshape(fluxes.shape),))[1]

    return residuals(fluxes), jax.vmap(column)(indices)


def _refit(fixed, fluxes, chi2, scale, rotation):
    """A major cycle: refit the component fluxes by non-negative least squares on
    the linearized residuals, backtracking until χ² falls. Zeroed components are
    removed; the old fluxes if no step lowers χ².
    """
    from scipy.optimize import lsq_linear, nnls

    flat = onp.asarray(fluxes).ravel()
    active = onp.flatnonzero(flat > 0)
    if active.size == 0:
        return fluxes
    # Pad to a power of two, so the jitted Jacobian compiles a few times.
    size = 1 << int(onp.ceil(onp.log2(active.size)))
    indices = onp.concatenate(
        [active, onp.full(size - active.size, active[0])]
    )
    r, columns = _clean_columns(*fixed, fluxes, indices, scale, rotation)
    jacobian = onp.asarray(columns, float)[: active.size].T
    current = flat[active]
    rhs = jacobian @ current - onp.asarray(r, float)
    try:
        solution, _ = nnls(jacobian, rhs, maxiter=50 * active.size)
    except RuntimeError:
        # nnls gives up on ill-conditioned columns (high signal-to-noise);
        # BVLS returns its best point, and the backtracking keeps it only if
        # χ² falls. Not TRF: its line search can loop forever.
        solution = lsq_linear(
            jacobian, rhs, bounds=(0.0, onp.inf), method="bvls"
        ).x
    for fraction in (1.0, 0.5, 0.25, 0.125):
        trial = flat.copy()
        trial[active] = current + fraction * (solution - current)
        trial = np.asarray(trial.reshape(fluxes.shape), fluxes.dtype)
        if float(_clean_chi2(*fixed, trial, scale, rotation)) < chi2:
            return trial
    return fluxes


def _clean_model(base, components, pixel_scale_mas, rotation_deg, spectrum):
    """The base with the components as an Image (the model ``clean`` returns);
    the base alone when they have no flux.
    """
    components = onp.asarray(components, float)
    total = float(components.sum())
    if not total > 0:
        return base
    on = components > 0
    if base is None:
        flux = 1.0
    elif spectrum is None:
        flux = total
    else:  # the spectrum's shape, with the components' total flux
        if not hasattr(spectrum, "ratio"):  # a Sum, Nodes or line
            spectrum = Scaled(spectrum)
        scale = total / spectrum(None)
        flux = eqx.tree_at(lambda f: f.ratio, spectrum, spectrum.ratio * scale)
    image = Image(
        onp.log(onp.where(on, components, 1.0)),
        pixel_scale_mas,
        support=on,
        flux=flux,
        rotation_deg=rotation_deg,
    )
    if base is None:
        return image
    if isinstance(base, System):
        return System(**base.components, clean=image)
    return System(base=base, clean=image)


# deliberate: one joint fit of the base's free parameters and the component fluxes, so neither absorbs the other's error
def _joint_refit(
    base, components, observations, priors, geometry, spectrum, dtype
):
    """Fit the base's free parameters (``priors``, keyed by paths in the base) and
    the components' fluxes together, so neither absorbs the other's error.
    Returns ``(base, components)``.
    """
    import numpyro.distributions as dist

    model = _clean_model(base, components, *geometry, spectrum)
    with_image = model is not base
    prefix = "" if isinstance(base, System) or not with_image else "base."
    joint = {prefix + k: v for k, v in priors.items()}
    if with_image:
        joint |= {
            k: v
            for k, v in image_priors(model).items()
            if k.startswith("clean.")
        }
        flux_path = "clean.flux" if spectrum is None else "clean.flux.ratio"
        joint[flux_path] = dist.ImproperUniform(
            dist.constraints.positive, (), ()
        )
    fitted = fit(model, joint, list(observations), dtype=dtype).model
    if not with_image:
        return fitted, components
    image = fitted.clean
    components = onp.asarray(image.brightness) * float(
        flux_at(image.flux, None)
    )
    if isinstance(base, System):
        base = System(**{name: fitted.components[name] for name in base.names})
    else:
        base = fitted.base
    return base, components


@dataclasses.dataclass(frozen=True)
class CleanResult:
    """The result of :func:`clean`.

    !!! warning "Provisional"
        May change in any 0.4.x release without a deprecation cycle.

    Attributes
    ----------
    model : SourceModel
        ``System(base=base, clean=Image(...))`` (a System base's components and
        ``clean`` side by side). The Image is non-zero only on the components,
        and its ``flux`` is their total relative to the base. Without a base,
        the Image alone; with no components, the base alone.
    components : array, shape (npix, npix)
        The components' total flux in each pixel, ``Σ_s G_s * F_s`` over the
        scales, relative to the base's weight (without a base, unit sum).
    pixel_scale_mas : float
        Pixel size in milliarcseconds.
    chi2_red : array
        χ² per data point before each iteration; the last entry is the final
        model's.
    stop : str
        ``"target"`` (``target_chi2_red`` reached), ``"stalled"`` (χ² stopped
        falling, even after a major cycle) or ``"max_iterations"``.
    components_by_scale : array, shape (n_scales, npix, npix)
        The fluxes ``F_s`` at each scale, at the centre of their shape, in the
        units of ``components``; each sums to that scale's share of the flux.
    scales_mas : tuple of float
        The FWHM of each scale's Gaussian shape (0 for a point).
    rotation_deg : float
        Position angle of the pixel grid's "up" axis, the frame of
        ``components``: ``frame_deg`` when set, else the model's (0 for North
        up).
    frame_deg : float, optional
        The frame ``clean`` ran in; ``rotation_deg`` uses it when set.
    """

    model: object
    components: jax.Array
    pixel_scale_mas: float
    chi2_red: jax.Array
    stop: str
    components_by_scale: jax.Array = None
    scales_mas: tuple = (0.0,)
    frame_deg: float = None

    @property
    def rotation_deg(self):
        # With no components the model is the bare base, with no frame of its
        # own: use the one ``clean`` ran in.
        if self.frame_deg is not None:
            return float(self.frame_deg)
        image = getattr(self.model, "clean", self.model)
        return float(image._frame()) if hasattr(image, "_frame") else 0.0

    def restored(self, beam):
        """The components convolved with ``beam``: the "restored" image.

        In the frame of the pixel grid (``rotation_deg``), in the units of
        ``components``; the beam's position angle is turned into that frame.
        Unlike radio astronomy's restored image, it does not include the
        residuals.
        """
        beam = dataclasses.replace(
            beam, pa_deg=beam.pa_deg - self.rotation_deg
        )
        return convolve_beam(self.components, self.pixel_scale_mas, beam)


def clean(
    data,
    npix,
    pixel_scale_mas,
    base=None,
    *,
    gain=0.1,
    max_iterations=1000,
    target_chi2_red=1.0,
    refit_every=50,
    stall_window=50,
    stall_tolerance=1e-3,
    refresh_norms=False,
    base_priors=None,
    spectrum=None,
    support=None,
    init=None,
    rotation_deg=0.0,
    dtype="float64",
    scales_mas=(0.0,),
    scale_bias=0.0,
):
    """Build an image from components, one at a time: gradient CLEAN.

    For optical `OIData`. Variants: Högbom's point-component CLEAN (1974),
    multi-scale Gaussian components with ``scales_mas`` (Cornwell 2008), and a
    gradient generalization to nonlinear data. For radio complex visibilities
    (Clark and Cotton–Schwab CLEAN) use
    [`virgil.radio_clean.clean`][virgil.radio_clean.clean].

    !!! warning "Provisional"
        May change in any 0.4.x release without a deprecation cycle.

    Each iteration adds ``gain`` times the Gauss–Newton step at the pixel that
    lowers χ² most (Högbom's CLEAN for linear data, else matching pursuit); every
    ``refit_every`` iterations a major cycle refits all fluxes by non-negative
    least squares. See [CLEAN](../imaging_clean.md).
    Source: Högbom (1974), [references](../references.md#hogbom1974); Cornwell (2008), [references](../references.md#cornwell2008).

    Parameters
    ----------
    data : OIData or sequence of OIData
        The data, fitted jointly.
    npix, pixel_scale_mas : int and float
        Grid size and pixel size (mas).
    base, gain : SourceModel and float, optional
        Fixed scene (e.g. a star) to add components to, not offset if a System;
        fraction of each step taken, in (0, 1].
    max_iterations, target_chi2_red, refit_every : int, float and int, optional
        Iteration limit; χ² per point to stop at; iterations per major cycle
        (0: none).
    stall_window, stall_tolerance : int and float, optional
        Stop when χ² falls by less than this fraction in this many iterations.
    base_priors, refresh_norms : dict and bool, optional
        Base priors refitted, and pixel norms ``|J e_p|`` recomputed (costly),
        each major cycle.
    spectrum, support, init : Spectrum and array-like, optional
        Shared spectrum (default grey; needs a base); boolean ``(npix, npix)``
        mask, e.g. [`circular_support`][virgil.models.circular_support];
        non-negative starting fluxes ``(npix, npix)`` or
        ``(n_scales, npix, npix)``.
    rotation_deg, dtype : float or "grid", and str, optional
        Grid angle, default 0 (North up); ``"grid"`` (provisional) is the uv
        lattice's (North up if the datasets' differ, without a warning), for the fast transform ([`Image`][virgil.models.Image]);
        [precision](../common_arguments.md#dtype).
    scales_mas, scale_bias : sequence of float and float, optional
        FWHMs (mas) of the components, 0 for a point (``(0.0, 3.0)``: both);
        in [0, 1), the down-weighting ``1 - scale_bias s / max(scales_mas)``.

    Returns
    -------
    CleanResult
        The model, components and χ² history.
    """
    observations = tuple(_as_list(data))
    npix, pixel_scale_mas = int(npix), float(pixel_scale_mas)
    rotation_deg = _grid_rotation(observations, rotation_deg)
    if not 0.0 < gain <= 1.0:
        raise ValueError(f"gain must be in (0, 1], not {gain}.")
    for name, value in (
        ("max_iterations", max_iterations),
        ("refit_every", refit_every),
        ("stall_window", stall_window),
    ):
        if int(value) != value or value < 0:
            raise ValueError(
                f"{name} must be a non-negative integer, not {value}."
            )
    max_iterations, refit_every, stall_window = (
        int(max_iterations),
        int(refit_every),
        int(stall_window),
    )
    scales_mas = tuple(float(s) for s in onp.atleast_1d(scales_mas))
    if (
        not scales_mas
        or not all(onp.isfinite(s) and s >= 0.0 for s in scales_mas)
        or len(set(scales_mas)) != len(scales_mas)
    ):
        raise ValueError(
            f"scales_mas must be distinct, finite and non-negative, not "
            f"{scales_mas}."
        )
    if not 0.0 <= scale_bias < 1.0:
        raise ValueError(f"scale_bias must be in [0, 1), not {scale_bias}.")
    nscales = len(scales_mas)
    if base is not None and base.time_dependent:
        raise ValueError("The base scene must not change with time.")
    if spectrum is not None and base is None:
        raise ValueError("A spectrum for the components needs a base scene.")
    base_priors = dict(base_priors or {})
    if base_priors and (base is None or not refit_every):
        raise ValueError(
            "base_priors needs a base scene and major cycles (refit_every > 0)."
        )
    if base_priors and isinstance(base, System):
        # A root path (e.g. "dra") would move the whole scene, image and
        # all, and the base rebuilt from its components would lose it.
        loose = [k for k in base_priors if k.split(".")[0] not in base.names]
        if loose:
            raise ValueError(
                f"base_priors on a System base must name its components' "
                f"parameters (e.g. '{base.names[-1]}.dra'), not {loose}."
            )
    if isinstance(base, System):
        if float(base.dra) != 0.0 or float(base.ddec) != 0.0:
            raise ValueError(
                "A System base must not be offset; offset its components."
            )
        if "clean" in base.components:
            raise ValueError("The base already has a component 'clean'.")
    shape = (npix, npix)
    support = (
        onp.ones(shape, bool)
        if support is None
        else onp.asarray(support, bool)
    )
    if support.shape != shape or not support.any():
        raise ValueError(
            f"support must have shape {shape} and at least one pixel."
        )
    if init is None:
        init = onp.zeros((nscales,) + shape)
        if base is None:  # the supported pixel nearest the centre
            offsets = pixel_offsets(npix, 1.0)
            radius = onp.hypot(offsets[None, :], offsets[:, None])
            centre = onp.argmin(onp.where(support, radius, onp.inf))
            init[onp.argmin(scales_mas)].flat[centre] = 1.0
    init = onp.asarray(init, float)
    if init.shape == shape:  # point components
        if 0.0 not in scales_mas:
            raise ValueError(
                f"An init of shape {shape} is point components; give "
                f"one of shape {(nscales,) + shape}, or a scale of 0."
            )
        points = init
        init = onp.zeros((nscales,) + shape)
        init[scales_mas.index(0.0)] = points
    if init.shape != (nscales,) + shape or not onp.all(
        onp.isfinite(init) & (init >= 0)
    ):
        raise ValueError(
            f"init must have shape {shape} or {(nscales,) + shape} and be "
            f"finite and non-negative."
        )
    if onp.any(init[:, ~support] > 0):
        raise ValueError("init has flux outside the support.")
    if base is None and not init.sum() > 0:
        raise ValueError("Without a base scene, init needs a positive pixel.")
    ndata = sum(d.n_independent for d in observations)
    shapes = _scale_shapes(scales_mas, support, pixel_scale_mas)
    bias = onp.ones((nscales, 1, 1))
    if scale_bias and max(scales_mas) > 0.0:
        bias[:, 0, 0] -= scale_bias * onp.array(scales_mas) / max(scales_mas)
    with run_in(dtype):
        cast_observations = cast_tree(observations, dtype)
        fixed = (
            cast_tree((base, spectrum, shapes), dtype),
            cast_observations,
        )
        fluxes = np.asarray(init, dtype)
        geometry = (pixel_scale_mas, rotation_deg)

        def scores_for(fluxes):
            norms = _atom_norms(*fixed, fluxes, *geometry)
            # Pixels whose flux cannot change the model (the seed pixel with
            # no base) have |J e_p| ~ eps, so 1/|J e_p|² would win the search
            # and take an infinite step: those below 100 eps of the largest
            # are dead.
            eps = float(np.finfo(norms.dtype).eps)
            live = norms > (100.0 * eps) ** 2 * np.max(norms)
            scores = np.where(
                support & live, 1.0 / np.where(live, norms, 1.0), 0.0
            )
            return scores if not scale_bias else scores * bias

        def major_cycle(fluxes, chi2):
            # Fit the free base parameters and the fluxes together, then
            # refit the fluxes (which can remove components) against the
            # corrected base. With several scales the joint fit gives the
            # base only: the image has no unique split into scales.
            nonlocal base, fixed
            if base_priors:
                base, components = _joint_refit(
                    base,
                    onp.asarray(_sky(fluxes, fixed[0][2]), float),
                    observations,
                    base_priors,
                    geometry,
                    spectrum,
                    dtype,
                )
                fixed = (
                    cast_tree((base, spectrum, shapes), dtype),
                    cast_observations,
                )
                if scales_mas == (0.0,):
                    fluxes = np.asarray(components, fluxes.dtype)[None]
                chi2 = float(_clean_chi2(*fixed, fluxes, *geometry))
            return _refit(fixed, fluxes, chi2, *geometry)

        scores = scores_for(fluxes)
        eps = float(np.finfo(fluxes.dtype).eps)
        history, stop = [], "max_iterations"
        since_refit = 0  # iterations since the last major cycle
        for iteration in range(max_iterations + 1):
            chi2, p, decrease, step = _clean_step(
                *fixed, fluxes, scores, *geometry
            )
            history.append(float(chi2) / ndata)
            if history[-1] <= target_chi2_red:
                stop = "target"
                break
            if iteration == max_iterations:
                break
            # A step that cannot lower χ² beyond its rounding error is no
            # step: at the optimum the gradient's sign is roundoff, so the
            # test is against eps·χ², not against exactly zero.
            stalled = not float(decrease) > eps * float(chi2) or (
                stall_window
                and since_refit >= stall_window
                and history[-1 - stall_window] - history[-1]
                < stall_tolerance * history[-1]
            )
            due = refit_every and since_refit >= refit_every
            if (due or stalled) and refit_every and since_refit > 0:
                fluxes = major_cycle(fluxes, float(chi2))
                if refresh_norms:
                    scores = scores_for(fluxes)
                since_refit = 0
                continue
            if stalled:
                stop = "stalled"
                break
            fluxes = (
                fluxes.ravel().at[p].add(gain * step).reshape(fluxes.shape)
            )
            since_refit += 1
        if refit_every and since_refit > 0:
            # A last major cycle, so the returned fluxes are always refitted.
            fluxes = major_cycle(fluxes, float(chi2))
            chi2 = _clean_chi2(*fixed, fluxes, *geometry)
            history.append(float(chi2) / ndata)
        by_scale = onp.asarray(fluxes, float)
        components = onp.asarray(_sky(fluxes, fixed[0][2]), float)
    norm = components.sum() if base is None else 1.0  # unit total flux
    components, by_scale = components / norm, by_scale / norm
    model = _clean_model(
        base, components, pixel_scale_mas, rotation_deg, spectrum
    )
    return CleanResult(
        model,
        np.asarray(components),
        pixel_scale_mas,
        np.asarray(history),
        stop,
        np.asarray(by_scale),
        scales_mas,
        rotation_deg,
    )


@dataclasses.dataclass(frozen=True)
class LCurve:
    """The result of :func:`l_curve`.

    Attributes
    ----------
    weights : array
        The regularization weights, in the order fitted (largest first).
    chi2 : array
        Total χ² of each fit.
    chi2_red : array, shape (n_weights, n_datasets)
        χ² per data point of each dataset.
    penalty : array
        The unweighted regularizer, ``value / weight``, of each fit.
    results : list of FitResult
        The fits.
    refit : callable, optional
        ``refit(weight, init) -> FitResult``, set by :func:`l_curve`; the secant
        step of :meth:`dof_discrepancy` needs it.
    others : tuple, optional
        The fixed regularizers of the sweep, set by :func:`l_curve`.
    ndata : int, optional
        The total data count, set by :func:`l_curve`; :meth:`corner` merges fits
        closer than ``1/ndata``.
    """

    weights: object
    chi2: object
    chi2_red: object
    penalty: object
    results: list
    refit: object = dataclasses.field(default=None, repr=False, compare=False)
    others: tuple = ()
    ndata: object = None

    def _converged(self):
        """Which fits did not report ``converged=False``."""
        if len(self.results) != len(self.weights):
            return onp.ones(len(self.weights), bool)
        return onp.array(
            [
                getattr(r, "info", {}).get("converged") is not False
                for r in self.results
            ],
            bool,
        )

    def _converged_pair(self, finite, caller):
        """Indices of the converged fits that are ``finite``; ``ValueError`` if
        leaving the others out leaves fewer than two."""
        usable = finite & self._converged()
        kept = onp.flatnonzero(usable)
        if kept.size < min(2, len(usable)):
            raise ValueError(
                f"{caller} needs two converged fits with a finite χ²: only "
                f"{kept.size} of {len(usable)} are. Raise max_steps and sweep "
                "again."
            )
        return kept

    def _warn_left_out(self, kept, i, caller):
        """Warn if unconverged fits lie beyond the last fit ``kept``, or between
        ``kept[i]`` and ``kept[i + 1]``, where the crossing was found."""
        dropped = onp.flatnonzero(~self._converged())
        if not dropped.size or not kept.size:
            return
        beyond = (dropped < kept[0]) | (dropped > kept[-1])
        across = False
        if i is not None:
            across = (dropped > kept[i]) & (dropped < kept[i + 1])
        if onp.any(beyond | across):
            warnings.warn(
                f"{caller}: left out unconverged fits beyond the ones used or "
                "next to the crossing, which may hide or move it. Raise "
                "max_steps and sweep again.",
                stacklevel=external_stacklevel(),
            )

    def corner(self):
        """The weight at the L-curve's corner, where it turns most sharply.

        The curve is ``(ln χ², ln penalty)`` ordered from strong to weak weight.
        The corner is the interior fit with the largest clockwise turning angle
        between consecutive segments (Hansen, Jensen & Rodriguez 2007). Check it
        by eye: a sparse or noisy sweep has a noisy corner.

        Before the turns are measured:

        - A fit with a non-finite χ² or penalty, or that did not converge
          (``converged=False``: uncertified at its step or time limit), is left out.
        - The minimizers of ``½χ² + w·P + R`` have a penalty that never falls as
          ``w`` falls (Hansen 1992), so a fit out of that order was not optimal
          at its weight. Only the fits in every longest non-decreasing run of
          the penalty are kept; an ambiguous pair is dropped whole.
        - Walking from the strong end, a fit within ``1/N`` of the last kept fit
          in the ``(ln χ², ln penalty)`` plane (one χ² unit of N data) is merged
          into it, so stalled fits at the weak end cannot make a corner. ``N`` is
          ``ndata``, or the smallest χ² if that is not set.

        Raises
        ------
        ValueError
            If fewer than three distinct fits remain, or no turn is clockwise.
        """
        weights = onp.asarray(self.weights)
        chi2 = onp.asarray(self.chi2, dtype=float)
        penalty = onp.asarray(self.penalty)
        eps = (
            float(onp.finfo(penalty.dtype).eps)
            if penalty.dtype.kind == "f"
            else 0.0
        )
        penalty = penalty.astype(float)
        ok = (
            onp.isfinite(chi2)
            & onp.isfinite(penalty)
            & (chi2 > 0)
            & (penalty > 0)
            & self._converged()
        )
        weights, chi2, penalty = weights[ok], chi2[ok], penalty[ok]
        order = onp.argsort(-weights, kind="stable")  # strong to weak
        weights, chi2, penalty = weights[order], chi2[order], penalty[order]
        # Longest non-decreasing runs (ties within rounding count as equal): f
        # and g are the run lengths ending and starting at each fit.
        n = penalty.size
        le = penalty[:, None] <= penalty[None, :] * (1.0 + 4.0 * eps)
        f, g = onp.ones(n, dtype=int), onp.ones(n, dtype=int)
        for k in range(n):
            for j in range(k):
                if le[j, k]:
                    f[k] = max(f[k], f[j] + 1)
        for j in range(n - 1, -1, -1):
            for k in range(j + 1, n):
                if le[j, k]:
                    g[j] = max(g[j], g[k] + 1)
        on_run = (f + g - 1) == (f.max() if n else 0)
        keep = on_run & (onp.bincount(f[on_run], minlength=n + 2)[f] == 1)
        if keep.sum() < 3:
            raise ValueError(
                "The sweep needs at least three weights in penalty order; "
                f"the order filter left {int(keep.sum())} of {n} fits."
            )
        weights, chi2, penalty = weights[keep], chi2[keep], penalty[keep]
        points = onp.stack([onp.log(chi2), onp.log(penalty)], axis=1)
        # One χ² unit of N data; without ndata, min χ² stands in for N.
        scale = 1.0 / (self.ndata or chi2.min())
        kept = [0]
        for i in range(1, len(points)):
            if onp.hypot(*(points[i] - points[kept[-1]])) >= scale:
                kept.append(i)
        if len(kept) < 3:
            raise ValueError(
                "The sweep needs at least three distinct fits; merging fits "
                f"closer than 1/N left {len(kept)} of {len(points)}."
            )
        steps = onp.diff(points[kept], axis=0)
        angle = onp.arctan2(steps[:, 1], steps[:, 0])
        clockwise = -onp.angle(onp.exp(1j * (angle[1:] - angle[:-1])))
        if clockwise.max() <= 0.0:
            raise ValueError("The L-curve has no clockwise turn.")
        return float(weights[kept[1 + int(onp.argmax(clockwise))]])

    def discrepancy(self, target=1.0):
        """The weight at which χ² per data point reaches ``target``.

        Morozov's discrepancy principle: regularize as strongly as the data allow.
        With several datasets the binding one (the largest χ² per point) must reach
        the target. It interpolates linearly in ``log w`` and returns ``None`` if the
        sweep never crosses the target. The truth has χ² per point 1 ± √(2/N), so 1
        is the natural target; it relies on correct error bars and over-regularizes
        if they are underestimated.

        Fits that did not converge (or with a non-finite χ²) are left out, as
        in :meth:`corner`; ``ValueError`` if that leaves fewer than two.
        """
        binding = onp.max(
            onp.reshape(self.chi2_red, (len(self.weights), -1)), axis=1
        )
        kept = self._converged_pair(onp.isfinite(binding), "discrepancy")
        binding, weights = binding[kept], onp.asarray(self.weights)[kept]
        above = binding > target
        crossings = np.nonzero(above[:-1] & ~above[1:])[0]
        if crossings.size == 0:
            self._warn_left_out(kept, None, "discrepancy")
            return None
        i = int(crossings[0])
        self._warn_left_out(kept, i, "discrepancy")
        t = onp.log(weights[i : i + 2])
        c = binding[i : i + 2]
        fraction = (c[0] - target) / (c[0] - c[1])
        return float(np.exp(t[0] + fraction * (t[1] - t[0])))

    def dof_discrepancy(
        self,
        data,
        regularizer,
        *,
        noise_scale2=1.0,
        noise_scale_sigma=None,
        nprobe=16,
        tol=1e-4,
        maxit=2000,
        seed=0,
        secant=True,
        max_secant=1,
        curvature=None,
    ):
        """The weight of the degrees-of-freedom-corrected discrepancy principle.

        !!! warning "Provisional"
            May change in any 0.4.x release without a deprecation cycle.

        Morozov's discrepancy with the fitted degrees of freedom removed: ``w``
        is the root in ``ln w`` of ``m(w) = χ²/s² − (n − G)``, with ``n`` the
        number of real data, ``s²`` the noise scale on the quoted variances
        and ``G = Tr[K (K + H_R)⁻¹]`` (Hutchinson's estimator). ``K`` is the
        data's Gauss–Newton curvature and ``H_R`` the Hessian of the swept
        regularizer and the sweep's ``others``, in the pixel fluxes of a
        [`LinearImage`][virgil.models.LinearImage] over its free pixels
        (inside the support, flux above zero); it must be positive definite
        (MaxEntropy, TSV).

        Fits that did not converge are left out of the sweep, as in
        :meth:`corner`. The root is interpolated linearly in ``ln w``. Where ``m`` changes
        sign more than once, ``roots`` lists every crossing and the one at the
        largest weight (the strongest regularization) is chosen. Refits then
        take up to ``max_secant`` secant steps until ``|m| ≤ 3 se(G)``.
        Failures warn and show in the result: no sign change gives
        ``weight=None``, an unmet tolerance ``accepted=False``; the weak end
        of the sweep is never a fallback. Source: Morozov (1966), Wahba
        (1983) and Craven & Wahba (1979), [references](../references.md#morozov1966);
        Hutchinson (1989), [references](../references.md#hutchinson1989).

        ``K`` covers the fitted image pixels only, and ``n`` is not reduced
        for fitted nuisances. Closure phases of four or more telescopes have
        more residual rows than independent data: do not use them. ``h`` uses
        Skilling's unnormalized entropy, so it is classic ``h`` only if
        ``Σ b = 1``.

        Parameters
        ----------
        data : OIData or sequence of OIData
            The data the sweep was fitted to.
        regularizer
            The regularizer swept, with its ``path`` (its weight is replaced
            by the sweep's weights, without its ``n_data`` factor).
        noise_scale2 : float, optional
            ``s²``, from the data scatter rather than an image fit.
        noise_scale_sigma : float, optional
            Its standard error; ``weight_band`` is then the root at
            ``s² ± 2σ_s``.
        nprobe, tol, maxit, seed : optional
            Rademacher probes, relative CG tolerance and iteration limit of
            the trace estimator, and its seed.
        secant : bool, optional
            Refit at the interpolated weight (default) and take secant steps;
            needs a sweep from :func:`l_curve`. ``False`` only interpolates.
        max_secant : int, optional
            The most secant steps after the first refit (default 1).
        curvature : callable, optional
            ``curvature(model) -> matvec`` giving the whole ``K v`` for a flat
            NumPy ``v`` over the pixels, in place of the default from the
            whitened residuals of ``data``. Needed when the fit had further
            likelihood terms (such as a Toeplitz χ²), else a ``ValueError``.

        Returns
        -------
        DofDiscrepancy
        """
        n_real = float(sum(self.results[0].info["ndata"]))
        if curvature is None and len(self.results[0].info["ndata"]) > len(
            _as_list(data)
        ):
            raise ValueError(
                "The fit has likelihood terms beyond `data`, whose curvature "
                "the default K lacks: pass `curvature=` for all of them."
            )

        def evaluate(result, weight):
            return dict(
                _dof_point(
                    result,
                    regularizer,
                    weight,
                    data,
                    noise_scale2,
                    n_real,
                    (nprobe, tol, maxit, seed),
                    curvature,
                    self.others,
                ),
                weight=weight,
            )

        kept = self._converged_pair(
            onp.isfinite(onp.asarray(self.chi2, float)), "dof_discrepancy"
        )
        weights = onp.asarray(self.weights, dtype=float)[kept]
        points = [
            evaluate(self.results[k], float(w)) for k, w in zip(kept, weights)
        ]
        m = onp.array([pt["m"] for pt in points])
        crossings = _dof_roots(weights, points, n_real, noise_scale2)
        fields = dict(
            weights=weights,
            m_sweep=m,
            g_sweep=onp.array([pt["g"] for pt in points]),
            n_real=n_real,
            roots=tuple(w for _, w in crossings),
        )
        if not crossings:
            warnings.warn(
                "dof_discrepancy: m(w) does not change sign over the sweep "
                f"(m from {m.min():.3g} to {m.max():.3g}); no weight chosen. "
                "Extend the sweep.",
                UserWarning,
                stacklevel=external_stacklevel(),
            )
            return DofDiscrepancy(**fields)
        i, weight = max(crossings, key=lambda c: c[1])
        chosen, trace = dict(points[i], weight=weight), []
        if (
            secant
            and self.refit is not None
            and i + 1 < len(points)
            and points[i]["m"] != 0.0
        ):
            ends = [points[i], points[i + 1]]  # bracketing fits
            for _ in range(1 + max_secant):
                strong = max(ends, key=lambda pt: pt["weight"])
                lo, hi = (onp.log(pt["weight"]) for pt in ends)
                a, b = ends[0]["m"], ends[1]["m"]
                step = float(onp.exp(lo - a * (hi - lo) / (b - a)))
                new = evaluate(self.refit(step, strong["result"].values), step)
                trace.append(new)
                if abs(new["m"]) < abs(chosen["m"]) or len(trace) == 1:
                    chosen = new
                if abs(new["m"]) <= 3.0 * new["se"]:
                    break
                # Keep the bracket: the new point replaces the end it matches.
                ends[0 if a * new["m"] > 0 else 1] = new
            accepted = bool(abs(chosen["m"]) <= 3.0 * chosen["se"])
            if not accepted:
                warnings.warn(
                    f"dof_discrepancy: |m| = {abs(chosen['m']):.3g} exceeds "
                    f"3 se(G) = {3.0 * chosen['se']:.3g} at w = "
                    f"{chosen['weight']:.4g} after {len(trace)} refit(s); "
                    "raise max_secant, nprobe or tighten the sweep.",
                    UserWarning,
                    stacklevel=external_stacklevel(),
                )
        else:
            accepted = None
            if points[i]["m"] != 0.0:  # no fit at the interpolated weight
                chosen = {"weight": weight}
        band = None
        if noise_scale_sigma is not None:
            ends = []
            for sign in (1.0, -1.0):
                s2 = noise_scale2 + sign * 2.0 * noise_scale_sigma
                found = _dof_roots(weights, points, n_real, s2)
                if not found:
                    warnings.warn(
                        f"dof_discrepancy: no root at s² = {s2:.4g} "
                        "(non-positive or outside the sweep); that band end "
                        "is None.",
                        UserWarning,
                        stacklevel=external_stacklevel(),
                    )
                ends.append(max(w for _, w in found) if found else None)
            band = tuple(ends)
        at = {k: float(v) for k, v in chosen.items() if k != "result"}
        return DofDiscrepancy(
            weight=at["weight"],
            m=at.get("m"),
            g=at.get("g"),
            g_se=at.get("se"),
            chi2=at.get("chi2"),
            accepted=accepted,
            h=(
                2.0 * at["weight"] / noise_scale2 * at["penalty"] - at["g"]
                if isinstance(regularizer, MaxEntropy) and "g" in at
                else None
            ),
            weight_band=band,
            trace=tuple((t["weight"], t["m"], t["se"]) for t in trace),
            **fields,
        )

    def classic_maxent(self, data, path="env"):
        """The maximum-entropy weight of Gull and Skilling's "classic MaxEnt".

        For a sweep of [`MaxEntropy`][virgil.imaging.MaxEntropy] fits, the weight
        ``w`` at which ``-2 w S`` equals the number of well-measured directions in
        the image, ``N = Σ λ / (λ + w)`` (Gull 1989, Skilling 1989, both in
        *Maximum Entropy and Bayesian Methods*, Kluwer). ``S`` is the entropy
        (minus the sweep's ``penalty``) and the ``λ`` are the eigenvalues of the
        data's Gauss–Newton curvature in the entropy metric ``diag(√b) JᵀJ
        diag(√b)``. It is the stationary point of the Laplace evidence in ``w``, so
        it assumes correct error bars. Both sides are evaluated at each fit in the
        sweep and the crossing is interpolated linearly in ``log w``; ``None`` if
        the sweep does not bracket it. Like [`log_evidence`][virgil.imaging.log_evidence]
        it uses the quoted errors, and rejects a sweep fitted with ``noise=`` terms
        or one model per dataset. Fits that did not converge are used, with a
        warning if one brackets the crossing, or if there is no crossing: a fit
        stopped short usually still places the weight better than its
        neighbours do.

        Parameters
        ----------
        data : OIData or sequence of OIData
            The data the sweep was fitted to.
        path : str, optional
            Path of the regularized Image in the model (default ``"env"``).
        """
        gap = []
        for weight, penalty, result in zip(
            self.weights, self.penalty, self.results
        ):
            model = _single_model(result, "classic_maxent")
            image = model.get(path)
            if _whitened_field(image.log_brightness):
                raise TypeError("classic_maxent needs a pixel Image.")
            if image.blur_fwhm_mas is not None:
                raise ValueError(
                    "classic_maxent does not support a smoothed Image: its "
                    "entropy metric uses the raw pixels."
                )
            _, jac = _residual_jacobian(
                model, data, path + ".log_brightness", on_device=True
            )
            # dr/db = (dr/dη) / b on the support, so √b dr/db = (dr/dη) / √b.
            with run_in("float64"):
                b = onp.ravel(
                    onp.asarray(
                        cast_tree(image, "float64").brightness, dtype=float
                    )
                )
                scaled = jac[:, np.asarray(b > 0)] / np.asarray(
                    onp.sqrt(b[b > 0])
                )
            curvature = _singular_values(scaled) ** 2
            n_good = onp.sum(curvature / (curvature + weight))
            gap.append(2.0 * weight * penalty - n_good)
        gap = onp.asarray(gap)
        # Skip non-finite sweep points (NaN compares unequal, so would fake a crossing).
        finite = onp.isfinite(gap)
        gap = gap[finite]
        weights = onp.asarray(self.weights, dtype=float)[finite]
        converged = self._converged()
        crossings = onp.nonzero(onp.sign(gap[:-1]) != onp.sign(gap[1:]))[0]
        if crossings.size:
            converged = converged[finite][crossings[0] : crossings[0] + 2]
        if not converged.all():
            warnings.warn(
                "classic_maxent: "
                + (
                    "a fit bracketing the crossing did not converge"
                    if crossings.size
                    else "no crossing, and some fits did not converge"
                )
                + ". Raise max_steps and sweep again.",
                stacklevel=external_stacklevel(),
            )
        if crossings.size == 0:
            return None
        i = int(crossings[0])
        t = onp.log(weights[i : i + 2])
        fraction = gap[i] / (gap[i] - gap[i + 1])
        return float(onp.exp(t[0] + fraction * (t[1] - t[0])))


@dataclasses.dataclass(frozen=True)
class DofDiscrepancy:
    """The result of :meth:`LCurve.dof_discrepancy`.

    !!! warning "Provisional"
        May change in any 0.4.x release without a deprecation cycle.

    Attributes
    ----------
    weight : float or None
        The chosen weight: the best refit among the chosen crossing and its
        secant steps. ``None`` if ``m`` never changes sign over the sweep
        (a warning is also raised).
    m, g, g_se, chi2 : float or None
        ``m(w)``, the effective degrees of freedom ``G`` with its standard
        error, and ``χ²`` (quoted weights), at ``weight``; ``None``, as is
        ``h``, where no fit was made there (an interpolated root alone).
    n_real : float
        The number of real data.
    accepted : bool or None
        Whether ``|m| ≤ 3 g_se`` at ``weight`` (``False`` with a warning if
        not, or if there is no root); ``None`` if no refit was made.
    h : float or None
        Classic MaxEntropy's ``h(w) = 2 (w / s²) KL − G`` at ``weight``, a
        diagnostic only (``None`` unless the regularizer is a
        [`MaxEntropy`][virgil.imaging.MaxEntropy]).
    weight_band : tuple or None
        The roots at ``s² + 2σ_s`` and ``s² − 2σ_s`` from the sweep alone;
        an end is ``None`` (with a warning) if it has no root.
    roots : tuple of float
        Every interpolated root of ``m`` over the sweep, in sweep order.
    weights, m_sweep, g_sweep : array
        The sweep's weights, ``m`` and ``G``.
    trace : tuple
        ``(weight, m, g_se)`` of each refit.
    """

    n_real: float
    roots: tuple
    weights: object
    m_sweep: object
    g_sweep: object
    weight: object = None
    m: object = None
    g: object = None
    g_se: object = None
    chi2: object = None
    accepted: object = False
    h: object = None
    weight_band: object = None
    trace: tuple = ()


def _dof_roots(weights, points, n_real, s2):
    """Every root of ``m = χ²/s² − (n − G)`` over a sweep's points; none for
    a non-positive ``s²``."""
    if s2 <= 0.0:
        return []
    m = [pt["chi2"] / s2 - (n_real - pt["g"]) for pt in points]
    return _lerp_roots(weights, onp.array(m))


def _lerp_roots(weights, values):
    """``[(i, w)]``: each sign change of ``values`` from ``i`` to ``i + 1``
    (or a zero at ``i``), interpolated linearly in ``ln w``. A non-finite
    value warns and spoils its intervals."""
    found = []
    for i in range(len(values)):
        a = values[i]
        if not onp.isfinite(a):
            warnings.warn(
                f"dof_discrepancy: m is not finite at w = {weights[i]:.4g}; "
                "the intervals either side are skipped.",
                RuntimeWarning,
                stacklevel=external_stacklevel(),
            )
            continue
        if a == 0.0:
            found.append((i, float(weights[i])))
        elif i + 1 < len(values) and onp.isfinite(values[i + 1]):
            b = values[i + 1]
            if a * b < 0.0:
                lw = onp.log(weights[i : i + 2])
                found.append(
                    (i, float(onp.exp(lw[0] - a * (lw[1] - lw[0]) / (b - a))))
                )
    return found


def _hutchinson_g(
    k_matvec, h_matvec, mask, nprobe=16, tol=1e-4, maxit=2000, seed=0
):
    """``(G, se)``, ``G = Tr[K (K + H)⁻¹]`` over the pixels in ``mask``.

    Hutchinson's estimator with Rademacher probes, ``E[zᵀ K (K + H)⁻¹ z]``,
    each solve by CG; ``se`` is the standard error of the probe mean. The
    matvecs take and return flat NumPy vectors.
    """
    rng = onp.random.default_rng(seed)
    mask = onp.asarray(mask, float)

    def total(v):
        return (k_matvec(v * mask) + h_matvec(v * mask)) * mask

    values = []
    for _ in range(nprobe):
        z = rng.choice([-1.0, 1.0], size=mask.size) * mask
        y, r = onp.zeros_like(z), z.copy()  # conjugate gradients, total y = z
        d, rs, norm = r.copy(), r @ r, onp.sqrt(z @ z)
        for _ in range(maxit):
            if onp.sqrt(rs) <= tol * norm:
                break
            ad = total(d)
            curvature = d @ ad
            if not curvature > 0.0:
                raise ValueError(
                    "K + H_R is not positive definite: the regularizer's "
                    "Hessian must be positive definite on the free pixels."
                )
            a = rs / curvature
            y, r = y + a * d, r - a * ad
            rs_new = r @ r
            d, rs = r + (rs_new / rs) * d, rs_new
        else:
            if onp.sqrt(rs) > tol * norm:
                warnings.warn(
                    f"Conjugate gradients did not reach tol={tol:g} in "
                    f"{maxit} iterations: G is biased; raise maxit.",
                    RuntimeWarning,
                    stacklevel=external_stacklevel(),
                )
        values.append(z @ (k_matvec(y) * mask))
    values = onp.array(values)
    return float(values.mean()), float(values.std(ddof=1) / onp.sqrt(nprobe))


def _pixel_theta(b, sqrt):
    """The ``pixels`` leaf for fluxes ``b`` (safe at ``b <= 0``)."""
    if not sqrt:
        return b
    return np.where(b > 0.0, np.sqrt(np.where(b > 0.0, b, 1.0)), 0.0)


@eqx.filter_jit
def _flux_curvature_matvec(model, datasets, leaf, sqrt, b0, v):
    """``Jᵀ J v`` for the whitened residuals' Jacobian in pixel fluxes."""

    def residuals(b):
        changed = model.set(leaf, _pixel_theta(b, sqrt))
        return np.concatenate(
            [np.ravel(whitened_residuals(changed, d)) for d in datasets]
        )

    _, jvp = jax.linearize(residuals, b0)
    return jax.linear_transpose(jvp, b0)(jvp(v))[0]


@eqx.filter_jit
def _flux_hessian_matvec(model, regularizers, leaf, sqrt, b0, v):
    """The regularizers' Hessian-vector product in pixel fluxes."""

    def value(b):
        changed = model.set(leaf, _pixel_theta(b, sqrt))
        return sum(reg.value(changed) for reg in regularizers)

    return jax.jvp(jax.grad(value), (b0,), (v,))[1]


def _dof_point(
    result, regularizer, weight, data, s2, n_real, probe, curvature, others=()
):
    """χ², ``G`` (with its error) and ``m`` of one fit of a sweep."""
    nprobe, tol, maxit, seed = probe
    weighted = eqx.tree_at(
        lambda r: r.weight, regularizer, np.asarray(weight, dtype=float)
    )
    model = _reference(_single_model(result, "dof_discrepancy"))
    image = weighted.image(model)
    if not isinstance(image, LinearImage):
        raise TypeError("dof_discrepancy needs a LinearImage.")
    leaf = ("" if weighted.path is None else weighted.path + ".") + "pixels"
    sqrt = image.parametrization == "sqrt"
    datasets = tuple(_as_list(data))
    with run_in("float64"):
        model, datasets, weighted, others = cast_tree(
            (model, datasets, weighted, tuple(others)), "float64"
        )
        x = np.asarray(model.get(leaf), dtype=float)
        b0 = x**2 if sqrt else x
        free = onp.asarray(b0 > 0.0)
        if image.support is not None:
            free &= onp.asarray(image.support, bool)
        shape = b0.shape

        def h_matvec(v):
            out = _flux_hessian_matvec(
                model,
                (weighted, *others),
                leaf,
                sqrt,
                b0,
                np.asarray(v.reshape(shape)),
            )
            return onp.asarray(out, dtype=float).ravel()

        if curvature is None:

            def k_matvec(v):
                out = _flux_curvature_matvec(
                    model,
                    datasets,
                    leaf,
                    sqrt,
                    b0,
                    np.asarray(v.reshape(shape)),
                )
                return onp.asarray(out, dtype=float).ravel()

        else:
            k_matvec = curvature(model)
        g, se = _hutchinson_g(
            k_matvec, h_matvec, free.ravel(), nprobe, tol, maxit, seed
        )
        chi2 = float(sum(result.info["chi2"]))
        penalty = float(weighted.value(model)) / weight
    return dict(
        result=result,
        weight=weight,
        chi2=chi2,
        g=g,
        se=se,
        penalty=penalty,
        m=chi2 / s2 - (n_real - g),
    )


def _set_each(model, paths, values):
    """``model`` with each of ``paths`` set to its value, one at a time.

    The oldest zodiax does not accept a list of paths in ``set`` and ``get``.
    """
    for path, value in zip(paths, values):
        model = model.set(path, value)
    return model


# Basis vectors pushed through together when building a residual Jacobian.
_JACOBIAN_BATCH = 64


@eqx.filter_jit
def _jitted_residual_jacobian(model, datasets, path, regularizers=()):
    """Jitted body of ``_residual_jacobian``; ``path`` is one leaf's path or a tuple
    of paths, whose concatenated raveled leaves the Jacobian is taken with
    respect to.
    """
    paths = (path,) if isinstance(path, str) else tuple(path)
    if len(paths) == 1:
        leaf = np.asarray(model.get(paths[0]), dtype=float)

        def with_leaf(x):
            return model.set(paths[0], x)

    else:
        leaves = [np.asarray(model.get(p), dtype=float) for p in paths]
        shapes = [np.shape(x) for x in leaves]
        edges = onp.cumsum([0] + [int(onp.prod(s)) for s in shapes])
        leaf = np.concatenate([np.ravel(x) for x in leaves])

        def with_leaf(x):
            return _set_each(
                model,
                paths,
                [
                    x[edges[i] : edges[i + 1]].reshape(shape)
                    for i, shape in enumerate(shapes)
                ],
            )

    def residuals(x):
        changed = with_leaf(x)
        parts = [whitened_residuals(changed, d) for d in datasets]
        parts += [np.ravel(reg.residuals(changed)) for reg in regularizers]
        return np.concatenate(parts)

    n_data = sum(d.n_residuals for d in datasets) + sum(
        int(np.size(reg.residuals(model))) for reg in regularizers
    )
    n_leaf = np.size(leaf)
    # Rows (reverse mode) or columns (forward mode), whichever are fewer, in
    # batches: jacrev/jacfwd push every basis vector through at once, and the
    # memory then grows as data x data x pixels.
    if n_data < n_leaf:
        r, pullback = jax.vjp(residuals, leaf)

        def row(i):
            cotangent = np.zeros(n_data, r.dtype).at[i].set(1.0)
            return pullback(cotangent)[0].ravel()

        jac = jax.lax.map(row, np.arange(n_data), batch_size=_JACOBIAN_BATCH)
    else:
        r = residuals(leaf)

        def column(j):
            tangent = np.zeros(n_leaf, leaf.dtype).at[j].set(1.0)
            return jax.jvp(
                residuals, (leaf,), (tangent.reshape(np.shape(leaf)),)
            )[1]

        jac = jax.lax.map(
            column, np.arange(n_leaf), batch_size=_JACOBIAN_BATCH
        ).T
    return r, jac.reshape(n_data, -1)


def _residual_jacobian(model, data, path, on_device=False, regularizers=()):
    """All the whitened residuals, and their Jacobian with respect to leaves.

    ``path`` is one leaf's path or a tuple of paths. Returns NumPy
    ``(residuals, jacobian)``, float64; ``on_device=True`` leaves the
    Jacobian a JAX array. Probabilistic regularizers in ``regularizers``
    (such as ``Centroid``) append their ``residuals(model)`` to the residual
    vector and Jacobian.
    """
    datasets = tuple(_as_list(data))
    probs = tuple(
        r for r in (regularizers or ()) if getattr(r, "probabilistic", False)
    )
    if not isinstance(path, str):
        path = tuple(path)
    with run_in("float64"):
        model, datasets, probs = cast_tree((model, datasets, probs), "float64")
        r, jac = _jitted_residual_jacobian(model, datasets, path, probs)
        r = onp.asarray(r, dtype=float)
        return r, (jac if on_device else onp.asarray(jac, dtype=float))


def _singular_values(jac):
    """Singular values of ``jac`` (descending, NumPy), float64 on the device;
    QR-reduced first when far from square (the Gram matrix would lose the
    small ones)."""
    with run_in("float64"):
        a = np.asarray(jac, dtype=np.float64)
        if a.shape[0] > 2 * a.shape[1]:
            a = np.linalg.qr(a, mode="r")
        elif a.shape[1] > 2 * a.shape[0]:
            a = np.linalg.qr(a.T, mode="r")
        return onp.asarray(np.linalg.svd(a, compute_uv=False), dtype=float)


def _svd(jac):
    """``(s, Vᵀ)`` of the thin SVD of ``jac`` (NumPy), on the device in
    float64; QR-reduced first when tall, so ``U`` is never formed."""
    with run_in("float64"):
        a = np.asarray(jac, dtype=np.float64)
        if a.shape[0] > 2 * a.shape[1]:
            a = np.linalg.qr(a, mode="r")  # J = QR has R's V
        _, s, vt = np.linalg.svd(a, full_matrices=False)
        return onp.asarray(s, dtype=float), onp.asarray(vt, dtype=float)


def _single_model(model, caller):
    """The one model of a fit, for the evidence helpers. Fitted ``noise=`` terms
    (in a ``FitResult``) and per-dataset model lists are rejected: the helpers use
    the data's quoted errors.
    """
    if isinstance(model, FitResult):
        noise = [
            site
            for site in model.values
            if site.startswith(("noise.", "noise["))
        ]
        if noise:
            raise ValueError(
                f"{caller} uses the data's quoted errors, but this fit has "
                f"fitted error terms {noise}. Fit without noise=, after "
                "rescaling the errors with OIData.with_error_scale if needed."
            )
        model = model.model
    if isinstance(model, (list, tuple)):
        raise TypeError(
            f"{caller} needs a single model, not a list of models (one per "
            "dataset)."
        )
    return model


@eqx.filter_jit
def _jitted_log_norm(model, datasets):
    """The marginal nuisances' log-normalizer, summed over datasets.

    ``model_loglike`` is ``-½ Σ r² - log_norm`` plus a term that depends only on
    the data and the error terms; ``log_norm`` is ½ log det of the covariance
    factors of marginalized gains and closure offsets (zero without them).
    """
    return sum(
        _whitened_errors_and_log_norm(model, d, {})[2] for d in datasets
    )


def _log_norm(model, data):
    """The marginal nuisances' log-normalizer at ``model``, in float64."""
    datasets = tuple(_as_list(data))
    with run_in("float64"):
        model, datasets = cast_tree((model, datasets), "float64")
        return float(_jitted_log_norm(model, datasets))


def _whitened_field(obj):
    """Whether ``obj`` is a whitened field: it evaluates and has latents."""
    return callable(getattr(obj, "evaluate", None)) and hasattr(obj, "latent")


def _field_paths(model):
    """The paths of every Image in ``model`` with a whitened field."""
    return tuple(
        p
        for p, part in _parts(model)
        if isinstance(part, Image) and _whitened_field(part.log_brightness)
    )


def _latent_path(image_path):
    return (
        "log_brightness.latent"
        if image_path is None
        else image_path + ".log_brightness.latent"
    )


def _field_images(model, path, caller):
    """The paths of the Images with whitened fields that ``path`` selects: one
    path, a tuple, or ``None`` for all of them (a ``TypeError`` if there is none).
    """
    if path is None:
        found = _field_paths(model)
        if not found:
            raise TypeError(
                f"{caller} found no Image with a GaussianField in the model; "
                "give path= for an Image with one."
            )
        return found
    paths = (path,) if isinstance(path, str) else tuple(path)
    if not paths:
        raise ValueError(f"{caller} needs at least one path, not none.")
    if len(set(paths)) != len(paths):
        raise ValueError(f"{caller} was given repeated paths {paths}.")
    for p in paths:
        image = model.get(p)
        if not (
            isinstance(image, Image) and _whitened_field(image.log_brightness)
        ):
            raise TypeError(
                f"{caller} needs an Image with a GaussianField at {p!r}."
            )
    return paths


@off_limited_device()
def _evidence_latents(model, path, caller):
    """The paths of every whitened latent that ``path`` selects: those of Images
    with a GaussianField and the Gaussian-process latents of MultipoleDisks.
    ``path`` is a path or tuple of paths, or ``None`` for all in ``model``.
    """
    from .models import MultipoleDisk, _multipole_disks

    if path is None:
        images = _field_paths(model)
        disks = [
            (pre, d) for pre, d in _multipole_disks(model) if d.gp_sites()
        ]
        if not images and not disks:
            raise TypeError(
                f"{caller} found no Image with a GaussianField and no "
                "MultipoleDisk with a RadialGP or MultipoleKernel in the model; "
                "give path= for one."
            )
    else:
        paths = (path,) if isinstance(path, str) else tuple(path)
        if not paths:
            raise ValueError(f"{caller} needs at least one path.")
        images, disks = [], []
        for p in paths:
            if isinstance(model.get(p), MultipoleDisk):
                if not model.get(p).gp_sites():
                    raise TypeError(
                        f"{caller} needs a MultipoleDisk with a RadialGP or a "
                        f"MultipoleKernel at {p!r}."
                    )
                disks.append((p + ".", model.get(p)))
            else:
                images.append(p)
        if images:
            images = _field_images(model, tuple(images), caller)
        if len(set(paths)) != len(paths):
            raise ValueError(f"{caller} was given repeated paths {paths}.")
    latents = [_latent_path(p) for p in images]
    for prefix, disk in disks:
        latents.extend(f"{prefix}{rel}.z" for rel in disk.gp_sites())
    return tuple(latents)


def _log_prior(prior, value):
    """Log density of ``prior`` at a fitted value; an angle vector's is on the angle."""
    if is_angle_vector(prior):
        return prior.angle_log_prob(value)
    return prior.log_prob(value)


def log_evidence(model, data, path="env", *, priors=None, regularizers=()):
    """Laplace-approximated log evidence of a Gaussian-process fit.

    At the MAP ``model``, ``log Z ≈ -½ χ² - L - ½ |z|² - ½ log det(I + JᵀJ)``
    up to a data-only constant, with ``z`` the whitened latents of the Image's
    [`GaussianField`][virgil.fields.GaussianField] (or the Gaussian-process parts
    of a [`MultipoleDisk`][virgil.models.MultipoleDisk]), ``J`` their Jacobian and
    ``L`` the likelihood normalizer; extra priors in ``priors`` enter through
    their ``log_prob`` at the MAP and add ``-∂² log p`` (0 for a prior with a flat coordinate, such as LogUniform) to their
    ``JᵀJ`` block of the Hessian. Without ``priors=``, every non-latent parameter is held at its
    MAP: the result is a profile likelihood in them and cannot compare scenes
    with different numbers of parameters. Compare
    it across hyperparameters: it is conditional on those held in ``model`` (or
    sample them: log-uniform priors from [`gp_priors`][virgil.models.gp_priors]
    for a ``MultipoleDisk``, your own log-uniform priors on a field's ``sigma``
    and ``length_mas`` for an Image). Exact only for a linear model, and it
    assumes correct error bars (see [`error_scale`][virgil.imaging.error_scale])
    and uses the quoted errors, so no ``noise=`` terms or per-dataset models. See
    [Evidence](../imaging_gp.md#choosing-and-l-from-the-evidence).
    Source: MacKay (1992), [references](../references.md#mackay1992).

    Parameters
    ----------
    model : SourceModel or FitResult
        The MAP model, or better the [`FitResult`][virgil.fitting.FitResult], so
        fitted ``noise=`` terms are caught (``ValueError``); a list of models
        raises ``TypeError``.
    data : OIData or sequence of OIData
        The data it was fitted to.
    path : str or tuple of str or None, optional
        Path of the Image (default ``"env"``), a tuple of paths, or ``None`` for
        every such Image and disk (``TypeError`` if there is none).
    priors : dict, optional
        Priors of free parameters; non-latent parameters enter via ``log_prob``
        and their ``JᵀJ`` plus prior-precision block of the Hessian.
    regularizers : sequence, optional
        Fit regularizers; probabilistic ones (``Centroid``) enter ``χ²`` and ``J``.

    Returns
    -------
    float
    """
    model = _single_model(model, "log_evidence")
    latent_paths = _evidence_latents(model, path, "log_evidence")
    extra_paths = tuple(
        p
        for p in (priors or ())
        if p not in latent_paths and not p.endswith("_vec")
    )
    all_paths = latent_paths + extra_paths
    r, jac = _residual_jacobian(
        model, data, all_paths, on_device=True, regularizers=regularizers
    )
    chi2 = float(r @ r)
    log_norm = _log_norm(model, data)
    with run_in("float64"):
        double = cast_tree(model, "float64")
        priors = uncommit_limited(priors)
        latents = [onp.asarray(double.get(p), float) for p in latent_paths]
    z2 = sum(onp.sum(z**2) for z in latents)
    if not extra_paths:
        # log det(I + JᵀJ) = Σ log(1 + s²); the singular values avoid forming
        # the Gram matrix (see "Evidence" in docs/api/imaging.md).
        singular = _singular_values(jac)
        logdet = float(onp.sum(onp.log1p(singular**2)))
        return float(-0.5 * chi2 - log_norm - 0.5 * z2 - 0.5 * logdet)
    n_z = sum(z.size for z in latents)
    with run_in("float64"):
        jac_z = jac[:, :n_z]
        jac_extra = onp.asarray(jac[:, n_z:], dtype=float)
    singular, vt = _svd(jac_z)
    logdet = float(onp.sum(onp.log1p(singular**2)))
    c = vt @ (onp.asarray(jac_z, dtype=float).T @ jac_extra)
    # Λ = -∂² Σ log p at the MAP, by autodiff, one block per parameter. A prior
    # with a flat coordinate (LogUniform) is fitted there without its density
    # in the loss, so the MAP is the likelihood's mode and Λ = 0.
    blocks = []
    with run_in("float64"):
        for p in extra_paths:
            x = np.asarray(double.get(p), dtype=np.float64)
            if _flat_coordinate(priors[p]) is not None:
                blocks.append(onp.zeros((x.size, x.size)))
                continue

            def neg_log_prior(v, p=p, shape=x.shape):
                return -np.sum(_log_prior(priors[p], v.reshape(shape)))

            blocks.append(onp.asarray(jax.hessian(neg_log_prior)(x.ravel())))
    precision = scipy.linalg.block_diag(*blocks)
    schur = (
        jac_extra.T @ jac_extra + precision - (c.T / (1.0 + singular**2)) @ c
    )
    sign, logdet_extra = onp.linalg.slogdet(schur)
    if sign <= 0:
        return float(-onp.inf)
    with run_in("float64"):
        log_prior = sum(
            float(
                np.sum(
                    _log_prior(
                        priors[p], np.asarray(double.get(p), np.float64)
                    )
                )
            )
            for p in extra_paths
        )
    extra_term = (
        log_prior
        + 0.5 * jac_extra.shape[1] * float(onp.log(2.0 * onp.pi))
        - 0.5 * float(logdet_extra)
    )
    return float(-0.5 * chi2 - log_norm - 0.5 * z2 - 0.5 * logdet + extra_term)


def evidence_weights(log_z, *axes, log=True):
    """Normalized weights of a grid of log evidences, for averaging over it.

    !!! warning "Provisional"
        May change in any 0.4.x release without a deprecation cycle.

    Experimental: it failed a controlled check against NUTS ([`gp_hyper_weights_vs_nuts`](https://github.com/benjaminpope/virgil-validation/tree/main/results/gp_hyper_weights_vs_nuts) in
    virgil-validation); do not use it for uncertainties.

    ``w ∝ exp(log_z − max) · Δ`` with ``Δ`` the product over ``axes`` of
    trapezoid cell widths: quadrature of the hyperposterior under a prior that
    is uniform in the coordinate used. Scales (σ, ℓ) get log-uniform priors, so
    their widths are in the logarithm; a coordinate that is not a scale, such
    as the spectral ``order``, needs ``log=False``. A single dominant weight, or
    appreciable weight on an edge of an axis, means the grid does not resolve
    the posterior: refine it around its best point.

    Source: Rue, Martino & Chopin (2009), [references](../references.md#rue2009).
    Their grid is eigen-rotated and equally weighted; this one is rectilinear
    and geometric, with trapezoid weights, and the evidence is the
    Gauss–Newton Laplace one of [`log_evidence`][virgil.imaging.log_evidence].

    Parameters
    ----------
    log_z : array-like
        Log evidences on a rectilinear grid, one dimension per axis.
    *axes : array-like
        The ascending coordinate values of each dimension (positive for those
        with ``log=True``).
    log : bool or sequence of bool, optional
        Per axis, whether the prior is uniform in the logarithm of the
        coordinate (the default for all axes) or in the coordinate.

    Returns
    -------
    numpy.ndarray
        Weights of the shape of ``log_z``, summing to 1; non-finite entries
        of ``log_z`` get 0 (``ValueError`` if none is finite).
    """
    log_w = _log_quadrature(log_z, axes, log)
    if not onp.isfinite(log_w).any():
        raise ValueError("evidence_weights needs a finite log evidence.")
    weights = onp.exp(log_w - log_w.max())
    return weights / weights.sum()


def _log_quadrature(log_z, axes, log=True):
    """``log_z`` plus the log trapezoid cell widths of ``axes``, in log
    coordinate where ``log`` is true (``-inf`` where ``log_z`` is not finite)."""
    log_z = onp.asarray(log_z, dtype=float)
    log_w = onp.where(onp.isfinite(log_z), log_z, -onp.inf)
    if len(axes) != log_z.ndim:
        raise ValueError(
            f"evidence_weights needs one axis per dimension of log_z "
            f"({log_z.ndim}), not {len(axes)}."
        )
    logs = onp.broadcast_to(log, len(axes))
    for k, x in enumerate(axes):
        t = onp.asarray(x, dtype=float)
        t = onp.log(t) if logs[k] else t
        # NaN (the log of a non-positive value) fails the comparison too.
        if t.shape != (log_z.shape[k],) or not onp.all(onp.diff(t) > 0):
            raise ValueError(
                f"axis {k} must be {log_z.shape[k]} ascending values "
                "(positive for a log axis)."
            )
        gap = onp.diff(t)
        # Half the gap to each neighbour; a lone point has width 1.
        cell = (
            onp.ones(1)
            if t.size == 1
            else 0.5 * (onp.r_[0.0, gap] + onp.r_[gap, 0.0])
        )
        log_w = log_w + onp.log(cell).reshape(
            [-1 if i == k else 1 for i in range(log_z.ndim)]
        )
    return log_w


@eqx.filter_jit
def _render_latents(
    model, latent_path, latents, npix, fov_mas
):  # deliberate: jit boundary
    """The whole model rendered with each of ``latents`` at its field.

    ``latent_path`` is one path with ``latents`` an array, or a tuple of
    paths with ``latents`` a tuple of arrays, each with a leading draw axis.
    """
    if isinstance(latent_path, str):

        def put(x):
            return model.set(latent_path, x)

    else:

        def put(x):
            return _set_each(model, latent_path, x)

    return jax.vmap(lambda x: put(x).render(npix, fov_mas))(latents)


# deliberate: 3 standard deviations of the χ² of N points, sqrt(2N)
_MISFIT_SIGMAS = 3.0


@eqx.filter_jit
def _jitted_draw_chi2(model, datasets, probs, paths, values):
    """Raw χ² of ``model`` with each draw of ``values`` set at ``paths``."""

    def chi2(x):
        changed = _set_each(model, paths, x)
        parts = [whitened_residuals(changed, d) for d in datasets]
        parts += [np.ravel(reg.residuals(changed)) for reg in probs]
        r = np.concatenate(parts)
        return r @ r

    return jax.lax.map(chi2, values, batch_size=_JACOBIAN_BATCH)


def _draw_chi2(model, data, regularizers, paths, pieces):
    """Raw χ² (quoted errors) of the model at each draw, float64."""
    datasets = tuple(_as_list(data))
    probs = tuple(
        r for r in (regularizers or ()) if getattr(r, "probabilistic", False)
    )
    with run_in("float64"):
        model, datasets, probs = cast_tree((model, datasets, probs), "float64")
        values = tuple(np.asarray(x, dtype=np.float64) for x in pieces)
        out = _jitted_draw_chi2(model, datasets, probs, tuple(paths), values)
        return onp.asarray(out, dtype=float)


def _warn_misfit(chi2, chi2_map, expected, n_data):
    """Warn if a draw χ² is not finite, or the median exceeds ``expected`` by
    over ``3 sqrt(2 n_data)`` less three standard errors of the median."""
    chi2 = onp.where(onp.isfinite(chi2), chi2, onp.inf)
    excess = chi2 - expected
    n = excess.size
    # deliberate: the MAD, not the standard deviation, which one outlying draw
    # inflates until the warning never fires
    mad = 1.4826 * onp.median(onp.abs(excess - onp.median(excess)))
    se = 1.2533 * mad / onp.sqrt(n) if n > 1 else onp.inf
    if not onp.all(onp.isfinite(chi2)) or (
        onp.median(excess) - _MISFIT_SIGMAS * se
        > _MISFIT_SIGMAS * onp.sqrt(2.0 * n_data)
    ):
        warnings.warn(
            "The Laplace draws misfit the data more than the Gaussian itself "
            f"predicts: median χ² per datum {onp.median(chi2) / n_data:.3g} "
            f"against {onp.median(chi2_map) / n_data:.3g} at the MAP. The "
            "draws, and pixel uncertainties made from them, are not reliable "
            "here; sample with NUTS (see the imaging_sampling tutorial).",
            UserWarning,
            stacklevel=external_stacklevel(),
        )


# deliberate: 1 draw in 1000 inside the supports, a budget cap.
_DRAW_ROUNDS = 1000


def laplace_samples(
    model,
    data,
    n,
    key,
    path="env",
    npix=None,
    fov_mas=None,
    *,
    priors=None,
    regularizers=(),
):
    """Draws from the Laplace posterior of a Gaussian-field image.

    The whitened latents ``z`` are drawn from ``N(z₀, (I + JᵀJ)⁻¹)`` about the
    MAP ``z₀``, the approximation of [`log_evidence`][virgil.imaging.log_evidence].
    With ``priors``, the latents' covariance is the marginal one of the full
    Hessian, with the other parameters' columns in ``J``. They are drawn in
    their own units, each prior adding minus the Hessian of its log density at
    the MAP (a Normal ``1/σ²``, a uniform nothing, and nothing where that would
    be negative, as for a log-uniform), and a draw outside a prior's support is
    drawn again, so a parameter at a bound has a Gaussian truncated there;
    ``ValueError`` if hardly any draws are inside. A log-uniform parameter's
    posterior is narrower towards zero than this. Exact only for a linear model, assumes correct error bars, uses the quoted
    errors and is conditional on the hyperparameters held in ``model`` (or sample
    them, as for [`log_evidence`][virgil.imaging.log_evidence]).

    Each draw's raw χ² on the quoted errors is returned. The Gaussian, before
    any truncation, predicts its mean to be the MAP's plus
    ``γ = Σ s²/(1 + s²)`` over the singular values ``s`` of ``J`` (the effective
    number of fitted parameters; the extra parameters add theirs), so this
    warns when the median draw exceeds that by more than ``3 sqrt(2 N)``, ``N``
    the number of residuals, after allowing the median three of its standard
    errors (so a few draws, or a poor MAP fit, do not warn), or when any χ² is
    not finite: the draws, and pixel uncertainties from them, are then not
    reliable. A controlled check at large ``σ`` failed this; see
    [Imaging, part 5](../imaging_sampling.md#what-about-and-l). The χ² costs
    one forward model per draw.

    Source: MacKay (1992), [references](../references.md#mackay1992); the
    covariance form is shared with MGVI, Knollmüller & Enßlin (2019),
    [references](../references.md#knollmuller2019) (no iteration).

    Parameters
    ----------
    model : SourceModel or FitResult
        The MAP model, or the [`FitResult`][virgil.fitting.FitResult] (fitted
        ``noise=`` terms raise ``ValueError``, lists of models ``TypeError``).
    data : OIData or sequence of OIData
        The data it was fitted to.
    n : int
        Number of draws.
    key : jax.Array
        A JAX random key.
    path : str or tuple of str or None, optional
        Path of the Image (default ``"env"``), a tuple of paths, or ``None`` for
        every Image with a GaussianField (``TypeError`` if there is none).
    npix, fov_mas : int and float, optional
        Together, also render the whole model for each draw (see
        [`SourceModel.render`][virgil.models.SourceModel.render]); one alone
        raises ``ValueError``.
    priors : dict or sequence of str, optional
        Free parameters besides the latents: a dict of their priors, or bare
        paths, which are taken as flat and unbounded, as angle vectors are.
    regularizers : sequence, optional
        Fit regularizers; probabilistic ones (``Centroid``) enter ``J``.

    Returns
    -------
    dict
        ``"latents"``, an array ``(n, *latent.shape)`` (a dict by Image path if
        several are selected), and with ``npix`` and ``fov_mas`` ``"images"``,
        ``(n, npix, npix)`` unit-sum images of the whole model, and
        ``"chi2"``, the raw χ² of each draw's model (``(n,)``), with
        ``"chi2_map"``, the MAP's.
    """
    out, expected, n_data = _laplace_draws(
        model, data, n, key, path, npix, fov_mas, priors, regularizers
    )
    _warn_misfit(out["chi2"], out["chi2_map"], expected, n_data)
    return out


@off_limited_device()  # reads float64 leaves and slices a float64 Jacobian
def _laplace_draws(
    model, data, n, key, path, npix, fov_mas, priors, regularizers
):
    """``laplace_samples``' dict, the Gaussian's expected draw χ² (the MAP's
    plus ``tr(J H⁻¹ Jᵀ)``, ``H`` the Hessian drawn from) and the residual count.
    """
    if (npix is None) != (fov_mas is None):
        raise ValueError(
            "laplace_samples renders images only given both npix and fov_mas."
        )
    model = _single_model(model, "laplace_samples")
    fields = tuple(
        (p, _latent_path(p))
        for p in _field_images(model, path, "laplace_samples")
    )
    latent_paths = tuple(latent for _, latent in fields)
    extra_paths = tuple(
        p
        for p in (priors or ())
        if p not in latent_paths and not p.endswith("_vec")
    )
    all_paths = latent_paths + extra_paths
    r, jac = _residual_jacobian(
        model, data, all_paths, on_device=True, regularizers=regularizers
    )
    zs = [onp.asarray(model.get(p), dtype=float) for p in all_paths]
    z = onp.concatenate([x.ravel() for x in zs])
    n_z = sum(x.size for x in zs[: len(fields)])
    jac_z = jac[:, :n_z]
    singular, vt = _svd(jac_z)
    first, second = jax.random.split(key)
    e1 = onp.asarray(jax.random.normal(first, (n, singular.size)), float)
    e2 = onp.asarray(jax.random.normal(second, (n, n_z)), float)
    # V diag((1+s²)^-½) ε₁ along the data's directions, and ε₂ projected
    # off them, (I - VVᵀ) ε₂, along the prior's.
    draws = (e1 / onp.sqrt(1.0 + singular**2)) @ vt
    draws += e2 - (e2 @ vt.T) @ vt
    gamma = float(onp.sum(singular**2 / (1.0 + singular**2)))
    if extra_paths:
        precision, inside = _prior_terms(
            priors, extra_paths, zs[len(fields) :]
        )
        jac_extra = onp.asarray(jac[:, n_z:], dtype=float)
        c = vt @ (onp.asarray(jac_z, dtype=float).T @ jac_extra)
        a_inv_b = vt.T @ (c / (1.0 + singular[:, None] ** 2))
        schur = jac_extra.T @ jac_extra - (c.T / (1.0 + singular**2)) @ c
        schur += precision
        # The latents' draw given the others is Gaussian and unbounded, so
        # redrawing the others alone truncates the joint Gaussian exactly.
        draws_extra = _truncated_normal(
            jax.random.split(second)[1],
            onp.linalg.inv(schur),
            z[n_z:],
            inside,
            n,
        )
        # The draw's residual change is J_z u + (J_e - J_z A⁻¹B) δ_e, with u and
        # δ_e ~ N(0, S⁻¹) independent: the second term's mean square adds.
        shift = jac_extra - onp.asarray(jac_z, dtype=float) @ a_inv_b
        gamma += float(onp.trace(onp.linalg.solve(schur, shift.T @ shift)))
        draws = onp.hstack([draws - draws_extra @ a_inv_b.T, draws_extra])
    flat = z + draws
    edges = onp.cumsum([0] + [x.size for x in zs])
    pieces = [
        flat[:, edges[i] : edges[i + 1]].reshape((n,) + x.shape)
        for i, x in enumerate(zs)
    ]
    latent_pieces = pieces[: len(fields)]
    if len(latent_pieces) == 1:
        out = {"latents": latent_pieces[0]}
    else:
        out = {
            "latents": {
                "" if image is None else image: piece
                for (image, _), piece in zip(fields, latent_pieces)
            }
        }
    chi2_map = float(r @ r)
    out["chi2"] = _draw_chi2(model, data, regularizers, all_paths, pieces)
    out["chi2_map"] = chi2_map
    if npix is not None and fov_mas is not None:
        dtypes = [np.asarray(model.get(p)).dtype for p in all_paths]
        if len(pieces) == 1:
            where = all_paths[0]
            values = np.asarray(pieces[0], dtype=dtypes[0])
        else:
            where = all_paths
            values = tuple(
                np.asarray(piece, dtype=dtype)
                for piece, dtype in zip(pieces, dtypes)
            )
        out["images"] = onp.asarray(
            _render_latents(model, where, values, int(npix), float(fov_mas))
        )
    return out, chi2_map + gamma, int(r.size)


def _prior_terms(priors, paths, values):
    """``(precision, inside)`` of the parameters at ``paths``, flattened:
    minus the Hessian of each prior's log density at ``values``, and the rows
    of an array of draws that lie in every support. Bare paths and angle
    vectors are flat."""
    given = priors if isinstance(priors, dict) else {}
    ends = onp.cumsum([0] + [v.size for v in values])
    precision = onp.zeros((ends[-1], ends[-1]))
    supports = []
    with run_in("float64"):
        for p, v, start, stop in zip(paths, values, ends, ends[1:]):
            if p not in given or is_angle_vector(given[p]):
                continue
            log_prob = lambda x, prior=given[p]: np.sum(prior.log_prob(x))  # noqa: E731
            curvature = -jax.hessian(log_prob)(np.asarray(v, float))
            w, vec = onp.linalg.eigh(
                onp.nan_to_num(onp.reshape(curvature, (v.size, v.size)))
            )
            # A log density that curves upwards (log-uniform) is left out, so
            # that the Gaussian's covariance stays positive definite.
            block = (vec * onp.maximum(w, 0.0)) @ vec.T
            precision[start:stop, start:stop] = block
            supports.append((start, stop, v.shape, given[p].support))

    def inside(draws):
        keep = onp.ones(len(draws), bool)
        with run_in("float64"):
            for start, stop, shape, support in supports:
                x = draws[:, start:stop].reshape((len(draws), *shape))
                ok = onp.asarray(support(np.asarray(x)))
                keep &= ok.reshape(len(draws), -1).all(axis=1)
        return keep

    return precision, inside


def _truncated_normal(key, covariance, centre, inside, n):
    """``n`` deviations from ``N(0, covariance)`` whose ``centre`` plus
    deviation is ``inside``, by drawing again."""
    chol = onp.linalg.cholesky(covariance)
    kept, total = [], 0
    for i in range(_DRAW_ROUNDS):
        batch = jax.random.fold_in(key, i) if i else key
        e = onp.asarray(jax.random.normal(batch, (n, len(centre))), float)
        draws = e @ chol.T
        kept.append(draws[inside(centre + draws)])
        total += len(kept[-1])
        if total >= n:
            return onp.concatenate(kept)[:n]
    raise ValueError(
        f"laplace_samples: only {total} of {_DRAW_ROUNDS * n} Gaussian draws "
        "lie inside the priors' supports, so the Gaussian is no guide to this "
        "posterior (parameters at bounds, or barely constrained). Fix them, "
        "or sample with NUTS (virgil.fitting.numpyro_model)."
    )


@eqx.filter_jit
def _jitted_white_jacobian(model, datasets, paths, regularizers):
    """The Jacobian of the white residual of ``datasets`` (``white_problem``'s
    ``x``), then of the regularizers' residuals, with respect to the raveled
    leaves at ``paths``."""
    leaves = [np.asarray(model.get(p), dtype=float) for p in paths]
    edges = onp.cumsum([0] + [v.size for v in leaves])
    leaf = np.concatenate([v.ravel() for v in leaves])

    def residuals(x):
        values = [
            x[a:b].reshape(v.shape)
            for a, b, v in zip(edges, edges[1:], leaves)
        ]
        changed = _set_each(model, paths, values)
        parts = [white_problem(changed, d).x for d in datasets]
        parts += [np.ravel(reg.residuals(changed)) for reg in regularizers]
        return np.concatenate(parts)

    r, pullback = jax.vjp(residuals, leaf)

    def row(i):
        return pullback(np.zeros_like(r).at[i].set(1.0))[0]

    def column(j):
        tangent = np.zeros_like(leaf).at[j].set(1.0)
        return jax.jvp(residuals, (leaf,), (tangent,))[1]

    # Rows (reverse mode) or columns (forward), whichever are fewer.
    if r.size < leaf.size:
        return jax.lax.map(row, np.arange(r.size), batch_size=_JACOBIAN_BATCH)
    return jax.lax.map(
        column, np.arange(leaf.size), batch_size=_JACOBIAN_BATCH
    ).T


def _pooled_white_problem(model, datasets, by_observable):
    """One ``WhiteProblem`` over ``datasets``, its groups per kind of observable
    or (``by_observable=False``) the single group ``"all"``."""
    problems = [white_problem(model, d) for d in datasets]
    nuisance, rows, start = {}, {}, 0
    for i, p in enumerate(problems):
        for name, part in p.nuisance.items():
            nuisance[f"{i}:{name}"] = part
            rows[f"{i}:{name}"] = p.rows[name] + start
        start += p.x.shape[0]
    groups = NoiseGroups.pooled(
        [
            p.groups if by_observable else d.noise_groups(None)
            for p, d in zip(problems, datasets)
        ]
    )
    x = np.concatenate([p.x for p in problems])
    return WhiteProblem(x, nuisance, rows, groups)


def _scale_columns(jac, n_data, n_z):
    """``(dense, flat)``: the columns of the Jacobian of the white residual
    (``n_data`` rows, then the regularizers') in the ``n_z`` latents, ready for
    ``group_scales``, and in the other free parameters, as they are."""
    dense, extra = jac[:n_data, :n_z], jac[:n_data, n_z:]
    reg = jac[n_data:, :n_z]
    if reg.shape[0]:
        # A probabilistic regularizer (e.g. Centroid) adds prior precision
        # J_regᵀJ_reg to the latents, which does not scale with the errors;
        # whiten the latent columns by (I + J_regᵀJ_reg)^(-1/2).
        s_reg, vt_reg = _svd(reg)
        shrink = 1.0 / onp.sqrt(1.0 + s_reg**2) - 1.0
        dense = dense + ((dense @ vt_reg.T) * shrink) @ vt_reg
    if n_z > n_data:
        # Only J Jᵀ enters, so Rᵀ from Jᵀ = QR replaces J: n_data columns.
        dense = np.linalg.qr(dense.T, mode="r").T
    return dense, extra


def unscalable_nuisances(d):
    """What in dataset ``d`` has a covariance that does not scale with its errors.

    Calibration gains, closure-phase offsets and extra blocks with data that
    are marginalized, have a finite ``prior_width`` or have nuisance modes: a
    list of phrases. Used only by ``DiskPipeline``'s ``error_scale="auto"``;
    [`error_scale`][virgil.imaging.error_scale] weights all of these.
    """
    reasons = []
    if d._has_gain_modes:
        reasons.append("calibration gains (with_gains)")
    if d.phase_offsets is not None:
        reasons.append("closure-phase offsets (with_closure_offsets)")
    for b in d.extras:
        if not onp.size(b.data()):
            continue
        if b.model_dependent_covariance:
            reasons.append(f"a marginalized {b.kind} block")
        elif getattr(b, "prior_width", None) is not None:
            reasons.append(f"a {b.kind} block with a finite prior_width")
        elif getattr(b, "modes", None) is not None:
            reasons.append(f"a {b.kind} block with nuisance modes")
    return reasons


def error_scale(
    model,
    data,
    path="env",
    *,
    by_observable=False,
    priors=None,
    regularizers=(),
    full=False,
):
    r"""Re-estimate the scale of the error bars from a Gaussian-field fit.

    Returns the factor ``s`` to multiply every error bar by for consistency with
    the fit (``s < 1``: bars too large), solving ``s² = χ² / (N − γ)`` with
    ``γ`` the effective number of parameters the data measure; see
    [Error scale](../imaging_gp.md#are-the-error-bars-right). Fit, call this,
    rescale with [`OIData.with_error_scale`][virgil.oidata.OIData.with_error_scale]
    and refit, until ``s`` settles at 1: the latents are held at the fitted MAP,
    so one call can be tens of percent from the evidence maximum. A call that
    does not converge also returns 1, with a warning (``report["converged"]``
    is then False). A noise group with under one effective degree of freedom
    keeps 1 too, with a warning. Refit before choosing hyperparameters (bars that are too large make the evidence
    over-regularize). ``s > 2`` means a failed model or calibration problem, not
    a noise fix, and warns.

    With a line window, differential phases with the default flat prior count
    only the line channels, but the continuum channels too with a finite
    ``prior_width``, so the two give different scales; see
    [differential phases](../spectro_observables.md#differential-phases).

    Gains, closure-phase offsets and the nuisances of extra blocks
    (experimental) are marginalized at their stated widths, which are not
    scaled; they are linearized at the fit. The quoted errors are used, so no
    ``noise=`` terms or per-dataset models.
    Source: MacKay (1992), [references](../references.md#mackay1992); Harville
    (1977), [references](../references.md#harville1977).

    Parameters
    ----------
    model : SourceModel or FitResult
        The MAP model, as for [`log_evidence`][virgil.imaging.log_evidence].
    data : OIData or sequence of OIData
        The data it was fitted to.
    path : str or tuple of str or None, optional
        Path of the Image (default ``"env"``), a tuple of paths, or ``None`` for
        every such Image and disk (``TypeError`` if there is none).
    by_observable : bool, optional
        One scale per kind of observable instead of one for all.
    priors : dict or sequence of str, optional
        Free parameters (priors or paths) besides the latents. They count as
        fitted out of the data, with no prior.
    regularizers : sequence, optional
        Fit regularizers; probabilistic ones (``Centroid``) add to the prior
        precision of the latents.
    full : bool, optional
        Also return the report: raw ``chi2_total`` and ``n_total`` first, then
        ``groups`` (``"all"``, or one per kind): ``chi2``, ``n``, ``gamma``,
        ``n_minus_gamma``, ``s``, ``s_se``; then ``n_flat``, ``converged``,
        ``iterations``, ``residual``. ``s_se`` ignores the coupling between
        groups, so it can be about 20% too small.

    Returns
    -------
    float or dict
        The scale ``s``, or with ``by_observable=True`` a dict from each
        observable kind (``"vis"``, ``"phi"``, ...) to its scale, ready for
        ``OIData.with_error_scale``. All 1, with a warning, if the estimator
        did not converge.
    report : dict
        Only with ``full=True``, as ``(s, report)``.

    Raises
    ------
    ValueError
        If a kind is fitted exactly or has no degrees of freedom left.

    Warns
    -----
    UserWarning
        Scales not converged, ``s > 2``, or closure phases far from the model
        (as when 180° out, which the scales cannot show). A combination of
        ``priors`` that the data barely see, which may make the scales
        miscount the parameters.
    """
    model = _single_model(model, "error_scale")
    latent_paths = _evidence_latents(model, path, "error_scale")
    extra_paths = tuple(
        p
        for p in (priors or ())
        if p not in latent_paths and not p.endswith("_vec")
    )
    probs = tuple(
        r for r in (regularizers or ()) if getattr(r, "probabilistic", False)
    )
    with run_in("float64"):
        model, datasets, probs = cast_tree(
            (model, tuple(_as_list(data)), probs), "float64"
        )
        problem = _pooled_white_problem(model, datasets, by_observable)
        jac = _jitted_white_jacobian(
            model, datasets, latent_paths + extra_paths, probs
        )
        n_z = sum(int(onp.size(model.get(p))) for p in latent_paths)
        n_data = problem.x.shape[0]
        dense, flat = _scale_columns(jac, n_data, n_z)
        if extra_paths:
            closed = tuple(closed_triangles(d) for d in datasets)
            columns = _jitted_white_jacobian(model, closed, extra_paths, ())
            flat = columns[:n_data, -flat.shape[1] :]
        if flat.shape[1]:
            # A column at round-off of ``dense`` (the total flux of a
            # normalized image) is noise of float32 inputs, not a parameter.
            # The noise is relative to each row, or to one error bar.
            size = np.maximum(np.linalg.norm(dense, axis=1), 1.0)
            floor = np.linalg.norm(dense / size[:, None], 2)
            floor = floor * onp.finfo(onp.float32).eps
            flat = flat_basis(flat, floor, datasets, "error_scale", size)
        else:
            flat = None
        report = group_scales(problem, dense=dense, flat=flat)
    if report["converged"]:
        scales = {k: g["s"] for k, g in report["groups"].items()}
    else:
        warnings.warn(
            "error_scale: the noise scales did not converge, so 1 is returned: "
            "leave the errors as they are.",
            stacklevel=external_stacklevel(),
        )
        scales = dict.fromkeys(report["groups"], 1.0)
    phi = scales.get("phi", 1.0) if by_observable else scales["all"]
    for d in datasets:
        warn_flipped_phases(model, d, phi, "error_scale", "the model")
    s = scales if by_observable else scales["all"]
    return (s, report) if full else s


def l_curve(
    model,
    priors,
    data,
    regularizer,
    weights,
    others=(),
    *,
    warm_start=True,
    **fit_options,
):
    """Fit a model over a range of weights for one regularizer.

    The weights are fitted from largest to smallest, each starting from the
    previous solution. Plot ``penalty`` against ``chi2`` (log axes) to see the
    trade-off, and compare [`LCurve.corner`][virgil.imaging.LCurve.corner] and
    [`LCurve.discrepancy`][virgil.imaging.LCurve.discrepancy] with the images
    either side: there is usually a wide range of good weights.

    Parameters
    ----------
    model, priors, data
        As for [`fit`][virgil.fitting.fit].
    regularizer : TSV, TV, MaxEntropy, Laplacian, StarletL1 or LogSum
        The regularizer whose ``weight`` is swept (its own is ignored).
    weights : sequence of float
        The weights to try (sorted internally, largest first). Each is the
        final ``weight``: the regularizer's ``n_data`` factor is not applied.
    others : sequence, optional
        Further regularizers kept fixed, e.g. a
        [`Centroid`][virgil.imaging.Centroid] prior.
    warm_start : bool, optional
        Start each fit from the previous, stronger one (default), or every
        fit from ``model`` (and ``init``). Use ``False`` for penalties that
        switch pixels off, such as [`LogSum`][virgil.imaging.LogSum]: pixels
        a strong weight has driven dark cannot recover in the weaker fits
        that follow.
    **fit_options
        Passed to [`fit`][virgil.fitting.fit].

    Returns
    -------
    LCurve
    """
    weights = sorted((float(w) for w in weights), reverse=True)
    if not weights or not all(onp.isfinite(w) and w > 0.0 for w in weights):
        raise ValueError(
            f"weights must be a non-empty sequence of finite positive numbers, "
            f"not {weights}."
        )
    results, chi2, chi2_red, penalty = [], [], [], []
    start = init = fit_options.pop("init", None)
    with _float32_warned_once() as said:
        for weight in weights:
            weighted = eqx.tree_at(
                lambda r: r.weight,
                regularizer,
                np.asarray(weight, dtype=float),
            )
            result = fit(
                model,
                priors,
                data,
                [weighted, *others],
                init=init,
                **fit_options,
            )
            init = result.values if warm_start else start
            results.append(result)
            chi2.append(sum(result.info["chi2"]))
            chi2_red.append(
                [
                    c / n
                    for c, n in zip(result.info["chi2"], result.info["ndata"])
                ]
            )
            penalty.append(
                float(weighted.value(_reference(result.model))) / weight
            )

    def refit(weight, init):
        weighted = eqx.tree_at(
            lambda r: r.weight, regularizer, np.asarray(weight, dtype=float)
        )
        with _float32_warned_once(said):
            return fit(
                model,
                priors,
                data,
                [weighted, *others],
                init=init,
                **fit_options,
            )

    return LCurve(
        np.asarray(weights),
        np.asarray(chi2),
        np.asarray(chi2_red),
        np.asarray(penalty),
        results,
        refit,
        tuple(others),
        int(sum(results[0].info["ndata"])) if results else None,
    )


@eqx.filter_jit
def _jitted_residuals(model, observations):
    return tuple(whitened_residuals(model, d) for d in observations)


def _residual_vector(model, observations):
    """All the whitened residuals as one float64 array."""
    with run_in("float64"):
        model64, obs64 = cast_tree((model, tuple(observations)), "float64")
        parts = _jitted_residuals(model64, obs64)
        return onp.concatenate([onp.ravel(onp.asarray(x)) for x in parts])


def chi2_by_observable(model, data, path=None):
    """Raw χ² of a model for each kind of observable, on the quoted errors.

    The errors are the data's own (no ``noise=`` terms). Closure phases from
    four or more telescopes contribute their whitened combinations, and their
    periodic penalty rows (see
    [`whitened_residuals`][virgil.likelihood.whitened_residuals]) add to the χ²
    but not to the count.

    Parameters
    ----------
    model : SourceModel
        The model.
    data : OIData or sequence of OIData
        The data.
    path : str or tuple of str, optional
        Path(s) of the Gaussian-process Images, as for
        [`log_evidence`][virgil.imaging.log_evidence]. If given, the
        result also holds ``n_gamma``.

    Returns
    -------
    dict
        ``chi2``, ``n`` and ``chi2_red`` (χ² per independent datum), each a
        dict from the kinds of observable (``"vis"``, ``"phi"``, then any
        extras) and ``"total"`` to a number. With ``path``, ``n_gamma``:
        MacKay's number of well-determined latent parameters,
        ``Σ s²/(1 + s²)`` over the singular values ``s`` of the Jacobian of
        the whitened residuals by the latents.

    Warns if a dataset has calibration gains coupled to amplitude blocks:
    whitening then mixes rows across observables, so only the total is exact.
    """
    observations = _as_list(data)
    if any(
        d.gains is not None and d.gains.n_vis != onp.size(d.vis)
        for d in observations
    ):
        warnings.warn(
            "chi2_by_observable: calibration gains whiten across rows of "
            "different observables, so the per-observable χ² here is "
            "approximate; the total is exact.",
            UserWarning,
            stacklevel=external_stacklevel(),
        )
    rows, counts = rows_by_kind(observations)
    r = _residual_vector(model, observations)
    chi2 = {kind: float(onp.sum(r[idx] ** 2)) for kind, idx in rows.items()}
    n = dict(counts)
    chi2["total"] = float(onp.sum(r**2))
    n["total"] = sum(counts.values())
    out = {
        "chi2": chi2,
        "n": n,
        "chi2_red": {k: chi2[k] / n[k] for k in chi2},
    }
    if path is not None:
        single = _single_model(model, "chi2_by_observable")
        latents = _evidence_latents(single, path, "chi2_by_observable")
        _, jac = _residual_jacobian(single, data, latents, on_device=True)
        s2 = _singular_values(jac) ** 2
        out["n_gamma"] = float(onp.sum(s2 / (1.0 + s2)))
    return out


def _no_baselines(observations):
    """Why the visibility residual rows have no baselines, or ``None``."""
    for d in observations:
        if d.vis_mat is not None:
            return (
                "The visibilities are a linear combination of samples "
                "(vis_mat), so they have no baseline of their own."
            )
        if d._has_gain_modes:
            return (
                "The visibilities carry calibration gains, whose "
                "marginalization mixes the residual rows, so a row does "
                "not belong to one baseline."
            )
    if "vis" not in rows_by_kind(observations)[0]:
        return "The data have no visibilities."
    return None


def short_baseline_residual(model, data, quantile=0.2):
    """Mean whitened visibility residual on the shortest baselines.

    A reconstruction that loses flux on large scales leaves a coherent residual
    on the shortest frequencies though the total χ² looks fine (the test of
    MACIM, Ireland et al. 2006). The residuals are (model − data)/σ, so the
    mean of ``n`` of them has standard error ``1/√n`` if the model is right.

    Parameters
    ----------
    model : SourceModel
        The model.
    data : OIData or sequence of OIData
        The data. Visibilities in a linear combination (``vis_mat``, as in
        kernel-phase and DISCO data) and data with calibration gains are
        not supported: a ``ValueError``.
    quantile : float, optional
        The fraction of visibility samples, shortest first by B/λ, that
        are used (default 0.2).

    Returns
    -------
    tuple of float
        ``(mean, standard_error)``.
    """
    if not 0.0 < quantile <= 1.0:
        raise ValueError(f"quantile must be in (0, 1], not {quantile}.")
    observations = _as_list(data)
    reason = _no_baselines(observations)
    if reason:
        raise ValueError(reason)
    rows, _ = rows_by_kind(observations)
    r = _residual_vector(model, observations)[rows["vis"]]
    rho = []  # spatial frequency B/λ of each visibility row of the residuals
    for d in observations:
        b = onp.hypot(
            onp.ravel(onp.asarray(d.u, float)),
            onp.ravel(onp.asarray(d.v, float)),
        )
        lam = onp.broadcast_to(onp.ravel(onp.asarray(d.wavel, float)), b.shape)
        if d.vis_index is not None:
            keep = onp.asarray(d.vis_index)
            b, lam = b[keep], lam[keep]
        rho.append(b / lam)
    rho = onp.concatenate(rho)
    n = max(1, int(round(quantile * rho.size)))
    shortest = onp.argsort(rho, kind="stable")[:n]
    return float(onp.mean(r[shortest])), float(1.0 / onp.sqrt(n))


def residual_image(model, data, npix, pixel_scale_mas, rotation_deg=0.0):
    """The residual dirty map of a model, for any observable.

    The normalized χ² gradient ``-g_p / |J e_p|`` of adding a little flux at
    each pixel ``p`` (``g`` the gradient of χ², ``J e_p`` the response of the
    whitened residuals), as [`clean`][virgil.imaging.clean] uses. For linear
    data it is the dirty image of the residuals; for closure phases, the
    gradient the fit still feels. Positive pixels need more flux; pixels the
    model cannot respond to are zero.

    Parameters
    ----------
    model : SourceModel
        The model, which needs a flux for the added point sources to be
        measured against.
    data : OIData or sequence of OIData
        The data.
    npix, pixel_scale_mas : int, float
        The centred grid of the map, as in [`clean`][virgil.imaging.clean].
    rotation_deg : float or "grid", optional
        The grid's rotation, as in ``clean`` (default 0, North up, the
        orientation of [`plot_residual_map`][virgil.plotting.plot_residual_map];
        ``"grid"`` takes the data's uv lattice).

    Returns
    -------
    numpy.ndarray
        Shape ``(npix, npix)``.
    """
    observations = _as_list(data)
    rotation_deg = _grid_rotation(observations, rotation_deg)
    shapes = _scale_shapes(
        (0.0,), onp.ones((npix, npix), bool), pixel_scale_mas
    )
    with run_in("float64"):
        fixed = cast_tree((model, None, shapes), "float64")
        obs = cast_tree(tuple(observations), "float64")
        fluxes = np.zeros((1, npix, npix))
        geometry = (pixel_scale_mas, rotation_deg)
        norms = _atom_norms(fixed, obs, fluxes, *geometry)
        residuals = _clean_residuals(fixed, obs, *geometry)
        r, vjp = jax.vjp(residuals, fluxes)
        (gradient,) = vjp(2.0 * r)
        norms, gradient = onp.asarray(norms), onp.asarray(gradient)
    live = norms > (100.0 * onp.finfo(float).eps) ** 2 * norms.max()
    safe = onp.where(live, norms, 1.0)
    return onp.where(live, -gradient / onp.sqrt(safe), 0.0)[0]


@dataclasses.dataclass(frozen=True)
class Diagnosis:
    """The result of :func:`diagnose`.

    Attributes
    ----------
    checks : dict
        Check name to value. Checks made per dataset or per Image are lists,
        in the order of the data or of the Images in the model.
    warnings : list of str
        One sentence for each problem found, saying what to do about it.
        Empty if none.
    """

    checks: dict
    warnings: list

    def __str__(self):
        def show(value):
            if isinstance(value, (list, tuple)):
                return "[" + ", ".join(show(v) for v in value) + "]"
            return f"{value:.3g}" if isinstance(value, float) else str(value)

        width = max(map(len, self.checks))
        lines = [f"{k:<{width}}  {show(v)}" for k, v in self.checks.items()]
        if self.warnings:
            lines += ["", *(f"Warning: {w}" for w in self.warnings)]
        else:
            lines += ["", "No warnings."]
        return "\n".join(lines)


def _parts(model, path=None):
    """``(path, part)`` for ``model`` and everything nested in it.

    The path is ``None`` for the model itself, else e.g. ``"env"``.
    """
    model = model.resolved()
    found = [(path, model)]
    prefix = "" if path is None else path + "."
    if isinstance(model, System):
        for name, part in model.components.items():
            found += _parts(part, prefix + name)
    elif isinstance(model, (Rotated, Blurred)):
        found += _parts(model.source, prefix + "source")
    return found


def _map_images(model, fn):
    """``model`` with ``fn`` applied to each of its Images."""
    model = model.resolved()
    if isinstance(model, Image):
        return fn(model)
    if isinstance(model, (Rotated, Blurred)):
        return eqx.tree_at(
            lambda r: r.source, model, _map_images(model.source, fn)
        )
    if not isinstance(model, System):
        return model
    parts = tuple(_map_images(c, fn) for c in model.components.values())
    return eqx.tree_at(lambda s: tuple(s.components.values()), model, parts)


@eqx.filter_jit
def _jitted_chi2(model, observations):
    return np.stack(
        [np.sum(whitened_residuals(model, d) ** 2) for d in observations]
    )


def _chi2(model, observations):
    """χ² of each dataset, jitted so that :func:`diagnose` compiles once."""
    return [float(c) for c in _jitted_chi2(model, tuple(observations))]


def _has_absolute_phases(data):
    """Whether ``data`` has baseline phases, which fix the position."""
    kinds = {b.kind for b in data.extras if b.n_data}
    return (
        data.vis_encoding == "split"
        and not data.cp_flag
        and data.phi_mat is None
        and bool(data.phi.size or "visphi" in kinds)
        and "bispectrum" not in kinds  # closure phases, blind to a shift
    )


def diagnose(model, data, regularizers=()):
    """Check a model and its data for common imaging pitfalls.

    Nothing is printed or warned: print the returned
    [`Diagnosis`][virgil.imaging.Diagnosis]. Run it on the fitted model, with
    the fit's regularizers.

    Parameters
    ----------
    model : SourceModel
        The model, normally containing at least one
        [`Image`][virgil.models.Image] (the Image checks are skipped
        otherwise).
    data : OIData or sequence of OIData
        The data.
    regularizers : sequence, optional
        The regularizers of the fit; a
        [`Centroid`][virgil.imaging.Centroid] fixes the position.

    Returns
    -------
    Diagnosis
        ``checks`` holds, per dataset, ``chi2_red`` (χ² per data point),
        ``phase_regime`` (fraction of model visibilities with |arg V| > 0.8π
        or |V| < 0.05, for projected phases only), ``chi2_red_by_observable``
        (see [`chi2_by_observable`][virgil.imaging.chi2_by_observable]) and
        ``short_baseline_mean`` (see
        [`short_baseline_residual`][virgil.imaging.short_baseline_residual];
        the shortest 20% of baselines, ``None`` for ``vis_mat`` operators such
        as kernel-phase and DISCO data, or calibration gains); per Image, ``pixel_scale_mas``,
        ``edge_flux`` (fraction of the flux in the outer 2 pixels) and
        ``centroid_mas`` (East, North offset); and ``anchored`` (whether
        something fixes the position) and ``flip_dchi2`` (Δχ² when every Image
        is rotated by 180° about the origin).
    """
    observations = _as_list(data)
    parts = _parts(model)
    images = [(path, part) for path, part in parts if isinstance(part, Image)]
    checks, warns = {}, []

    chi2, lattice = _chi2(model, observations), _grid_rotation(observations)
    checks["chi2_red"] = [
        c / d.n_independent for c, d in zip(chi2, observations)
    ]
    for i, red in enumerate(checks["chi2_red"]):
        if red > 2.0:
            warns.append(
                f"Dataset {i} has chi2 per point {red:.2f} > 2: the model "
                "under-fits or the errors are underestimated; refit, or "
                "check the error bars."
            )
        elif red < 0.5:
            warns.append(
                f"Dataset {i} has chi2 per point {red:.2f} < 0.5: the model "
                "over-fits or the errors are overestimated; regularize more "
                "or check the error bars."
            )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        red = [chi2_by_observable(model, d)["chi2_red"] for d in observations]
    warns.extend(str(w.message) for w in caught)
    checks["chi2_red_by_observable"] = [
        {k: v for k, v in r.items() if k != "total"} for r in red
    ]
    checks["short_baseline_mean"] = (
        None
        if _no_baselines(observations)
        else short_baseline_residual(model, observations)[0]
    )

    checks["anchored"] = (
        any(isinstance(part, PointSource) for _, part in parts)
        or any(isinstance(r, Centroid) for r in regularizers)
        or any(map(_has_absolute_phases, observations))
    )
    if images and not checks["anchored"]:
        warns.append(
            "Nothing fixes the position of the Image: closure, kernel and "
            "DISCO phases are blind to a shift. Add a PointSource star or a "
            "Centroid prior."
        )

    if images:
        nyquist = nyquist_pixel_scale(observations)
        checks["pixel_scale_mas"] = [im.pixel_scale_mas for _, im in images]
        checks["edge_flux"], checks["centroid_mas"] = [], []
        for (path, im), scale in zip(images, checks["pixel_scale_mas"]):
            label = path or "the Image"
            if scale > nyquist:
                warns.append(
                    f"{label} has pixels of {scale:.3g} mas, coarser than "
                    f"the Nyquist scale {nyquist:.3g} mas of the longest "
                    "baseline; use smaller pixels."
                )
            edge = float(1.0 - np.sum(im.smoothed()[2:-2, 2:-2]))
            checks["edge_flux"].append(edge)
            if edge > 0.05:
                warns.append(
                    f"{label} has {edge:.0%} of its flux in the outer 2 "
                    "pixels; enlarge the field or add a support."
                )
            x, y = Centroid(1.0, path).centroid(model, lattice)
            checks["centroid_mas"].append((float(x), float(y)))

        # Each Image turned by 180 degrees about the origin of the sky.
        flipped = _map_images(
            model,
            lambda im: dataclasses.replace(
                im,
                log_brightness=im.eta[::-1, ::-1],
                support=None if im.support is None else im.support[::-1, ::-1],
                dra=-im.dra,
                ddec=-im.ddec,
            ),
        )
        checks["flip_dchi2"] = sum(_chi2(flipped, observations)) - sum(chi2)
        if abs(checks["flip_dchi2"]) < 1.0:
            warns.append(
                "Rotating the Images by 180 degrees changes chi2 by "
                f"{checks['flip_dchi2']:.2g}: the data do not constrain "
                "the orientation (V^2-only data cannot); expect a mirror "
                "ambiguity."
            )
        elif checks["flip_dchi2"] <= -1.0:
            warns.append(
                "The Images rotated by 180 degrees fit better, by "
                f"{-checks['flip_dchi2']:.3g} in chi2: the fit may be "
                "trapped in a mirrored solution; refit from the rotated "
                "image."
            )

    regimes = []
    for d in observations:
        if d.phi_mat is None and d.vis_encoding != "mixed_log_complex":
            continue
        if d.bandwidth is None:
            cvis = d._cvis(model)
        else:
            cvis = smeared_model(model, d.u, d.v, d.wavel, d.bandwidth)
        bad = (np.abs(np.angle(cvis)) > 0.8 * np.pi) | (np.abs(cvis) < 0.05)
        regimes.append(float(np.mean(bad)))
    if regimes:
        checks["phase_regime"] = regimes
        if any(regimes):
            warns.append(
                "Some model visibilities have |phase| > 0.8 pi or |V| < "
                "0.05, where projected (kernel or DISCO) phases, built from "
                "wrapped phases, are unreliable; use a smaller field or "
                "fainter extended flux."
            )

    return Diagnosis(checks, warns)


# Legacy statistics of ``kkt_report`` (report-only; the verdict is Z_TOL below).
# They are conventions, not derived limits: KKT_TOL and KKT_W_TOL mark the
# relative-residual flags of the old verdict, and BAND_TOL (about 1 at an
# optimum, so 2 allows twice the hard low-pass's excess power) gates
# ``converged`` only when ``band_tol=`` is passed.
KKT_TOL = 1e-3
BAND_TOL = 2.0
# _ACTIVE: pixels above 1e-3 of the peak have gradients well resolved against
# the unit-sum scale. _FROZEN: below 1e-6 a softmax pixel's eta-gradient is a
# millionth of an active one's, so L-BFGS cannot move it. _GROW: a frozen pixel
# counts as wanting flux only if its unmet gradient exceeds 3 times the gradient
# scale times the tolerance (virgil's margin over the noise on faint pixels).
_ACTIVE, _FROZEN, _GROW = 1e-3, 1e-6, 3.0
_IMAGE_COORDS = ("log_brightness", "pixels")
_FWHM = 2 * onp.sqrt(2 * onp.log(2))  # FWHM over sigma of a Gaussian
# band_limit windows, in resolution elements (1 / cut): the lit region is the
# image blurred by 5/3 elements, the window edge is soft over 10/9. Convention:
# a blur of order one element keeps the support the data can see and drops
# pixels they cannot.
_LIT_FWHM, _EDGE_FWHM = 5 / 3, 10 / 9
# kkt_w: the rms of the weighted KKT residual, in units of w / F. Convention.
KKT_W_TOL = 1e-4
NUISANCE_TOL = 1e-3  # grad_rel of a nuisance, relative to the start gradient


def _smooth(img, sigma):
    """``img`` blurred by a Gaussian of ``sigma`` pixels (zero-padded FFT)."""
    n = img.shape[0]
    if img.ndim != 2 or img.shape[1] != n:
        raise ValueError(f"_smooth needs a square image, got {img.shape}.")
    f = onp.fft.fftfreq(2 * n)
    gauss = onp.exp(
        -2 * onp.pi**2 * sigma**2 * (f[:, None] ** 2 + f[None, :] ** 2)
    )
    pad = onp.fft.ifft2(onp.fft.fft2(img, s=(2 * n, 2 * n)) * gauss).real
    return pad[:n, :n]


def _band_limit(brightness, pixel_scale_mas, cut):
    """Fraction of the windowed ``ln b`` power beyond ``cut`` over that of its
    hard low-pass (``f_eta / f_floor``).

    The window is the lit region (``b`` blurred with a Gaussian of FWHM
    ``_LIT_FWHM`` resolution elements ``1 / cut``, above 1e-3 of its peak),
    smoothed with one of FWHM ``_EDGE_FWHM``. Non-finite ``ln b`` (empty pixels)
    become the finite minimum. The windows are conventions in resolution
    elements, not validated limits. Images must be square.
    """
    b = onp.asarray(brightness, float)
    if b.ndim != 2 or b.shape[0] != b.shape[1]:
        raise ValueError(
            f"band_limit needs a square image, got shape {b.shape}."
        )
    n = b.shape[0]
    step = pixel_scale_mas * onp.pi / 180 / 3.6e6
    element = 1.0 / (cut * step * _FWHM)  # sigma of one element, in pixels
    with onp.errstate(divide="ignore"):
        eta = onp.log(b / b.max())
    eta = onp.where(onp.isfinite(eta), eta, eta[onp.isfinite(eta)].min())
    blurred = _smooth(b, _LIT_FWHM * element)
    mask = blurred >= 1e-3 * blurred.max()
    window = onp.clip(
        _smooth(mask.astype(float), _EDGE_FWHM * element), 0.0, 1.0
    )

    def beyond(img, freq):
        power = (
            onp.abs(
                onp.fft.fft2(
                    window * (img - img[mask].mean()), s=(2 * n, 2 * n)
                )
            )
            ** 2
        )
        return power[freq > cut].sum() / power.sum()

    f = onp.fft.fftfreq(n, step)
    low = onp.fft.ifft2(
        onp.fft.fft2(eta) * (onp.hypot(f[:, None], f[None, :]) <= cut)
    ).real
    k = onp.fft.fftfreq(2 * n, step)
    freq = onp.hypot(k[:, None], k[None, :])
    floor = beyond(low, freq)
    return beyond(eta, freq) / floor if floor > 0 else float("nan")


def _peak(grad, start, key, pen):
    """The gradient ∞-norm that a certificate is relative to: the start's, or the
    larger of the data and penalty parts at the result."""
    if start is not None:
        top = onp.max(onp.abs(onp.asarray(start[key], float)), initial=0.0)
    else:
        g, gp = (onp.asarray(t[key], float) for t in (grad, pen))
        top = max(
            onp.max(onp.abs(g - gp), initial=0.0),
            onp.max(onp.abs(gp), initial=0.0),
        )
    return float(top) or 1.0


def _pixel_gradient(problem, z, grads, key, parent, image):
    """``(d, dp, mu, b, live, scale)`` at ``z`` for a softmax or √I image.

    ``d`` and ``dp`` are the total and penalty gradients per pixel flux, ``mu``
    the multiplier, ``b`` the pixel fluxes, ``live`` the pixels whose gradient is
    defined and ``scale`` the rms gradient over the active pixels.
    """
    g, gp = (onp.asarray(t[key], float).ravel() for t in grads)
    if isinstance(image, Image):
        b = onp.asarray(image.brightness, float).ravel()
        live = b > 0.0
        # mu = Σ b g = flux dJ/dflux for a unit-sum image: fixed flux, so not
        # a coordinate (fitted, it is stationary at a converged fit).
        path = f"{parent}.flux" if parent else "flux"
        mu = 0.0
        if path not in problem.priors:
            if not isinstance(problem.model, SourceModel):
                raise NotImplementedError(
                    "kkt_report of a softmax image needs a model template, not a function."
                )
            flux = problem.model.get(path)
            if problem.model.resolved() is not problem.model or not isinstance(
                flux, (int, float, jax.Array, onp.ndarray)
            ):
                raise NotImplementedError(
                    f"kkt_report needs a plain fitted or fixed {path}, not a tied or derived one."
                )

            def loss(t):
                model = problem.model.set([path], [flux * (1.0 + t)])
                return eqx.tree_at(lambda p: p.model, problem, model).loss(z)

            mu = float(jax.grad(loss)(0.0))
        scale = onp.where(live, b, 1.0)  # g_eta = b (g_b - mu)
    else:
        b = onp.asarray(image.fluxes, float).ravel()
        x = onp.asarray(z[key], float).ravel()
        live, mu = x != 0.0, 0.0
        scale = 2.0 * onp.where(live, x, 1.0)  # f = x²
    d, dp = (onp.where(live, v / scale, 0.0) for v in (g, gp))
    act = live & (b > _ACTIVE * b.max())
    rms = 0.0
    if act.any():
        rms = float(onp.sqrt(onp.mean((d[act] - dp[act]) ** 2 + dp[act] ** 2)))
    return d, dp, mu, b, live, rms


# deliberate: kkt_report would exceed the 120-line cap with the nuisance branch inline.
def _nuisance_entry(x, g, box, top):
    """Projected-gradient ∞-norm of one nuisance and its ratio to ``top``."""
    lower, upper, offset = box
    lo, hi = -onp.inf, onp.inf
    if lower is not None:
        lo, hi = (
            lower[offset : offset + g.size],
            upper[offset : offset + g.size],
        )
    norm = _projected_norm(x, g, lo, hi)
    return {"grad_norm": norm, "grad_rel": norm / top}


# deliberate: kkt_report would exceed the 120-line cap with the growth rule inline.
def _want_grow(d, b, masks, margin, softmax):
    """Frozen pixels whose gradient ``d`` says they want flux.

    The rule is ``g_j < mu - 3 scale kkt_rel`` (``margin = scale * kkt_rel``,
    with ``kkt_rel`` floored at ``KKT_TOL``: a converged fit has ~0). A sqrt
    pixel moves in x = sqrt(f), where its gradient is 2 x d, so the rule is
    measured there: faint pixels' noise 1 / x is not read as a want to grow.
    """
    inside, live = masks
    peak = b.max()
    frozen = inside & live & (b < _FROZEN * peak)
    reach = 1.0 if softmax else onp.sqrt(peak / onp.where(live, b, peak))
    return frozen & (d < -_GROW * margin * reach)


# deliberate: kkt_report would exceed the 120-line cap with the linear-pixel branch inline.
def _linear_certificate(x, g, image, top, w):
    """``(out, ok)``: the certificate of one linear-parametrised pixel array."""
    lo, hi = (onp.ravel(a) for a in image.bounds())
    out = {"kind": "linear", "pg_rel": _projected_norm(x, g, lo, hi) / top}
    zero = (x == 0.0) & (hi > 0.0)
    bad = zero & (g < -KKT_TOL * top)
    out["zero_violation"] = float(bad.sum() / max(zero.sum(), 1))
    ok = out["pg_rel"] < KKT_TOL and not bad.any()
    if w is not None:  # registered statistic, in units of w / F0
        pg = x - onp.clip(x - g, lo, hi)
        sel = (x > _ACTIVE * x.max()) | ((x <= lo) & (g < 0))
        out["kkt_w"] = float(onp.sqrt(onp.mean(pg[sel] ** 2)) / (w / x.sum()))
        ok = out["kkt_w"] < KKT_W_TOL and not bad.any()
    return out, ok


# deliberate: kkt_report would exceed the 120-line cap with the band-limit setup inline.
def _data_band_limit(data, image, b, terms=()):
    """``_band_limit`` of fluxes ``b`` at the data's largest spatial frequency.

    That is in cycles per radian: OIData ``u, v`` are metres, per ``wavel``;
    radio ``u, v`` are already wavelengths.
    """
    sets = list(data) if isinstance(data, (list, tuple)) else [data]
    # a radio term holds its own (padded, wavelength) u, v
    sets += [
        types.SimpleNamespace(u=t.arrays["u"], v=t.arrays["v"])
        if "u" in t.arrays
        else types.SimpleNamespace(u=t.uv_max, v=0.0)  # a Toeplitz term
        for t in terms
        if hasattr(t, "arrays")
    ]
    cut = max(
        float(onp.max(onp.hypot(s.u, s.v) / getattr(s, "wavel", 1.0)))
        for s in sets
    )
    shape = onp.shape(image.brightness)
    return _band_limit(b.reshape(shape), image.pixel_scale_mas, cut)


# Level 1 certificate of ``kkt_report``: documented criteria, not fitted to any
# target. Z_TOL: no free coordinate wants a diagonal Newton step longer than this
# fraction of its data-only conditional sigma. GUARD_NATS: the soft-mode guard
# fires when a rigorous lower bound on the Newton decrement exceeds it, which
# proves the Newton step is longer than 1 sigma in the Hessian norm.
# _GUARD_ITERS caps the guard's cost (a budget, not a tolerance); _FLOOR keeps
# an empty pixel differentiable (relative to the brightest pixel, so that the
# second derivative through the √ or log does not cancel to nothing); the probe limits are the relative standard
# error and count of Bekas et al. (2007).
Z_TOL = 0.1
GUARD_NATS = 0.5
_GUARD_ITERS = 50
_FLOOR = 1e-12
_PROBES_MAX, _PROBE_SE = 256, 0.1
# The guarded penalties. Convex in the pixel fluxes only at fixed flux: on an
# Image each acts on b/Σb, so with a free flux it is homogeneous of degree 0 in
# flux and H can be indefinite. The bound below is the model decrease at a
# box-feasible point, valid for any H (CG stops at non-positive curvature); only
# its reading as a Newton decrement needs convexity, and the report says
# "guard_convex": False there.
_CONVEX = (TSV, TV, MaxEntropy, Laplacian, StarletL1, Centroid)


def _image_kinds(problem, built):
    """``{key: (kind, parent, image)}`` of the pixel coordinates of ``built``:
    kind ``"softmax"``, ``"linear"`` or ``"sqrt"``. A field image has none."""
    out = {}
    if not isinstance(built, SourceModel):
        return out
    for key in problem.coordinate_keys:
        parent, _, name = key.rpartition(".")
        if name not in _IMAGE_COORDS:
            continue
        image = built.get(parent) if parent else built
        if isinstance(image, Image) and name == "log_brightness":
            out[key] = ("softmax", parent, image)
        elif isinstance(image, LinearImage) and name == "pixels":
            out[key] = (image.parametrization, parent, image)
    return out


def _pixel_image(problem, z, key, kind, parent):
    """``(image, built)``: the image at ``key`` and the array the model holds
    there. Where a function model only scales or masks each pixel's flux (a
    beam, a taper), the image holds the fitted coordinate instead."""
    model = problem.build(z)
    image = model.get(parent) if parent else model
    name = key.rpartition(".")[2]
    built = onp.asarray(getattr(image, name))
    if isinstance(problem.model, SourceModel):
        return image, built
    values = problem.constrain(z)
    x = onp.asarray(values[key])
    if built.shape != x.shape:
        raise NotImplementedError(f"the model function reshapes {key!r}.")
    if onp.array_equal(built, x):
        return image, built
    # a scale of each pixel on its own is, for a log-brightness, a shift
    move = onp.add if kind == "softmax" else onp.multiply
    r = onp.random.default_rng(0).uniform(0.5, 1.5, x.shape)
    values = {**values, key: np.asarray(move(x, r))}
    other = build_model(
        problem.model, problem.paths, [values[p] for p in problem.paths]
    )
    other = other.get(parent) if parent else other
    atol = 1e-5 if kind == "softmax" else 0.0
    if onp.allclose(
        getattr(other, name), move(built, r), rtol=1e-5, atol=atol
    ):
        flux = f"{parent}.flux" if parent else "flux"
        # moving a pixel moves the total too, but only part of it passes the
        # beam, so z would be too small
        if kind == "softmax" and flux in problem.priors:
            if onp.ptp(built - x) > atol:
                raise NotImplementedError(
                    "the model function weights a softmax image whose flux "
                    "is fitted."
                )
        image = image.set(name, np.asarray(x))
    return image, built


def _lift_support(problem, kinds):
    """``problem`` with every image support removed, so that the data's pull on
    pixels outside it is visible (a function model is left as it is)."""
    model = problem.model
    if not isinstance(model, SourceModel):
        return problem
    for _, parent, image in kinds.values():
        if image.support is not None:
            model = eqx.tree_at(
                lambda m, p=parent: reduce(getattr, p.split("."), m).support
                if p
                else m.support,
                model,
                None,
            )
    return eqx.tree_at(lambda q: q.model, problem, model)


class _FluxMap(eqx.Module):
    """``v -> z``: flux-space coordinates back to the fit's own (a pytree, so that
    the jitted functions below take it as an argument and compile once)."""

    z: dict
    spec: list = eqx.field(static=True)
    problem: _Objective  # its flux priors' bijections: a new object per call is a recompile
    floor: jax.Array  # an array: a Python float is static, so recompiles

    def __call__(self, v):
        out = dict(self.z)
        for key, kind, shape, start, stop, flux in self.spec:
            f = v[start:stop]
            if kind == "sqrt":
                f = np.sqrt(f + self.floor)  # d/df stays finite at f = 0
            elif kind == "softmax":
                if flux is not None:
                    prob = self.problem
                    out[flux] = prob.bijection(prob.priors[flux]).inv(
                        np.sum(f)
                    )
                f = np.log(f + self.floor)
            out[key] = f.reshape(shape)
        return out


# The certificate's derivatives, jitted with the problem as an argument: run
# eagerly, a likelihood with a scan (a radio term) compiles again on every call.
@eqx.filter_jit
def _loss_gradient(prob, z_of, v):
    return jax.grad(lambda w: prob.loss(z_of(w)))(v)


def _scalar_parts(prob, z_of):
    scalar = [t for t in prob.likelihoods if _scalar(t)]

    def curv(w):
        values = prob.constrain(z_of(w))
        return [t.curvature_params(values) for t in scalar]

    def loss(theta):
        return sum(t.curvature_loss(p) for t, p in zip(scalar, theta))

    return scalar, curv, loss


@eqx.filter_jit
def _exact_diagonal(prob, z_of, v, sel):
    scalar, curv, loss = _scalar_parts(prob, z_of)
    rows = lambda w: prob.curvature_rows(z_of(w), skip_scalar=True)  # noqa: E731
    sub = lambda f: (lambda w: f(v.at[sel].set(w)))  # noqa: E731
    h = _gn_diagonal(sub(rows), v[sel], None)
    if scalar:
        h += np.maximum(_gn_params_diagonal(sub(curv), loss, v[sel], None), 0)
    return h


@eqx.filter_jit
def _row_count(prob, z_of, v):
    return prob.curvature_rows(z_of(v), skip_scalar=True).size


@eqx.filter_jit
def _row_pull(prob, z_of, v, u):
    rows = lambda w: prob.curvature_rows(z_of(w), skip_scalar=True)  # noqa: E731
    return jax.vjp(rows, v)[1](u)[0]


@eqx.filter_jit
def _gn_product(prob, z_of, v, x):
    scalar, curv, loss = _scalar_parts(prob, z_of)
    rows = lambda w: prob.curvature_rows(z_of(w), skip_scalar=True)  # noqa: E731
    _, push = jax.linearize(rows, v)
    out = jax.linear_transpose(push, v)(push(x))[0]
    if scalar:
        theta, push_p = jax.linearize(curv, v)
        hess = jax.jvp(jax.grad(loss), (theta,), (push_p(x),))[1]
        out = out + jax.linear_transpose(push_p, v)(hess)[0]
    return out


@eqx.filter_jit
def _penalty_product(prob, z_of, v, x):
    grad = jax.grad(lambda w: prob.penalty(z_of(w)))
    return jax.jvp(grad, (v,), (x,))[1]


@eqx.filter_jit
def _penalty_diagonal(prob, z_of, v, key):
    penalty = lambda w: prob.penalty(z_of(w))  # noqa: E731
    return _hessian_diagonal(penalty, v, _DIAG_PROBES, key)


def _flux_space(problem, z, box, held=()):
    """Namespace of ``problem`` at ``z`` with images in absolute flux per pixel
    (``prob``, ``v``, ``z_of``, ``lo``, ``hi``, ``free``, ``blocks``, ``nuis``,
    ``negative``). The softmax fluxes in ``held`` stay fixed."""
    lower, upper, offsets = box
    kinds = _image_kinds(problem, problem.build(z))
    fkeys = {
        f"{p}.flux" if p else "flux"
        for kind, p, _ in kinds.values()
        if kind == "softmax"
    } & set(problem.priors) - set(held)
    negative = []
    spec, parts, lo, hi, free, blocks, nuis, start = (
        [],
        [],
        [],
        [],
        [],
        {},
        {},
        0,
    )
    peak = 0.0
    for key in problem.coordinate_keys:
        if key in fkeys or key in held:
            continue
        x, off = onp.asarray(z[key], float), offsets[key]
        sl, flux = slice(start, start + x.size), None
        start += x.size
        box_lo, box_hi = lower[off : off + x.size], upper[off : off + x.size]
        kind, parent, image = kinds.get(key, (None, "", None))
        ok = onp.ones(x.size, bool)
        bad = onp.zeros(x.size, bool)
        f = x.ravel()
        if kind is None:
            nuis[key] = sl
        else:
            image, built = _pixel_image(problem, z, key, kind, parent)
            if kind == "linear":
                bad = built.ravel() < 0
            if image.support is not None:
                ok = onp.asarray(image.support).ravel() != 0
            if kind == "softmax":
                if onp.ndim(image.flux) or not isinstance(
                    image.flux, (int, float, jax.Array, onp.ndarray)
                ):
                    raise NotImplementedError(
                        f"the certificate needs a plain flux of {parent or 'the image'}."
                    )
                f = float(image.flux) * onp.asarray(image.brightness).ravel()
                path = f"{parent}.flux" if parent else "flux"
                flux = (
                    (path, problem.bijection(problem.priors[path]))
                    if path in fkeys
                    else None
                )
            else:
                f = onp.asarray(image.fluxes, float).ravel()
            peak = max(peak, float(onp.max(f)))
            if kind != "linear":
                box_lo, box_hi = onp.zeros(x.size), onp.full(x.size, onp.inf)
            box_lo = onp.where(ok, box_lo, 0.0)
            box_hi = onp.where(ok, box_hi, onp.inf)
            ok = ok & (box_lo < box_hi)
            blocks[parent or "."] = dict(
                sl=sl,
                shape=x.shape,
                free=ok,
                kind=kind,
                flux=flux and flux[0],
                fixed=kind == "softmax" and flux is None,
                unit_sum=getattr(image, "regularize_unit_sum", False),
            )
        spec.append((key, kind, x.shape, sl, flux))
        parts.append(onp.asarray(f, float))
        lo.append(box_lo)
        hi.append(box_hi)
        free.append(ok)
        negative.append(bad)

    floor = _FLOOR * (peak if peak > 0 else 1.0)

    z_of = _FluxMap(
        {k: np.asarray(a) for k, a in z.items()},
        tuple(
            (key, kind, shape, sl.start, sl.stop, flux and flux[0])
            for key, kind, shape, sl, flux in spec
        ),
        problem,
        np.asarray(floor),
    )

    cat = onp.concatenate
    return types.SimpleNamespace(
        prob=problem,
        lifted=_lift_support(problem, kinds),
        v=np.asarray(cat(parts)),
        z_of=z_of,
        lo=cat(lo),
        hi=cat(hi),
        free=cat(free),
        blocks=blocks,
        nuis=nuis,
        negative=cat(negative),
    )


def _held_fluxes(fs):
    """The fitted softmax fluxes on a prior bound with the loss still falling
    outward: fixed there, as a pixel on its bound is."""
    v = onp.asarray(fs.v, float)
    scale, ends = onp.ones(v.size), {}
    for b in fs.blocks.values():
        interval = b.get("flux") and _interval(
            fs.prob.priors[b["flux"]], flat=False
        )
        if not interval:
            continue
        total = v[b["sl"]].sum()
        for bound, inward in zip(interval[1:], (1.0, -1.0)):
            if bound and onp.isclose(total, bound, 1e-6, 0.0):
                # the flux's coordinate is infinite at the bound: look inside
                inside = bound + inward * 1e-6 * abs(bound)
                scale[b["sl"]] = inside / total
                ends[b["flux"]] = (b["sl"], inward)
    if not ends:
        return ()
    w = np.asarray(v * scale)
    g = onp.asarray(_loss_gradient(fs.prob, fs.z_of, w), float)
    return tuple(
        p for p, (sl, inward) in ends.items() if inward * (v[sl] @ g[sl]) >= 0
    )


_DARK = (
    "the fitted flux is 0, so the image cannot be judged; check the starting "
    "flux and the prior's lower bound"
)


def _dark(problem, kinds, values):
    """Whether a fitted softmax flux is 0 in ``values``: its image is not in the
    model."""
    return any(
        onp.all(onp.asarray(values[key]) < onp.finfo(onp.float32).tiny)
        for kind, parent, _ in kinds.values()
        if kind == "softmax"
        and (key := f"{parent}.flux".lstrip(".")) in problem.priors
    )


def _on_bounds(problem, z, values):
    """``z`` with each softmax flux that ``values`` puts on a prior bound just inside it.

    The flux's coordinate is infinite on the bound, and ``init`` would move it by
    1e-5 of the prior's range. ``_held_fluxes`` still holds a flux this close.
    A boxed coordinate is the flux itself, so it stays. Either raises
    ``ValueError`` on a flux outside its prior.
    """
    moved = {}
    for kind, parent, _ in _image_kinds(problem, problem.build(z)).values():
        key = f"{parent}.flux".lstrip(".")
        if kind != "softmax" or key not in problem.priors or key not in values:
            continue
        flux = onp.asarray(values[key], float)
        interval = _interval(problem.priors[key], flat=False)
        for bound, inward in zip(interval[1:] if interval else (), (1, -1)):
            near = bound * (1 + inward * 5e-7)  # fluxes are never negative
            if onp.any(inward * (flux - bound) < -1e-6 * abs(bound)):
                raise ValueError(f"{key} = {flux} is outside its prior.")
            if not problem.boxed and onp.all(inward * (flux - near) < 0):
                moved[key] = onp.full(flux.shape, near)
    inside = problem.init({**values, **moved}) if moved else z
    return {**z, **{key: inside[key] for key in moved}}


def _data_diagonal(fs):
    """``(H, path, approximate)``: data-only Gauss–Newton diagonal by the
    ``"linear"``, ``"exact"`` or ``"hutchinson"`` path (Bekas 2007)."""
    prob, v, z_of = fs.lifted, fs.v, fs.z_of
    scalar = [t for t in prob.likelihoods if _scalar(t)]
    exact = lambda sel: onp.asarray(  # noqa: E731
        _exact_diagonal(prob, z_of, v, np.asarray(sel, int))
    )

    pixel = onp.zeros(v.size, bool)
    sample, rng = [], onp.random.default_rng(0)
    for b in fs.blocks.values():
        r, c = b["shape"]
        pixel[b["sl"]] = True
        ids = {0, c - 1, c * (r - 1), r * c - 1, (r // 2) * c + c // 2}
        ids |= set(rng.choice(r * c, min(8, r * c), replace=False).tolist())
        keep = [i for i in sorted(ids) if b["free"][i]]
        if fs.lifted is not fs.prob:  # else a masked pixel has no curvature
            keep += [i for i in sorted(ids) if not b["free"][i]][:2]
        sample += [b["sl"].start + i for i in keep]
    nuis = onp.flatnonzero(~pixel)
    probe = exact(onp.concatenate([onp.array(sample, int), nuis]))
    pix = probe[: len(sample)]
    if len(pix) and pix.min() > 0 and onp.ptp(pix) <= 1e-10 * pix.mean():
        h = onp.where(pixel, pix.mean(), 0.0)
        h[nuis] = probe[len(sample) :]
        return h, "linear", False
    m = int(_row_count(prob, z_of, v))
    # exact: min(coordinates, rows) passes; scalar χ² terms cost one per coordinate
    if v.size <= _EXACT_DIAG or (not scalar and m <= _EXACT_DIAG):
        return exact(onp.arange(v.size)), "exact", False
    if scalar:
        raise NotImplementedError(
            "kkt_report cannot certify a scalar-χ² term that is not linear "
            f"in the image on more than {_EXACT_DIAG} coordinates."
        )
    total = square = onp.zeros(v.size)
    seen = pixel & fs.free
    keys = jax.random.split(jax.random.PRNGKey(0), _PROBES_MAX)
    for n, key in enumerate(keys, 1):
        q = (
            onp.asarray(
                _row_pull(
                    prob, z_of, v, jax.random.rademacher(key, (m,), v.dtype)
                )
            )
            ** 2
        )
        total, square = total + q, square + q * q
        mean = total / n
        se = onp.sqrt(onp.maximum(square / n - mean**2, 0) / max(n - 1, 1))
        live = seen & (mean > 0)
        if n >= 16 and onp.all(se[live] <= _PROBE_SE * mean[live]):
            break
    mean[nuis] = exact(nuis)
    return mean, "hutchinson", True


def _guard(hv, g, m, groups, room):
    """``(lower, kappa, fired)``: CG lower bound on the Newton decrement ½ gᵀH⁻¹g
    (Hestenes & Stiefel 1952), bounded to the box ``room`` (infinite: none)."""
    # room = (down, up): the move is -x with down <= x <= up. The bound is the
    # best model decrease t gᵀy - ½ t² yᵀHy, t in [0, 1], at y = the box
    # projection of a candidate (a feasible point, so valid for any H; Moré &
    # Toraldo 1989): the Jacobi gradient g/m (a descent direction, so never
    # vacuous) and, every 5th CG iterate (one product a check), the iterate.
    # ``groups`` have zero sum (fixed total flux).

    def project(x):
        for idx in groups:
            x[idx] -= x[idx].mean()
        return x

    def apply(x):
        return project(onp.array(hv(x), float))

    def clipped(c):
        # the M-metric projection y = clip(c - λ/m, down, up), with λ per group
        # (found by bisection) so that its sum is zero
        down, up = room
        y = onp.clip(c, down, up)
        for idx in groups:
            f = lambda lam: onp.clip(  # noqa: E731
                c[idx] - lam / m[idx], down[idx], up[idx]
            ).sum()
            lo, hi = -1.0, 1.0
            while f(lo) < 0 and lo > -1e300:
                lo *= 2
            while f(hi) > 0 and hi < 1e300:
                hi *= 2
            for _ in range(200):
                mid = 0.5 * (lo + hi)
                lo, hi = (mid, hi) if f(mid) > 0 else (lo, mid)
            y[idx] = onp.clip(c[idx] - lo / m[idx], down[idx], up[idx])
        return y

    def bound(c):
        y = clipped(c)
        hy = apply(y)
        if not onp.isfinite(hy).all():
            return float("nan")
        gy, yhy = g @ y, y @ hy
        t = min(1.0, gy / yhy) if yhy > 0 else 1.0
        return float(max(t, 0.0) * gy - 0.5 * max(t, 0.0) ** 2 * yhy)

    g = project(g.copy())
    x, r = onp.zeros_like(g), g.copy()
    zz = project(r / m)
    p, rz, alphas, betas = zz.copy(), r @ zz, [], []
    if not rz > 0:
        return (float("nan") if onp.isnan(rz) else 0.0), None, False
    best = bound(zz.copy())
    if onp.isnan(best) or best > GUARD_NATS:
        return best, None, bool(best > GUARD_NATS)
    seen = 0  # the CG iterate the best bound was last taken at
    for _ in range(_GUARD_ITERS):
        hp = apply(p)
        if not onp.isfinite(hp).all():
            return float("nan"), None, False
        if not p @ hp > 0:
            break
        alphas.append(rz / (p @ hp))
        x, r = x + alphas[-1] * p, r - alphas[-1] * hp
        if 0.5 * (g @ x + r @ x) > GUARD_NATS and len(alphas) % 5 == 0:
            now = bound(x.copy())
            if onp.isnan(now):
                return now, None, False
            best, seen = max(best, now), len(alphas)
            if best > GUARD_NATS:
                break
        zz = project(r / m)
        new = r @ zz
        if not new > 0:
            break
        betas.append(new / rz)
        p, rz = zz + betas[-1] * p, new
    k = len(alphas)
    if k and seen != k:
        now = bound(x.copy())
        if onp.isnan(now):
            return now, None, False
        best = max(best, now)
    lower = best
    kappa = None
    if k > 1:
        main = [
            1 / alphas[i] + (betas[i - 1] / alphas[i - 1] if i else 0.0)
            for i in range(k)
        ]
        off = [onp.sqrt(betas[i]) / alphas[i] for i in range(k - 1)]
        eig = onp.linalg.eigvalsh(
            onp.diag(main) + onp.diag(off, 1) + onp.diag(off, -1)
        )
        kappa = float(eig[-1] / eig[0]) if eig[0] > 0 else None
    return float(lower), kappa, bool(lower > GUARD_NATS)


def _soft_mode_guard(fs, d, h, regularizers, face):
    """The soft-mode guard of ``_certify``: its report entries, for the free
    face of the pixels (nuisances held fixed)."""
    if not face.any():
        return {"guard": "skipped: no free pixel"}
    if not all(isinstance(r, _CONVEX) for r in regularizers):
        return {
            "guard": "skipped: a penalty that is not convex",
            "guard_convex": False,
        }
    prob, v, z_of = fs.prob, fs.v, fs.z_of
    idx = onp.flatnonzero(face)
    diag = h[idx]
    if regularizers:
        diag = diag + onp.maximum(
            onp.asarray(
                _penalty_diagonal(prob, z_of, v, jax.random.PRNGKey(0))
            )[idx],
            0.0,
        )

    def hv(y):
        # pad and slice on the host: the face's shape varies from iterate to
        # iterate, and a scatter or gather of each shape is an XLA program
        full = onp.zeros(v.size, v.dtype)
        full[idx] = y
        out = _gn_product(prob, z_of, v, full)
        if regularizers:
            out = out + _penalty_product(prob, z_of, v, full)
        return onp.asarray(out)[idx]

    groups = [
        onp.flatnonzero((idx >= b["sl"].start) & (idx < b["sl"].stop))
        for b in fs.blocks.values()
        if b["fixed"]
    ]
    xv = onp.asarray(v, float)
    room = (xv[idx] - fs.hi[idx], xv[idx] - fs.lo[idx])  # the move is -x
    lower, kappa, fired = _guard(
        hv, d[idx], onp.where(diag > 0, diag, 1.0), groups, room
    )
    if onp.isnan(lower):
        return {
            "guard": "skipped: non-finite Hessian-vector product",
            "decrement_lower": None,
            "kappa_est": None,
        }
    blocks = ((r, fs.blocks.get(r.path or ".")) for r in regularizers)
    # a penalty on b/Σb (as Centroid's always is) with a free total is not convex
    nonconvex = any(
        b is not None
        and (
            b["unit_sum"]
            or (b["kind"] == "softmax" or isinstance(r, Centroid))
            and not b["fixed"]
        )
        for r, b in blocks
    )
    return {
        "guard": "fired" if fired else "passed",
        "decrement_lower": lower,
        "kappa_est": kappa,
        "guard_convex": not nonconvex,
    }


def _lift(fs, d, h, box, z, loss):
    """``z`` after the certificate's projected diagonal-Newton step of the pixels
    in flux, halved until ``loss`` falls within ``box``; ``None`` if not."""
    # Pixels only: a nuisance has no vanishing gradient to escape, and a diagonal
    # data-only step would ignore its prior and its coupling to the image. A
    # softmax renormalizes, so a fixed flux stays fixed and a free one moves.
    v = onp.asarray(fs.v, float)
    moving = fs.free & (h > 0)
    for sl in fs.nuis.values():
        moving[sl] = False
    step = d / onp.where(moving, h, 1.0)
    x = onp.where(moving, onp.clip(v - step, fs.lo, fs.hi) - v, 0.0)
    start, slope, t = loss(z), d @ x, 1.0
    lower, upper, offsets = box
    # until the predicted decrease is below the rounding of the loss
    floor = onp.finfo(next(iter(z.values())).dtype).eps * max(abs(start), 1.0)
    while -t * slope > floor:
        with run_in("float64"):
            new = fs.z_of(np.asarray(v + t * x))
        new = {k: np.asarray(onp.asarray(new[k]), z[k].dtype) for k in z}
        # L-BFGS-B clips a start outside its box, which the loss does not see:
        # only a point it would start from as it is may be compared
        parts = ((offsets[k], onp.ravel(new[k])) for k in new)
        inside = all(
            onp.all(
                onp.isfinite(a)
                & (a >= lower[i : i + a.size])
                & (a <= upper[i : i + a.size])
            )
            for i, a in parts
        )
        if inside and loss(new) < start:
            return new
        t *= 0.5
    return None


def _prior_curvature(problem, key, zk):
    """``max(0, ∂²[-ln p])`` of the own elementwise prior of the nuisance
    ``key`` in its fitted coordinate ``zk``, less what the bend of the log or
    logit map adds to it (for a log-normal or truncated normal, the normal's
    own precision instead); 0 where flat or not finite."""
    import numpyro.distributions as dist

    prior = dict(problem._coordinate_priors())[key]
    try:
        if problem._no_prior_curvature(prior, False):
            return 0.0
    except NoLeastSquaresForm:  # not elementwise: the data's curvature alone
        return 0.0
    bijection = problem.bijection(prior)
    grad = jax.grad(lambda v: -np.sum(prior.log_prob(bijection(v))))
    zk = np.asarray(zk)
    one = np.ones_like(zk)
    base = _base(prior)
    truncated = (
        dist.LeftTruncatedDistribution,
        dist.RightTruncatedDistribution,
        dist.TwoSidedTruncatedDistribution,
    )
    if isinstance(base, truncated) and isinstance(base.base_dist, dist.Normal):
        # the Gaussian's own precision, carried to the fitted coordinate
        slope = jax.jvp(bijection, (zk,), (one,))[1]
        return onp.ravel((slope / base.base_dist.scale) ** 2).astype(float)
    c = onp.ravel(jax.jvp(grad, (zk,), (one,))[1]).astype(float)
    if isinstance(base, dist.LogNormal):
        return c  # Gaussian in ln x, the fitted coordinate: no bend to remove
    # The bend: (-ln p)'(x) x''(v). At a sloping prior's edge it would give
    # any pull a small z.
    bend = jax.jvp(
        lambda v: jax.jvp(bijection, (v,), (one,))[1], (zk,), (one,)
    )
    pull = jax.grad(lambda x: -np.sum(prior.log_prob(x)))(bijection(zk))
    c = c - onp.maximum(onp.ravel(pull * bend[1]), 0.0)
    return onp.where(onp.isfinite(c) & (c > 0), c, 0.0)


# deliberate: the null-trap rule of design/imaging_convergence_criteria.md H1a
_NULL = 1e-3  # |V| below this fraction of the largest: no closure phase there
_STUCK = (
    "the model visibility is almost zero on a baseline used in a closure phase, "
    "where the phase is undefined, so the fit may be stuck (or the source may "
    "have a real null there); fit V² first and add closure phases after, or start "
    "from a point plus a halo"
)
_FLOOR_MOVES = (
    "the certificate's pixel floor moves the loss here, so this point cannot be "
    "certified"
)
_FLOORED = _FLOOR_MOVES + "; z is that of the floored point"


class _FloorRefusal(NotImplementedError):
    """The pixel floor moves the loss by more than ``GUARD_NATS``: too far for
    a ``z``, but the point is refused, not left to the solver's verdict."""


def _on_null(problem, z):
    """Whether a baseline in a fitted closure phase has ``|V|`` below ``_NULL``
    of the largest model ``|V|`` of its dataset, at ``z``."""
    values = problem.constrain(z)
    models = _per_dataset(problem.build(z), len(problem.data))
    for i, (m, d) in enumerate(zip(models, problem.data)):
        if not getattr(d, "cp_flag", False):
            continue
        # sample where the likelihood does: fitted wavelength and North terms
        terms = noise_for(problem.noise, values, i)
        wavel = {
            k.removeprefix("wavel_"): v
            for k, v in terms.items()
            if k.startswith("wavel_")
        }
        if wavel:
            d = d.with_wavelength_scale(**wavel)
        if "north_angle" in terms:
            d = d.with_north_angle(terms["north_angle"])
        vis = onp.abs(onp.asarray(d._cvis(m)))
        legs = onp.concatenate(
            [onp.asarray(i) for i in (d.i_cps1, d.i_cps2, d.i_cps3)]
        )
        if vis[legs].min() < _NULL * onp.nanmax(vis):
            return True
    return False


def _certify(problem, z, box, regularizers):
    """The Level 1 certificate at ``z``: per-image and nuisance ``z``, the guard and
    ``"lift"``, the step from here (see ``_lift``)."""
    fs = _flux_space(problem, z, box)
    if held := _held_fluxes(fs):
        fs = _flux_space(problem, z, box, held)
    loss = lambda x: float(_forward_summary(problem, x)[0])  # noqa: E731
    here, there = loss(z), loss(fs.z_of(fs.v))
    close = 1e-6 * max(1.0, abs(here))
    moved = 0.0
    if onp.isfinite(here) and not abs(there - here) <= close:
        # the pixel floor alone may move the loss, and z is then reported there,
        # never certified; the coordinates must not move it
        unfloored = eqx.tree_at(lambda m: m.floor, fs.z_of, np.zeros(()))
        exact = loss(unfloored(fs.v))
        if not abs(exact - here) <= close:
            raise NotImplementedError(
                "the certificate's flux coordinates do not reproduce this model."
            )
        moved = abs(there - here)
        if not moved <= GUARD_NATS:
            raise _FloorRefusal(_FLOOR_MOVES)
    d = onp.asarray(_loss_gradient(fs.prob, fs.z_of, fs.v), float)
    data_only = eqx.tree_at(lambda q: q.regularizers, fs.lifted, ())
    dd = onp.asarray(_loss_gradient(data_only, fs.z_of, fs.v), float)
    h, path, approximate = _data_diagonal(fs)
    h = onp.array(h, float)
    for key, sl in fs.nuis.items():  # a nuisance's σ includes its own prior
        h[sl] += _prior_curvature(problem, key, z[key])
    x = onp.asarray(fs.v, float)
    with onp.errstate(all="ignore"):
        # no curvature: an unmoved coordinate has z = 0, a pulled one is infinite
        inf = lambda a: onp.where(a == 0, 0.0, onp.sign(a) * onp.inf)  # noqa: E731
        step = onp.where(h > 0, d / onp.where(h > 0, h, 1.0), inf(d))
        pi = x - onp.clip(x - step, fs.lo, fs.hi)
        zs = onp.where(h > 0, pi * onp.sqrt(h), inf(pi))
    zs = onp.where(fs.negative, onp.inf, zs)  # not a sky: never certified
    images, pixel = {}, onp.zeros(x.size, bool)
    for name, b in fs.blocks.items():
        sl, ok = b["sl"], b["free"]
        pixel[sl] = True
        n, fx = max(int(ok.sum()), 1), x[sl]
        dark = ok & (fx <= _FROZEN * fx[ok].max(initial=0.0))
        pull = -dd[sl][~ok] / onp.sqrt(onp.maximum(h[sl][~ok], 1e-300))
        images[name] = {
            "z_max": float(onp.max(onp.abs(zs[sl][ok]), initial=0.0)),
            "z_rms": float(onp.sqrt(onp.sum(zs[sl][ok] ** 2) / n)),
            "dark_fraction": float(dark.sum() / n),
            "dead_fraction": float(
                (dark & (onp.abs(zs[sl]) > Z_TOL)).sum() / n
            ),
            "support_pull": float(max(pull.max(initial=0.0), 0.0))
            if (~ok).any() and fs.lifted is not fs.prob
            else None,
        }
    live = zs[fs.free]
    held = ((x <= fs.lo) & (d >= 0)) | ((x >= fs.hi) & (d <= 0))
    return {
        "lift": partial(_lift, fs, d, h, box),
        "images": images,
        "nuisances": {
            k: float(onp.max(onp.abs(zs[sl]), initial=0.0))
            for k, sl in fs.nuis.items()
        },
        "z_max": float("nan")
        if onp.isnan(live).any() or onp.isnan(here)
        else float(onp.max(onp.abs(live), initial=0.0)),
        "z_rms": float(onp.sqrt(onp.mean(live**2))) if live.size else 0.0,
        "path": path,
        "approximate": approximate,
        "negative_pixels": int(fs.negative.sum()),
        "stuck": _on_null(problem, z),
        "floored": moved,  # nats the pixel floor moves the loss, if beyond rounding
        "decrement_lower": None,
        "kappa_est": None,
        "guard_convex": None,
        **_soft_mode_guard(fs, d, h, regularizers, pixel & fs.free & ~held),
    }


def _box_offsets(problem, z):
    """``(lower, upper, offsets)``: the box of ``problem`` at ``z`` and where each
    coordinate starts in it."""
    lower, upper = _box(problem, z, strict=False)
    keys = problem.coordinate_keys
    sizes = onp.cumsum([0] + [onp.size(z[k]) for k in keys])
    return lower, upper, dict(zip(keys, sizes))


def _level1(cert):
    """Whether ``z_max`` of ``cert`` (from ``_certify``) is within ``Z_TOL`` and
    its soft-mode guard neither fired nor met a non-finite product."""
    unsure = cert["guard"] == "fired" or "non-finite" in cert["guard"]
    return bool(cert["z_max"] <= Z_TOL) and not unsure


def _verdict(cert):
    """Whether ``cert`` certifies: ``_level1``, no closure-phase null, and a
    loss the pixel floor leaves alone."""
    return _level1(cert) and not (cert["stuck"] or cert["floored"])


def _refusal(reason, level, unbounded=None):
    """The `kkt_report` of a point refused without a ``z``, with its warning."""
    warnings.warn(
        f"kkt_report: {reason}.", UserWarning, stacklevel=external_stacklevel()
    )
    verdict = {"certified": False, "converged": False, "reason": reason}
    if level == 2:
        report = _no_report(unbounded or reason)
        if unbounded is None:  # the loss has a value, but the point is refused
            report["guard"] = "skipped: the point is refused"
        return {**report, **verdict}
    return {"images": {}, "nuisances": {}, "z_max": float("nan"), **verdict}


def _refused():
    """The verdict on a closure-phase null alone: ``final``, so that ``fit``
    neither lifts nor restarts it."""
    return {"certified": False, "reason": _STUCK, "final": True}


def _unnamed_pixels(problem, z, built):
    """The verdict without a pixel site: ``None``, or ``certified=None`` with a
    warning where a regularized pixel array is there but fitted elsewhere."""
    for r in problem.regularizers:
        if isinstance(r, _ImageRegulariser):
            image = r.image(built)
            field = getattr(image, "log_brightness", None)
            if not hasattr(field, "evaluate"):
                reason = (
                    "no fitted parameter is the 'pixels' or 'log_brightness' "
                    "of a bare Image or LinearImage"
                )
                if _on_null(problem, z):
                    return _refused()
                warnings.warn(
                    f"No convergence certificate: {reason}, so converged is "
                    "the solver's verdict.",
                    UserWarning,
                    stacklevel=external_stacklevel(),
                )
                return {"certified": None, "reason": reason}
    return None


def _certificate(problem, z):
    """The verdict ``fit`` reads at ``z``: ``certified``, ``z_max``, ``guard``, ``z_tol``;
    ``None`` without an image, ``certified=None`` if unsure; ``lift`` if rejected."""
    with run_in("float64"):
        problem, z = cast_tree((problem, z), "float64")
        if not (kinds := _image_kinds(problem, built := problem.build(z))):
            return _unnamed_pixels(problem, z, built)
        if _dark(problem, kinds, values := problem.constrain(z)):
            return {"certified": False, "reason": _DARK, "final": True}
        try:
            z = _on_bounds(problem, z, values)
            cert = _certify(
                problem, z, _box_offsets(problem, z), problem.regularizers
            )
        except NotImplementedError as error:
            if _on_null(problem, z):  # not left to the solver's verdict
                return _refused()
            # not final: a restart may move off a point the floor cannot judge
            refused = False if isinstance(error, _FloorRefusal) else None
            return {"certified": refused, "reason": str(error)}
    verdict = {
        "certified": _verdict(cert),
        "z_max": cert["z_max"],
        "guard": cert["guard"],
        "z_tol": Z_TOL,
        "dead_fraction": max(
            (i["dead_fraction"] for i in cert["images"].values()), default=0.0
        ),
        **{k: cert[k] for k in ("decrement_lower", "path", "approximate")},
        "negative_pixels": cert["negative_pixels"],
    }
    if cert["stuck"]:
        verdict["reason"] = _STUCK
        verdict["final"] = _level1(cert)  # the null is all that is wrong
    elif cert["floored"] and _level1(cert):
        verdict.update(reason=_FLOORED, final=True)
    if not (verdict["certified"] or verdict.get("final")):
        verdict["lift"] = cert["lift"]
    return verdict


# Level 2: the gate on the upper bound of the Newton decrement, ½ Z_TOL² (the
# decrement of one coordinate at Z_TOL), the budget of the CG that seeks it, and
# the floor that keeps the polish's pixels differentiable (of the brightest).
LEVEL2_NATS = 0.5 * Z_TOL**2
_L2_CG_ITERS = 1500
_POLISH_FLOOR = 1e-30


def _entropy_block(problem, z, regularizers):
    """The √ image that Level 2 and `newton_polish` work on (``key``, ``path``,
    support indices ``idx``, ``weight``, ``flux`` = F0, default image ``q`` in
    flux); or, as a string, why they cannot."""
    import numpyro.distributions as dist

    if len(regularizers) != 1 or not isinstance(regularizers[0], MaxEntropy):
        return "needs a lone MaxEntropy regularizer"
    reg = regularizers[0]
    if reg.smoothed or not float(reg.weight) > 0:
        return "needs MaxEntropy with a positive weight and smoothed=False"
    if any(_scalar(t) for t in problem.likelihoods):
        return (
            "cannot use a scalar-χ² likelihood term, which has no "
            "Gauss–Newton rows (for a radio term pass chi2='direct')"
        )
    kinds = _image_kinds(problem, problem.build(z))
    found = [kind[:2] for kind in kinds.values()]
    if found != [("sqrt", reg.path or "")]:
        return (
            "needs one LinearImage(parametrization='sqrt') with free flux, "
            "its pixels fitted and penalized (not a softmax Image)"
        )
    ((key, (_, parent, image)),) = kinds.items()
    if getattr(image, "regularize_unit_sum", False):
        return (
            "cannot take regularize_unit_sum=True: the penalty is then not "
            "convex in the total flux, which the Level 2 bound assumes; "
            "kkt_report(level=1) still applies, or give the total flux a "
            "measurement and leave regularize_unit_sum off"
        )
    if not isinstance(_base(problem.priors[key]), dist.ImproperUniform):
        return "needs a flat prior on the pixels"
    inside = onp.ones(image.pixels.shape, bool)
    if image.support is not None:
        inside = onp.asarray(image.support) != 0
    x = onp.asarray(problem.constrain(z)[key], float)
    fluxes = onp.asarray(image.fluxes, float)
    if not onp.allclose(fluxes, onp.where(inside, x * x, 0.0), 1e-10, 0.0):
        return "needs a model that passes the fitted pixels through unchanged"
    ones = problem.build({**z, key: np.ones_like(z[key])})
    q = reg._brightness_and_default(_reference(ones))[1]
    q = onp.broadcast_to(onp.asarray(q, float), inside.shape)[inside]
    if not onp.all(q > 0):
        return "needs a default image that is positive on the support"
    return types.SimpleNamespace(
        key=key,
        path=parent,
        idx=onp.flatnonzero(inside),
        weight=float(reg.weight),
        flux=image.reference_flux,
        q=q * image.reference_flux,
    )


@eqx.filter_jit
def _face_loss(prob, z_of, v, idx, f):
    """Loss and gradient in the fluxes ``f`` of the coordinates ``idx`` of ``v``."""
    return jax.value_and_grad(lambda y: prob.loss(z_of(v.at[idx].set(y))))(f)


def _face_product(prob, z_of, v, idx, y):
    """The data Gauss–Newton product with ``y`` on the coordinates ``idx``."""
    full = np.zeros(v.size, v.dtype).at[idx].set(y)
    return _gn_product(prob, z_of, v, full)[idx]


def _decrement_upper(problem, z, box, regularizers):
    """``(upper, reason)``: the Level 2 bound at ``z``; ``inf`` with the reason
    where it cannot be computed."""
    blk = _entropy_block(problem, z, regularizers)
    if isinstance(blk, str):
        return float("inf"), f"Level 2 {blk}."
    fs = _flux_space(problem, z, box)
    idx = fs.blocks[blk.path or "."]["sl"].start + blk.idx
    f = onp.asarray(fs.v, float)[idx] + float(fs.z_of.floor)
    g = onp.asarray(_loss_gradient(fs.prob, fs.z_of, fs.v), float)[idx]
    h = _data_diagonal(fs)[0][idx]
    hv = partial(_face_product, fs.prob, fs.z_of, fs.v, idx)
    kw = dict(weight=blk.weight, flux=blk.flux)
    # CG to where the residual adds at most a tenth of the gate
    norm = onp.linalg.norm(2 * onp.sqrt(f) * g)
    slack = onp.sqrt(0.2 * LEVEL2_NATS * 4 * blk.weight / blk.flux)
    rtol = min(0.5, slack / norm) if norm > 0 else 0.5
    x, _, _, solved = cg_solve_scaled(
        hv, f, g, rtol=rtol, maxit=_L2_CG_ITERS, hessian_diag=h, **kw
    )
    upper = decrement_bounds(hv, f, g, x, **kw)[1]
    if not onp.isfinite(upper):
        return float("inf"), "Level 2 met a non-finite gradient or product."
    if not solved and upper > LEVEL2_NATS:
        return (
            upper,
            "Level 2: CG stopped at its iteration limit; loose bound.",
        )
    return upper, None


def _unevaluable(problem, values):
    """Why the loss has no value at the fitted ``values``, or ``None``."""
    if not all(onp.all(onp.isfinite(v)) for v in values.values()):
        return "a fitted value is not finite"
    built = problem.build(problem.init(values))
    for kind, _, image in _image_kinds(problem, built).values():
        if kind == "softmax":
            continue
        if not 0.0 < float(onp.sum(onp.asarray(image.fluxes))) < onp.inf:
            return "an image's total flux is zero or not finite"
    return None


def _no_report(why):
    """The Level 2 report of a point at which the loss has no value."""
    nan = float("nan")
    return {
        "images": {},
        "nuisances": {},
        "z_max": nan,
        "z_rms": nan,
        "path": None,
        "approximate": False,
        "decrement_lower": None,
        "kappa_est": None,
        "guard": "skipped: the loss has no value here",
        "guard_convex": None,
        "decrement_upper": float("inf"),
        "level": 2,
        "level2_reason": f"Level 2 cannot bound: {why}.",
        "certified": False,
        "converged": False,
        "chi2_red_raw": None,
    }


def _polish_callables(prob, z_of, v, idx, f):
    """``(value_and_grad, hvp, options)`` of the data term for `newton_cg`.

    Where the data are quadratic in the fluxes (tested by the gradient at a
    second point) the value is the difference ``g_ref·δ + ½ δᵀHδ`` about a
    reference in the context, which does not cancel (Higham 2002).
    """
    idx = np.asarray(idx)

    def product(at, y):
        return _face_product(prob, z_of, v.at[idx].set(at), idx, y)

    f = np.asarray(f)
    step = (
        0.5 * f * np.asarray(onp.random.default_rng(0).uniform(-1, 1, f.size))
    )
    g0, g1 = (_face_loss(prob, z_of, v, idx, a)[1] for a in (f, f + step))
    change = product(f, step)
    error = np.linalg.norm(g1 - g0 - change)
    if not bool(error <= 1e-8 * np.linalg.norm(change)):
        return (
            lambda a, at: _face_loss(prob, z_of, v, idx, a),
            lambda y, at: product(at, y),
            dict(relinearize=True),
        )

    def value_and_grad(a, ref):
        hd = product(ref[0], a - ref[0])
        return np.vdot(a - ref[0], ref[1] + 0.5 * hd), ref[1] + hd

    def context(a):
        a = np.asarray(a)
        return a, _face_loss(prob, z_of, v, idx, a)[1]

    return (
        value_and_grad,
        lambda y, ref: product(ref[0], y),
        dict(line_search="quadratic", context=context),
    )


def _polish_setup(result, priors, data, regularizers, noise, likelihoods):
    """What the polish keeps fixed: the objective at ``result``, its pixel block,
    the start ``f`` and the data term's callables; raises where unsupported."""
    boxed = result.info.get("method", "lbfgsb") == "lbfgsb"
    result = dataclasses.replace(
        result,
        model=uncommit_limited(result.model),
        values=uncommit_limited(result.values),
    )
    problem = cast_tree(
        _Objective(
            result.model,
            priors,
            data,
            regularizers,
            noise,
            likelihoods,
            boxed=boxed,
        ),
        "float64",
    )
    z = problem.init(result.values)
    blk = _entropy_block(problem, z, problem.regularizers)
    if isinstance(blk, str):
        raise ValueError(f"newton_polish {blk}.")

    fs = _flux_space(problem, z, _box_offsets(problem, z))
    idx = fs.blocks[blk.path or "."]["sl"].start + blk.idx
    v = np.asarray(fs.v)
    peak = float(np.max(v[idx])) or blk.flux / idx.size
    z_of = eqx.tree_at(
        lambda m: m.floor, fs.z_of, np.asarray(_POLISH_FLOOR * peak)
    )
    data_only = eqx.tree_at(lambda q: q.regularizers, fs.prob, ())
    f = onp.maximum(onp.asarray(v[idx], float), _FLOOR * peak)
    vg, hvp, options = _polish_callables(data_only, z_of, v, idx, f)
    return types.SimpleNamespace(
        problem=problem,
        z=z,
        blk=blk,
        fs=fs,
        idx=idx,
        v=v,
        z_of=z_of,
        f=f,
        value_and_grad=vg,
        hvp=hvp,
        context=options.pop("context", None),
        options=options,
    )


def newton_polish(
    result,
    priors,
    data,
    regularizers,
    *,
    noise=None,
    likelihoods=(),
    level=2,
    max_steps=300,
    time_limit=None,
):
    """Polish a maximum-entropy image fit by truncated Newton-CG.

    !!! warning "Provisional"
        May change in any 0.4.x release without a deprecation cycle.

    For a fit that L-BFGS-B leaves uncertified at weak regularization, or to
    certify at Level 2. Only the pixels move, from those of ``result``; the
    other fitted values are held at it. Needs a lone
    [`MaxEntropy`][virgil.imaging.MaxEntropy] on a
    ``LinearImage(parametrization="sqrt")`` (free flux) with a flat pixel
    prior, no scalar-χ² likelihood term and no ``regularize_unit_sum``.

    Parameters
    ----------
    result : FitResult
        The fit to polish, left unchanged. For a function model pass
        ``dataclasses.replace(result, model=<the function>)``.
    priors, data, regularizers, noise, likelihoods
        As given to [`fit`][virgil.fitting.fit] (``data=()`` if only
        ``likelihoods``).
    level : {2, 1}, optional
        The certificate that ``converged`` needs (see `kkt_report`).
    max_steps : int, optional
        Newton steps allowed. After ``"limit"``, pass the returned result back,
        or raise it.
    time_limit : float, optional
        Stop between steps once this many seconds have passed since the call,
        setup and compilation included.

    Returns
    -------
    FitResult
        In float64. ``info`` has ``converged``, ``stop`` (``None``,
        ``"limit"``, ``"time"`` or ``"stalled"``), ``steps``, ``rounds``
        (each restarts from a fresh reference point), ``loss`` and
        ``certificate``, the ``kkt_report(level=level)`` of the result.
        It stops at a zero of visibility in a closure phase, and
        ``certificate["reason"]`` then says so (see `kkt_report`).
        If another fitted parameter fails its check, refit with
        ``init=polished.values``. Very weak weights may stall.

    Raises
    ------
    ValueError
        For a setup it cannot polish, with the reason.

    Source: [Skilling & Bryan (1984)](../references.md#skillingbryan1984);
    [Eisenstat & Walker (1996)](../references.md#eisenstatwalker1996);
    [Boyd & Vandenberghe (2004)](../references.md#boyd2004), §9.5.1;
    [Higham (2002)](../references.md#higham2002) (difference form).
    """
    if level not in (1, 2):
        raise ValueError(f"level must be 1 or 2, not {level!r}.")
    if result.info.get("function_model") and isinstance(
        result.model, SourceModel
    ):
        raise ValueError(
            "newton_polish needs the fitted function as the model: pass "
            "dataclasses.replace(result, model=<the fitted function>)."
        )
    data = () if data is None else data
    began = time.perf_counter()
    with run_in("float64"):
        setup = _polish_setup(
            result, priors, data, regularizers, noise, likelihoods
        )
        problem, z, blk, fs = setup.problem, setup.z, setup.blk, setup.fs
        idx, v, f = setup.idx, setup.v, setup.f
        method = result.info.get("method", "lbfgsb")
        # margins of one half: the report recomputes the bound and z itself
        gate = 0.5 * (LEVEL2_NATS if level == 2 else GUARD_NATS)
        options = dict(setup.options)
        steps = rounds = 0

        def point(a):  # the fitted values and coordinates with pixel fluxes a
            x = onp.array(problem.constrain(z)[blk.key], float)
            x.ravel()[blk.idx] = onp.sqrt(a)
            values = {
                **cast_tree(result.values, "float64"),
                blk.key: np.asarray(x),
            }
            return values, problem.init(values)

        closes = any(getattr(d, "cp_flag", False) for d in problem.data)
        while True:
            here = {**vars(fs), "v": v.at[idx].set(f), "z_of": setup.z_of}
            h = _data_diagonal(types.SimpleNamespace(**here))[0][idx]
            curve = onp.maximum(h, 1e-300)

            def stop(a, g, upper):
                if closes and _on_null(problem, point(a)[1]):
                    return True  # further steps only go deeper into the zero
                pi = a - onp.maximum(a - g / curve, 0.0)
                zmax = onp.max(onp.abs(pi) * onp.sqrt(curve))
                return bool(upper <= gate and zmax <= 0.5 * Z_TOL)

            left = None
            if time_limit is not None:
                left = max(time_limit - (time.perf_counter() - began), 0.0)
            if setup.context is not None:  # a new reference each round
                options["context"] = setup.context(f)
            solved = newton_cg(
                setup.value_and_grad,
                setup.hvp,
                f,
                weight=blk.weight,
                flux=blk.flux,
                prior_level=blk.q,
                hessian_diag=h,
                stop=stop,
                positivity="log",
                max_steps=max_steps - steps,
                time_budget_s=left,
                **options,
            )
            f, rounds, steps = solved.f, rounds + 1, steps + solved.steps
            values, new = point(f)
            polished = FitResult(
                problem.build(new), values, {"method": method}
            )
            certificate = kkt_report(
                dataclasses.replace(polished, model=result.model),
                priors,
                data,
                regularizers,
                noise=noise,
                likelihoods=likelihoods,
                level=level,
            )
            if certificate["converged"]:
                reason = None
            elif solved.reason == "budget":
                reason = "time"
            elif steps >= max_steps:
                reason = "limit"
            elif solved.steps == 0:
                reason = "stalled"
            else:
                continue
            break
        loss = float(_forward_summary(problem, new)[0])
    if reason is not None:
        more = (
            "pass the returned result back, or raise max_steps, to go on; "
            if reason == "limit"
            else ""
        )
        why = certificate.get("reason")  # a refusal, such as a zero of V
        warnings.warn(
            f"newton_polish did not converge ({reason}) after {steps} steps; "
            f"{more}{why + '; ' if why else ''}see info['certificate'].",
            UserWarning,
            stacklevel=external_stacklevel(),
        )
    polished.info.update(
        function_model=bool(result.info.get("function_model", False)),
        converged=reason is None,
        stop=reason,
        steps=steps,
        rounds=rounds,
        loss=loss,
        certificate=certificate,
    )
    # float64 whatever the caller's device, so the next operation must not
    # follow it to a GPU
    return dataclasses.replace(
        polished,
        model=commit_float64(polished.model),
        values=commit_float64(polished.values),
    )


def kkt_report(
    result,
    priors,
    data,
    regularizers=(),
    *,
    noise=None,
    likelihoods=(),
    weight=None,
    band_tol=None,
    level=1,
):
    """The convergence certificate of an image fit, not a loss plateau.

    !!! warning "Provisional"
        May change in any 0.4.x release without a deprecation cycle.

    Call with the [`FitResult`][virgil.fitting.FitResult] and the arguments it
    was fitted with. ``"certified"`` (and ``"converged"``) holds when ``z_max`` ≤
    ``Z_TOL`` = 0.1 and the soft-mode guard has neither fired nor met a
    non-finite Hessian-vector product (it then reports why it was skipped).

    **Zero visibility.** A closure phase is undefined where ``V = 0``, and a fit
    can stick there. It is not certified, and ``"reason"`` says so, if a baseline
    of a fitted closure phase has model ``|V|`` below 10⁻³ of the largest
    ``|V|`` of its dataset. A correct fit of data that really sample a null (a
    resolved disc, a near-equal binary) is refused too: the certificate cannot
    tell the two apart. To get out of a stuck fit, try
    ``data.select(observables="vis")`` first, then all the data from that fit's
    ``model``.

    **z.** Each free coordinate has ``z_j = π_j (H_jj)^½``: ``π_j`` is the
    projected diagonal-Newton step and ``H`` the data-only Gauss–Newton
    diagonal, with images in absolute flux per pixel whatever their
    parametrization, so ``z`` is in σ of one pixel given the others and does not
    depend on the start. A nuisance's ``H`` adds its own prior's curvature,
    where positive (for a log-normal or truncated normal, the normal's own
    precision). For a softmax image of fixed flux ``H`` is the curvature
    along ``e_j - b/F`` (Gill et al. 1981; Nocedal & Wright 2006): within a factor
    2 of the per-pixel curvature for complex visibilities, unbounded for V², either
    way. Pixels outside a support are fixed; their ``support_pull`` is reported,
    never gated. A dark pixel the data want lit gives ``dead_fraction``. A
    softmax flux on its prior bound is held there (one outside its prior raises
    ``ValueError``), and the total flux is not tested separately. A negative
    linear pixel has ``z = inf``.

    **Guard.** CG on the pixel Newton system (at most 61 products), clipped to
    pixels ≥ 0, bounds the remaining model decrease below by ``decrement_lower``;
    above ``GUARD_NATS`` = ½ nat the fit is rejected. Skipped for a non-convex
    penalty; ``guard_convex`` is ``False`` with a free flux or a unit-sum image. ``kappa_est`` > 100 warns.

    **Level 2** (``level=2``). ``certified`` then also needs an upper bound on
    the Newton decrement of the pixels, ``decrement_upper``, of at most
    ``LEVEL2_NATS`` = ½ ``Z_TOL``² = 0.005 nats (Gauss–Newton for nonlinear
    data). It is computed for a lone ``MaxEntropy`` on a
    ``LinearImage(parametrization="sqrt")`` without ``regularize_unit_sum``;
    otherwise it is ``inf``, the fit
    is not certified and ``level2_reason`` says why; a bound left loose by CG at
    its iteration limit keeps its value and says so. `newton_polish` aims for it.
    Where the loss itself has no value (a fitted value not finite, a total flux
    of zero), or the certificate's pixel floor moves it by more than ½ nat, the
    report is uncertified, with empty ``"images"``.

    **Not proved.** For nonlinear data or a non-convex penalty the certificate
    is local (a saddle can pass); check ``chi2_red_raw`` and start from more
    than one image. Level 1 can certify a square-root image with pixels at
    exactly 0, because their gradient is zero there. At Level 1
    ``decrement_upper`` is ``None``.

    The report holds ``"images"`` by path (``z_max``, ``z_rms``,
    ``dark_fraction``, ``dead_fraction``, ``support_pull``), ``"nuisances"``
    (``grad_rel`` is relative to the result's own gradient; read ``grad_norm``)
    and ``"path"`` (``"linear"``, ``"exact"`` or ``"hutchinson"``, the last
    ``approximate``; exact when the coordinates or the data rows, wrap-penalty
    rows of correlated closure phases included, number at most 1024). Report only: ``kkt_w``, ``kkt_rel``, ``pg_rel``,
    ``want_grow``, ``zero_violation`` and ``band_limit``; ``band_limit`` gates ``converged`` if ``band_tol`` is given. A
    function model needs ``dataclasses.replace(result, model=<function>)``; a fixed-flux softmax image then has no
    ``kkt_rel``, ``want_grow``, ``kkt_w`` or ``band_limit`` (``band_tol`` raises). ``chi2_red_raw`` is χ² per
    independent point of ``data`` on the quoted errors (``None`` without ``data``; ``likelihoods`` terms are not
    counted). Make a new likelihood, regularizer or model function; never change one in place.

    Source: [Nocedal & Wright (2006)](../references.md#nocedal2006), ch. 12 and §16.7;
    [Bertsekas (1982)](../references.md#bertsekas1982) (scaled projected step);
    [Golub & Meurant (1997)](../references.md#golubmeurant1997) (the CG bound);
    [Boyd & Vandenberghe (2004)](../references.md#boyd2004), §9.5.1 (Level 2).
    """
    if level not in (1, 2):
        raise ValueError(f"level must be 1 or 2, not {level!r}.")
    if result.info.get("function_model") and isinstance(
        result.model, SourceModel
    ):
        raise ValueError(
            "kkt_report needs the fitted function as the model, not the model "
            "built from it: pass dataclasses.replace(result, "
            "model=<the fitted function>)."
        )
    with run_in("float64"):
        result = dataclasses.replace(
            result,
            model=uncommit_limited(result.model),
            values=uncommit_limited(result.values),
        )
        try:
            problem = cast_tree(
                _Objective(
                    result.model,
                    priors,
                    data,
                    regularizers,
                    noise,
                    likelihoods,
                    boxed=result.info.get("method", "lbfgsb") == "lbfgsb",
                ),
                "float64",
            )
        except (
            KeyError,
            ValueError,
        ) as error:  # zodiax < 0.5 raises ValueError
            if "not found in object" not in str(error.args[0]):
                raise
            raise ValueError(
                "kkt_report needs the fitted function as the model: pass "
                "dataclasses.replace(result, model=<the fitted function>); "
                f"a prior has no site in the model ({error.args[0]})."
            ) from error
        if why := _unevaluable(problem, result.values):
            return _no_report(why) if level == 2 else _refusal(why, level)
        z = problem.init(result.values)
        kinds = _image_kinds(problem, problem.build(z))
        if _dark(problem, kinds, result.values):  # as `fit` does
            return _refusal(_DARK, level, "a fitted softmax flux is 0")
        z = _on_bounds(problem, z, result.values)
        grad = jax.grad(problem.loss)(z)
        pen = jax.grad(problem.penalty)(z)
        lower, upper, offsets = _box_offsets(problem, z)
        keys = problem.coordinate_keys
        images, nuisances = {}, {}
        lone = regularizers[0] if len(regularizers) == 1 else None
        w = weight if weight is not None else getattr(lone, "weight", None)
        w = None if w is None else float(w)
        # a function model: the image is read off the model it builds at the result
        model = problem.model
        if callable(model) and not isinstance(model, SourceModel):
            model = problem.build(z)
        for key in keys:
            parent, _, name = key.rpartition(".")
            g = onp.asarray(grad[key], float).ravel()
            x = onp.asarray(z[key], float).ravel()
            # Error terms (``noise.<term>``) and function models have no image.
            image = None
            if isinstance(model, SourceModel) and name in _IMAGE_COORDS:
                image = model.get(parent) if parent else model
            softmax = isinstance(image, Image) and name == "log_brightness"
            linear = isinstance(image, LinearImage) and name == "pixels"
            if not (softmax or linear):
                top = _peak(grad, None, key, pen)
                box = (lower, upper, offsets[key])
                nuisances[key] = _nuisance_entry(x, g, box, top)
                continue
            out = {}
            top = _peak(grad, None, key, pen)
            kind = "softmax" if softmax else image.parametrization
            image = _pixel_image(problem, z, key, kind, parent)[0]
            if softmax and not isinstance(problem.model, SourceModel):
                if f"{parent}.flux".lstrip(".") not in problem.priors:
                    # a function model with a fixed flux: no template to differentiate
                    if band_tol is not None:
                        raise ValueError(
                            "band_tol needs a model template; a function model has none."
                        )
                    images[parent or "."] = {"kind": "softmax"}
                    continue
            if linear and image.parametrization == "linear":
                out = _linear_certificate(x, g, image, top, w)[0]
            else:
                d, dp, mu, b, live, scale = _pixel_gradient(
                    problem, z, (grad, pen), key, parent, image
                )
                inside = (
                    onp.ones(b.shape, bool)
                    if image.support is None
                    else onp.asarray(image.support).ravel() != 0
                )
                peak = b.max()
                act = live & (b > _ACTIVE * peak)
                rel = (
                    onp.sqrt(onp.mean(d[act] ** 2)) / (abs(mu) + scale)
                    if scale
                    else 0.0
                )
                grow = _want_grow(
                    d, b, (inside, live), scale * max(rel, KKT_TOL), softmax
                )
                out["kind"] = "softmax" if softmax else "sqrt"
                out["kkt_rel"] = float(rel)
                out["want_grow"] = float(grow.sum() / max(inside.sum(), 1))
                if w is not None:  # registered statistic, in units of w / F
                    flux = (
                        1.0 if softmax else b.sum()
                    )  # d is per unit-sum b for softmax
                    out["kkt_w"] = float(
                        onp.sqrt(onp.mean(d[act] ** 2)) / (w / flux)
                    )
                if (
                    isinstance(lone, MaxEntropy)
                    and (lone.path or "") == parent
                ):
                    out["band_limit"] = _data_band_limit(
                        problem.data, image, b, problem.likelihoods
                    )
            images[parent or "."] = out
        try:
            cert = _certify(problem, z, (lower, upper, offsets), regularizers)
        except _FloorRefusal as error:
            why = _STUCK if _on_null(problem, z) else str(error)
            return _refusal(why, level)
        cert.pop("lift")  # fit's, not the report's
        second = {"decrement_upper": None, "level": 1}
        gated = True
        if level == 2:
            bound, why = _decrement_upper(
                problem, z, (lower, upper, offsets), regularizers
            )
            gated = bool(bound <= LEVEL2_NATS)
            second = {
                "decrement_upper": bound,
                "level": 2,
                "level2_reason": why,
            }
        built = problem.build(z)
        resid = [  # quoted σ, one model per dataset if the function gives them
            whitened_residuals(m, d)
            for m, d in zip(
                _per_dataset(built, len(problem.data)), problem.data
            )
        ]
        size = sum(d.n_independent for d in problem.data)
        chi2 = (
            sum(float(onp.sum(onp.asarray(r) ** 2)) for r in resid) / size
            if size
            else None
        )
    if regularizers and not images:
        raise ValueError(
            "kkt_report found no image block: the fitted pixels must be a "
            "'pixels' or 'log_brightness' site of a bare Image or LinearImage."
        )
    for name, entry in cert.pop("images").items():
        images[name].update(entry)
    for key, zscore in cert.pop("nuisances").items():
        nuisances[key]["z"] = zscore
    for (
        key,
        entry,
    ) in nuisances.items():  # a fitted softmax flux: its pixels' z
        owner = images.get(key.rpartition(".")[0] or ".")
        if "z" not in entry and owner is not None:
            entry["z"] = owner["z_max"]
            entry["note"] = (
                "the pixels' z; the total flux is not tested separately"
            )
    certified = _verdict(cert) and gated
    stuck, floored = cert.pop("stuck"), cert.pop("floored")
    if stuck or floored:
        cert["reason"] = _STUCK if stuck else _FLOORED
        warnings.warn(
            f"kkt_report: {cert['reason']}.",
            UserWarning,
            stacklevel=external_stacklevel(),
        )
    if cert["kappa_est"] is not None and cert["kappa_est"] > 1 / Z_TOL**2:
        warnings.warn(
            f"kkt_report: kappa_est = {cert['kappa_est']:.3g} is above "
            f"1/Z_TOL² = {1 / Z_TOL**2:.0f}, so z_max <= Z_TOL says little "
            "about the distance to the optimum along soft modes.",
            UserWarning,
            stacklevel=external_stacklevel(),
        )
    gate = band_tol is None or all(
        e["band_limit"] < band_tol
        for e in images.values()
        if "band_limit" in e
    )
    return {
        "images": images,
        "nuisances": nuisances,
        **cert,
        **second,
        "certified": certified,
        "converged": certified and gate,
        "chi2_red_raw": chi2,
    }
