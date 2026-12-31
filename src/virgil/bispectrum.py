"""The opt-in bispectrum likelihood (experimental).

For each frame and channel the residual is ``T3AMP exp(i T3PHI) − s B``: the
real and imaginary parts of every triangle together, ``B`` the model
bispectrum and ``s`` an amplitude scale of the exposure. Its covariance ``C``
is built from a *reference* model when the data are prepared and is constant
during a fit. With ``J`` the derivative of the triple products with respect
to the real and imaginary parts of the reference's baseline visibilities,
each row divided by ``√(Σ|V_b V_c|² + p Σ|V_b|² + p²)``, ``p = q`` times the
frame's mean ``|V|²``:

* ``R = J Jᵀ``, plus what is needed to put 1 on the diagonal;
* ``C = W R Wᵀ``, where ``W`` stretches each triangle's noise to
  ``σ_along = T3AMPERR`` along the reference bispectrum B_ref and to ``σ``
  across it, ``σ² = σ_along² + (σ_across² − σ_along²) |B_ref|²
  (|B_ref|² + 2σ_along²)/(|B_ref|² + σ_along²)²``, with ``σ_across =
  |B_ref| T3PHIERR``; the noise is circular where ``B_ref = 0``.

The constant covariance taken from a reference model, and the correlation
set by ``q``, are virgil's own derivation. The elliptical noise along and
across a bispectrum follows Thiébaut & Young (2017, Eq. 53), who take the
axes from the measured phase.

The scale ``s`` enters linearly and is marginalized analytically under
``s ~ N(1, scale_sd²)``, one per exposure.

Source: virgil (own design), [references](../references.md#virgil_bispectrum);
Thiébaut & Young (2017), [references](../references.md#thiebaut2017).
"""

import equinox as eqx
import jax
import jax.numpy as np
import jax.scipy.linalg as jsl
import numpy as onp

from ._closure import _groups
from ._linear import arrow_problem, whiten_blocks
from ._utils import wrap_phase
from .observables import _Block

__all__ = ["BispectrumBlock"]

__provisional__ = ("BispectrumBlock",)


def _baselines(legs, stations, frame, wavel):
    """``(base, flip)`` (n, 3): a label of each leg's physical baseline, and
    whether the leg is stored reversed (its visibility is the conjugate)."""
    base, flip = legs.copy(), onp.zeros(legs.shape, dtype=bool)
    if stations is None or frame is None:
        return base, flip
    wavel = onp.broadcast_to(wavel.reshape(-1), frame.shape)
    key = onp.round(onp.log(wavel) * 1e10)  # wavelengths within ~1e-10
    first = {}
    for k in onp.unique(legs):
        a, b = stations[k]
        twin = first.get((frame[k], key[k], b, a))
        if twin is None:
            first.setdefault((frame[k], key[k], a, b), k)
        else:
            base[legs == k], flip[legs == k] = twin, True
    return base, flip


def _correlation(v, base, flip, q):
    """R of the triangles of one frame and channel (real parts, then
    imaginary), for legs' reference visibilities ``v`` (n, 3)."""
    n = len(v)
    labels, col = onp.unique(base, return_inverse=True)
    col, n_base = col.reshape(base.shape), labels.size
    power = onp.zeros(n_base)
    power[col] = onp.abs(v) ** 2
    # deliberate: the floor only keeps a frame with no flux at all finite
    p = max(q * power.mean(), onp.finfo(float).tiny ** 0.25)
    v1, v2, v3 = v.T
    others = (v2 * v3.conj(), v1 * v3.conj(), v1 * v2)  # dB/dV of each leg
    size = sum(onp.abs(g) ** 2 for g in others)
    size = onp.sqrt(size + p * (onp.abs(v) ** 2).sum(1) + p**2)
    J = onp.zeros((2 * n, 2 * n_base))
    row = onp.arange(n)
    for leg, g in enumerate(others):
        # B depends on V of the first two legs and on V* of the third; a
        # reversed leg is the conjugate of its baseline.
        sign = onp.where(flip[:, leg], -1.0, 1.0) * (-1.0 if leg == 2 else 1.0)
        g, c = g / size, col[:, leg]
        J[row, c], J[n + row, c] = g.real, g.imag
        J[row, n_base + c] = -sign * g.imag
        J[n + row, n_base + c] = sign * g.real
    R = J @ J.T
    R[onp.diag_indices(2 * n)] = 1.0
    return R


def _stretch(b_ref, sigma_along, sigma_phase):
    """W: the 2n × 2n matrix setting each triangle's errors about ``b_ref``."""
    m2 = onp.abs(b_ref) ** 2
    across2 = m2 * sigma_phase**2
    fade = m2 * (m2 + 2 * sigma_along**2) / (m2 + sigma_along**2) ** 2
    across = onp.sqrt(sigma_along**2 + fade * (across2 - sigma_along**2))
    along = onp.where(m2 > 0, b_ref / onp.sqrt(onp.where(m2 > 0, m2, 1)), 1)
    e = onp.stack([along.real, along.imag])  # (2, n)
    stretch = (sigma_along - across) * e[:, None] * e[None]
    stretch = stretch + across * onp.eye(2)[..., None]
    return onp.block(
        [[onp.diag(stretch[i, j]) for j in (0, 1)] for i in (0, 1)]
    )


def _padded(groups, fill):
    out = onp.full((len(groups), max(g.size for g in groups)), fill, onp.int32)
    for row, g in zip(out, groups):
        row[: g.size] = g
    return out


class BispectrumBlock(_Block):
    """The complex bispectrum of closure triangles (experimental).

    ``values``: the real parts of ``T3AMP exp(i T3PHI)`` of every triangle,
    then the imaginary parts; ``errors``: the square roots of the diagonal of
    the covariance. See [the module][virgil.bispectrum] for the likelihood.
    Made by [`OIData.with_bispectrum`][virgil.oidata.OIData.with_bispectrum].

    !!! warning "Provisional"
        May change in any 0.4.x release without a deprecation cycle.

    Source: virgil (own design), [references](../references.md#virgil_bispectrum);
    Thiébaut & Young (2017, Eq. 53), [references](../references.md#thiebaut2017).
    """

    i1: onp.ndarray
    i2: onp.ndarray
    i3: onp.ndarray
    base: onp.ndarray  # (n, 3) physical baseline of each leg
    flip: onp.ndarray  # (n, 3) whether the leg is stored reversed
    exposure: onp.ndarray  # (n,) label sharing one amplitude scale
    amp_error: onp.ndarray  # T3AMPERR
    phase_error: onp.ndarray  # T3PHIERR, radians
    reference: onp.ndarray  # (n, 3) reference visibilities of the legs
    ref_scale: onp.ndarray  # (n,) reference amplitude scale
    # Cholesky factors of C per frame and channel, and their data rows
    # (padded out of range), then the rows of each exposure.
    chol: onp.ndarray
    rows: onp.ndarray
    scale_rows: onp.ndarray
    q: float = eqx.field(static=True)
    scale_sd: float | None = eqx.field(static=True)
    factor: float = eqx.field(static=True, default=1.0)  # on every error
    kind: str = eqx.field(static=True, default="bispectrum")

    @classmethod
    def build(
        cls,
        amplitude,
        phase,
        amp_error,
        phase_error,
        legs,
        cvis,
        *,
        stations=None,
        frame=None,
        wavel,
        q=0.3,
        scale_sd=0.5,
        factor=1.0,
    ):
        """Build from per-triangle data and the reference's visibilities.

        Parameters
        ----------
        amplitude, phase : array-like
            ``T3AMP`` and ``T3PHI`` (radians) of each triangle.
        amp_error, phase_error : array-like
            ``T3AMPERR`` and ``T3PHIERR`` (radians).
        legs : sequence of three int arrays
            The samples of each triangle's baselines.
        cvis : array-like of complex
            The reference model's visibility at every sample.
        stations, frame, wavel : array-like, optional
            Per sample, as in [`OIData`][virgil.oidata.OIData].
        q : float, optional
            Noise power per baseline in one short frame, relative to ``|V|²``.
        scale_sd : float or None, optional
            Prior width of each exposure's amplitude scale about 1; ``None``
            fixes the scale at 1.
        factor : float, optional
            Multiplies every error: ``C`` is multiplied by its square.
        """
        q = float(q)
        if not (onp.isfinite(q) and q > 0):
            raise ValueError(f"q must be positive and finite, not {q}.")
        if scale_sd is not None:
            scale_sd = float(scale_sd)
            if not (onp.isfinite(scale_sd) and scale_sd > 0):
                raise ValueError(
                    "scale_sd must be positive and finite (or None to fix "
                    f"the scale at 1), not {scale_sd}."
                )
        legs = onp.stack([onp.asarray(i, int) for i in legs], axis=1)
        frame = None if frame is None else onp.asarray(frame)
        base, flip = _baselines(
            legs,
            None if stations is None else onp.asarray(stations),
            frame,
            onp.asarray(wavel, float),
        )
        if frame is not None:
            exposure = frame[legs[:, 0]]
        else:  # no frames: a scale per frame and channel
            exposure = onp.zeros(len(legs), int)
            for label, g in enumerate(_groups(*base.T)):
                exposure[g] = label
        fields = dict(
            values=onp.concatenate(
                [amplitude * onp.cos(phase), amplitude * onp.sin(phase)]
            ),
            legs=legs,
            base=base,
            flip=flip,
            exposure=exposure,
            amp_error=onp.asarray(amp_error, float),
            phase_error=onp.asarray(phase_error, float),
            reference=onp.asarray(cvis, complex)[legs],
            q=q,
            scale_sd=scale_sd,
            factor=factor,
        )
        ref_scale = onp.ones(len(legs))
        # The reference includes its fitted scales: the posterior mean of
        # each under C, which depends on them, so two passes from 1.
        for _ in range(0 if scale_sd is None else 2):
            block = cls._assemble(ref_scale=ref_scale, **fields)
            fitted = block._fitted_scales(block._reference())
            ref_scale = onp.abs(onp.asarray(fitted, float))
        return cls._assemble(ref_scale=ref_scale, **fields)

    @classmethod
    def _assemble(
        cls,
        values,
        legs,
        base,
        flip,
        exposure,
        amp_error,
        phase_error,
        reference,
        ref_scale,
        q,
        scale_sd,
        factor,
    ):
        n = len(legs)
        v1, v2, v3 = reference.T
        b_ref = ref_scale * v1 * v2 * v3.conj()
        errors = onp.zeros(2 * n)
        chols, rows = [], []
        for g in _groups(*base.T) if n else []:
            W = _stretch(b_ref[g], amp_error[g], phase_error[g])
            C = W @ _correlation(reference[g], base[g], flip[g], q) @ W.T
            index = onp.concatenate([g, g + n])
            errors[index] = factor * onp.sqrt(onp.diag(C))
            chols.append(factor * onp.linalg.cholesky(C))
            rows.append(index)
        size = max((r.size for r in rows), default=0)
        chol = onp.tile(onp.eye(size), (len(rows), 1, 1))
        for out, L in zip(chol, chols):
            out[: len(L), : len(L)] = L
        scale_rows = [
            onp.concatenate([g, g + n])
            for g in (
                onp.flatnonzero(exposure == e) for e in onp.unique(exposure)
            )
        ]
        return cls(
            values=np.asarray(values),
            errors=np.asarray(errors),
            i1=legs[:, 0].astype(onp.int32),
            i2=legs[:, 1].astype(onp.int32),
            i3=legs[:, 2].astype(onp.int32),
            base=base,
            flip=flip,
            exposure=exposure,
            amp_error=amp_error,
            phase_error=phase_error,
            reference=reference,
            ref_scale=ref_scale,
            chol=chol,
            rows=_padded(rows, 2 * n) if rows else onp.zeros((0, 0), int),
            scale_rows=(
                _padded(scale_rows, 2 * n) if n else onp.zeros((0, 0), int)
            ),
            q=q,
            scale_sd=scale_sd,
            factor=factor,
        )

    def _rebuild(self, keep=None, legs=None, factor=1.0):
        """These triangles (``keep``) with errors times ``factor``."""
        n = self.i1.size
        keep = onp.arange(n) if keep is None else keep
        if legs is None:
            legs = [self.i1, self.i2, self.i3]
        return self._assemble(
            values=onp.asarray(self.values)[onp.concatenate([keep, keep + n])],
            legs=onp.stack(legs, axis=1),
            base=self.base[keep],
            flip=self.flip[keep],
            exposure=self.exposure[keep],
            amp_error=self.amp_error[keep],
            phase_error=self.phase_error[keep],
            reference=self.reference[keep],
            ref_scale=self.ref_scale[keep],
            q=self.q,
            scale_sd=self.scale_sd,
            factor=self.factor * factor,
        )

    def _reference(self):
        """The unscaled reference bispectra, in the data vector's layout."""
        v1, v2, v3 = self.reference.T
        b = v1 * v2 * v3.conj()
        return np.concatenate([np.asarray(b.real), np.asarray(b.imag)])

    def _solve(self, x):
        """``L⁻¹ x``, group by group, in the data's row order."""
        chol = np.asarray(self.chol, x.dtype)
        grouped = x.at[self.rows].get(mode="fill", fill_value=0)
        w = jsl.solve_triangular(chol, grouped[..., None], lower=True)[..., 0]
        return np.zeros_like(x).at[self.rows].set(w, mode="drop")

    def _diagonal(self, dtype):
        """The diagonal of L, in the data's row order."""
        diag = np.diagonal(np.asarray(self.chol, dtype), axis1=1, axis2=2)
        out = np.zeros(self.values.size, dtype)
        return out.at[self.rows].set(diag, mode="drop")

    def _columns(self, x):
        """Column(s) of each exposure's rows: ``(n_exposure, n_row, 1)``."""
        return x.at[self.scale_rows].get(mode="fill", fill_value=0)[..., None]

    def _fitted_scales(self, prediction):
        """Each triangle's posterior mean amplitude scale, given the model."""
        n = self.i1.size
        if self.scale_sd is None or not n:
            return np.ones(n, prediction.dtype)
        u = self._solve(prediction) * self.scale_sd
        y = self._solve(np.asarray(self.values, prediction.dtype))
        u_rows = self._columns(u)[..., 0]
        # s = 1 + scale_sd ω, with ω ~ N(0, 1)
        residual = self._columns(y)[..., 0] - u_rows / self.scale_sd
        omega = np.sum(u_rows * residual, 1) / (1 + np.sum(u_rows**2, 1))
        scales = 1 + self.scale_sd * omega
        out = np.zeros(2 * n, scales.dtype)
        out = out.at[self.scale_rows].set(scales[:, None], mode="drop")
        return out[:n]

    def gain_legs(self):
        return ()  # gains are refused with a bispectrum

    @property
    def model_dependent_covariance(self):
        return self.scale_sd is not None

    @property
    def n_independent(self):
        return 2 * self.i1.size

    @property
    def n_white(self):
        return 2 * self.i1.size

    def predict(self, model, cvis):
        b = cvis[self.i1] * cvis[self.i2] * np.conj(cvis[self.i3])
        return np.concatenate([b.real, b.imag])

    def whiten(self, prediction, data, errors):
        """Whitened residuals and their effective errors. ``C`` is fixed when
        the block is built, so ``errors`` is not used."""
        if not self.i1.size:
            return prediction - data, errors
        x = self._solve(prediction - data)
        diag = self._diagonal(x.dtype)
        if self.scale_sd is None:
            return x, diag
        u = self._solve(prediction) * self.scale_sd
        x, extra = whiten_blocks(x, self.scale_rows, self._columns(u))
        return x, diag * np.exp(extra)

    def marginal_problem(self, prediction, data, errors=None):
        """The scale's marginal as a ``_linear.arrow_problem``, to be
        evaluated at any factor on the covariance."""
        x = self._solve(prediction - data)
        u = self._solve(prediction) * self.scale_sd
        return arrow_problem(x, self.scale_rows, self._columns(u))

    def with_errors(self, errors):
        """The block with ``T3AMPERR`` and ``T3PHIERR`` times one factor."""
        ratio = onp.asarray(errors, float) / onp.asarray(self.errors, float)
        if not self.i1.size or onp.allclose(ratio, 1.0, rtol=1e-6):
            return self
        if not onp.allclose(ratio, ratio[0], rtol=1e-5):
            raise ValueError(
                "Bispectrum errors can only be scaled by one factor "
                "(with_error_scale)."
            )
        return self._rebuild(factor=float(ratio.mean()))

    def subset(self, keep, new_index, flux_keep=None):
        """The triangles whose three samples are all kept."""
        legs = [self.i1, self.i2, self.i3]
        kept = onp.stack([keep[i] for i in legs])
        if onp.any(kept != kept[0]):
            raise ValueError("A bispectrum would be split between parts.")
        rows = onp.flatnonzero(kept[0])
        return self._rebuild(
            rows, [new_index[i[rows]].astype(onp.int32) for i in legs]
        )

    def closure_data(self):
        """``(amplitude, phase, d_amplitude, d_phase)`` of the data."""
        n = self.i1.size
        re, im = self.values[:n], self.values[n:]
        phase = wrap_phase(np.arctan2(im, re))
        errors = (self.amp_error, self.phase_error)
        return np.hypot(re, im), phase, *(self.factor * e for e in errors)

    def simulated(self, prediction, cvis, noise, key=None):
        """These data replaced by the model with the likelihood's noise: a
        scale per exposure drawn from its prior (with ``key``) and noise of
        covariance ``C``."""
        values = prediction
        if key is not None and self.scale_sd is not None and self.i1.size:
            labels, index = onp.unique(self.exposure, return_inverse=True)
            z = jax.random.normal(key, labels.shape, values.dtype)
            scales = (1 + self.scale_sd * z)[index.reshape(-1)]
            values = values * np.concatenate([scales, scales])
        if noise is not None and self.i1.size:
            chol = np.asarray(self.chol, values.dtype)
            z = noise.astype(values.dtype)
            z = z.at[self.rows].get(mode="fill", fill_value=0)
            z = np.einsum("gij,gj->gi", chol, z)
            values = values.at[self.rows].add(z, mode="drop")
        values = values.astype(self.values.dtype)
        return eqx.tree_at(lambda b: b.values, self, values)
