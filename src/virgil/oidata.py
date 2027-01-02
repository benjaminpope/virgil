import warnings
import jax
import jax.numpy as np

import numpy as onp

import equinox as eqx
import zodiax as zdx

from ._closure import ClosureNoise
from .bispectrum import BispectrumBlock
from ._residuals import layout, rows_by_kind
from ._utils import inflate_errors, wrap_phase
from .gains import (
    ClosureOffsets,
    GainModes,
    _vis_sample_index,
    closure_offsets,
    gain_modes,
    offsets_noise,
)
from ._noise_scale import NoiseGroups
from .observables import (
    KINDS,
    DifferentialPhase,
    FluxSpectrum,
    TripleAmplitude,
    VisibilityAmplitude,
    _check_modes,
    _ranges,
    in_ranges,
)
from ._geometry import UVGrid, find_uv_grid  # noqa: F401 (re-exported)
from ._geometry import _disco_uv_grid
from ._geometry import rotate
from .amigo import is_mixed_disco_record, mixed_disco_fields
from .models import smeared_model
from .oifits import _phase_unit_scale, read_oifits
from ._deprecate import external_stacklevel, require_model


__all__ = ["OIData", "closure_phases", "cp_indices"]

_UNSET = object()


class OIData(zdx.Base):  # type: ignore[reportGeneralTypeIssues]
    """Store and transform optical-interferometry observables.

    Parameters
    ----------
    data : dict, str, os.PathLike, astropy.io.fits.HDUList, or a list of files
        An OIFITS file (a list of them is concatenated; read with
        [`read_oifits`][virgil.oifits.read_oifits]), or a dictionary of arrays
        (keys in [`virgil.oidata`](../api/oidata.md#dictionary-input)): at
        least ``u``, ``v``, ``wavel``, ``vis`` and ``d_vis``, usually ``phi``,
        ``d_phi`` and the closure indices ``i_cps1``, ``i_cps2``, ``i_cps3``.
    target : str or int, optional
        For OIFITS input, the target to keep (name or ``TARGET_ID``); required
        when the file holds more than one.
    extras : sequence of str, optional
        For OIFITS input, extra observables to read (as `read_oifits`);
        default ``()``, none.
    bandwidth : bool, optional
        For OIFITS input, keep the channel widths (``EFF_BAND``, metres) as
        ``bandwidth`` (see
        [`with_bandwidth`][virgil.oidata.OIData.with_bandwidth]) so models are
        smeared over each channel; default False, ``bandwidth`` is None. For a
        dictionary give a ``bandwidth`` key.
    insname : str or sequence of str, optional
        For OIFITS input, the ``INSNAME`` table(s) to keep; None keeps all.
        A GRAVITY file with fringe-tracker and science tables raises
        ``ValueError`` without it.

    Notes
    -----
    Every (baseline, wavelength) sample is one element of the flat ``u``, ``v``
    (metres) and ``wavel`` (metres) arrays; models are evaluated on them. The
    observables are ``vis``/``d_vis`` (squared visibilities or amplitudes) and
    ``phi``/``d_phi`` (closure or absolute phases, radians), optionally
    projected through ``vis_mat``/``phi_mat``. Flagged samples are left out;
    ``vis_index`` and ``phi_index`` list those that remain (``None`` when all
    are used). Visibility-only data have an empty phase block
    (``has_phases`` is False). The other attributes (``uv_grid``, times,
    ``gains``, ``phase_offsets``, ``extras``) are described in
    [`virgil.oidata`](../api/oidata.md#attributes).
    """

    u: jax.Array
    v: jax.Array
    wavel: jax.Array
    bandwidth: jax.Array | None
    vis: jax.Array
    d_vis: jax.Array
    phi: jax.Array
    d_phi: jax.Array
    i_cps1: jax.Array | onp.ndarray | None
    i_cps2: jax.Array | onp.ndarray | None
    i_cps3: jax.Array | onp.ndarray | None
    vis_mat: jax.Array | None
    phi_mat: jax.Array | None
    vis_index: jax.Array | None
    phi_index: jax.Array | None
    uv_grid: UVGrid | None
    cp_noise: ClosureNoise | None
    dt: jax.Array | None
    frame: jax.Array | None
    stations: jax.Array | None
    gains: GainModes | None
    phase_offsets: ClosureOffsets | None
    extras: tuple
    # "split" (V² or amplitude, and phases, as separate rows) or
    # "mixed_log_complex" (an AMIGO mixed-DISCO product); named for its
    # layout so that it is not mistaken for the record key ``vis_mode``.
    vis_encoding: str = eqx.field(static=True)
    vis_mode: str = eqx.field(static=True)
    v2_flag: bool = eqx.field(static=True)
    cp_flag: bool = eqx.field(static=True)
    # Static on purpose: a traced t_ref would be float32, which cannot hold an
    # MJD to better than ~0.004 d, and orbits subtract it in host float64.
    t_ref: float | None = eqx.field(static=True)

    def __init__(
        self, data, target=None, extras=(), bandwidth=False, insname=None
    ):
        """Initialize from an OIFITS file or explicit arrays (see the class)."""
        if not isinstance(data, dict):
            data = read_oifits(
                data,
                target=target,
                insname=insname,
                extras=extras,
                bandwidth=bandwidth,
            )
        elif target is not None or insname is not None:
            raise ValueError("target and insname only apply to OIFITS input.")
        elif bandwidth:
            raise ValueError(
                "bandwidth=True only applies to OIFITS input; give a "
                "'bandwidth' key in the dictionary."
            )
        elif extras:
            raise ValueError(
                "extras only applies to OIFITS input; a dictionary carries "
                "its extra observables as keys."
            )

        if is_mixed_disco_record(data):
            for name, value in mixed_disco_fields(data).items():
                setattr(self, name, value)
            self.dt = self.frame = self.t_ref = None
            self.bandwidth = None
            self.stations = self.gains = self.phase_offsets = None
            self.extras = ()
            return

        u = onp.asarray(data["u"], dtype=float)
        v = onp.asarray(data["v"], dtype=float)
        wavel = onp.atleast_1d(onp.asarray(data["wavel"], dtype=float))
        bandwidth = data.get("bandwidth")
        if bandwidth is not None:
            bandwidth = onp.atleast_1d(onp.asarray(bandwidth, dtype=float))
            _check_bandwidth(bandwidth)
        vis = onp.asarray(data["vis"], dtype=float)
        d_vis = onp.asarray(data["d_vis"], dtype=float)
        phi_unit = data.get("phi_unit", data.get("phase_unit", "rad"))
        # Visibility-only data have no phases: no "phi", or an empty one.
        phi_in, d_phi_in = data.get("phi"), data.get("d_phi")
        phi, d_phi = self._phase_to_radians(
            onp.zeros(0) if phi_in is None else onp.asarray(phi_in, float),
            onp.zeros(0) if d_phi_in is None else onp.asarray(d_phi_in, float),
            phi_unit,
            default_unit="rad",
        )
        phi, d_phi = onp.asarray(phi), onp.asarray(d_phi)
        # (Projected phases may have fewer values than raw errors, so only
        # one of the two being empty is an error.)
        if (phi.size == 0) != (d_phi.size == 0):
            raise ValueError(
                f"phi has {phi.size} values but d_phi has {d_phi.size}: give "
                "both, or neither for visibility-only data."
            )

        indices = [data.get(key) for key in ("i_cps1", "i_cps2", "i_cps3")]
        if any(index is None for index in indices):
            indices = None
        else:
            indices = [onp.asarray(index, dtype=int) for index in indices]

        v2_flag = self._coerce_bool_flag(data.get("v2_flag", True), "v2_flag")
        cp_flag = self._coerce_bool_flag(
            data.get("cp_flag", indices is not None), "cp_flag"
        )
        if cp_flag and indices is None:
            raise ValueError(
                "cp_flag=True needs the closure-phase indices i_cps1, "
                "i_cps2 and i_cps3."
            )
        vis_flag = data.get("vis_flag")
        phi_flag = data.get("phi_flag")
        mjd, frame = data.get("mjd"), data.get("frame")
        stations = data.get("stations")
        if mjd is not None:
            mjd = onp.asarray(mjd, dtype=onp.float64)
        if frame is not None:
            frame = onp.asarray(frame)
        if stations is not None:
            stations = onp.asarray(stations, dtype=int).reshape(-1, 2)
        if vis.ndim == 2:
            # Per-baseline times are repeated over channels, like u and v;
            # per-sample ones (shaped like vis, or flat) are flattened.
            def per_sample(values):
                if values is None or values.size == vis.size:
                    return None if values is None else values.reshape(-1)
                return onp.repeat(values, vis.shape[1])

            mjd, frame = per_sample(mjd), per_sample(frame)
            if stations is not None and len(stations) == vis.shape[0]:
                stations = onp.repeat(stations, vis.shape[1], axis=0)
        if vis.ndim == 2:
            # One sample per (baseline, channel), baseline-major; closure
            # indices (per baseline) map to the samples at the same channel.
            n_baseline, n_wavel = vis.shape
            if u.shape != (n_baseline,) or v.shape != (n_baseline,):
                raise ValueError(
                    f"vis has shape {vis.shape}, so u and v need "
                    f"{n_baseline} entries (one per baseline)."
                )
            if wavel.size != n_wavel:
                raise ValueError(
                    f"vis has {n_wavel} wavelength channels but wavel has "
                    f"{wavel.size} values."
                )
            if indices is not None:
                channels = onp.arange(n_wavel)
                indices = [
                    (index[:, None] * n_wavel + channels[None, :]).reshape(-1)
                    for index in indices
                ]
            u, v = onp.repeat(u, n_wavel), onp.repeat(v, n_wavel)
            wavel = onp.tile(wavel, n_baseline)
            if bandwidth is not None and bandwidth.size > 1:
                bandwidth = onp.tile(bandwidth, vis.shape[0])
            vis, d_vis = vis.reshape(-1), d_vis.reshape(-1)
            phi, d_phi = phi.reshape(-1), d_phi.reshape(-1)
            vis_flag = None if vis_flag is None else onp.ravel(vis_flag)
            phi_flag = None if phi_flag is None else onp.ravel(phi_flag)
        elif wavel.size not in (1, u.size):
            raise ValueError(
                f"wavel has {wavel.size} values for {u.size} samples. For "
                "several wavelength channels give vis with shape "
                "(n_baseline, n_wavel), or give one wavelength per sample."
            )
        if bandwidth is not None and bandwidth.size not in (1, u.size):
            raise ValueError(
                f"bandwidth has {bandwidth.size} values for {u.size} "
                "samples: give one, or one per sample (or per channel "
                "with vis of shape (n_baseline, n_wavel))."
            )

        has_disco_vis = "disco_vis_mat" in data
        has_disco_phi = "disco_phi_mat" in data
        vis_mat_in = data.get("disco_vis_mat", data.get("vis_mat", None))
        phi_mat_in = data.get("disco_phi_mat", data.get("phi_mat", None))
        vis_mat = (
            None if vis_mat_in is None else onp.asarray(vis_mat_in, float)
        )
        phi_mat = (
            None if phi_mat_in is None else onp.asarray(phi_mat_in, float)
        )

        # Drop flagged samples from the observables. Their baselines stay in
        # u and v, because closure phases may still need them.
        vis_index = None
        keep = _good_samples(
            vis, d_vis, vis_flag, u.size, "vis", vis_mat is not None
        )
        if keep is not None:
            if vis_mat is not None:
                raise ValueError(
                    "Flagged visibilities cannot be combined with vis_mat; "
                    "remove the flagged samples and the matching operator "
                    "columns first."
                )
            vis_index = onp.flatnonzero(keep)
            vis, d_vis = vis[keep], d_vis[keep]

        phi_index = None
        all_legs = indices  # before flagging, for the triple amplitudes
        has_extras = any(kind in data for kind in _RECORD_KEYS)
        no_phases = not cp_flag and phi.size == 0 and phi_mat is None
        if no_phases:
            # Visibilities alone: an empty phase block (no phase sample is
            # observed), so every phase term below has length zero.
            phi_index = onp.zeros(0, dtype=int)
        else:
            n_phi = len(indices[0]) if cp_flag else u.size
            keep = _good_samples(
                phi, d_phi, phi_flag, n_phi, "phi", phi_mat is not None
            )
            if cp_flag and phi_mat is None and phi.size == 0:
                keep = onp.zeros(0, bool)  # no triangle read: same fallback
        if not no_phases and keep is not None:
            if phi_mat is not None:
                raise ValueError(
                    "Flagged phases cannot be combined with phi_mat; "
                    "remove the flagged samples and the matching operator "
                    "columns first."
                )
            phi, d_phi = phi[keep], d_phi[keep]
            if cp_flag and phi.size == 0:
                warnings.warn(
                    "Every closure phase is flagged (or not finite, or has no "
                    "positive error): using "
                    "the visibilities alone.",
                    UserWarning,
                    stacklevel=external_stacklevel(),
                )
                cp_flag, indices = False, None
                phi_index = onp.zeros(0, dtype=int)
            elif cp_flag:
                indices = [index[keep] for index in indices]
            else:
                phi_index = onp.flatnonzero(keep)
        if vis.size == 0 and phi.size == 0 and not has_extras:
            raise ValueError(
                "No unflagged data: every visibility and every phase is "
                "flagged (or not finite, or has no positive error), or there are none."
            )

        self.u = np.asarray(u)
        self.v = np.asarray(v)
        self.wavel = np.asarray(wavel)
        self.bandwidth = None if bandwidth is None else np.asarray(bandwidth)
        self.vis = np.asarray(vis)
        self.d_vis = np.asarray(d_vis)
        self.phi = np.asarray(phi)
        self.d_phi = np.asarray(d_phi)
        self.i_cps1, self.i_cps2, self.i_cps3 = (
            (None, None, None)
            if indices is None
            else tuple(np.asarray(index) for index in indices)
        )
        self.v2_flag = v2_flag
        self.cp_flag = cp_flag
        self.vis_mat = None if vis_mat is None else np.asarray(vis_mat)
        self.phi_mat = None if phi_mat is None else np.asarray(phi_mat)
        self.vis_index = None if vis_index is None else np.asarray(vis_index)
        self.phi_index = None if phi_index is None else np.asarray(phi_index)
        # Closure phases of triangles sharing baselines are correlated, and
        # only some of them are independent: whiten them as a group (see
        # _closure). A phase operator applied to them gets their full
        # covariance instead (_transform_observed_channels).
        self._set_times(mjd, frame)
        if stations is not None and len(stations) != onp.size(self.u):
            raise ValueError(
                f"stations has {len(stations)} station pairs for "
                f"{onp.size(self.u)} samples; give one per sample (or per "
                "baseline, for several channels)."
            )
        self.stations = (
            None if stations is None else np.asarray(stations, np.int32)
        )
        closure = self._closure_noise(indices) if cp_flag else None
        self.cp_noise = closure if phi_mat is None else None
        self.gains = self.phase_offsets = None
        self.extras = _build_extras(data, self, all_legs)
        vis_mode_in = data.get(
            "vis_mode", data.get("observable_vis_mode", "auto")
        )
        self.vis_mode = self._resolve_vis_mode(vis_mode_in)
        self.uv_grid = (
            _disco_uv_grid(u, v, wavel)
            if has_disco_vis or has_disco_phi
            else None
        )
        self.vis_encoding = "split"
        self._transform_observed_channels(
            validate_vis_covariance=has_disco_vis,
            validate_phi_covariance=has_disco_phi,
            closure=closure,
        )
        if (
            np.asarray(self.vis).size == 0
            and np.asarray(self.phi).size == 0
            and not self.extras
        ):
            # A projection can drop rows too (zero-variance operator rows).
            raise ValueError(
                "No data left: the operators (vis_mat, phi_mat) project "
                "every observable away."
            )

    def _closure_noise(self, legs, keep=None, **kw):
        """`ClosureNoise` of ``legs``, aliasing reversed legs (``keep``: kept samples)."""
        alias = {}
        if self.stations is not None and self.frame is not None:
            k = slice(None) if keep is None else keep
            wavel = onp.asarray(self.wavel)
            alias = {
                "stations": onp.asarray(self.stations)[k],
                "frame": onp.asarray(self.frame)[k],
                "wavel": wavel if wavel.size == 1 else wavel[k],
            }
        return ClosureNoise.from_indices(*legs, **alias, **kw)

    def _set_times(self, mjd, frame):
        """Store ``mjd`` as ``t_ref`` + ``dt`` and ``frame``, per sample."""
        n = onp.size(self.u)
        for name, values in (("mjd", mjd), ("frame", frame)):
            if values is not None and onp.shape(values) != (n,):
                raise ValueError(
                    f"{name} has shape {onp.shape(values)} but there are "
                    f"{n} samples; give one value per sample (or per "
                    "baseline, for several channels)."
                )
        if frame is None and mjd is not None:
            frame = onp.unique(mjd, return_inverse=True)[1]
        if mjd is None:
            self.t_ref, self.dt = None, None
        else:
            self.t_ref = float(onp.min(mjd))
            self.dt = np.asarray(mjd - self.t_ref)
        # int32 is the same in both x64 modes (see _closure.ClosureNoise).
        self.frame = None if frame is None else np.asarray(frame, np.int32)

    @property
    def mjd(self):
        """Time of each sample (days, float64), or ``None`` if unknown."""
        if self.dt is None:
            return None
        return self.t_ref + onp.asarray(self.dt, dtype=onp.float64)

    def epochs(self, gap_days=0.5):
        """Label each sample with its epoch: a run of frames with no gap.

        Parameters
        ----------
        gap_days : float, optional
            Frames whose mean times are more than this far apart (days)
            are in different epochs; the default separates nights. A frame
            is never split between epochs.

        Returns
        -------
        numpy.ndarray
            Integer epoch of each sample, numbered in time order from 0.
        """
        mjd = self.mjd
        if mjd is None:
            raise ValueError(
                "These data have no times: read them from OIFITS, or give "
                "mjd per sample."
            )
        # Whole frames go into one epoch, at the mean time of their samples.
        frames, frame_of = onp.unique(
            onp.asarray(self.frame), return_inverse=True
        )
        times = onp.bincount(frame_of, weights=mjd) / onp.bincount(frame_of)
        order = onp.argsort(times)
        sorted_epochs = onp.concatenate(
            [[0], onp.cumsum(onp.diff(times[order]) > gap_days)]
        )
        epoch_of_frame = onp.empty(frames.size, dtype=int)
        epoch_of_frame[order] = sorted_epochs
        return epoch_of_frame[frame_of]

    def split_by_epoch(self, gap_days=0.5):
        """One [`OIData`][virgil.oidata.OIData] per epoch, in time order.

        See :meth:`epochs`. Each part keeps its own samples, observables and
        closure phases, so it can be fitted on its own or with a model per
        epoch. Not available for projected (kernel, DISCO) observables, nor
        for data with a gain or closure-offset mode shared between epochs (a
        supplied mode spanning frames): the parts' likelihoods would then not
        add up to the whole.
        """
        labels = self.epochs(gap_days)
        flux_labels = self._flux_epochs(labels)
        for b in self.extras:
            legs = b.gain_legs()
            if len(legs) > 1 and onp.size(b.values):
                l0 = labels[onp.asarray(legs[0])]
                if any(
                    onp.any(labels[onp.asarray(leg)] != l0) for leg in legs[1:]
                ):
                    raise ValueError(
                        "A triple amplitude would be split between parts."
                    )
            if isinstance(b, DifferentialPhase) and onp.size(b.values):
                if b.labels_shared(labels[onp.asarray(b.sample)]):
                    raise ValueError(
                        "A differential-phase mode spans several epochs, so "
                        "the epochs are not independent and their likelihoods "
                        "would not add up; fit the data together, or drop "
                        "that mode first."
                    )
            if isinstance(b, FluxSpectrum) and onp.size(b.values):
                b_labels = (
                    flux_labels[id(b)]
                    if b.sample is None
                    else labels[onp.asarray(b.sample)]
                )
                if b.labels_shared(b_labels):
                    raise ValueError(
                        f"A {b.kind!r} scale group or mode spans several "
                        "epochs, so the epochs are not independent and their "
                        "likelihoods would not add up; fit the data together, "
                        "or drop that mode first."
                    )
        if self.gains is not None:
            gain_labels = labels[_vis_sample_index(self)]
            if self.gains.n_vis != self.vis.size:
                gain_labels = onp.concatenate(
                    [
                        gain_labels,
                        *(
                            labels[onp.asarray(b.gain_legs()[0])]
                            for b in self.extras
                            if b.gain_legs() and onp.size(b.values)
                        ),
                    ]
                )
            if self.gains.labels_shared(gain_labels):
                raise ValueError(
                    "A gain mode spans several epochs, so the epochs are not "
                    "independent and their likelihoods would not add up; "
                    "fit the data together, or drop that mode first."
                )
        if self.phase_offsets is not None:
            phi_labels = labels[onp.asarray(self.i_cps1)]
            if self.phase_offsets.labels_shared(phi_labels):
                raise ValueError(
                    "A closure-phase offset mode spans several epochs, so the "
                    "epochs are not independent and their likelihoods would "
                    "not add up; fit the data together, or drop that mode "
                    "first."
                )
        return [
            self._subset(
                labels == k,
                lambda b: flux_labels[id(b)] == k,  # noqa: B023
            )
            for k in range(labels.max() + 1)
        ]

    def _flux_epochs(self, labels):
        """Epoch of each sample of the OI_FLUX blocks, by nearest frame time."""
        out = {}
        blocks = [
            b
            for b in self.extras
            if isinstance(b, FluxSpectrum) and b.sample is None
        ]
        if not blocks:
            return out
        mjd = self.mjd
        frames, frame_of = onp.unique(
            onp.asarray(self.frame), return_inverse=True
        )
        times = onp.bincount(frame_of, weights=mjd) / onp.bincount(frame_of)
        epoch_of_frame = onp.zeros(frames.size, dtype=int)
        epoch_of_frame[frame_of] = labels
        for b in blocks:
            if b.mjd is None:
                if labels.max() > 0:
                    raise ValueError(
                        "These OI_FLUX data have no times, so they cannot be "
                        "split by epoch."
                    )
                out[id(b)] = onp.zeros(b.wavel.size, dtype=int)
                continue
            nearest = onp.argmin(
                onp.abs(b.mjd[:, None] - times[None, :]), axis=1
            )
            out[id(b)] = epoch_of_frame[nearest]
        return out

    def select(
        self,
        wavel_min=None,
        wavel_max=None,
        *,
        ranges=None,
        exclude=None,
        observables=None,
    ):
        """These data restricted to wavelength windows and observables.

        Parameters
        ----------
        wavel_min, wavel_max : float, optional
            Keep ``wavel_min <= wavel <= wavel_max`` (metres); either may be open.
        ranges : sequence of (lo, hi), optional
            Keep the samples in any of these ranges (metres, inclusive), instead
            of ``wavel_min`` and ``wavel_max``.
        exclude : sequence of (lo, hi), optional
            Then drop the samples in any of these ranges, e.g. a line.
        observables : str or sequence of str, optional
            The observables to keep: ``"vis"``, ``"phi"`` and the kinds of
            ``extras``; all by default. Without the closure phases, differential
            phases keep their closure part (``closure_free=False``).

        Returns
        -------
        OIData
            The samples in range (closure triangles are kept whole). Windows are
            not available for projected (kernel, DISCO) observables; selecting
            ``observables`` alone is.

        Examples
        --------
        ``data.select(2.05e-6, 2.16e-6)`` keeps a continuum window;
        ``data.select(exclude=[(2.162e-6, 2.170e-6)])`` drops a line.
        """
        if ranges is not None and (
            wavel_min is not None or wavel_max is not None
        ):
            raise ValueError(
                "Give ranges, or wavel_min and wavel_max, not both."
            )
        windowless = (
            ranges is None
            and wavel_min is None
            and wavel_max is None
            and not exclude
        )
        if ranges is None:
            lo = -onp.inf if wavel_min is None else float(wavel_min)
            hi = onp.inf if wavel_max is None else float(wavel_max)
            ranges = [(lo, hi)]
        ranges = _ranges(ranges)
        exclude = _ranges(exclude) or ()

        def inside(wavel):
            keep = in_ranges(wavel, ranges)
            if exclude:
                keep &= ~in_ranges(wavel, exclude)
            return keep

        data = self
        if observables is not None:
            data = data._keep_observables(observables)
            if windowless:  # nothing to split: projected data pass through
                if data.n_independent == 0:
                    raise ValueError("No observables are left.")
                return data
        wavel = onp.broadcast_to(onp.asarray(data.wavel), onp.shape(data.u))
        keep = inside(wavel)
        if not keep.any():
            outside = f", outside {list(exclude)}," if exclude else ""
            raise ValueError(
                f"No samples in {list(ranges)}{outside} "
                f"while the data span {wavel.min():.4g} to "
                f"{wavel.max():.4g} m."
            )
        out = data._subset(keep, lambda block: inside(block.wavel))
        if out.n_independent == 0:
            raise ValueError("No observables are left in these windows.")
        return out

    def _keep_observables(self, observables):
        """These data with only the observables named (see ``select``)."""
        if isinstance(observables, str):
            observables = (observables,)
        names = set(observables)
        known = ("vis", "phi", *KINDS)
        if not names or names - set(known):
            raise ValueError(
                f"observables must name some of {list(known)}; got "
                f"{sorted(names)}."
            )
        out = self
        empty = np.zeros(0, dtype=int)
        gains = out._subset_gains(
            onp.full(out.vis.size, "vis" in names, dtype=bool),
            lambda b: onp.full(b.values.size, b.kind in names, dtype=bool),
        )
        if "vis" not in names:
            out = eqx.tree_at(
                lambda d: (d.vis, d.d_vis, d.vis_index, d.vis_mat, d.gains),
                out,
                (out.vis[:0], out.d_vis[:0], empty, None, gains),
                is_leaf=lambda x: x is None,
            )
        elif gains is not out.gains:
            out = eqx.tree_at(
                lambda d: d.gains, out, gains, is_leaf=lambda x: x is None
            )
        dropped_phases = (
            "phi" not in names and "bispectrum" not in names and out.has_phases
        )
        if "phi" not in names:
            out = eqx.tree_at(
                lambda d: (
                    d.phi,
                    d.d_phi,
                    d.i_cps1,
                    d.i_cps2,
                    d.i_cps3,
                    d.phi_index,
                    d.cp_noise,
                    d.phase_offsets,
                    d.phi_mat,
                ),
                out,
                (
                    out.phi[:0],
                    out.d_phi[:0],
                    None,
                    None,
                    None,
                    empty,
                    None,
                    None,
                    None,
                ),
                is_leaf=lambda x: x is None,
            )
            # A static field: tree_at made a fresh copy, so set it there.
            object.__setattr__(out, "cp_flag", False)
        extras = []
        for block in out.extras:
            if block.kind not in names:
                continue
            if (
                dropped_phases
                and isinstance(block, DifferentialPhase)
                and block.closure_free
            ):
                block = block.rebuild(closure_free=False)
            extras.append(block)
        out = eqx.tree_at(lambda d: d.extras, out, tuple(extras))
        if (
            out.gains is not None
            and "_flux" in out.gains.groups
            and "corrflux" not in names
        ):
            out = eqx.tree_at(
                lambda d: d.gains,
                out,
                out.gains.with_corrflux(out),
                is_leaf=lambda x: x is None,
            )
        return out

    def _subset_gains(self, kept_vis, extra_keep):
        """Subset ``self.gains`` across ``vis`` and amplitude ``extras``."""
        if self.gains is None:
            return None
        kept = kept_vis
        if self.gains.n_vis != self.vis.size:
            kept = onp.concatenate(
                [
                    kept_vis,
                    *(
                        extra_keep(b)
                        for b in self.extras
                        if b.gain_legs() and onp.size(b.values)
                    ),
                ]
            )
        if not kept.any():
            return None
        return self.gains if kept.all() else self.gains.subset(kept)

    def _subset(self, keep, flux_keep=None):
        """These data restricted to the samples where ``keep`` is True.

        ``flux_keep(block)`` selects the samples of an OI_FLUX block.
        """
        if (
            self.vis_encoding != "split"
            or self.vis_mat is not None
            or self.phi_mat is not None
            or self.uv_grid is not None
        ):
            raise ValueError(
                "Only unprojected data can be split: projected (kernel, "
                "DISCO) observables mix samples."
            )
        keep = onp.asarray(keep, dtype=bool)
        new_index = onp.cumsum(keep) - 1  # old sample -> new sample

        def observed(index):
            """Rows of the observables to keep, and their new sample index."""
            if index is None:
                return onp.flatnonzero(keep), None
            index = onp.asarray(index)
            rows = onp.flatnonzero(keep[index])
            return rows, np.asarray(new_index[index[rows]])

        vis_rows, vis_index = observed(self.vis_index)
        phase_offsets = None
        if self.cp_flag:
            legs = [
                onp.asarray(i) for i in (self.i_cps1, self.i_cps2, self.i_cps3)
            ]
            if onp.any(keep[legs[0]] != keep[legs[1]]) or onp.any(
                keep[legs[0]] != keep[legs[2]]
            ):
                raise ValueError(
                    "A closure phase would be split between parts."
                )
            phi_rows = onp.flatnonzero(keep[legs[0]])
            if phi_rows.size:
                legs = [new_index[leg[phi_rows]] for leg in legs]
                closure = self._closure_noise(
                    legs, keep, force=self.phase_offsets is not None
                )
                if self.phase_offsets is not None:
                    kept_phi = onp.zeros(self.phi.size, bool)
                    kept_phi[phi_rows] = True
                    phase_offsets = self.phase_offsets.subset(
                        kept_phi, closure
                    )
                legs = [np.asarray(leg) for leg in legs]
            else:
                legs, closure = [None] * 3, None
            phi_index = None
        else:
            phi_rows, phi_index = observed(self.phi_index)
            legs, closure = [None] * 3, None
        wavel = self.wavel if self.wavel.size == 1 else self.wavel[keep]
        bandwidth = (
            self.bandwidth[keep]
            if self.bandwidth is not None and self.bandwidth.size > 1
            else self.bandwidth
        )
        times = [
            None if x is None else x[keep]
            for x in (self.dt, self.frame, self.stations)
        ]
        extras = []
        for block in self.extras:
            own = None
            if isinstance(block, FluxSpectrum) and block.sample is None:
                if flux_keep is None:
                    raise ValueError("OI_FLUX data cannot be split this way.")
                own = onp.asarray(flux_keep(block), dtype=bool)
            part = block.subset(keep, new_index, own)
            if isinstance(part, TripleAmplitude):
                part = part.with_noise(
                    lambda legs, **kw: self._closure_noise(legs, keep, **kw)
                )
            extras.append(part)
        kept_vis = onp.zeros(self.vis.size, bool)
        kept_vis[vis_rows] = True
        gains = self._subset_gains(kept_vis, lambda b: keep[b.gain_legs()[0]])
        updates = {
            **dict(
                zip(
                    ("i_cps1", "i_cps2", "i_cps3", "dt", "frame", "stations"),
                    (*legs, *times),
                )
            ),
            "u": self.u[keep],
            "v": self.v[keep],
            "wavel": wavel,
            "bandwidth": bandwidth,
            "vis": self.vis[vis_rows],
            "d_vis": self.d_vis[vis_rows],
            "phi": self.phi[phi_rows],
            "d_phi": self.d_phi[phi_rows],
            "vis_index": vis_index,
            "phi_index": phi_index,
            "cp_noise": closure,
            "gains": gains,
            "phase_offsets": phase_offsets,
            "extras": tuple(extras),
        }
        out = eqx.tree_at(
            lambda d: tuple(getattr(d, k) for k in updates),
            self,
            tuple(updates.values()),
            is_leaf=lambda x: x is None,
        )
        if self.cp_flag and not phi_rows.size:
            object.__setattr__(out, "cp_flag", False)
        if out.gains is not None and any(
            b.kind == "corrflux" for b in self.extras
        ):
            out = eqx.tree_at(
                lambda d: d.gains,
                out,
                out.gains.with_corrflux(out),
                is_leaf=lambda x: x is None,
            )
        return out

    def _resolve_vis_mode(self, vis_mode):
        """Resolve the visibility channel convention used before linear projection."""
        mode = str(vis_mode).strip().lower()
        if mode == "auto":
            return "v2" if self.v2_flag else "amp"
        valid = {"v2", "amp", "logamp"}
        if mode not in valid:
            raise ValueError(
                f"Unsupported vis_mode '{vis_mode}'. Expected one of {sorted(valid)} or 'auto'."
            )
        return mode

    @staticmethod
    def _coerce_bool_flag(value, name):
        if isinstance(value, str):
            text = value.strip().lower()
            if text in {"true", "t", "1", "yes", "y", "on"}:
                return True
            if text in {"false", "f", "0", "no", "n", "off"}:
                return False
            raise ValueError(
                f"Unsupported {name!r} value {value!r}; expected a boolean."
            )
        return bool(value)

    @classmethod
    def _phase_to_radians(cls, phi, d_phi, unit, default_unit):
        """Convert phase observables and uncertainties to radians."""
        scale = _phase_unit_scale(unit, default_unit, "phi_unit")
        return np.asarray(phi, dtype=float) * scale, np.asarray(
            d_phi, dtype=float
        ) * np.abs(scale)

    @staticmethod
    def _validate_operator_shape(operator, input_size, label):
        """Check an operator has shape ``(n_out, input_size)``."""
        if operator is None:
            return
        if operator.ndim != 2:
            raise ValueError(
                f"{label} must be a 2D matrix; got shape {operator.shape}."
            )
        if operator.shape[1] != input_size:
            hint = (
                " It looks transposed; pass its transpose."
                if operator.shape[0] == input_size
                else ""
            )
            raise ValueError(
                f"{label} has shape {operator.shape}, but operators must have "
                f"shape (n_out, n_in) with n_in = {input_size} samples.{hint}"
            )

    @staticmethod
    def _apply_linear_operator(values, operator):
        """Apply an ``(n_out, n_in)`` operator to a length-``n_in`` vector."""
        if operator is None:
            return values
        return np.matmul(
            operator,
            np.asarray(values, dtype=float).reshape(-1),
            precision=jax.lax.Precision.HIGHEST,
        )

    @classmethod
    def _diagonalized(cls, operator, channel_sigma, correlation=None):
        """The operator rotated to independent outputs, and their errors.

        Outputs have covariance A D^½ R D^½ Aᵀ (D = ``channel_sigma``², R =
        ``correlation``); a non-diagonal one is rotated onto its eigenvectors.
        """
        # Projected outputs are not wrapped, so projecting closure phases is
        # not invariant to a 2π shift of one input: prefer unprojected ones.
        # Rotating, not keeping the diagonal, because the diagonal would count
        # shared information more than once.
        # Built on the host in float64: this runs once at construction and is
        # never traced, and the rank cut below (1e-10 of the largest
        # eigenvalue) is under float32 eps, so a float32 ``eigh`` would keep
        # the numerically zero directions of a rank-deficient operator.
        operator = onp.asarray(operator, dtype=onp.float64)
        sigma = onp.asarray(channel_sigma, dtype=onp.float64).reshape(-1)
        if correlation is not None:
            correlation = onp.asarray(correlation, dtype=onp.float64)

        def projected_covariance(sigma):
            weighted = operator * sigma[None, :]
            if correlation is None:
                return weighted @ weighted.T
            return weighted @ correlation @ weighted.T

        def as_output(matrix, errors):
            # Back to the default dtype (float32 unless x64 is enabled).
            return np.asarray(matrix, dtype=float), np.asarray(
                errors, dtype=float
            )

        covariance = projected_covariance(sigma)
        diagonal = onp.diag(covariance)
        # A tolerance relative to the covariance's own scale, so that
        # rescaling an operator or its errors cannot bypass this check.
        scale = float(onp.max(onp.abs(diagonal)))
        off = covariance - onp.diag(diagonal)
        if scale == 0.0 or float(onp.max(onp.abs(off))) <= 1e-7 * scale:
            # Already independent; drop outputs with no variance (e.g. a
            # closure relation of correlated closure phases), which carry
            # no measurement and would divide 0 by 0.
            keep = diagonal > 1e-10 * scale
            # A non-zero row with no variance has a zero projected error
            # (zero input errors); a zero row projects everything away.
            used = onp.any(operator != 0.0, axis=1)
            if correlation is None and bool(onp.any(used & ~keep)):
                raise ValueError(_ZERO_PROJECTED_ERROR)
            return as_output(operator[keep], onp.sqrt(diagonal[keep]))
        variance, vectors = onp.linalg.eigh(covariance)
        keep = variance > 1e-10 * float(onp.max(variance))
        zero = sigma == 0.0
        if onp.any(zero) and onp.any(operator[:, zero] != 0.0):
            # A zero error on an input the operator uses must not make a
            # direction vanish unseen: with a positive placeholder for it,
            # the same covariance keeps more directions if it did. (Rank
            # lost to the correlation itself is lost in both.)
            placeholder = projected_covariance(
                onp.where(zero, onp.max(sigma), sigma)
            )
            expected = onp.linalg.eigvalsh(placeholder)
            if onp.sum(keep) < onp.sum(expected > 1e-10 * onp.max(expected)):
                raise ValueError(_ZERO_PROJECTED_ERROR)
        return as_output(
            vectors[:, keep].T @ operator, onp.sqrt(variance[keep])
        )

    @classmethod
    def _validate_diagonal_covariance(cls, channel_sigma, operator, label):
        """Assert that an explicitly labelled DISCO operator whitens covariance."""
        if operator is None:
            return
        sigma = np.asarray(channel_sigma, dtype=float).reshape(-1)
        weighted = operator * sigma[None, :]
        covariance = weighted @ weighted.T
        diagonal = np.diag(np.diag(covariance))
        scale = float(np.max(np.abs(np.diag(covariance))))
        atol = max(1e-12, 1e-7 * scale)
        if not bool(np.allclose(covariance, diagonal, rtol=1e-5, atol=atol)):
            raise ValueError(
                f"{label} does not produce diagonal propagated covariance. "
                "DISCO observables must be statistically independent."
            )

    def _visibility_channel_from_model(self, cvis):
        """Convert complex visibilities to the configured scalar visibility channel."""
        amp = np.abs(cvis)
        if self.vis_mode == "v2":
            return amp**2
        if self.vis_mode == "logamp":
            return np.log(np.maximum(amp, 1e-30))
        return amp

    def _visibility_channel_from_data(self, vis, d_vis):
        """Convert stored visibility observables to the scalar channel ``vis_mode``.

        Values are transformed as they are, never floored. Samples where the
        transform is undefined (V² or |V| ≤ 0 for ``logamp``, V² ≤ 0 for
        ``amp`` from V²) were already flagged on construction.
        """
        vis = np.asarray(vis, dtype=float)
        if self.vis_mode == "logamp":
            if self.v2_flag:
                return 0.5 * np.log(vis)
            return np.log(vis)
        if self.vis_mode == "amp" and self.v2_flag:
            return np.sqrt(vis)
        if self.vis_mode == "v2" and (not self.v2_flag):
            return vis**2
        return vis

    def _visibility_uncertainty_channel(self, vis, d_vis):
        """Propagate visibility errors to first order into the channel ``vis_mode``.

        σ_f = |f'(x)| σ_x on the data as given, with no floor: log|V| from V²
        gives σ/(2V²); log|V| from |V| gives σ/|V|; |V| from V² gives
        σ/(2|V|). These diverge as the datum goes to zero and are poor once σ
        ≳ the datum (the transformed noise is then far from Gaussian); such
        points are flagged out where undefined and counted otherwise. V² from
        a Gaussian |V| is the exact standard deviation σ·√(4V² + 2σ²)
        (Var a² = 4μ²σ² + 2σ⁴); it tends to first-order 2|V|σ for |V| ≫ σ,
        and stays finite at |V| = 0, so first-order weights ∝ 1/V² are
        avoided.
        """
        vis = np.asarray(vis, dtype=float)
        d_vis = np.asarray(d_vis, dtype=float)
        if self.vis_mode == "logamp":
            if self.v2_flag:
                return 0.5 * d_vis / vis
            return d_vis / np.abs(vis)
        if self.vis_mode == "amp" and self.v2_flag:
            return 0.5 * d_vis / np.sqrt(vis)
        if self.vis_mode == "v2" and (not self.v2_flag):
            return d_vis * np.sqrt(4.0 * vis**2 + 2.0 * d_vis**2)
        return d_vis

    def _transform_observed_channels(
        self,
        validate_vis_covariance=False,
        validate_phi_covariance=False,
        closure=None,
    ):
        """Convert observed channels to ``vis_mode`` and apply operators.

        Data already in the projected basis (their size differs from the
        number of observed samples) are left unchanged.
        """
        n_vis = self._n_vis_samples()
        n_phi = self._n_phi_samples()
        self._validate_operator_shape(self.vis_mat, n_vis, "vis_mat")
        self._validate_operator_shape(self.phi_mat, n_phi, "phi_mat")

        mode, v2 = self.vis_mode, self.v2_flag
        cut = mode == "logamp" or (mode == "amp" and v2)
        if np.asarray(self.vis).size == n_vis and (
            cut or (mode == "v2" and not v2)
        ):
            # logamp takes log|V| and amp from V² takes sqrt(V²); both are
            # undefined for V² (or |V|) <= 0, which noisy data reach
            # legitimately. Flag those samples out (one counted warning)
            # rather than flooring them: a floor replaces a measured value
            # with an invented one and biases the fit. Valid samples with the
            # datum below σ are kept at their own value, but the propagated
            # error is poor there (the transformed noise is far from
            # Gaussian), so they are counted in a second warning, also for
            # v2 from |V|. Flagged and invalid samples are already gone.
            vis, err = onp.asarray(self.vis), onp.asarray(self.d_vis)
            undefined = (vis <= 0) if cut else onp.zeros(vis.shape, bool)
            weak = ~undefined & (onp.abs(vis) < err)
            what = "V²" if v2 else "|V|"
            if undefined.any() and self.vis_mat is not None:
                raise ValueError(
                    f"{undefined.sum()} of {vis.size} visibilities have "
                    f"{what} <= 0, where vis_mode={mode!r} is undefined, and "
                    "data with an operator (vis_mat) cannot be flagged per "
                    "sample: drop those samples and the matching operator "
                    "columns, or use vis_mode='v2'."
                )
            if undefined.any():
                warnings.warn(
                    f"{undefined.sum()} of {vis.size} points with {what} <= "
                    f"0 are excluded from {mode} because the channel is "
                    "undefined there (not floored).",
                    UserWarning,
                    stacklevel=external_stacklevel(),
                )
            if weak.any():
                warnings.warn(
                    f"{weak.sum()} of {vis.size} points have {what} < σ: "
                    f"kept at their own value in {mode}, but the error "
                    "propagation is poor there (the transformed noise is far "
                    "from Gaussian).",
                    UserWarning,
                    stacklevel=external_stacklevel(),
                )
            if undefined.any():
                kept = ~undefined
                rows = (
                    onp.arange(vis.size)
                    if self.vis_index is None
                    else onp.asarray(self.vis_index)
                )
                self.vis_index = np.asarray(rows[kept])
                self.vis, self.d_vis = (
                    np.asarray(vis[kept]),
                    np.asarray(err[kept]),
                )
                n_vis = self._n_vis_samples()

        if np.asarray(self.vis).size == n_vis:
            vis_channel = self._visibility_channel_from_data(
                self.vis, self.d_vis
            )
            vis_sigma = self._visibility_uncertainty_channel(
                self.vis, self.d_vis
            )
            if self.vis_mat is None:
                self.vis, self.d_vis = vis_channel, vis_sigma
            else:
                if validate_vis_covariance:
                    self._validate_diagonal_covariance(
                        vis_sigma, self.vis_mat, "disco_vis_mat"
                    )
                self.vis_mat, self.d_vis = self._diagonalized(
                    self.vis_mat, vis_sigma
                )
                self.vis = self._apply_linear_operator(
                    vis_channel, self.vis_mat
                )

        if self.phi_mat is not None and np.asarray(self.phi).size == n_phi:
            phi_sigma = np.asarray(self.d_phi, dtype=float)
            if validate_phi_covariance:
                self._validate_diagonal_covariance(
                    phi_sigma, self.phi_mat, "disco_phi_mat"
                )
            correlation = (
                None if closure is None else closure.correlation(n_phi)
            )
            self.phi_mat, self.d_phi = self._diagonalized(
                self.phi_mat, phi_sigma, correlation
            )
            self.phi = self._apply_linear_operator(self.phi, self.phi_mat)

    def _n_vis_samples(self):
        """Number of visibility samples before any projection."""
        if self.vis_index is not None:
            return int(np.asarray(self.vis_index).size)
        return int(np.asarray(self.u).size)

    def _n_phi_samples(self):
        """Number of phase samples (or closure phases) before projection."""
        if self.cp_flag:
            return len(self.i_cps1)
        if self.phi_index is not None:
            return int(np.asarray(self.phi_index).size)
        return int(np.asarray(self.u).size)

    @property
    def unflagged(self):
        """Which samples an observable uses, as a boolean array shaped like ``u``.

        Flagged samples (and those not finite or without a positive error) keep
        their ``u``, ``v`` and ``wavel`` but no observable uses them; the image
        resolution and field come from the unflagged samples only. Projected data
        (kernel, DISCO) cannot be flagged per sample, so all their samples count.
        """
        n = int(onp.size(self.u))
        if (
            self.vis_encoding != "split"
            or self.vis_mat is not None
            or self.phi_mat is not None
            or self.uv_grid is not None
        ):
            return onp.ones(n, dtype=bool)
        used = onp.zeros(n, dtype=bool)
        if onp.size(self.vis) > 0:
            if self.vis_index is None:
                used[:] = True
            else:
                used[onp.asarray(self.vis_index)] = True
        if self.cp_flag:
            for leg in (self.i_cps1, self.i_cps2, self.i_cps3):
                used[onp.asarray(leg)] = True
        elif onp.size(self.phi) > 0:
            if self.phi_index is None:
                used[:] = True
            else:
                used[onp.asarray(self.phi_index)] = True
        for block in self.extras:
            if isinstance(block, (TripleAmplitude, BispectrumBlock)):
                for leg in (block.i1, block.i2, block.i3):
                    used[onp.asarray(leg)] = True
            elif block.sample is not None:
                used[onp.asarray(block.sample)] = True
        return used if used.any() else onp.ones(n, dtype=bool)

    @property
    def has_phases(self):
        """Whether the data hold any phase observables. Visibility-only
        data (e.g. V² without closure phases) have an empty phase block."""
        if any(isinstance(b, BispectrumBlock) for b in self.extras):
            return True
        if self.vis_encoding != "split":
            return True
        return self._n_phi_samples() > 0

    @property
    def n_independent(self):
        """Number of independent observables, for degrees of freedom.

        Equal to the size of :meth:`flatten_data`, except where triangles
        share baselines and only the independent combinations count: closure
        phases from four or more telescopes (three of four), triple amplitudes
        from six or more. The residual vector of
        [`whitened_residuals`][virgil.likelihood.whitened_residuals] is
        longer for such data; see :attr:`n_residuals`.
        """
        return sum(block.n_independent for block in layout(self))

    @property
    def n_residuals(self):
        """Length of [`whitened_residuals`][virgil.likelihood.whitened_residuals].

        Equal to ``n_independent`` (correlated triple amplitudes included),
        except for correlated closure phases (four or more telescopes), which add one periodic penalty residual
        per closure phase that keeps the likelihood continuous where a
        residual crosses ±π. Use ``n_independent`` for degrees of freedom.
        """
        return sum(
            b.n_independent + (b.penalty[1] - b.penalty[0] if b.penalty else 0)
            for b in layout(self)
        )

    def noise_groups(self, by="kind"):
        """The noise groups of the data rows (the white residual, without the
        periodic penalty rows): one group (``by=None``) or one per observable
        kind (``"vis"``, ``"phi"`` and the kinds of ``extras``).

        !!! warning "Provisional"
            May change in any 0.4.x release without a deprecation cycle.

        Parameters
        ----------
        by : None or "kind"
            One group, or a group per observable kind.

        Returns
        -------
        NoiseGroups
            Labels, row indices and numbers of independent data.

        Raises
        ------
        RuntimeError
            If the groups do not partition the ``n_independent`` data rows.
        ValueError
            For any other ``by``.
        """
        if by not in (None, "kind"):
            raise ValueError(f"Group by None or 'kind', not {by!r}.")
        rows, count = rows_by_kind([self], "white")
        if by is None:
            n = self.n_independent
            rows = {"all": onp.arange(n)} if n else {}
            count = dict.fromkeys(rows, n)
        return NoiseGroups(
            tuple(rows), tuple(rows.values()), tuple(count[k] for k in rows)
        ).check()

    def flatten_data(self):
        """
        Return the data vector and its uncertainties.

        Returns
        -------
        tuple[array-like, array-like]
            The visibility observables followed by the phases (radians),
            in the order of
            [`model`][virgil.oidata.OIData.model], and matching one-sigma uncertainties.
        """
        if self.vis_encoding == "mixed_log_complex":
            return self.vis, self.d_vis
        return (
            np.concatenate(
                [self.vis, self.phi] + [b.data() for b in self.extras]
            ),
            np.concatenate(
                [self.d_vis, self.d_phi]
                + [b.data_errors() for b in self.extras]
            ),
        )

    @property
    def has_model_covariance(self):
        """Whether the likelihood's covariance depends on the model: with
        gains, or with marginalized flux scales (``extras``). Least squares
        then does not give the likelihood, so ``fit`` uses L-BFGS."""
        return self._has_gain_modes or any(
            b.model_dependent_covariance for b in self.extras
        )

    @property
    def _has_gain_modes(self):
        """Whether calibration gains act on these data (an epoch split off
        may keep the declared gain terms but no mode)."""
        return self.gains is not None and getattr(
            self.gains, "has_modes", True
        )

    @property
    def _phases_wrap(self):
        """Whether the phase block is raw angles that wrap at ±π."""
        return self.vis_encoding == "split" and self.phi_mat is None

    def residuals(self, prediction, reference=None):
        """Return ``prediction - reference`` with phase residuals wrapped.

        Parameters
        ----------
        prediction : array-like
            Model vector, e.g. from [`model`][virgil.oidata.OIData.model].
        reference : array-like, optional
            Vector to compare against; by default the data
            (the first vector of :meth:`flatten_data`).

        Returns
        -------
        array-like
            Residual vector. Unprojected phase residuals are wrapped into
            ``[-π, π)``, so that a closure phase of ``π - ε`` against a model
            of ``-π + ε`` counts as a small residual rather than ``2π``.

        Notes
        -----
        This is for display. Likelihoods and fits use
        [`whitened_residuals`][virgil.likelihood.whitened_residuals],
        which is smooth where phases wrap.
        """
        if reference is None:
            reference = self.flatten_data()[0]
        resid = np.asarray(prediction) - np.asarray(reference)
        if not self._phases_wrap:
            return resid
        n_vis = np.asarray(self.vis).size
        n_phase = n_vis + np.asarray(self.phi).size
        phase = wrap_phase(resid[n_vis:n_phase])
        return np.concatenate([resid[:n_vis], phase, resid[n_phase:]])

    def standardize_model(self, cvis):
        """Map model complex visibilities (one per sample) to the data vector.

        The result lines up with the first vector of :meth:`flatten_data`.
        """
        if self.vis_encoding == "mixed_log_complex":
            if self.vis_mat is None or self.phi_mat is None:
                raise ValueError(
                    "Mixed log-complex observables require model operators."
                )
            log_cvis = np.log(cvis)
            highest = jax.lax.Precision.HIGHEST
            return np.matmul(
                self.vis_mat, log_cvis.real, precision=highest
            ) + np.matmul(self.phi_mat, log_cvis.imag, precision=highest)
        return np.concatenate([self.to_vis(cvis), self.to_phases(cvis)])

    def to_vis(self, cvis):
        """
        Convert model complex visibilities to the visibility observables.

        The channel follows ``vis_mode`` (V², amplitude or log-amplitude);
        flagged samples are dropped, and ``vis_mat`` is applied if set.
        """
        vis = self._visibility_channel_from_model(cvis)
        if self.vis_index is not None:
            vis = vis[self.vis_index]
        return self._apply_linear_operator(vis, self.vis_mat)

    def to_phases(self, cvis):
        """
        Convert complex visibilities to closure or absolute phases in radians.
        """
        if self.cp_flag:
            phases = closure_phases(
                cvis, self.i_cps1, self.i_cps2, self.i_cps3
            )
        else:
            phases = np.angle(cvis)
            if self.phi_index is not None:
                phases = phases[self.phi_index]
        return self._apply_linear_operator(phases, self.phi_mat)

    def model(self, model):
        """
        Compute the model visibilities and phases for the given model object.

        A model that changes with time (see
        [`SourceModel.at`][virgil.models.SourceModel.at]) is evaluated at
        each sample's own time, which the data must have (``mjd``), with the
        direct Fourier transform: a ``uv_grid`` (AMIGO DISCO data, which
        carry no times) is not used for it.
        """
        cvis = self._cvis(model)
        prediction = self.standardize_model(cvis)
        if not self.extras:
            return prediction
        return np.concatenate(
            [prediction] + [b.predict(model, cvis) for b in self.extras]
        )

    def _cvis(self, model):
        """The model's complex visibility at every sample."""
        if getattr(model, "time_dependent", False):
            return self._cvis_in_time(model)
        if self.bandwidth is not None:
            return smeared_model(
                model, self.u, self.v, self.wavel, self.bandwidth
            )
        if self.uv_grid is None:
            return model.model(self.u, self.v, self.wavel)
        return model.model_on_grid(self.u, self.v, self.wavel, self.uv_grid)

    def _cvis_in_time(self, model):
        """Complex visibilities with every sample at its own time."""
        if self.dt is None:
            raise ValueError(
                "The model changes with time but these data have no times: "
                "read them from OIFITS, or give mjd per sample."
            )
        wavel = np.broadcast_to(self.wavel, np.shape(self.u))
        bandwidth = self.bandwidth
        if bandwidth is not None:
            bandwidth = np.broadcast_to(bandwidth, np.shape(self.u))
        if getattr(model, "broadcast_in_time", False):
            # One time per sample: the snapshot's positions are arrays and
            # the Fourier transform broadcasts, with no loop and no vmap.
            scene = model.at(self.dt, self.t_ref)
            if bandwidth is None:
                return scene.model(self.u, self.v, wavel)
            return smeared_model(scene, self.u, self.v, wavel, bandwidth)

        def one(dt, u, v, w, b):
            scene = model.at(dt, self.t_ref)
            if bandwidth is None:
                return scene.model(u[None], v[None], w[None])[0]
            return smeared_model(scene, u[None], v[None], w[None], b[None])[0]

        # A compiled loop over samples, not vmap: with JAX 0.11, vmapping
        # components whose angles vary per sample (an Attached disc's bound
        # inclination or position angle) and differentiating made JAX run
        # executables with the wrong batch size (RuntimeProgramInputMismatch,
        # or "Expected cotangent type" in fit). Only such models need it.
        bw = np.zeros_like(wavel) if bandwidth is None else bandwidth
        return jax.lax.map(
            lambda x: one(*x), (self.dt, self.u, self.v, wavel, bw)
        )

    def with_error_scale(self, factor):
        """A copy of the data with its uncertainties multiplied by ``factor``.

        Parameters
        ----------
        factor : float or dict
            Positive scale for every uncertainty, or a dictionary of positive
            scales by kind of observable (``"vis"``, ``"phi"`` and the kinds in
            ``observables.KINDS``, as returned by
            [`error_scale`][virgil.imaging.error_scale] with
            ``by_observable=True``). Kinds missing from the dictionary, or absent
            from the data, are left unchanged.

        Raises
        ------
        ValueError
            For a factor that is not finite and positive, or a dictionary key that
            is not a kind of observable.

        Examples
        --------
        >>> data = OIData({"u": [1.0, 2.0], "v": [0.0, 1.0], "wavel": 1e-6,
        ...                "vis": [0.9, 0.5], "d_vis": [0.01, 0.02]})
        >>> [round(float(e), 3) for e in data.with_error_scale(3.0).d_vis]
        [0.03, 0.06]
        """
        if isinstance(factor, dict):
            unknown = sorted(set(factor) - {"vis", "phi", *KINDS})
            if unknown:
                raise ValueError(
                    f"Unknown observables {unknown}; use 'vis', 'phi' or "
                    f"one of {list(KINDS)}."
                )
            factors = {k: _positive_factor(v) for k, v in factor.items()}
        else:
            factor = _positive_factor(factor)
            factors = dict.fromkeys(
                ["vis", "phi", *(b.kind for b in self.extras)], factor
            )
        out = eqx.tree_at(
            lambda d: (d.d_vis, d.d_phi),
            self,
            (
                self.d_vis * factors.get("vis", 1.0),
                self.d_phi * factors.get("phi", 1.0),
            ),
        )
        extras = tuple(
            b.with_errors(b.errors * factors[b.kind])
            if b.kind in factors
            else b
            for b in self.extras
        )
        return eqx.tree_at(lambda d: d.extras, out, extras)

    def with_error_floor(self, absolute=None, relative=None):
        """A copy of the data with a minimum uncertainty per observable.

        Each uncertainty becomes ``max(σ, absolute, relative × |data|)``. This is a
        fixed change to the data; the fitted counterpart is the ``noise=`` terms
        (see [`inflated_errors`][virgil.likelihood.inflated_errors]).

        Parameters
        ----------
        absolute, relative : dict, optional
            Floors per observable: ``"vis"``, ``"phi"`` (radians) and the kinds of
            ``extras``. Relative floors are not defined for phases.

        Returns
        -------
        OIData

        Notes
        -----
        Closure phases from four or more telescopes are floored before they are
        whitened; the periodic penalty rows keep their effective error 1/√(2π).

        Examples
        --------
        >>> data = OIData({"u": [1.0, 2.0], "v": [0.0, 1.0], "wavel": 1e-6,
        ...                "vis": [0.9, 0.5], "d_vis": [0.001, 0.02]})
        >>> floored = data.with_error_floor(relative={"vis": 0.01})
        >>> [round(float(e), 4) for e in floored.d_vis]
        [0.009, 0.02]
        """
        absolute = dict(absolute or {})
        relative = dict(relative or {})
        names = {"vis", "phi"} | {b.kind for b in self.extras}
        unknown = sorted((set(absolute) | set(relative)) - names)
        if unknown:
            raise ValueError(
                f"No observables {unknown} in these data; they have "
                f"{sorted(names)}."
            )
        phases = {"phi", "visphi", "bispectrum"} & set(relative)
        if phases:
            raise ValueError(
                f"Relative floors are not defined for phases {sorted(phases)}."
            )
        if "bispectrum" in absolute:
            raise ValueError(
                "Error floors are not defined for bispectrum data; scale its "
                "errors with with_error_scale."
            )
        if self.vis_mat is not None and {"vis"} & (
            set(absolute) | set(relative)
        ):
            raise ValueError(
                "Floors apply to observed visibilities, not to projected "
                "(vis_mat) ones."
            )
        if self.phi_mat is not None and "phi" in absolute:
            raise ValueError(
                "Floors apply to observed phases, not to projected "
                "(phi_mat) ones."
            )

        def floor(name, sigma, values):
            return inflate_errors(
                sigma,
                values,
                absolute=absolute.get(name),
                relative=relative.get(name),
                combine="max",
            )

        out = eqx.tree_at(
            lambda d: (d.d_vis, d.d_phi),
            self,
            (
                floor("vis", self.d_vis, self.vis),
                floor("phi", self.d_phi, None),
            ),
        )
        extras = tuple(
            b.with_errors(floor(b.kind, b.errors, b.values))
            for b in self.extras
        )
        return eqx.tree_at(lambda d: d.extras, out, extras)

    def _replace_extra(self, kinds, change):
        """These data with ``change(block)`` for the extras of ``kinds``."""
        found = [b for b in self.extras if b.kind in kinds]
        if not found:
            raise ValueError(
                f"These data have no {' or '.join(kinds)} observables; read "
                "them with extras=."
            )
        extras = tuple(
            change(b) if b.kind in kinds else b for b in self.extras
        )
        return eqx.tree_at(lambda d: d.extras, self, extras)

    def with_continuum(
        self,
        continuum=_UNSET,
        lines=_UNSET,
        order=_UNSET,
        prior_width=_UNSET,
        modes=_UNSET,
    ):
        """A copy with the continuum and line windows of the extra spectra.

        They set how differential phases (``"visphi"``) and normalized spectra
        (``"nflux"``) are normalized; see
        [`DifferentialPhase`][virgil.observables.DifferentialPhase].

        Parameters
        ----------
        continuum, lines : sequence of (lo, hi), optional
            Wavelength ranges (metres); each defaults to the complement of the
            other. Differential phases are fitted over the continuum and kept in
            the lines; normalized spectra use the continuum. Pass ``None`` to
            clear an existing window.
        order : int, optional
            The continuum polynomial in wavenumber: 1 by default for differential
            phases, 0 for spectra.
        prior_width : float or (float, float), optional
            For differential phases: marginalize each baseline and frame's offset
            (and slope) under Gaussian priors of these widths (radians), instead
            of projecting them out (pass ``None`` to restore projection).
        modes : array-like, optional
            For differential phases: linear tangent-space nuisance modes
            ``(n_mode, data.u.size)`` in radians per 1σ (pass ``None`` to clear).

        Examples
        --------
        ``data.with_continuum([(2.150e-6, 2.162e-6)], lines=[(2.163e-6, 2.169e-6)])``.
        """
        kinds = {b.kind for b in self.extras} & {"visphi", "nflux"}
        if not kinds:
            raise ValueError(
                "These data have no differential phases or normalized "
                "spectra; read them with extras=('visphi',) or ('nflux',)."
            )
        has_pw = prior_width is not _UNSET and prior_width is not None
        has_m = modes is not _UNSET and modes is not None
        if (has_pw or has_m) and "visphi" not in kinds:
            raise ValueError(
                "prior_width and modes require 'visphi' observables; read "
                "them with extras=('visphi',)."
            )
        modes_arr = (
            None
            if modes is _UNSET or modes is None
            else _check_modes(modes, onp.size(self.u), "visphi")
        )
        out = self
        if "visphi" in kinds:
            out = out._replace_extra(
                ("visphi",),
                lambda b: b.rebuild(
                    continuum=(
                        b.continuum if continuum is _UNSET else continuum
                    ),
                    lines=b.lines if lines is _UNSET else lines,
                    order=(
                        b.order if order is _UNSET or order is None else order
                    ),
                    prior_width=(
                        b.prior_width if prior_width is _UNSET else prior_width
                    ),
                    modes=(
                        b.modes
                        if modes is _UNSET
                        else (
                            None
                            if modes_arr is None
                            else modes_arr[:, b.sample]
                        )
                    ),
                ),
            )
        if "nflux" in kinds:
            out = out._replace_extra(
                ("nflux",),
                lambda b: b.rebuild(
                    continuum=(
                        b.continuum if continuum is _UNSET else continuum
                    ),
                    continuum_order=(
                        b.continuum_order
                        if order is _UNSET or order is None
                        else order
                    ),
                ),
            )
        return out

    def with_flux_scale(
        self,
        scale=_UNSET,
        per=_UNSET,
        poly_order=_UNSET,
        poly_width=_UNSET,
        kinds=None,
        modes=_UNSET,
    ):
        """A copy with new grey-scale nuisances for the extra spectra.

        Each spectrum (OI_FLUX, or correlated fluxes) is known up to a scale,
        marginalized analytically under a Gaussian prior that you state (see
        [`FluxSpectrum`][virgil.observables.FluxSpectrum]).

        Parameters
        ----------
        scale : (float, float), optional
            The prior ``(mean, sd)`` of the scale, in the data's units. Required
            for ``"flux"`` and ``"corrflux"`` before fitting; ``(1, 0.1)`` by
            default for ``"nflux"`` (pass ``None`` to clear).
        per : {"dataset", "row", "frame", "station"}, optional
            One scale for the whole dataset (default), or one per spectrum (row),
            exposure, or telescope.
        poly_order : int, optional
            Also marginalize a polynomial in λ of this order times the model
            spectrum.
        poly_width : float, optional
            Prior width of each polynomial coefficient, relative to the scale's
            prior mean.
        kinds : str or sequence of str, optional
            Which blocks to change: ``"flux"`` and ``"corrflux"`` when ``scale`` or
            ``modes`` is given, every spectrum otherwise. Required when ``modes``
            is passed and both ``"flux"`` and ``"corrflux"`` are present.
        modes : array-like, optional
            Linear nuisance modes ``(n_mode, n_block)`` in ``d log F`` per 1σ
            for ``"flux"`` or ``"corrflux"`` (refused on ``"nflux"``; pass
            ``None`` to clear).
        """
        if isinstance(kinds, str):
            kinds = (kinds,)
        has_modes = modes is not _UNSET and modes is not None
        if kinds is None:
            present = {b.kind for b in self.extras}
            if has_modes and present <= {"nflux"} and "nflux" in present:
                raise ValueError(
                    "Nuisance modes are not supported for continuum-normalized "
                    "'nflux' spectra."
                )
            kinds = (
                ("flux", "corrflux")
                if scale is not _UNSET or modes is not _UNSET
                else ("flux", "nflux", "corrflux")
            )
        elif has_modes and "nflux" in kinds:
            raise ValueError(
                "Nuisance modes are not supported for continuum-normalized "
                "'nflux' spectra."
            )
        if has_modes:
            matching = [b for b in self.extras if b.kind in kinds]
            if len(matching) > 1:
                raise ValueError(
                    "modes in with_flux_scale is indexed per block; give "
                    "kinds='flux' or kinds='corrflux' when multiple spectrum "
                    "blocks are present."
                )

        def rebuilt(block):
            return block.rebuild(
                per=block.per if per is _UNSET or per is None else per,
                scale=block.scale if scale is _UNSET else scale,
                poly_order=(
                    block.poly.shape[1] - 1
                    if poly_order is _UNSET or poly_order is None
                    else poly_order
                ),
                poly_width=(
                    block.poly_width
                    if poly_width is _UNSET or poly_width is None
                    else poly_width
                ),
                modes=block.modes if modes is _UNSET else modes,
            )

        out = self._replace_extra(tuple(kinds), rebuilt)
        if (
            out.gains is not None
            and "corrflux" in kinds
            and any(b.kind == "corrflux" for b in out.extras)
        ):
            out = eqx.tree_at(
                lambda d: d.gains,
                out,
                out.gains.with_corrflux(out),
                is_leaf=lambda x: x is None,
            )
        return out

    def with_wavelength_scale(self, scale=1.0, offset=0.0):
        """A copy of the data whose wavelengths are ``scale · λ + offset``.

        A wavelength (or plate-scale) calibration error: models are evaluated at
        the corrected wavelengths, which rescales the spatial frequencies. Fit it
        with the noise terms ``wavel_scale`` and ``wavel_offset``, which call this;
        see [calibration nuisances](../api/oidata.md#calibration-nuisances).

        Parameters
        ----------
        scale : float, optional
            Factor on the wavelengths (default 1).
        offset : float, optional
            Shift added after scaling, in metres (default 0).

        Returns
        -------
        OIData
            The data with ``wavel`` replaced; a ``uv_grid`` is kept.
        """
        out = eqx.tree_at(lambda d: d.wavel, self, self.wavel * scale + offset)
        if self.bandwidth is None:
            return out
        # Channel widths scale with the wavelengths; a shift does not.
        return eqx.tree_at(lambda d: d.bandwidth, out, self.bandwidth * scale)

    def with_bandwidth(self, dlambda):
        """A copy of the data with channel widths ``dlambda`` (bandwidth smearing).

        For simulated data, which have no ``EFF_BAND``, or to override one. Models
        are then smeared over each channel (see
        [`smeared_model`][virgil.models.smeared_model]).

        Parameters
        ----------
        dlambda : float, array-like or None
            Full channel width in metres: one value, or one per sample. ``None``
            switches smearing off.

        Returns
        -------
        OIData
            The data with ``bandwidth`` set.
        """
        if dlambda is not None:
            dlambda = onp.atleast_1d(onp.asarray(dlambda, dtype=float))
            _check_bandwidth(dlambda)
            if dlambda.size not in (1, self.u.size):
                raise ValueError(
                    f"dlambda has {dlambda.size} values for {self.u.size} "
                    "samples: give one, or one per sample."
                )
            dlambda = np.asarray(dlambda)
        return eqx.tree_at(
            lambda d: d.bandwidth, self, dlambda, is_leaf=lambda x: x is None
        )

    def with_north_angle(self, angle):
        """A copy of the data that see the sky rotated by ``angle`` degrees.

        An error in the instrument's North: every position angle these data
        measure is the true one plus ``angle`` (North through East). Fit it with
        the noise term ``north_angle``, which calls this; its prior must be stated.
        See [calibration nuisances](../api/oidata.md#calibration-nuisances).

        Parameters
        ----------
        angle : float
            Rotation of the sky as these data see it, in degrees.

        Returns
        -------
        OIData
            The data with ``u`` and ``v`` rotated; a ``uv_grid`` is dropped, since
            its rotation is static.
        """
        u, v = rotate(self.u, self.v, -angle)
        rotated = eqx.tree_at(lambda d: (d.u, d.v), self, (u, v))
        if self.uv_grid is not None:
            rotated = eqx.tree_at(lambda d: d.uv_grid, rotated, None)
        return rotated

    def with_closure_offsets(
        self, baseline=None, triangle=None, modes=None, *, scale_penalty=True
    ):
        """A copy of the data with closure-phase offsets per frame.

        The likelihood marginalizes offsets common to the channels of a frame
        analytically (see [`ClosureOffsets`][virgil.gains.ClosureOffsets]), with
        these widths unless fitted as the noise terms ``phi_offset_baseline``,
        ``phi_offset_triangle`` or ``phi_offset_modes`` (log-uniform priors, see
        [conventions](../conventions.md)). Off by default; use it only if
        calibrators show such offsets. A small-offset approximation (δ ≲ 0.3
        rad); three or more telescopes are supported. With three, the log
        likelihood is not comparable with that of the data without offsets
        (it differs by about log(1 + σ²/8) per closure phase).

        Parameters
        ----------
        baseline : float, optional
            Width (radians) of a phase offset per (frame, baseline).
        triangle : float, optional
            Width (radians) of an offset per (frame, triangle).
        modes : array-like, optional
            Further modes, ``(n_mode, n_phase)``, radians per 1σ, each possibly
            spanning frames; their width, 1 by default, scales them.
        scale_penalty : bool, optional
            Divide the periodic wrap penalty by ``hypot(σ, σ_off)`` at the
            nominal widths (default ``True``). Pass ``False`` to keep ``σ``.

        Returns
        -------
        OIData
            The data with ``phase_offsets`` set (replacing any earlier ones).
        """
        self._refuse_bispectrum("Closure-phase offsets")
        offsets = closure_offsets(
            self, baseline, triangle, modes, scale_penalty=scale_penalty
        )
        # Three telescopes have no cp_noise; the offsets are whitened with
        # the one-triangle-per-group form. Their baseline offsets are folded
        # into the triangle group, and the likelihood whitens the sines with a
        # periodic penalty, not the von Mises form of plain three-telescope
        # data (a normalization differing by about log(1 + σ²/8) per phase).
        return eqx.tree_at(
            lambda d: (d.phase_offsets, d.cp_noise),
            self,
            (offsets, offsets_noise(self)),
            is_leaf=lambda x: x is None,
        )

    def with_gains(
        self,
        telescope=None,
        baseline=None,
        chromatic=None,
        modes=None,
        *,
        include_extras=True,
        wavel_ref=None,
    ):
        """A copy of the data with calibration gains correlated across channels.

        The likelihood marginalizes gains on log |V| per frame analytically (see
        [`virgil.gains`][virgil.gains]), across ``vis`` and (by default) any
        ``"corrflux"``, ``"visamp"``, or ``"t3amp"`` blocks in ``extras``, with
        these widths unless fitted as the noise terms ``vis_gain_telescope``,
        ``vis_gain_baseline``, ``vis_gain_chromatic`` or ``vis_gain_modes``
        (log-uniform priors on stated bounds). The covariance then depends on
        the model, so fits use L-BFGS.

        The gains are linearized, so they bias fits and understate errors
        unless narrow: baseline widths of 0.05 already bias fits, and widths
        of 0.1 are not reliable. A width stated too large biases fits towards
        faint or resolved models; see [safe widths](gains.md#safe-widths).

        Parameters
        ----------
        telescope, baseline, chromatic : float, optional
            Widths (1σ on log |V|) of gains per (frame, telescope), per (frame,
            baseline), and per (frame, baseline) shaped (λ_ref/λ)². ``None`` leaves
            a group out.
        modes : array-like, optional
            Further modes, ``(n_mode, n_sample)``, shapes on log |V| per 1σ; their
            width, 1 by default, scales them.
        include_extras : bool, optional
            Propagate the log-|V| modes to any ``"corrflux"``, ``"visamp"``, or
            ``"t3amp"`` blocks in ``extras`` (default ``True``). Pass ``False`` to
            restrict gains to ``vis`` (e.g. for
            [`marginal_loglike`][virgil.epochs.marginal_loglike] when both ``vis``
            and amplitude extras are present).
        wavel_ref : float, optional
            Reference wavelength of the chromatic shapes (default: the median
            wavelength of the samples the gains act on). Give
            ``full.with_gains(...).gains.wavel_ref`` when selecting first, so
            that ``with_gains`` and ``select`` commute.

        Returns
        -------
        OIData
            The data with ``gains`` set (replacing any earlier ones).
        """
        self._refuse_bispectrum("Calibration gains")
        gains = gain_modes(
            self,
            telescope,
            baseline,
            chromatic,
            modes,
            include_extras=include_extras,
            wavel_ref=wavel_ref,
        )
        return eqx.tree_at(
            lambda d: d.gains, self, gains, is_leaf=lambda x: x is None
        )

    def _refuse_bispectrum(self, what):
        if any(isinstance(b, BispectrumBlock) for b in self.extras):
            raise ValueError(
                f"{what} cannot be marginalized with a bispectrum block."
            )

    def with_bispectrum(
        self, reference=None, q=_UNSET, *, vis=None, scale_sd=_UNSET
    ):
        """A copy with the closure phases and ``T3AMP`` as one bispectrum.

        Experimental and **not validated**: its error bars can be too small
        (see the
        [limits](../spectro_observables.md#limits-of-the-triple-amplitude-error-bars)).
        See also
        [the bispectrum](../spectro_observables.md#the-bispectrum) and
        [`virgil.bispectrum`][virgil.bispectrum].

        Parameters
        ----------
        reference : SourceModel, optional
            The model whose visibilities set the noise's axes, the smoothing
            of its errors and the triangles' correlation; a point source by
            default. Call again with a fitted model to rebuild the covariance.
        q : float, optional
            Noise power per baseline in one short frame, relative to ``|V|²``;
            0.3 by default.
        vis : {None, "drop"}, optional
            ``"drop"`` removes visibility amplitudes and correlated fluxes,
            which share noise with ``T3AMP``; data that have them are refused
            otherwise.
        scale_sd : float or None, optional
            Prior width about 1 of the amplitude scale of each exposure,
            which is marginalized; 0.5 by default, ``None`` fixes the scale
            at 1. A second call keeps ``q`` and ``scale_sd`` unless given.

        Returns
        -------
        OIData
            With a [block][virgil.bispectrum.BispectrumBlock] in ``extras``.

        Raises
        ------
        ValueError
            If the data cannot support a bispectrum.

        Source: virgil (own design),
        [references](../references.md#virgil_bispectrum).

        """
        if vis not in (None, "drop"):
            raise ValueError(f"vis must be None or 'drop', not {vis!r}.")
        if reference is not None:
            require_model(reference, "with_bispectrum(reference=model)")
        old = [b for b in self.extras if isinstance(b, BispectrumBlock)]
        if old:
            q = old[0].q if q is _UNSET else q
            scale_sd = old[0].scale_sd if scale_sd is _UNSET else scale_sd
            return self._bispectrum(old[0], reference, q, scale_sd)
        q = 0.3 if q is _UNSET else q
        scale_sd = 0.5 if scale_sd is _UNSET else scale_sd
        if self.gains is not None or self.phase_offsets is not None:
            raise ValueError(
                "The bispectrum cannot yet be marginalized over calibration "
                "gains or closure-phase offsets; build it from data without "
                "with_gains and with_closure_offsets."
            )
        if self.vis_encoding != "split" or self.phi_mat is not None:
            raise ValueError("Projected phases have no bispectrum.")
        if not self.cp_flag or not self.phi.size:
            raise ValueError("The bispectrum needs closure phases.")
        amplitudes = self.vis.size or any(
            b.kind in ("visamp", "corrflux") and b.n_data for b in self.extras
        )
        if amplitudes and vis is None:
            raise ValueError(
                "These data have visibility amplitudes or correlated fluxes, "
                "which share noise with T3AMP: pass vis='drop' to remove "
                "them, or fit V² with the closure phases instead."
            )
        no_amp = (
            "Data without a usable T3AMP (AMICAL writes zeros) must be fitted "
            "with their closure phases."
        )
        t3 = [b for b in self.extras if b.kind == "t3amp"]
        if not t3:
            raise ValueError(
                "The bispectrum needs T3AMP: read the file with "
                f"extras=('t3amp',). {no_amp}"
            )

        # T3AMP and T3PHI are flagged separately, so match by triangle.
        t3 = t3[0]
        legs = [
            onp.asarray(i) for i in (self.i_cps1, self.i_cps2, self.i_cps3)
        ]
        amp_keys = list(zip(t3.i1, t3.i2, t3.i3, strict=True))
        phase_keys = list(zip(*legs, strict=True))
        for name, keys in (("T3AMP", amp_keys), ("T3PHI", phase_keys)):
            if len(set(keys)) != len(keys):
                raise ValueError(
                    f"{name} repeats a triangle (the same three samples), so "
                    "amplitudes and closure phases cannot be paired."
                )
        row = {key: i for i, key in enumerate(amp_keys)}
        match = [row.get(key) for key in phase_keys]
        missing = match.count(None)
        if missing:
            raise ValueError(
                f"{missing} closure phases have no T3AMP (flagged, missing, "
                "or with a zero or non-finite T3AMPERR); flag them too, or "
                f"use the closure phases. {no_amp}"
            )
        match = onp.asarray(match)
        amp = onp.asarray(t3.values, float)[match]
        d_amp = onp.asarray(t3.errors, float)[match]
        d_phi = onp.asarray(self.d_phi, float)
        if not onp.any(amp):
            raise ValueError(f"T3AMP is zero for every triangle. {no_amp}")
        for name, error in (("T3AMPERR", d_amp), ("T3PHIERR", d_phi)):
            bad = int(onp.sum(~(onp.isfinite(error) & (error > 0))))
            if bad:
                raise ValueError(
                    f"{bad} triangles have a zero or non-finite {name}; flag "
                    "them, or use the closure phases."
                )
        unused = t3.values.size - onp.unique(match).size
        if unused:
            warnings.warn(
                f"{unused} triple amplitudes without a closure phase are "
                "dropped.",
                UserWarning,
                stacklevel=external_stacklevel(),
            )

        dropped = {"phi", "t3amp"}
        if vis == "drop":
            dropped |= {"vis", "visamp", "corrflux"}
        names = {"vis", "phi", *KINDS} - dropped
        data = (amp, onp.asarray(self.phi, float), d_amp, d_phi, legs)
        block = self._bispectrum_block(data, reference, q, scale_sd)
        out = self._keep_observables(names)
        extras = [b for b in self.extras if b.kind in names] + [block]
        return eqx.tree_at(lambda d: d.extras, out, tuple(extras))

    def _bispectrum_block(self, data, reference, q, scale_sd, factor=1.0):
        """A block of ``(amp, phase, d_amp, d_phi, legs)`` about ``reference``."""
        cvis = (
            onp.ones(onp.size(self.u))
            if reference is None
            else onp.asarray(self._cvis(reference))
        )
        return BispectrumBlock.build(
            *data,
            cvis,
            stations=self.stations,
            frame=self.frame,
            wavel=self.wavel,
            q=q,
            scale_sd=scale_sd,
            factor=factor,
        )

    def _bispectrum(self, old, reference, q, scale_sd):
        """These data with the covariance of ``old`` built again."""
        amp, phase = (onp.asarray(x, float) for x in old.closure_data()[:2])
        legs = (old.i1, old.i2, old.i3)
        data = (amp, phase, old.amp_error, old.phase_error, legs)
        block = self._bispectrum_block(
            data, reference, q, scale_sd, old.factor
        )
        return self._replace_extra(("bispectrum",), lambda b: block)

    def with_model(self, model, key=None, noise_scale=1.0):
        """Return a copy populated from a model with optional Gaussian noise.

        Sampling, uncertainties, conventions, closure indices, and linear
        observable operators are preserved from this object. With ``key``,
        marginalized gains and extra-observable nuisance modes are drawn
        along with diagonal noise. ``T3AMP`` carries the noise bias of its
        errors, with or without ``key`` and at any ``noise_scale``.

        ``noise_scale`` scales the measurement noise only: gains, closure-phase
        offsets and nuisances are drawn whenever ``key`` is given, so pass no
        ``key`` for a copy that follows the model alone.
        """
        noise_scale = float(noise_scale)
        if noise_scale < 0.0:
            raise ValueError("noise_scale must be non-negative.")

        prediction = self.model(model)
        n_vis = self.vis.size
        n_phase = n_vis + self.phi.size
        vis = prediction[:n_vis]
        phi = prediction[n_vis:n_phase]
        gain_draw = None
        if key is not None:
            vis_key, phi_key = jax.random.split(key)
            if self.gains is not None:
                gain_key = jax.random.fold_in(key, 2)
                gain_draw = self.gains.sample(gain_key, self.gains.widths)
                g_vis = gain_draw[:n_vis]
                vis = {
                    "v2": vis * np.exp(2.0 * g_vis),
                    "amp": vis * np.exp(g_vis),
                }.get(self.vis_mode, vis + g_vis)
            vis = vis + noise_scale * self.d_vis * jax.random.normal(
                vis_key, vis.shape
            )
            if self.cp_noise is None:
                phi_noise = self.d_phi * jax.random.normal(phi_key, phi.shape)
            else:
                phi_noise = self.cp_noise.sample(phi_key, self.d_phi, phi.size)
            phi = phi + noise_scale * phi_noise
            if self.phase_offsets is not None:
                offsets = self.phase_offsets
                phi = phi + offsets.sample(
                    jax.random.fold_in(key, 3),
                    self.cp_noise,
                    phi.size,
                    offsets.widths,
                )
        out = self.set(["vis", "phi"], [vis, phi])
        if not self.extras:
            return out
        cvis = self._cvis(model)
        extras, offset, gain_offset = [], n_phase, n_vis
        has_extra_gains = gain_draw is not None and gain_draw.size > n_vis
        for i, block in enumerate(self.extras):
            n = int(block.data().size)
            pred_b = prediction[offset : offset + n]
            coupled_gain = bool(has_extra_gains and block.gain_legs() and n)
            if coupled_gain:
                g_b = gain_draw[gain_offset : gain_offset + n]
                if isinstance(block, FluxSpectrum):
                    pred_b = pred_b * (1.0 + g_b)
                else:
                    pred_b = pred_b * np.exp(g_b)
                gain_offset += n
            noise = None
            block_key = None
            if key is not None:
                block_key = jax.random.fold_in(key, 10 + i)
                noise = noise_scale * block.draw(
                    jax.random.fold_in(block_key, 0)
                )
            sim_key = (
                None
                if block_key is None
                or (coupled_gain and isinstance(block, FluxSpectrum))
                else jax.random.fold_in(block_key, 1)
            )
            extras.append(block.simulated(pred_b, cvis, noise, key=sim_key))
            offset += n
        return eqx.tree_at(lambda d: d.extras, out, tuple(extras))


# Keys of a record (or dictionary) holding extra observables.
_RECORD_KEYS = ("flux", "nflux", "visamp", "t3amp", "visphi")


def _positive_factor(factor):
    """``factor`` as a float, checked to be finite and positive."""
    factor = float(factor)
    if not (onp.isfinite(factor) and factor > 0.0):
        raise ValueError(f"factor must be finite and positive, not {factor}.")
    return factor


def _valid_samples(values, errors):
    """Mask of finite samples with a finite, positive error (``r / σ`` must be finite)."""
    return (
        onp.isfinite(values) & onp.isfinite(errors) & (onp.asarray(errors) > 0)
    )


def _good(record):
    """Unflagged, usable entries of an extra observable's record."""
    value = onp.asarray(record["value"], float).reshape(-1)
    error = onp.asarray(record["error"], float).reshape(-1)
    good = _valid_samples(value, error)
    if record.get("flag") is not None:
        good &= ~onp.asarray(record["flag"], bool).reshape(-1)
    return good, value, error


# deliberate: builds and validates every extra-observable block (flux, nflux, visamp/corrflux, t3amp, visphi) from the reader records, in KINDS order
def _build_extras(data, obj, legs):
    """The blocks of extra observables of a record, in ``KINDS`` order."""
    n = onp.size(obj.u)
    wavel = onp.broadcast_to(onp.asarray(obj.wavel), (n,))
    frame = None if obj.frame is None else onp.asarray(obj.frame)
    stations = None if obj.stations is None else onp.asarray(obj.stations)
    blocks = []
    for kind in ("flux", "nflux"):
        record = data.get(kind)
        if record is None:
            continue
        good, value, error = _good(record)
        size = value.size
        mjd = record.get("mjd")
        mjd = None if mjd is None else onp.asarray(mjd, onp.float64)
        times = (
            onp.zeros(size)
            if mjd is None
            else onp.unique(onp.round(mjd / 1e-4), return_inverse=True)[
                1
            ].reshape(-1)
        )
        row = onp.asarray(record.get("row", onp.zeros(size, int)))
        station = onp.asarray(record.get("station", onp.full(size, -1)))
        blocks.append(
            FluxSpectrum.build(
                kind,
                value[good],
                error[good],
                onp.asarray(record["wavel"], float).reshape(-1)[good],
                row.reshape(-1)[good],
                times[good],
                station.reshape(-1)[good],
                mjd=None if mjd is None else mjd[good],
            )
        )
    record = data.get("visamp")
    if record is not None:
        good, value, error = _good(record)
        sample = onp.asarray(record["sample"], int).reshape(-1)[good]
        if record.get("amptyp", "absolute") == "correlated flux":
            f = onp.zeros(sample.size) if frame is None else frame[sample]
            pair = (
                onp.zeros((sample.size, 2), int)
                if stations is None
                else stations[sample]
            )
            blocks.append(
                FluxSpectrum.build(
                    "corrflux",
                    value[good],
                    error[good],
                    wavel[sample],
                    # One label per (frame, station pair).
                    onp.unique(
                        onp.column_stack([f, pair]),
                        axis=0,
                        return_inverse=True,
                    )[1].reshape(-1),
                    f,
                    pair,
                    sample=sample,
                )
            )
        else:
            blocks.append(
                VisibilityAmplitude(
                    np.asarray(value[good]),
                    np.asarray(error[good]),
                    sample.astype(onp.int32),
                )
            )
    record = data.get("t3amp")
    if record is not None:
        if legs is None:
            raise ValueError(
                "Triple amplitudes need the closure triangles (i_cps1, "
                "i_cps2, i_cps3)."
            )
        good, value, error = _good(record)
        if value.size != len(legs[0]):
            raise ValueError(
                f"t3amp has {value.size} values for {len(legs[0])} closure "
                "phases; give one per closure phase."
            )
        t3 = TripleAmplitude(
            np.asarray(value[good]),
            np.asarray(error[good]),
            *(onp.asarray(leg)[good].astype(onp.int32) for leg in legs),
        )
        blocks.append(t3.with_noise(obj._closure_noise))
    record = data.get("visphi")
    if record is not None:
        if frame is None:
            raise ValueError(
                "Differential phases are normalized per frame: give 'frame' "
                "(or 'mjd') per sample."
            )
        closure_free = bool(obj.cp_flag)
        if closure_free and stations is None:
            raise ValueError(
                "Differential phases beside closure phases need each "
                "sample's 'stations', to remove their closure part."
            )
        good, value, error = _good(record)
        sample = onp.asarray(record["sample"], int).reshape(-1)[good]
        row = record.get("row")
        blocks.append(
            DifferentialPhase.build(
                value[good],
                error[good],
                sample,
                wavel[sample],
                frame[sample],
                (
                    onp.zeros((sample.size, 2), int)
                    if stations is None
                    else stations[sample]
                ),
                row=None
                if row is None
                else onp.asarray(row).reshape(-1)[good],
                closure_free=closure_free,
            )
        )
    return tuple(sorted(blocks, key=lambda b: KINDS.index(b.kind)))


def closure_phases(cvis, index_cps1, index_cps2, index_cps3):
    """
    Calculate closure phases from complex visibilities.

    Parameters
    ----------
    cvis : array-like
        Complex visibilities, one per sample.
    index_cps1 : array-like
        For each closure phase, the sample of baseline ``(a, b)``.
    index_cps2 : array-like
        For each closure phase, the sample of baseline ``(b, c)``.
    index_cps3 : array-like
        For each closure phase, the sample of baseline ``(a, c)``.

    Returns
    -------
    array-like
        Closure phases ``φ[i1] + φ[i2] − φ[i3]`` in radians, wrapped into
        ``[-π, π)``; convert to degrees for OIFITS columns such as ``T3PHI``.
    """
    phases = np.angle(np.asarray(cvis))
    cp = (
        phases[np.asarray(index_cps1)]
        + phases[np.asarray(index_cps2)]
        - phases[np.asarray(index_cps3)]
    )
    return wrap_phase(cp)


def cp_indices(vis_sta_index, cp_sta_index):
    """Map closure-triangle station indices to baseline indices.

    Baselines are matched on station indices alone; for several epochs or
    channels use [`read_oifits`][virgil.oifits.read_oifits].

    Parameters
    ----------
    vis_sta_index : array-like
        Station index pairs ``(a, b)``, one per baseline.
    cp_sta_index : array-like
        Station index triplets ``(a, b, c)``, one per closure triangle.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray]
        ``(i_cps1, i_cps2, i_cps3)``: the baselines ``(a, b)``, ``(b, c)`` and
        ``(a, c)`` of each triangle, so that the closure phase is
        ``φ[i_cps1] + φ[i_cps2] − φ[i_cps3]``.

    Raises
    ------
    ValueError
        If a triangle needs a baseline that is missing, or stored only in the
        reversed orientation.
    """
    vis_sta_index = onp.asarray(vis_sta_index, dtype=int).reshape(-1, 2)
    cp_sta_index = onp.asarray(cp_sta_index, dtype=int).reshape(-1, 3)
    lookup = {}
    for k, (a, b) in enumerate(vis_sta_index):
        lookup.setdefault((int(a), int(b)), k)

    def baseline(pair):
        pair = (int(pair[0]), int(pair[1]))
        if pair in lookup:
            return lookup[pair]
        # TODO: support reversed baselines by returning a sign per leg.
        detail = (
            f"it is only stored reversed as {pair[::-1]}"
            if pair[::-1] in lookup
            else "it is missing"
        )
        raise ValueError(
            f"A closure triangle needs baseline {pair}, but {detail}."
        )

    legs = [[], [], []]
    for a, b, c in cp_sta_index:
        for leg, pair in zip(legs, ((a, b), (b, c), (a, c))):
            leg.append(baseline(pair))
    return tuple(onp.asarray(leg, dtype=int) for leg in legs)


def _check_bandwidth(bandwidth):
    if not onp.all(onp.isfinite(bandwidth)) or onp.any(bandwidth < 0):
        raise ValueError("bandwidth must be finite and non-negative (metres).")


_ZERO_PROJECTED_ERROR = (
    "An operator output has zero projected error (the inputs it combines "
    "have zero errors); it cannot be whitened. Give the inputs positive "
    "errors."
)


def _good_samples(values, errors, flag, n_samples, name, operator=False):
    """Mask of unflagged, usable samples, or ``None`` if all are good.

    Already-projected data (size not ``n_samples``) cannot be flagged per
    sample, so they must be finite with positive finite errors.
    """
    if values.size != n_samples:
        if flag is not None:
            raise ValueError(
                f"{name}_flag was given, but {name} has {values.size} values "
                f"for {n_samples} samples (it looks already projected)."
            )
        if not onp.all(_valid_samples(values, errors)):
            raise ValueError(
                f"{name} has {values.size} values for {n_samples} samples (it "
                "looks already projected), and some are not finite or have a "
                "non-positive or non-finite error: projected data cannot be "
                "flagged, so remove them first."
            )
        return None
    if operator:
        # A raw error of zero is usable: only the projected errors enter, and
        # ``_diagonalized`` rejects a zero projected one.
        bad = ~(onp.isfinite(values) & onp.isfinite(errors) & (errors >= 0))
    else:
        bad = ~_valid_samples(values, errors)
    if flag is not None:
        flag = onp.asarray(flag, dtype=bool).reshape(-1)
        if flag.size != n_samples:
            raise ValueError(
                f"{name}_flag has {flag.size} entries for {n_samples} samples."
            )
        bad = bad | flag
    if not bad.any():
        return None
    return ~bad
