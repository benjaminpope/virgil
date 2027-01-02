"""Maximum a posteriori fits of models, including images.

[`fit`][virgil.fitting.fit] takes the same arguments as
[`numpyro_model`][virgil.likelihood.numpyro_model]: a model (a template,
or a function of the parameters), a dict of numpyro priors whose keys are the
free parameters, and the data, plus optional regularizers (see
[`virgil.imaging`][virgil.imaging]). It finds the maximum a
posteriori parameters with Levenberg–Marquardt, L-BFGS or Adam, optimizing
each parameter in unconstrained coordinates through the bijection to its
prior's support, in float64 by default. A parameter whose prior is uniform in
some coordinate (a log-uniform scale, an isotropic inclination) is fitted in
that flat coordinate, where its prior adds nothing to the loss, so that
Levenberg–Marquardt works with the Jeffreys priors. To sample the same
posterior, pass the same arguments to ``numpyro_model``; it samples in numpyro's
coordinates unless told ``flat_coordinates=True``.
"""

import contextlib
import contextvars
import dataclasses
import math
import time
import warnings

import equinox as eqx
import jax
import jax.numpy as np
import lineax as lx
import numpy as onp
import optax
import optimistix as optx
from jax.flatten_util import ravel_pytree

from ._flat import _base, _flat_coordinate, _FlatBijection
from ._precision import (
    cast_tree,
    off_limited_device,
    run_in,
    uncommit_limited,
)
from ._progress import bar
from ._utils import _per_dataset, _reference, is_flux_param
from .angles import is_angle_vector, vector_angle, vector_site
from .likelihood import (
    _check_positive_flux_prior,
    _curvature_rows,
    _whitened_and_errors,
    build_model,
    is_tied,
    noise_for,
    noise_sites,
    tied_log_prior,
)
from .models import (
    SourceModel,
    _scene_images,
)
from ._deprecate import external_stacklevel


__provisional__ = ("gauss_newton_diag",)


def _bijection(distribution):
    from numpyro.distributions.transforms import biject_to

    return biject_to(distribution.support)


def _box_bounds(component, name):
    """``(lower, upper)`` the component declares for its free array ``name``
    (``component.box_bounds(name)``), or ``None``."""
    hook = getattr(component, "box_bounds", None)
    return None if hook is None else hook(name)


class NoLeastSquaresForm(TypeError):
    """The objective has no residual vector (use L-BFGS or Adam).

    A ``TypeError`` for backward compatibility; ``fit`` picks L-BFGS on it
    and ``variational`` falls back to a diagonal start, while other errors
    propagate.
    """


def _scalar(term):
    """Whether a likelihood term gives a scalar χ² (``chi2_and_log_norm``)
    instead of a residual vector."""
    return hasattr(term, "chi2_and_log_norm")


class SingularCurvature(ValueError):
    """The Gauss–Newton curvature is singular at the given values: some
    direction is constrained by neither the data nor a proper prior (an
    ``ImproperUniform`` or flat-in-coordinate parameter the data do not
    fix), or the matrix is not positive definite in the working precision.
    """


class NoStartingValue(ValueError):
    """A free parameter has no starting value (a function model needs one)."""


class GaussNewtonMass(dict):
    """NUTS keyword arguments from ``gauss_newton_mass``.

    A ``dict`` that unpacks into ``NUTS(...)`` as usual, and records the
    ``flat_coordinates`` of its matrix as an attribute for
    [`chain_init_params`][virgil.likelihood.chain_init_params]. ``condition``
    is the condition number of the matrix's correlation form (``None`` for
    a diagonal mass).
    """

    flat_coordinates = False
    condition = None


def _traced(prior):
    """``prior`` with its Python-number parameters as JAX arrays, so that a new prior
    bound does not recompile the jitted solvers (equinox treats numbers as static).
    """

    def to_array(leaf):
        if isinstance(leaf, (int, float)) and not isinstance(leaf, bool):
            return np.asarray(float(leaf))
        return leaf

    return jax.tree.map(to_array, prior)


def _log_jacobian(bijection, z):
    """``log |dx/dz|`` of a bijection (virgil's flat one or numpyro's)."""
    if isinstance(bijection, _FlatBijection):
        return bijection.log_abs_det_jacobian(z)
    return bijection.log_abs_det_jacobian(z, bijection(z))


# deliberate: how far inside its bounds a start on one is moved, as a fraction
# of the prior's range: far below any useful resolution of a parameter, with
# enough slope left in the bounded-to-unbounded map to move away.
_NUDGE = 1e-5


def _nudge_inside(prior, start):
    """``start`` moved just inside the support of ``prior`` if it is on a bound.

    Unwraps ``.to_event`` / ``.expand`` wrappers to find the bounds.
    """
    support = prior.support
    while hasattr(support, "base_constraint"):
        support = support.base_constraint
    lo = np.asarray(getattr(support, "lower_bound", -np.inf), float)
    hi = np.asarray(getattr(support, "upper_bound", np.inf), float)
    bound = np.where(np.isfinite(lo), lo, np.where(np.isfinite(hi), hi, 0.0))
    eps = _NUDGE * np.where(
        np.isfinite(hi - lo), hi - lo, np.maximum(1.0, np.abs(bound))
    )
    start = np.asarray(start, float)
    # Only values on or outside a bound move; interior ones are kept.
    inside = (start > lo) & (start < hi)
    return np.where(inside, start, np.clip(start, lo + eps, hi - eps))


def _off_the_ends(problem, prior, z):
    """``z`` at least ``_NUDGE`` of the range inside an interval's ends, and so
    finite; a boxed problem's ``z`` are the values, and are left alone."""
    if problem.boxed or not _interval(prior, problem.flat):
        return z
    end = math.log((1.0 - _NUDGE) / _NUDGE)
    return np.clip(z, -end, end)


class _Objective(eqx.Module):
    """The negative log posterior of a fit, as a loss and as residuals.

    ``residuals(z)`` has half sum of squares ``loss(z)`` (up to a constant), for
    least-squares solvers; it raises ``TypeError`` if a regularizer or prior has
    no least-squares form, or if error terms are fitted. ``z`` are the
    unconstrained coordinates of the parameters and error terms. With ``flat=True``
    (for ``fit``) a prior with a flat coordinate is unconstrained through it; with
    ``flat=False``, as ``numpyro_model`` samples by default, every parameter uses
    numpyro's bijection of its prior's support.
    """

    model: object
    data: tuple
    priors: dict
    regularizers: tuple
    noise: dict
    likelihoods: tuple
    flat: bool = eqx.field(static=True)
    boxed: bool = eqx.field(static=True)
    # Whether any dataset's covariance depends on the model
    # (``OIData.has_model_covariance``); read here, where the data are
    # concrete, as ``fit`` picks its method inside ``jax.eval_shape``.
    _has_gains: bool = eqx.field(static=True)

    def __init__(
        self,
        model,
        priors,
        data,
        regularizers=(),
        noise=None,
        likelihoods=(),
        flat=True,
        boxed=False,
    ):
        self.model = model
        self.flat = flat
        self.boxed = boxed
        self.data = tuple(data) if isinstance(data, (list, tuple)) else (data,)
        self._has_gains = any(
            getattr(d, "has_model_covariance", False) for d in self.data
        )
        self.likelihoods = tuple(likelihoods)
        self.priors = {path: _traced(p) for path, p in priors.items()}
        self.regularizers = tuple(regularizers)
        self.noise = {
            site: (prior if is_tied(prior) else _traced(prior), datasets, term)
            for site, (prior, datasets, term) in noise_sites(
                noise, len(self.data)
            ).items()
        }
        if not self.priors:
            raise ValueError("priors must name at least one free parameter.")
        with off_limited_device():  # the lookups read float64 leaves
            if not boxed and isinstance(model, SourceModel):
                import numpyro.distributions as dist

                # Linear pixels are non-negative only under L-BFGS-B's bounds.
                for path in self.priors:
                    parent, _, name = path.rpartition(".")
                    image = model.get(parent) if parent else model
                    if _box_bounds(image, name) is not None and isinstance(
                        _base(self.priors[path]), dist.ImproperUniform
                    ):
                        raise TypeError(
                            f"{path!r}: linear pixels must stay non-negative, "
                            "which only fit(method='lbfgsb') enforces; use it, "
                            "or parametrization='sqrt'."
                        )
            for path, prior in self.priors.items():
                if isinstance(model, SourceModel):
                    model.get(path)  # raises for an unknown path
                    parent, _, name = path.rpartition(".")
                    if parent and name in getattr(
                        model.get(parent), "hyperparameters", ()
                    ):
                        warnings.warn(
                            f"Fitting {path!r} by MAP: the hyperparameters of a "
                            "Gaussian field are biased at the MAP and not "
                            "meaningful estimates. Fix them, choose them from "
                            "the evidence, or sample them.",
                            UserWarning,
                            stacklevel=external_stacklevel(),
                        )
                if is_flux_param(path):
                    _check_positive_flux_prior(path, prior)

    @property
    def paths(self):
        """The free parameters' paths, in the order of ``priors``."""
        return tuple(self.priors)

    def _in_flat_coordinate(self, prior):
        """Whether ``prior``'s parameter is fitted in its flat coordinate."""
        return (
            self.flat
            and not self.boxed
            and _flat_coordinate(prior) is not None
        )

    def bijection(self, prior):
        """The map from unconstrained coordinates to ``prior``'s support
        (the identity if ``boxed``: the coordinates are the values)."""
        if self.boxed:
            from numpyro.distributions.transforms import IdentityTransform

            return IdentityTransform()
        if self._in_flat_coordinate(prior):
            return _FlatBijection(*_flat_coordinate(prior))
        return _bijection(prior)

    @property
    def sites(self):
        """The numpyro sites of the free parameters, in the order of
        ``priors``: ``"<path>_vec"`` for an angle vector, else its path."""
        return tuple(
            vector_site(p) if is_angle_vector(q) else p
            for p, q in self.priors.items()
        )

    def _prior_value(self, values, path):
        """The value a prior's density is evaluated at: the vector for an
        angle vector, else the parameter."""
        if is_angle_vector(self.priors[path]):
            return values[vector_site(path)]
        return values[path]

    def init(self, values=None):
        """Unconstrained coordinates of ``values`` (default: the template's).

        Error terms start at 1 (scales and supplied gain widths), 0 (``wavel_offset``,
        ``north_angle``) or 0.01 (added errors, other gain widths), or at their
        prior's mean (just inside the bound if that is infinite) if outside the
        support or on its boundary.
        """
        values = {} if values is None else dict(values)
        z = {}
        for site, (prior, _, term) in self.noise.items():
            if is_tied(prior):
                continue  # a function of the parameters, not a coordinate
            unit = term.endswith("scale") or term.endswith("_modes")
            zero = term in ("wavel_offset", "north_angle")
            default = 0.0 if zero else 1.0 if unit else 0.01
            start = values.get(site, default)
            if not bool(prior.support(np.asarray(start, float))):
                mean = np.asarray(prior.mean, float)
                if site in values or not bool(np.all(np.isfinite(mean))):
                    start = _nudge_inside(prior, start)
                else:
                    start = mean
            z[site] = self.bijection(prior).inv(np.asarray(start, float))
            if not bool(np.all(np.isfinite(z[site]))):
                # On the boundary of a bounded prior (e.g. 0 for
                # Uniform(0, ...)): start at the prior's mean, or just
                # inside the bound where that is not finite (HalfCauchy).
                mean = np.asarray(prior.mean, float)
                if site in values or not bool(np.all(np.isfinite(mean))):
                    mean = _nudge_inside(prior, start)
                z[site] = _off_the_ends(
                    self, prior, self.bijection(prior).inv(mean)
                )
        for path, prior in self.priors.items():
            if is_angle_vector(prior) and vector_site(path) in values:
                z[path] = np.asarray(values[vector_site(path)], float)
                continue
            if path not in values:
                if not isinstance(self.model, SourceModel):
                    raise NoStartingValue(
                        f"No starting value for {path!r}: pass init= when "
                        "the model is a function."
                    )
                values[path] = self.model.get(path)  # raises if unknown
            if is_angle_vector(prior):
                # The unit vector of the starting angle (degrees).
                angle = np.deg2rad(np.asarray(values[path], float))
                z[path] = np.stack([np.cos(angle), np.sin(angle)])
                continue
            start = np.asarray(values[path], float)
            z[path] = self.bijection(prior).inv(start)
            if not bool(np.all(np.isfinite(z[path]))):
                # On or outside a bound (e.g. a railed earlier stage):
                # nudge just inside it, keeping the fitted value.
                start = _nudge_inside(prior, start)
                # Also in the fitted coordinate: 1e-5 of 180 degrees from
                # a pole is 1e-10 of cos i, where the slope vanishes.
                z[path] = _off_the_ends(
                    self, prior, self.bijection(prior).inv(start)
                )
        bad = [p for p, v in z.items() if not bool(np.all(np.isfinite(v)))]
        if bad:
            raise ValueError(
                f"Non-finite starting coordinates for {bad}: check their "
                "starting values against the priors' supports."
            )
        return z

    def constrain(self, z):
        """Map unconstrained coordinates to parameter and error-term values.

        An ``AngleVector`` angle appears twice: in degrees at its path, and as the
        vector at ``"<path>_vec"``.
        """
        values = {}
        for path, prior in self.priors.items():
            if is_angle_vector(prior):
                values[vector_site(path)] = z[path]
                values[path] = vector_angle(z[path])
            else:
                values[path] = self.bijection(prior)(z[path])
        for site, (prior, _, _) in self.noise.items():
            if not is_tied(prior):
                values[site] = self.bijection(prior)(z[site])
        params = {path: values[path] for path in self.priors}
        for site, (prior, _, _) in self.noise.items():
            if is_tied(prior):
                values[site] = prior(params)
        return values

    def build(self, z):
        """The model with the parameters at unconstrained coordinates ``z``."""
        values = self.constrain(z)
        return build_model(
            self.model, self.paths, [values[p] for p in self.paths]
        )

    def data_residuals(self, model, values=None):
        """Whitened residuals of ``model`` for each dataset, as a list.

        ``model`` is one model for all the datasets, or a list of them, one
        per dataset; ``values`` holds the error terms, if any are fitted.
        """
        return [w for w, _ in self._whitened(model, values)]

    def _whitened(self, model, values=None):
        """(whitened residuals, inflated errors) for each dataset."""
        models = _per_dataset(model, len(self.data))
        values = {} if values is None else values
        return [
            _whitened_and_errors(m, d, noise_for(self.noise, values, i))
            for i, (m, d) in enumerate(zip(models, self.data))
        ]

    def residuals(self, z):
        """Residual vector whose half sum of squares is ``loss(z)`` + const.

        Raises :class:`NoLeastSquaresForm` if a regularizer or prior has no
        least-squares form (use L-BFGS or Adam).
        """
        import numpyro.distributions as dist

        if self.noise:
            raise NoLeastSquaresForm(
                "Fitted error terms have no least-squares form (the "
                "likelihood's normalization depends on them); fit with "
                "method='lbfgs' or 'adam'."
            )
        if self._has_gains:
            raise NoLeastSquaresForm(
                "Data with gains or marginalized flux scales have no "
                "least-squares form (their covariance, and its determinant, "
                "depend on the model); fit "
                "with method='lbfgs' or 'adam'."
            )
        if any(_scalar(t) for t in self.likelihoods):
            raise NoLeastSquaresForm(
                "A likelihood term with a scalar χ² (no residual vector) has "
                "no least-squares form; fit with method='lbfgs' or 'adam'."
            )
        if any(getattr(t, "has_log_norm", False) for t in self.likelihoods):
            raise NoLeastSquaresForm(
                "Likelihood terms with a log_norm (a fitted RV jitter, or "
                "the Jacobian of a position-angle prior) have no "
                "least-squares form; fit with method='lbfgs' or 'adam'."
            )
        for regularizer in self.regularizers:
            if not hasattr(regularizer, "residuals"):
                raise NoLeastSquaresForm(
                    f"{type(regularizer).__name__} has no least-squares "
                    "form; fit with method='lbfgs' or 'adam'."
                )
        model = self.build(z)
        values = self.constrain(z)
        parts = self.data_residuals(model)
        parts += [term(values) for term in self.likelihoods]
        for regularizer in self.regularizers:
            parts.append(np.ravel(regularizer.residuals(_reference(model))))
        for path, prior in self.priors.items():
            value = self._prior_value(values, path)
            if self._in_flat_coordinate(prior):
                continue  # flat in the fitted coordinate: adds nothing
            prior = _base(prior)
            if is_angle_vector(prior):
                parts.append(prior.residuals(value))  # ``value`` is the vector
            elif isinstance(prior, (dist.Uniform, dist.ImproperUniform)):
                continue
            elif isinstance(prior, dist.Normal):
                parts.append(np.ravel((value - prior.loc) / prior.scale))
            else:
                raise NoLeastSquaresForm(
                    f"The {type(prior).__name__} prior on {path!r} has no "
                    "least-squares form; use Normal, Uniform, ImproperUniform "
                    "or LogUniform or AngleVector priors (or one with a flat "
                    "coordinate, such as an isotropic inclination; an "
                    "AngleVector takes von Mises priors on angles), or fit "
                    "with method='lbfgs' or 'adam'."
                )
        return np.concatenate(parts)

    # The Gauss–Newton curvature F = JᵀJ + diag(P) (design/history/gauss_newton_plan.md).

    @property
    def coordinate_keys(self):
        """The keys of ``z`` in the order of the flat coordinate vector: the
        paths of ``priors``, then the non-tied noise sites."""
        return tuple(self.priors) + tuple(
            site
            for site, (prior, _, _) in self.noise.items()
            if not is_tied(prior)
        )

    @property
    def coordinate_sites(self):
        """The numpyro sites of the flat coordinates, in the same order:
        ``sites``, then the non-tied noise sites."""
        return self.sites + self.coordinate_keys[len(self.priors) :]

    def ravel(self, z):
        """``(flat, unravel)``: ``z`` as one vector in ``coordinate_keys``
        order, and the map back to a dict. (``ravel_pytree`` of a dict would
        sort the keys, so the arrays go in as a list.)"""
        keys = self.coordinate_keys
        flat, unravel_list = ravel_pytree([z[k] for k in keys])

        def unravel(x):
            return dict(zip(keys, unravel_list(x)))

        return flat, unravel

    def _coordinate_priors(self):
        priors = dict(self.priors)
        priors.update({site: p for site, (p, _, _) in self.noise.items()})
        return [(key, priors[key]) for key in self.coordinate_keys]

    def curvature_rows(self, z, skip_scalar=False):
        """The curvature rows ρ(z), whose Jacobian J gives JᵀJ.

        In order: each dataset's mean and normalizer rows
        (``likelihood._curvature_rows``), each likelihood term's residuals, and the
        residuals of ``AngleVector`` priors. Regularizers are not included. A
        scalar-χ² term has no rows: it raises :class:`NoLeastSquaresForm`
        unless ``skip_scalar``.
        """
        scalar = [t for t in self.likelihoods if _scalar(t)]
        if scalar and not skip_scalar:
            raise NoLeastSquaresForm(
                "A likelihood term with a scalar χ² has no curvature rows "
                "(no Gauss–Newton mass or covariance from it)."
            )
        model = self.build(z)
        values = self.constrain(z)
        models = _per_dataset(model, len(self.data))
        rows = [
            _curvature_rows(m, d, noise_for(self.noise, values, i))
            for i, (m, d) in enumerate(zip(models, self.data))
        ]
        rows += [
            np.ravel(term(values))
            for term in self.likelihoods
            if not _scalar(term)
        ]
        rows += [
            prior.residuals(z[path])
            for path, prior in self.priors.items()
            if is_angle_vector(prior)
        ]
        seen = []
        for spec, _, _ in self.noise.values():
            if (
                is_tied(spec)
                and hasattr(spec, "curvature_rows")
                and spec not in seen
            ):
                seen.append(spec)
                rows.append(np.ravel(spec.curvature_rows(values)))
        return np.concatenate(rows) if rows else np.zeros(0)

    def _no_prior_curvature(self, prior, jacobian):
        """Whether ``prior``'s coordinates have P = 0 by type (known when tracing).

        Angle vectors, ``ImproperUniform``, and, without the Jacobian, priors flat in
        their fitted coordinate and ``Uniform``. A prior that is neither elementwise
        nor an angle vector raises :class:`NoLeastSquaresForm`.
        """
        import numpyro.distributions as dist

        base = _base(prior)
        # ``_base`` strips ``.expand`` and ``.to_event``: an image's
        # ``Normal(0, 1).to_event(2)`` is still a separable, elementwise prior.
        if is_angle_vector(prior):
            return True
        if isinstance(base, dist.ImproperUniform):
            return True
        if base.event_shape != ():
            raise NoLeastSquaresForm(
                f"{type(base).__name__} has event_shape {base.event_shape}: "
                "its curvature is not diagonal, and the Gauss–Newton matrix "
                "takes only elementwise priors and angle vectors."
            )
        if jacobian:
            return False
        return self._in_flat_coordinate(prior) or isinstance(
            base, dist.Uniform
        )

    def curvature_zero(self, z, jacobian):
        """A boolean NumPy vector over the flat coordinates: those whose P
        is zero by type (``_no_prior_curvature``)."""
        return onp.concatenate(
            [
                onp.full(
                    np.size(z[key]), self._no_prior_curvature(p, jacobian)
                )
                for key, p in self._coordinate_priors()
            ]
        )

    def curvature_diag(self, z, jacobian):
        """P, the diagonal of curvature from elementwise priors, over the flat coordinates.

        For each elementwise prior, ``max(0, ∂²/∂z² [-log p(x(z)) - log|dx/dz|])``,
        the Jacobian term only if ``jacobian`` (NUTS's potential has it, ``fit``'s
        loss does not). An ``AngleVector`` gives 0 (it has rows); a prior that is
        neither elementwise nor an angle vector raises :class:`NoLeastSquaresForm`.
        """
        parts = []
        for key, prior in self._coordinate_priors():
            zk = np.asarray(z[key])
            if self._no_prior_curvature(prior, jacobian):
                parts.append(np.zeros(zk.size, zk.dtype))
                continue
            bijection = self.bijection(prior)

            def potential(v, prior=prior, bijection=bijection):
                term = -prior.log_prob(bijection(v))
                if jacobian:
                    term = term - _log_jacobian(bijection, v)
                return np.sum(term)

            ones = np.ones_like(zk)
            second = jax.jvp(jax.grad(potential), (zk,), (ones,))[1]
            parts.append(np.ravel(np.maximum(0.0, second)))
        return np.concatenate(parts) if parts else np.zeros(0)

    @property
    def loss_constant(self):
        """What ``loss`` leaves out of the scalar-χ² terms' loss."""
        return sum(
            (t.loss_constant for t in self.likelihoods if _scalar(t)), 0.0
        )

    def penalty(self, z):
        """The summed regularizers at ``z``."""
        if not self.regularizers:
            return 0.0
        model = _reference(self.build(z))
        return sum((r.value(model) for r in self.regularizers), 0.0)

    def loss(self, z):
        """Negative log posterior (up to a constant) at ``z``.

        A prior with a flat coordinate adds nothing; other priors are evaluated at the
        constrained values, without the Jacobian of the bijection.
        """
        model = self.build(z)
        values = self.constrain(z)
        whitened = self._whitened(model, values)
        chi2 = sum(np.sum(w**2) for w, _ in whitened)
        norms = 0.0
        for t in self.likelihoods:
            if _scalar(t):
                # Less its constants (``loss_constant``).
                c, n = t.chi2_and_log_norm(values)
                chi2, norms = chi2 + c, norms + n
            elif hasattr(t, "residuals_and_log_norm"):
                # One evaluation gives both (a profiled scale needs the
                # residuals to find its own normalization).
                r, n = t.residuals_and_log_norm(values)
                chi2, norms = chi2 + np.sum(r**2), norms + n
            else:
                chi2 = chi2 + np.sum(t(values) ** 2)
                if getattr(t, "has_log_norm", False):
                    norms = norms + t.log_norm(values)
        # With fitted error terms, the normalization of the Gaussian
        # likelihood, sum(log σ), is no longer a constant.
        log_norm = sum(np.sum(np.log(e)) for _, e in whitened)
        log_norm = log_norm if self.noise or self._has_gains else 0.0
        # A likelihood term with a fitted jitter reports its own Σ log σ.
        log_norm = log_norm + norms
        penalty = sum(r.value(_reference(model)) for r in self.regularizers)
        log_prior = sum(
            np.sum(prior.log_prob(self._prior_value(values, path)))
            for path, prior in self.priors.items()
            if not self._in_flat_coordinate(prior)
        )
        for site, (prior, _, _) in self.noise.items():
            if not is_tied(prior) and not self._in_flat_coordinate(prior):
                log_prior = log_prior + np.sum(prior.log_prob(values[site]))
        log_prior = log_prior + tied_log_prior(self.noise, values)
        return 0.5 * chi2 + log_norm + penalty - log_prior


@dataclasses.dataclass(frozen=True)
class FitResult:
    """The result of [`fit`][virgil.fitting.fit].

    Attributes
    ----------
    model : SourceModel or list
        The fitted model, or models (one per dataset) if the model function
        returned a list.
    values : dict
        The fitted parameter values, keyed by path, in the model's own
        parameters (not the flat coordinates some are fitted in). An angle with an
        [`AngleVector`][virgil.angles.AngleVector] prior is in degrees at
        its path and its vector at ``"<path>_vec"``, so that ``values`` can
        start numpyro (``init_to_value``).
    info : dict
        ``method``; ``converged`` (Adam: the ``ftol_abs`` window stop fired or
        ``grad_norm <= gtol``); ``steps``; ``loss_history`` (Adam: the unscaled
        loss before each step); ``loss`` (the unscaled negative log posterior);
        ``chi2`` and ``ndata``, per dataset then per likelihood term (a Toeplitz
        term's re-evaluated directly at the result; with fitted error terms, on
        the inflated errors); ``likelihood_forms`` (``"toeplitz"``,
        ``"direct"`` or ``"direct (auto): <unmet conditions>"``); ``chi2_red``,
        the total χ² per data point; ``grad_norm``, the largest absolute
        component of the per-point loss gradient in the unconstrained
        coordinates of the convergence test (``gtol`` in
        [`fit`][virgil.fitting.fit]); ``stop``, why an unconverged fit ended
        (``None`` if it converged):
        ``"limit"`` (``max_steps``), ``"time"`` (``time_limit``), ``"stalled"`` (an L-BFGS step no longer moved
        the parameters), ``"non-finite"`` (a NaN or infinite loss or gradient; any
        method ending on a non-finite loss is unconverged), ``"failed"`` (another LM failure)
        or ``"bound"`` (a parameter ended at a prior bound with the loss still
        falling inward: its gradient is squashed to nothing there, so the test
        in the unconstrained coordinate passed; ``bound_stall`` names them);
        ``function_model``, ``True`` if the fitted model was a function, not a
        ``SourceModel`` (``model`` is then the model built at ``values``);
        ``at_bound``, a tuple of the parameters and error terms that ended within 1/1000
        of their prior's range of a finite end, in the coordinate they are
        fitted in (a fit at a bound, say an eccentricity at 0.9, is often not
        at a mode); and ``derived``, quantities that likelihood terms compute
        and that are not parameters, such as a radio term's profiled error
        scales ``ŝ`` (``"cal.sigma"``). With fitted error terms ``values``
        holds them too.
    """

    model: object
    values: dict
    info: dict


# deliberate: fit's argument checks, kept apart so fit stays short
def _check_options(
    method,
    precondition,
    post_step,
    max_step_size,
    learning_rate,
    dtype,
    time_limit,
    ftol_abs,
):
    """Validate ``fit``'s options; return ``(precondition, dtype)`` to use."""
    if not math.isfinite(max_step_size) or max_step_size <= 0:
        raise ValueError(
            f"max_step_size must be finite and positive, not {max_step_size}."
        )
    if time_limit is not None and not time_limit >= 0:
        raise ValueError(
            f"time_limit must be a number of seconds, not {time_limit}."
        )
    if ftol_abs is not None and not 0 <= ftol_abs < math.inf:
        raise ValueError(
            f"ftol_abs must be finite and non-negative, not {ftol_abs}."
        )
    if precondition not in (None, False, "diag"):
        raise ValueError(
            f"precondition must be None or 'diag', not {precondition!r}."
        )
    precondition = bool(precondition)
    if post_step is not None and (method != "adam" or precondition):
        raise ValueError(
            "post_step needs method='adam' without precondition: a projection "
            "breaks L-BFGS's curvature pairs and the preconditioner's metric."
        )
    if method == "lbfgsb" and dtype != "float64":
        warnings.warn(
            "method='lbfgsb' computes in float64 (the solver is double "
            f"precision); dtype={dtype!r} is ignored.",
            UserWarning,
            stacklevel=external_stacklevel(),
        )
        dtype = "float64"
    if method not in (None, "lm", "lbfgs", "adam", "lbfgsb"):
        raise ValueError(
            "method must be 'lm', 'lbfgs', 'adam' or 'lbfgsb', "
            f"not {method!r}."
        )
    if method == "lbfgsb" and precondition:
        raise ValueError("method='lbfgsb' does not take precondition.")
    if method == "lbfgsb" and (max_step_size != 2.0 or learning_rate != 1e-2):
        warnings.warn(
            "method='lbfgsb' ignores max_step_size and learning_rate.",
            UserWarning,
            stacklevel=external_stacklevel(),
        )
    return precondition, dtype


def fit(
    model,
    priors,
    data,
    regularizers=(),
    *,
    noise=None,
    init=None,
    method=None,
    max_steps=None,
    gtol=1e-4,
    max_step_size=2.0,
    lbfgs_memory=None,
    learning_rate=1e-2,
    cg_steps=50,
    dtype="float64",
    likelihoods=(),
    time_limit=None,
    progress=None,
    precondition=None,
    adam_eps=1e-8,
    ftol_abs=None,
    ftol_window=100,
    post_step=None,
    certify=True,
):
    """Find the maximum a posteriori parameters of a model given data.

    Arguments are shared with [`numpyro_model`][virgil.likelihood.numpyro_model]
    ([common arguments](../common_arguments.md)). Parameters under a prior uniform
    in some coordinate are optimized in it; `values` are in the model's own.

    Parameters
    ----------
    model : SourceModel or callable
        A template whose leaves at the paths in ``priors`` are fitted, or a
        function of the parameters returning a model (or one per dataset).
    priors : dict[str, numpyro.distributions.Distribution]
        A prior for each free parameter, keyed by its path.
    data : OIData or sequence of OIData
        The data, fitted jointly; ``()`` if ``likelihoods`` has it all.
    regularizers : sequence, optional
        Loss penalties, e.g. [`virgil.imaging`][virgil.imaging]; see
        [common arguments](../common_arguments.md). ``MaxEntropy`` on a
        square-root image refuses a start with an empty pixel (not checked when
        ``fit`` is traced, under ``jit`` or ``vmap``).
    noise : dict, optional
        Priors on error terms; see [common arguments](../common_arguments.md).
    init : dict, optional
        Starting values by path (required for a function model).
    method : {"lm", "lbfgs", "adam", "lbfgsb"}, optional
        ``"lm"`` (default for least squares), ``"lbfgs"`` (for penalties, which
        LM also fits in float64), ``"adam"`` or ``"lbfgsb"`` (provisional; bounded by
        ``Uniform`` priors and linear ``LinearImage`` pixels).
    max_steps : int, optional
        Step limit (1000 LM, 20000 L-BFGS and L-BFGS-B, 2000 Adam); see
        [fit stopping](../common_arguments.md#fit-stopping).
    gtol : float, optional
        Gradient tolerance; see [fit stopping](../common_arguments.md#fit-stopping).
    max_step_size : float, optional
        L-BFGS step cap; see [fit stopping](../common_arguments.md#fit-stopping).
    lbfgs_memory : int, optional
        L-BFGS history (100, cut to keep it under 1 GiB; 10, uncut, for L-BFGS-B).
    cg_steps : int, optional
        CG steps per LM step (above 200 coordinates).
    learning_rate : float or callable, optional
        Adam's rate: a float or an optax schedule (a callable of the step).
    dtype : {"float64", "float32"}, optional
        Precision; see [common arguments](../common_arguments.md#dtype).
        A converged ``float32`` LM or L-BFGS fit is restarted from its end point
        until the loss stops falling (eight rounds at most, all in ``steps``).
        ``float32`` can still report ``converged`` several nats (about 4σ in one
        test) short in a narrow valley, LM more than L-BFGS: ``float64`` is the
        check.
    likelihoods : sequence, optional
        Further terms, e.g. [`PositionData.term`][virgil.orbits.PositionData.term].
    time_limit : float, optional
        Wall-clock budget (s). One that runs out on Adam's or LM's last chunk
        reports ``"limit"``, not ``"time"``.
    progress : callable or True, optional
        ``True`` shows a bar (steps of ``max_steps``, time per step, loss and
        gradient norm; a line about every 30 s in a batch log; a notebook
        widget needs ``ipywidgets``). L-BFGS and Adam step in chunks that grow
        from one step to about half a second each. A callable is called on ``steps``,
        ``loss``, ``grad_norm``, ``elapsed`` (``grad_norm`` is NaN for Adam).
    adam_eps : float, optional
        Adam only: ``optax.adam``'s ``eps``.
    ftol_abs : float, optional
        Adam only: a plateau stop after ``2 * ftol_window`` steps, at the first
        step where the last window's loss range is below ``ftol_abs`` and its
        mean is not lower than the previous window's by ``ftol_abs`` or more
        (unscaled; off if ``None``).
    ftol_window : int, optional
        Adam only: the window of ``ftol_abs``, in steps; an integer of at
        least 2, and at most ``max_steps // 2`` or ``ftol_abs`` never fires.
    post_step : callable, optional
        (Provisional.) Adam only, not with ``precondition``: a jax-traceable ``post_step(z) -> z``
        on the unconstrained coordinates ``z`` (a dict by path, not ``values``),
        applied after each update. Source: [Charles et al. (2026)](../references.md#dorito).
    certify : bool, optional
        (Provisional.) With an image regularizer, ``converged`` means that the
        certificate of [`kkt_report`][virgil.imaging.kkt_report] holds, whatever
        stopped the solver: an uncertified fit is restarted while it still gains,
        from the certificate's projected diagonal-Newton step of the pixels
        ([Bertsekas (1982)](../references.md#bertsekas1982)).
        ``False`` keeps the solver's own test. ``info["certificate"]`` has the
        last verdict; see [fit stopping](../common_arguments.md#fit-stopping). Never change a
        likelihood, regularizer or model function in place between calls: make a new one.
    precondition : {None, "diag"}, optional
        ``"diag"`` rescales each coordinate by the Gauss–Newton curvature
        diagonal for L-BFGS and Adam (provisional); see
        [conventions](../conventions.md#preconditioning-image-fits).
        ``info["precondition_rounds"]`` records the spread per round. With a
        maximum-entropy regularizer at weak weights float32 can stall: use float64.
        Source: [Skilling & Bryan (1984)](../references.md#skillingbryan1984), [Hutchinson (1989)](../references.md#hutchinson1989); ``"lbfgsb"``: [Byrd et al. (1995)](../references.md#byrd1995), [Zhu et al. (1997)](../references.md#zhu1997).

    Returns
    -------
    FitResult
        Model, values and diagnostics; warns if LM, L-BFGS or Adam did not converge
        (``info["stop"]`` gives the reason, ``info["grad_norm"]`` the gradient).
    """
    precondition, dtype = _check_options(
        method,
        precondition,
        post_step,
        max_step_size,
        learning_rate,
        dtype,
        time_limit,
        ftol_abs,
    )
    budget = _Budget(time_limit, progress)
    with run_in(dtype), budget:  # the bar closes on an exception too
        model, priors = uncommit_limited((model, priors))
        problem = cast_tree(
            _Objective(
                model,
                priors,
                data,
                regularizers,
                noise,
                likelihoods,
                boxed=method == "lbfgsb",
            ),
            dtype,
        )
        z0 = _initial_point(problem, init, dtype)
        for r in problem.regularizers:
            if hasattr(r, "check_start"):
                r.check_start(_reference(problem.build(z0)), problem.priors)
        if not method:
            try:
                jax.eval_shape(problem.residuals, z0)
            except NoLeastSquaresForm:
                method = "lbfgs"
            else:
                method = (
                    "lbfgs"
                    if any(
                        getattr(r, "prefers_lbfgs", False)
                        for r in problem.regularizers
                    )
                    else "lm"
                )
        # Optimizers see the loss per data point, so step sizes and
        # tolerances do not depend on the size of the dataset.
        ndata = [d.n_independent for d in problem.data]
        # A term's size is its ``n_data``, or the length of its residuals.
        start = problem.constrain(z0)
        originals = problem.likelihoods
        asked = problem  # the certificate sees the terms as the user gave them
        resolved = [
            t.resolve(start, method == "lm")
            if hasattr(t, "resolve")
            else (t, "direct")
            for t in originals
        ]
        if originals:
            problem = eqx.tree_at(
                lambda p: p.likelihoods, problem, tuple(t for t, _ in resolved)
            )
        ndata += [
            int(term.n_data)
            if hasattr(term, "n_data")
            else int(np.size(term(start)))
            for term in problem.likelihoods
        ]
        scale = float(max(sum(ndata), 1))
        # Numbers go to the jitted solvers as arrays, which are traced, so
        # that new values do not recompile.
        traced_scale, gtol = np.asarray(scale), np.asarray(gtol)
        limit = (
            max_steps
            if max_steps is not None
            else {"lm": 1000, "adam": 2000}.get(method, 20_000)
        )
        # what the last round reported, and the steps of all rounds so far
        parts = {"extra": {}, "rounds": [], "steps": 0}

        def solve(start, room):
            """One round from ``start``: ``(z, steps, converged, stop, grad_norm)``."""
            budget.start(limit)
            budget.offset = parts["steps"]
            if method == "lbfgsb":
                *out, extra = _lbfgsb(
                    problem,
                    start,
                    traced_scale,
                    room,
                    gtol,
                    lbfgs_memory,
                    budget,
                )
                if parts["extra"]:  # the counts of the earlier rounds add
                    old = parts["extra"]
                    extra = extra | {
                        k: old[k] + extra[k]
                        for k in ("nit", "restarts", "restart_reasons")
                    }
                    extra["undefined"] = old["undefined"] or extra["undefined"]
                parts["extra"] = extra
            elif method == "lm":
                out = (
                    *_lm(
                        problem,
                        start,
                        traced_scale,
                        room,
                        gtol,
                        cg_steps,
                        budget,
                    ),
                    None,
                )
            elif method == "lbfgs":
                *out, rounds = _lbfgs(
                    problem,
                    start,
                    traced_scale,
                    np.asarray(room),
                    gtol,
                    np.asarray(max_step_size),
                    _lbfgs_memory(lbfgs_memory, start),
                    budget,
                    precondition,
                )
                parts["rounds"] += rounds
            else:
                metric = None
                if precondition:
                    metric, stats = _metric(problem, start, traced_scale)
                    parts["rounds"].append(stats)
                *out, history = _adam_run(
                    problem,
                    start,
                    traced_scale,
                    (
                        learning_rate
                        if callable(learning_rate)
                        else np.asarray(learning_rate),
                        np.asarray(adam_eps),
                    ),
                    room,
                    (ftol_abs, ftol_window),
                    budget,
                    None if metric is None else metric.normalized(),
                    post_step,
                )
                if "history" in parts:
                    history = onp.concatenate([parts["history"], history])
                parts["history"] = history
                out.append(None)
            parts["steps"] += out[1]
            return tuple(out)

        z, steps, converged, stop, grad_norm = solve(z0, limit)
        certificate = None
        hook = next(
            (r.certify for r in problem.regularizers if hasattr(r, "certify")),
            None,
        )
        decided = None  # the certificate's verdict, if it was computed
        if certify and hook is not None:
            z, steps, converged, stop, grad_norm, certificate = _certified(
                (problem, asked, hook),
                solve,
                (z0, z, steps, converged, stop, grad_norm),
                (limit, traced_scale),
            )
            decided = None if certificate is None else certificate["certified"]
        # float32's tolerance floor is set by the starting gradient
        if decided is None and dtype == "float32" and method != "adam":
            z, steps, converged, stop, grad_norm = _refit(
                problem,
                solve,
                (z, steps, converged, stop, grad_norm),
                limit,
            )
        budget.close()  # before any warning, which would print through the bar
        z = _recentre(problem, z)
        model = problem.build(z)
        values = problem.constrain(z)
        loss, chi2, grad_norm = _summary(problem, z, traced_scale, grad_norm)
        loss = float(loss)
        converged, stop, stalled = _convergence(
            problem,
            z,
            (z0, traced_scale, gtol),
            # the certificate has decided, not Adam's gradient test
            (
                method if decided is None else None,
                converged,
                stop,
                loss,
                grad_norm,
            ),
        )
        # a softmax Image's pixels are being fitted
        softmax = isinstance(model, SourceModel) and any(
            prefix + "log_brightness" in problem.coordinate_keys
            for prefix, _ in _scene_images(model)
        )
        from .imaging import TSV, TV  # imaging imports this module

        tv = any(isinstance(r, (TV, TSV)) for r in problem.regularizers)
        hint = _UNIT_SUM_HINT if softmax and tv else ""
        _warn_verdict(
            converged,
            lambda: (
                _unconverged(
                    certificate, method, stop, steps, limit, dtype, time_limit
                )
                + hint
            ),
            softmax and dtype == "float32",
        )
        _warn_shrunk(
            _shrunk_image(model, problem.regularizers, problem.likelihoods)
        )
        chi2 = [float(c) for c in chi2]
        for i, (old, (new, _)) in enumerate(zip(originals, resolved)):
            if new is not old:  # report the direct χ², which cancels no terms
                chi2[len(problem.data) + i] = float(_direct_chi2(old, values))
        info = {
            "method": method,
            "converged": converged,
            "stop": stop,
            "steps": steps,
            "loss": loss,
            "chi2": chi2,
            "likelihood_forms": [form for _, form in resolved],
            "ndata": ndata,
            "chi2_red": sum(chi2) / scale,
            "grad_norm": float(grad_norm),
            **({"loss_history": parts["history"]} if method == "adam" else {}),
            "function_model": not isinstance(problem.model, SourceModel),
            "post_step": post_step is not None,
            "precondition": "diag"
            if precondition and method not in ("lm", "lbfgsb")
            else None,
            "precondition_rounds": parts["rounds"],
            **parts["extra"],
            "certificate": certificate,
            "at_bound": _at_bound(problem, values),
            "bound_stall": stalled,
            "derived": {
                k: onp.asarray(v)
                for term in problem.likelihoods
                if hasattr(term, "derived")
                for k, v in term.derived(values).items()
            },
        }
    ambient = "float64" if jax.config.jax_enable_x64 else "float32"
    return FitResult(
        cast_tree(model, ambient), cast_tree(values, ambient), info
    )


# deliberate: seconds between the exact loss and gradient norm a progress bar
# computes (each costs a forward pass or a gradient); a display rate, not a fit setting
_BAR_VALUES_EVERY = 1.0
# deliberate: the time a progress bar's chunk of steps aims for, so the bar
# moves about twice a second; a display rate, not a fit setting
_BAR_CHUNK_SECONDS = 0.5


class _Pace:
    """Steps per chunk: ``cap``, or for a bar from 1, doubling to ``_BAR_CHUNK_SECONDS`` a chunk.

    The first ``ignore`` chunks may compile: they are not timed and stay 1 step.
    """

    def __init__(self, cap, adaptive, ignore=0):
        self.cap, self.adaptive, self.ignore = int(cap), adaptive, ignore
        self.size = 1 if adaptive else self.cap
        self._began = 0.0

    def next(self, remaining):
        """The next chunk's length, at most ``remaining``; starts its clock."""
        self._began = time.monotonic()
        return min(self.size, remaining)

    def end(self, steps):
        """Note that the chunk took ``steps`` steps; call once its result is on the host."""
        if not self.adaptive or steps < 1:
            return
        if self.ignore:  # not timed, so not grown: a slow step stays one step
            self.ignore -= 1
            return
        size = 2 * self.size
        per_step = (time.monotonic() - self._began) / steps
        if per_step > 0:
            size = min(size, _BAR_CHUNK_SECONDS / per_step)
        self.size = max(1, min(self.cap, round(size)))


class _Budget:
    """The time limit and progress report of a fit (see ``fit``).

    The clock starts at the budget's creation. ``start`` opens the bar and ``close`` ends it.
    """

    def __init__(self, time_limit=None, progress=None):
        self.time_limit = time_limit
        self.wants_bar = progress is True
        self.progress = None if progress is True else progress or None
        self.began = time.monotonic()
        self._reported = None
        self._bar = None
        self._valued = -math.inf
        self.offset = 0  # steps of the rounds before, in a restarted fit

    @property
    def chunked(self):
        """Whether the optimizer must stop between chunks of steps."""
        return (
            self.time_limit is not None
            or self.progress is not None
            or self.wants_bar
        )

    def pace(self, cap, ignore=0):
        """The chunk lengths of a chunked loop: ``cap`` unless a bar is shown (see ``_Pace``)."""
        return _Pace(cap, self.wants_bar, ignore)

    def start(self, total):
        """Open the bar for ``total`` steps, if there is one."""
        if self.wants_bar and self._bar is None:
            self._bar = bar(total, "fit")
            self._valued = (
                time.monotonic()
            )  # a fit under a second has one report

    def close(self):
        """Close the bar; safe to repeat."""
        if self._bar is not None:
            self._bar.close()
            self._bar = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def check(self, steps, loss_and_gradient, loss=None, gradient=True):
        """Report progress after ``steps`` steps; whether time is up.

        ``loss_and_gradient()`` returns the loss and the gradient norm,
        and is called only to report them. A bar calls it at most once per
        ``_BAR_VALUES_EVERY`` s and shows ``loss`` (free to the caller) in
        between; ``gradient=False`` leaves the exact values to ``finish``.
        """
        elapsed = self._report(steps, loss_and_gradient, loss, gradient, False)
        return self.time_limit is not None and elapsed >= self.time_limit

    def finish(self, steps, loss_and_gradient, loss=None, gradient=True):
        """Report progress at ``steps`` unless just reported; return the elapsed time."""
        return self._report(steps, loss_and_gradient, loss, gradient, True)

    def _report(self, steps, loss_and_gradient, loss, gradient, final):
        steps += self.offset
        now = time.monotonic()
        elapsed = now - self.began
        if self.progress is not None and self._reported != steps:
            self._reported = steps
            value, grad_norm = loss_and_gradient()
            self.progress(
                {
                    "steps": steps,
                    "loss": value,
                    "grad_norm": grad_norm,
                    "elapsed": elapsed,
                }
            )
        elif self._bar is not None:
            shown = {} if loss is None else {"loss": loss}
            if final or (gradient and now - self._valued >= _BAR_VALUES_EVERY):
                self._valued = now
                value, grad_norm = loss_and_gradient()
                shown = {"loss": value, "|g|": grad_norm}
            self._bar.update_to(
                steps, **{k: v for k, v in shown.items() if math.isfinite(v)}
            )
        return elapsed


# A parameter is at a bound of its prior when it is within this fraction of
# the prior's range of one end, in the coordinate it is fitted in. This is a
# MAP position test; _sampling._BOUND_FRACTION (1e-2) instead counts the
# share of posterior samples in a band at the edge, so it is wider by design.
# deliberate: a reporting threshold, not a fit setting. 1e-3 of a uniform range
# is 6.9 units from the edge in logit, where a MAP pushed against a bound sits
# (the sigmoid is flat there); it is a convention, not tuned to any target.
_AT_BOUND = 1e-3


def _interval(prior, flat=True):
    """``(to_flat, low, high)``: the finite interval ``prior`` is bounded to.

    ``to_flat`` maps a value to the interval's coordinate (the flat coordinate
    when ``flat`` and the prior has one), or is ``None`` when the value is that
    coordinate. The result is ``None`` for unbounded priors, angle vectors, and
    tied terms.
    """
    if is_tied(prior) or is_angle_vector(prior):
        return None
    fc = _flat_coordinate(prior)
    if flat and fc is not None:
        to_flat, _, low, high = fc
    else:
        to_flat = None
        support = _base(prior).support
        low = getattr(support, "lower_bound", None)
        high = getattr(support, "upper_bound", None)
        if low is None or high is None:
            return None
    low, high = onp.asarray(low, float), onp.asarray(high, float)
    if not (onp.all(onp.isfinite(low)) and onp.all(onp.isfinite(high))):
        return None
    return to_flat, low, high


def _bound_fraction(prior, value, flat=True):
    """Where ``value`` lies in its prior's finite interval, as a fraction.

    Only genuine edges of the support count (in the flat coordinate when ``flat``,
    except at sphere coordinate poles); ``None`` for unbounded priors, angle
    vectors, and tied terms.
    """
    interval = _interval(prior, flat)
    if interval is None:
        return None
    to_flat, low, high = interval
    base = _base(prior)
    if to_flat is not None:
        value = to_flat(value)
    fraction = onp.asarray((onp.asarray(value, float) - low) / (high - low))
    poles = getattr(base, "_poles", None)
    if poles is not None:
        # An end at a coordinate pole (a float32 copy of pi/2 is off by ~1e-7
        # relative) is not a prior bound: no fraction there (NaN never
        # compares below or above a threshold).
        lo_pole = onp.isclose(onp.asarray(base.low, float), poles[0], 1e-6, 0)
        hi_pole = onp.isclose(onp.asarray(base.high, float), poles[1], 1e-6, 0)
        if onp.all(lo_pole & hi_pole):
            return None
        fraction = onp.where(
            lo_pole & (fraction < _AT_BOUND), onp.nan, fraction
        )
        fraction = onp.where(
            hi_pole & (fraction > 1 - _AT_BOUND), onp.nan, fraction
        )
    return fraction


# deliberate: poles of isotropic priors are not bounds; pinned by test_poles_of_isotropic_priors_are_not_prior_bounds
def _at_bound(problem, values):
    """The paths and noise sites within ``_AT_BOUND`` of a prior bound."""
    priors = dict(problem.priors)
    priors.update({site: p for site, (p, _, _) in problem.noise.items()})
    found = []
    for site, prior in priors.items():
        fraction = _bound_fraction(prior, values[site], problem.flat)
        if fraction is not None and onp.any(
            (fraction < _AT_BOUND) | (fraction > 1 - _AT_BOUND)
        ):
            found.append(site)
    return tuple(found)


def _certified(problems, solve, first, limits):
    """Rounds of ``solve`` (from the certificate's lift, if any) until certified,
    stalled or capped: ``(z, steps, converged, stop, grad_norm, verdict)``."""
    # ``first`` is the first round's start and outcome; each later round starts
    # a fresh solver from the last point, its tolerance relative to its own
    # gradient (design D-I 1.5). ``hook`` returns None where it cannot say. A
    # softmax pixel driven low has a vanishing gradient that no restart escapes,
    # so each starts from the verdict's ``lift`` (Bertsekas 1982) if that helps.
    problem, asked, hook = problems
    limit, scale = limits
    z0, z, steps, converged, stop, grad_norm = first
    loss = lambda x: float(_forward_summary(problem, x)[0])  # noqa: E731
    before, rounds, lifts, lifted, idle = None, 1, 0, False, set()
    known = None  # the verdict of a point already certified
    while True:
        # a diverged or failed solve has nothing to certify (and may hold NaN)
        verdict, known = known, None
        if verdict is None and stop not in ("non-finite", "failed"):
            verdict = hook(asked, z)
        if verdict is None or verdict["certified"] is None:  # cannot say
            return z, steps, converged, stop, grad_norm, verdict
        verdict["rounds"], verdict["lifts"] = rounds, lifts
        lift = verdict.pop("lift", None)
        if verdict[
            "certified"
        ]:  # even where a cap or a stall ended the solver
            return z, steps, True, None, grad_norm, verdict
        if verdict.pop("final", False):  # no lift or restart mends this
            if stop not in ("time", "non-finite", "failed"):
                stop = "limit" if steps >= limit else "stalled"
            return z, steps, False, stop, grad_norm, verdict
        after = loss(z)
        gain = ((loss(z0) if before is None else before) - after) / float(
            scale
        )
        stop = (
            stop
            if stop in ("time", "non-finite", "failed")
            else "limit"
            if steps >= limit
            else None
        )
        # A lifted and a plain start may each gain nothing (or NaN) once: the
        # lifted one then yields to the plain one, and both end the rounds
        idle = set() if gain > _RESTART_GAIN else idle | {lifted}
        moved = None if stop or lift is None or True in idle else lift(z, loss)
        if not (stop or moved is not None or False not in idle):
            stop = "stalled"
        if stop:
            return z, steps, False, stop, grad_norm, verdict
        before, kept, lifted = after, (z, grad_norm), moved is not None
        lifts = verdict["lifts"] = lifts + lifted
        z, more, converged, stop, grad_norm = solve(
            moved if lifted else z, limit - steps
        )
        steps, rounds = steps + more, rounds + 1
        verdict["rounds"] = rounds  # a dropped round counts too
        if (
            not loss(z) <= after
        ):  # a worse or undefined round: keep the last point
            ended = stop in ("time", "non-finite", "failed") or steps >= limit
            z, grad_norm = kept
            if lifted and not ended:  # the plain start is still to try
                converged, stop, known = False, None, verdict
                continue
            stop = (
                stop
                if stop in ("time", "non-finite", "failed")
                else "limit"
                if steps >= limit
                else "stalled"
            )
            return z, steps, False, stop, grad_norm, verdict


def _refit(problem, solve, first, limit):
    """Restart a converged ``float32`` fit from its end while the loss still
    falls: ``(z, steps, converged, stop, grad_norm)``."""
    z, steps, converged, stop, grad_norm = first
    if not converged:
        return first
    loss = float(_forward_summary(problem, z)[0])
    again, idle = max(steps, 1), False
    for _ in range(_REFIT_MAX):
        # the first run's steps, doubled after each gain: a round that cannot
        # meet float32's tolerance spends all it is given
        room = min(limit - steps, again)
        if room <= 0:
            return z, steps, False, "limit", grad_norm
        new, more, _, ended, norm = solve(z, room)
        steps += more
        gain = loss - float(_forward_summary(problem, new)[0])
        # a smaller gain is the last bit of the loss, not progress
        gained = gain > float(onp.finfo(onp.float32).eps) * abs(loss)
        if gain > 0:  # never true of a NaN
            z, grad_norm, loss = new, norm, loss - gain
        if ended == "time":
            return z, steps, False, ended, grad_norm
        # a round that used all its steps may only have been short of them
        if not gained and (idle or ended != "limit"):
            return z, steps, True, None, grad_norm
        idle, again = not gained, 2 * again if gained else again
    return z, steps, False, "stalled", grad_norm


# deliberate: fit is over the 120-line cap and the size gate bars growing it, so its convergence verdict (Adam's gradient test, non-finite loss, bound stall) lives here
def _convergence(problem, z, start, outcome):
    """``(converged, stop, stalled)`` of a finished fit.

    ``start`` is ``(z0, scale, gtol)`` and ``outcome`` the solver's ``(method,
    converged, stop)`` and the final loss and gradient norm.
    """
    z0, scale, gtol = start
    method, converged, stop, loss, grad_norm = outcome
    if method == "adam" and not converged:
        tolerance = _lm_tolerance(problem, z0, scale, gtol)
        converged = bool(float(grad_norm) <= float(tolerance))
        stop = None if converged else stop or "limit"
    if not math.isfinite(loss) and converged is not False:
        # E.g. LM or Adam ending on NaN parameters.
        converged, stop = False, "non-finite"
    stalled = ()
    if converged and _bounded_sites(problem):
        tolerance = _lm_tolerance(problem, z0, scale, gtol)
        stalled = _bound_stall(problem, z, scale, tolerance)
        if stalled:
            converged, stop = False, "bound"
    return converged, stop, stalled


# A coordinate fitted through a sigmoid (the bounded-to-unbounded map) has
# its gradient scaled by dt/dz = t (1 - t) for t its fraction of the prior's
# range, at most 1/4: it vanishes towards a bound. A fit that ended with the
# gradient in z below its tolerance therefore has a gradient in t of at most
# tolerance / (t (1 - t)), which is no less than 4 times the tolerance (the
# midpoint's). ``_bound_stall`` allows that 4 times and looks only within
# ``_AT_BOUND`` of an end: further in, the gradient in t of a converged fit
# can exceed it for the same reason, with the optimum short of the end.
_SIGMOID_SLOPE = 4.0

# deliberate: the closest to an end, as a fraction of the range, where the
# bound check is evaluated. A long step can saturate the sigmoid, leaving
# dt/dz = 0 exactly and hiding the gradient; at 1e-6 the slope is resolved
# in float32, and the point is still well inside ``_AT_BOUND``.
_SATURATED = 1e-6


def _bounded_sites(problem):
    """``{site: (prior, interval)}`` of the fitted parameters and error terms
    with a finite interval (none for a boxed problem, which projects itself)."""
    if problem.boxed:
        return {}
    priors = dict(problem.priors)
    priors.update({site: p for site, (p, _, _) in problem.noise.items()})
    found = {}
    for site, prior in priors.items():
        interval = _interval(prior, problem.flat)
        if interval is not None:
            found[site] = (prior, interval)
    return found


def _bound_stall(problem, z, scale, tolerance):
    """The sites at a prior bound with the loss still falling inward.

    ``z`` is a fit's result and ``tolerance`` its gradient tolerance. With ``t``
    a parameter's fraction of its prior's range (in the flat coordinate, when
    it has one) and ``g`` the gradient of the loss per data point in ``t``, a
    site within ``_AT_BOUND`` of an end is a constrained stationary point only
    if the bound's multiplier is not negative: ``g >= 0`` at the lower end,
    ``g <= 0`` at the upper. It fails when ``g`` points inward by more than
    ``_SIGMOID_SLOPE`` times ``tolerance``. A gradient pointing outward is a
    genuine optimum at the bound, however far from it the fit stopped. The
    test in ``z`` cannot see this: ``dt/dz`` shrinks towards a bound as fast as
    the distance to it.

    Source: [Nocedal & Wright (2006)](../references.md#nocedal2006), eq. 12.34 (KKT).
    """
    sites = _bounded_sites(problem)
    if not sites:
        return ()  # no full-model gradient for an unbounded fit
    end = math.log((1.0 - _SATURATED) / _SATURATED)
    inner = {**z, **{site: np.clip(z[site], -end, end) for site in sites}}
    gradient, at_inner = (_gradient(problem, v, scale) for v in (z, inner))
    stalled = []
    for site, (prior, (_, low, high)) in sites.items():
        bijection = problem.bijection(prior)
        to_interval = (
            bijection.interval
            if problem._in_flat_coordinate(prior)
            else bijection
        )
        t, slope = jax.jvp(
            lambda zk: (to_interval(zk) - low) / (high - low),
            (inner[site],),
            (np.ones_like(inner[site]),),
        )
        # Only a moved coordinate takes the gradient at the moved point: the
        # move of a neighbour would change the gradient of the others.
        g = np.where(inner[site] == z[site], gradient[site], at_inner[site])
        t, slope, g = (onp.asarray(a, float) for a in (t, slope, g))
        with onp.errstate(divide="ignore", invalid="ignore"):
            g = onp.where(slope > 0, g / slope, 0.0)
        inward = onp.where(t < 0.5, -g, g)
        # Every end, the poles of isotropic priors too: a step saturates
        # there as well, and at a true optimum g points outward.
        at_end = onp.minimum(t, 1 - t) < _AT_BOUND
        if onp.any(at_end & (inward > _SIGMOID_SLOPE * float(tolerance))):
            stalled.append(site)
    return tuple(stalled)


# The one size limit for dense n × n matrices. Above this many coordinates
# ``gauss_newton_mass`` returns a diagonal mass (and no condition number), and
# ``svi.variational`` refuses the dense guides: n² entries are 134 MB in
# float64 here, and a 128² image (n = 16384) would be 2 GB, 256² 34 GB.
_DENSE_MASS_MAX = 4096


def _check_dense_size(n, what, hint=""):
    """Raise ``ValueError`` if ``what`` would need a dense n × n matrix."""
    if n > _DENSE_MASS_MAX:
        raise ValueError(
            f"{what} needs a dense {n} × {n} matrix ({n * n:.1e} entries), "
            f"more than the {_DENSE_MASS_MAX} coordinates virgil allows."
            + (f" {hint}" if hint else "")
        )


# P is floored at this fraction of its largest entry in the Woodbury branch,
# so that W = P^-½ is finite (it can be zero at run time). The floor is
# relative to the tightest prior, so it is not invariant to rescaling one
# coordinate's units: it only acts on a coordinate whose prior is over 1e6
# times wider (in standard deviation) than the tightest, i.e. one whose
# covariance is set by JᵀJ. 1e-12 keeps W ≤ 1e6/√largest, with ~4 digits of
# float64 (eps 2e-16) to spare; float32 has no such margin.
# deliberate: a numerical guard against division by zero, not a model choice
_P_FLOOR = 1e-12


def gauss_newton_mass(
    model,
    priors,
    data,
    values,
    *,
    likelihoods=(),
    noise=None,
    flat_coordinates=False,
):
    """A NUTS mass matrix from the Gauss–Newton curvature at a fit.

    Near the maximum a posteriori the posterior is close to a Gaussian with
    precision F = JᵀJ + diag(P) in numpyro's unconstrained coordinates; its
    inverse is the mass matrix. See [the Gauss–Newton mass matrix](../gauss_newton_mass.md)
    for the construction and [when not to use it](../gauss_newton_mass.md#when-not-to-use-it).
    Use it at fixed field hyperparameters, with every sampled parameter in
    ``priors``. Above 4096 coordinates the mass is diagonal, with a ``UserWarning``.

    Parameters
    ----------
    model, priors, data, likelihoods, noise
        As for [`fit`][virgil.fitting.fit]. Priors must be elementwise
        (a ``MultivariateNormal`` or ``Dirichlet`` raises ``NoLeastSquaresForm``).
    values : dict
        Where to take the curvature, normally ``fit(...).values`` (model's own parameters).
    flat_coordinates : bool, optional
        Pass the value given to ``numpyro_model``; see
        [common arguments](../common_arguments.md#flat_coordinates).

    Returns
    -------
    GaussNewtonMass
        Keyword arguments for ``numpyro.infer.NUTS``; ``condition`` is the
        correlation matrix's condition number (``None`` if diagonal; above 1e10
        the matrix is unreliable).

    Raises
    ------
    SingularCurvature
        If a direction is fixed by neither the data nor a proper prior, or the
        matrix is not positive definite.

    Examples
    --------
    >>> result = fit(scene, priors, data)  # doctest: +SKIP
    >>> kernel = NUTS(numpyro_model(result.model, priors, data),
    ...               init_strategy=init_to_value(values=result.values),
    ...               **gauss_newton_mass(scene, priors, data, result.values))  # doctest: +SKIP
    """
    with run_in("float64"):
        # The curvature is taken in the unconstrained coordinates NUTS
        # samples: numpyro_model's, flat or not as it is told.
        problem = cast_tree(
            _Objective(
                model,
                priors,
                data,
                noise=noise,
                likelihoods=likelihoods,
                flat=flat_coordinates,
            ),
            "float64",
        )
        z = problem.init(cast_tree(values, "float64"))
        n = sum(np.size(z[k]) for k in problem.coordinate_keys)
        dense = n <= _DENSE_MASS_MAX
        covariance, ok, condition = _gauss_newton_covariance(problem, z, dense)
    if not ok:
        raise SingularCurvature(
            "The Gauss–Newton curvature is singular: a direction is "
            "constrained by neither the data nor a proper prior (an "
            "ImproperUniform or flat-in-coordinate parameter the data do "
            "not fix), or the matrix is not positive definite."
        )
    sites = problem.coordinate_sites
    if not dense:
        warnings.warn(
            f"The Gauss–Newton mass has {n} coordinates, more than "
            f"{_DENSE_MASS_MAX}: returning its diagonal, not the dense "
            "matrix, which would need n² entries.",
            UserWarning,
            stacklevel=external_stacklevel(),
        )
    out = GaussNewtonMass(
        inverse_mass_matrix={sites: covariance},
        dense_mass=[sites] if dense else [],
        adapt_mass_matrix=False,  # deliberate: a covariance from a few hundred draws in thousands of dimensions is far worse
    )
    out.flat_coordinates = bool(flat_coordinates)
    out.condition = condition
    return out


def _gauss_newton_covariance(problem, z, dense=True):
    """F⁻¹ for F = JᵀJ + diag(P) over the flat coordinates of ``problem``.

    Returns ``(covariance, ok, condition)``: the covariance (its diagonal if
    ``dense`` is false), whether it is positive definite and finite, and the
    condition number of its correlation matrix (``None`` unless ``dense``).
    """
    covariance, ok = _covariance(problem, z, dense)
    covariance, ok = onp.asarray(covariance), bool(ok)
    if not dense:
        return covariance, ok, None
    # condition number of the covariance scaled to unit diagonal
    diagonal = onp.diag(covariance)
    if not (onp.all(onp.isfinite(covariance)) and onp.all(diagonal > 0)):
        return covariance, ok, onp.inf
    scale = onp.sqrt(diagonal)
    correlation = covariance / onp.outer(scale, scale)
    eigenvalues = onp.linalg.eigvalsh(0.5 * (correlation + correlation.T))
    if eigenvalues[0] <= 0.0:
        return covariance, ok, onp.inf
    return covariance, ok, float(eigenvalues[-1] / eigenvalues[0])


@eqx.filter_jit
# deliberate: jit boundary, compiled once per problem structure
def _covariance(problem, z, dense):
    """``(covariance, ok)`` of ``_gauss_newton_covariance``, from J and P.

    Cholesky of F = JᵀJ + diag(P) with at least as many rows as coordinates,
    otherwise a Woodbury inverse of the size of the rows; positive definiteness is
    checked on the covariance itself. See ``design/fitting_internals.md``.
    """
    flat, unravel = problem.ravel(z)
    n = flat.size

    def rows(x):
        return problem.curvature_rows(unravel(x))

    n_rows = jax.eval_shape(rows, flat).size
    p = problem.curvature_diag(z, True)
    zero = problem.curvature_zero(z, True)
    # Forward mode costs a pass per coordinate, reverse a pass per row.
    # The diagonal alone (no dense matrix) never needs the Jacobian itself.
    diagonal_only = not dense and n_rows >= n
    jac = None
    if not diagonal_only:
        jac = (jax.jacfwd if n_rows >= n else jax.jacrev)(rows)(flat)
    if n_rows >= n:
        if dense:
            factor = jax.scipy.linalg.cho_factor(jac.T @ jac + np.diag(p))
            covariance = jax.scipy.linalg.cho_solve(factor, np.eye(n))
            ok_factor = np.all(np.isfinite(factor[0]))
        else:
            # Never forming n × n: every coordinate must be constrained,
            # which a diagonal mass can check (not a rank deficiency).
            diagonal = _gn_diagonal(rows, flat, None) + p
            covariance = 1.0 / diagonal
            ok_factor = np.all(diagonal > 0)
    else:
        zero_np = onp.asarray(zero)
        largest = np.max(np.where(zero_np, 0.0, p), initial=0.0)
        floor = _P_FLOOR * np.where(largest > 0.0, largest, 1.0)
        w = 1.0 / np.sqrt(np.where(zero_np, 1.0, np.maximum(p, floor)))
        k = jac * w
        inner = jax.scipy.linalg.cho_factor(np.eye(n_rows) + k @ k.T)
        ok_factor = np.all(np.isfinite(inner[0]))
        flats = onp.flatnonzero(zero_np)
        if dense:
            shrink = k.T @ jax.scipy.linalg.cho_solve(inner, k)
            a_inv = w[:, None] * (np.eye(n) - shrink) * w[None, :]
            covariance = a_inv
            if flats.size:
                columns = a_inv[:, flats]
                schur = jax.scipy.linalg.cho_factor(
                    np.eye(flats.size) - columns[flats]
                )
                covariance = a_inv + columns @ jax.scipy.linalg.cho_solve(
                    schur, columns.T
                )
                ok_factor = ok_factor & np.all(np.isfinite(schur[0]))
        else:
            # The diagonal of the same expression, never forming n × n:
            # with Y = L⁻¹K and I + KKᵀ = LLᵀ, a_inv = W (I - YᵀY) W.
            # (cho_factor gives the upper factor U, I + KKᵀ = UᵀU, so L = Uᵀ.)
            y = jax.scipy.linalg.solve_triangular(
                inner[0], k, trans="T", lower=inner[1]
            )
            covariance = w**2 * (1.0 - np.sum(y**2, axis=0))
            if flats.size:
                e = (
                    np.zeros((n, flats.size))
                    .at[flats, np.arange(flats.size)]
                    .set(1.0)
                )
                columns = w[:, None] * (e - y.T @ y[:, flats])
                columns = columns * w[flats][None, :]
                schur = jax.scipy.linalg.cho_factor(
                    np.eye(flats.size) - columns[flats]
                )
                solved = jax.scipy.linalg.cho_solve(schur, columns.T)
                covariance = covariance + np.sum(columns * solved.T, axis=1)
                ok_factor = ok_factor & np.all(np.isfinite(schur[0]))
    finite = np.all(np.isfinite(covariance))
    if dense:
        covariance = 0.5 * (covariance + covariance.T)
        chol = np.linalg.cholesky(covariance)
        positive = np.all(np.isfinite(chol)) & np.all(np.diag(chol) > 0)
    else:
        positive = np.all(covariance > 0)
    return covariance, ok_factor & finite & positive


# The solvers below are jitted at module level, with the problem as an
# argument, so that repeated fits of problems with the same structure (an
# L-curve, a grid of hyperparameters, a fit per dataset) reuse one
# compilation. A function defined inside the call would be a new function
# each time and recompile.


@eqx.filter_jit
def _forward_summary(problem, z):
    """The loss and each dataset's chi-squared (with inflated errors) at ``z``.

    Forward only: it does not differentiate the model.
    """
    values = problem.constrain(z)
    residuals = problem.data_residuals(problem.build(z), values)
    chi2 = [np.sum(r**2) for r in residuals]
    for term in problem.likelihoods:
        if _scalar(term):
            chi2.append(term.chi2_and_log_norm(values)[0] + term.chi2_constant)
        else:
            chi2.append(np.sum(term(values) ** 2))
    return problem.loss(z) + problem.loss_constant, chi2


@eqx.filter_jit
# deliberate: jit boundary, compiled once per term shape
def _direct_chi2(term, values):
    """χ² of a residual term, compiled once per shape."""
    return np.sum(term(values) ** 2)


@eqx.filter_jit
def _gradient(problem, z, scale):
    """The loss-per-data-point gradient at ``z``."""
    return jax.grad(_scaled_loss(problem, scale))(z)


def _gradient_norm(problem, z, scale):
    """The largest component of the loss-per-data-point gradient at ``z``."""
    return _largest(_gradient(problem, z, scale))


def _summary(problem, z, scale, grad_norm=None):
    """The loss, each dataset's chi-squared and the gradient norm at ``z``, as
    reported in ``FitResult.info``.

    ``grad_norm`` is the gradient norm if the optimizer already holds it (L-BFGS
    does, in its loop's carry). Left as ``None`` (LM, Adam), it is computed by
    differentiating the whole model, which is costly to compile.
    """
    loss, chi2 = _forward_summary(problem, z)
    if grad_norm is None:
        grad_norm = _gradient_norm(problem, z, scale)
    return loss, chi2, grad_norm


def _loss_and_gradient(problem, z, scale, grad_norm=None):
    """The loss and gradient norm at ``z``, as ``_summary`` reports them."""
    loss, _, grad_norm = _summary(problem, z, scale, grad_norm)
    return float(loss), float(grad_norm)


def _largest(tree):
    """The largest absolute value in a pytree of arrays.

    Concrete arrays are reduced in NumPy on the host (no XLA compile);
    traced ones with ``jax.numpy``, where a NaN anywhere gives NaN: on the CPU
    in jax 0.10.2 to 0.11.2 ``jnp.max`` of 4096 or more values with a NaN
    returns ``-inf``, which would pass ``gradient <= tolerance``.
    """
    leaves = jax.tree.leaves(tree)
    if any(isinstance(x, jax.core.Tracer) for x in leaves):
        tops = np.stack(
            [
                np.where(np.any(np.isnan(x)), np.nan, np.max(np.abs(x)))
                for x in leaves
            ]
        )
        return np.where(np.any(np.isnan(tops)), np.nan, np.max(tops))
    return onp.max([onp.max(onp.abs(onp.asarray(x))) for x in leaves])


def _scaled_loss(problem, scale):
    return lambda z: problem.loss(z) / scale


def _tolerance(gradient, gtol):
    """The gradient tolerance of LM and L-BFGS, from the starting gradient.

    Relative to the starting gradient, not absolute: ``gtol``, or 1/1000 of the
    starting gradient's largest component if smaller, but no less than √eps
    times it, nor below ``1e-6 * gtol``, so the same fit started elsewhere can
    stop at a different gradient. See ``design/fitting_internals.md``.
    """
    largest = _largest(gradient)
    xp = onp if isinstance(largest, onp.generic) else np
    floor = xp.sqrt(xp.finfo(largest.dtype).eps) * largest
    # Both floors scale with the starting gradient, which at an exact,
    # zero-residual optimum is itself rounding noise; 1e-6 * gtol keeps
    # such a start reachable (converged at once).
    return xp.maximum(
        xp.minimum(gtol, 1e-3 * largest), xp.maximum(floor, 1e-6 * gtol)
    )


class _DescentTrustRegion(optx.ClassicalTrustRegion):
    """optimistix's trust region, also rejecting any step that raises the loss
    (optimistix accepts one when its predicted reduction is positive)."""

    def step(self, first_step, y, y_eval, f_info, f_eval_info, state):
        step_size, accept, result, new_state = super().step(
            first_step, y, y_eval, f_info, f_eval_info, state
        )
        worse = f_eval_info.as_min() > f_info.as_min()
        reject = worse & ~first_step
        shrunk = state.step_size * self.low_constant
        new_size = np.where(reject, shrunk, step_size)
        new_state = eqx.tree_at(lambda s: s.step_size, new_state, new_size)
        return new_size, accept & ~reject, result, new_state


class _GradientStoppedLM(optx.LevenbergMarquardt):
    """Levenberg-Marquardt that stops when the gradient of the loss is small, like the
    L-BFGS path (optimistix's own tests pass at once from a warm start, or never for
    pixels drifting to -inf). ``_lm_loop`` applies the step bound.
    """

    tolerance: jax.Array

    def __init__(self, tolerance, linear_solver):
        super().__init__(rtol=0.0, atol=0.0, linear_solver=linear_solver)
        self.search = _DescentTrustRegion()
        self.tolerance = tolerance

    def terminate(self, fn, y, args, options, state, tags):
        problem, scale, _ = args
        gradient = jax.grad(_scaled_loss(problem, scale))(y)
        converged = _largest(gradient) <= self.tolerance
        return converged, optx.RESULTS.successful


# deliberate: optx callback and test seam
def _lm_residuals(z, args):
    problem, scale, masks = args
    rows = problem.residuals(z) / np.sqrt(scale)
    # One residual per gauge block, the log total flux ``Σ exp(x)``: it turns the
    # constant null direction of the data's Jacobian (a QR solve steps along it
    # by rounding noise) into a well-conditioned one held at 0, where
    # ``_recentre`` puts it. The loss and the stopping test do not see it.
    gauge = [_log_flux(mask, z[key])[None] for key, mask in masks.items()]
    return np.concatenate([rows, np.zeros(0)] + gauge)


@eqx.filter_jit
# deliberate: jit boundary, compiled once per problem structure
def _lm_tolerance(problem, z0, scale, gtol):
    return _tolerance(_gradient(problem, z0, scale), gtol)


# Up to this many unconstrained coordinates, LM's inner solve is a dense QR
# of the Jacobian, which costs one Jacobian-vector product per coordinate.
# deliberate: a cost threshold (≤200 products and a dense QR per step), not
# swept; above it the CG normal equations run for ``cg_steps`` steps.
_DENSE_LM = 200


# Steps per chunk when fit has a time limit or reports progress: LM steps
# (a Jacobian and a solve each) cost far more than L-BFGS steps.
# deliberate: the granularity of the time limit and progress reports only, not
# swept; chunks carry the solver state, so the path does not depend on it.
_LM_CHUNK = 50
_LBFGS_CHUNK = 200
# L-BFGS restarts after this many steps without converging, while a round
# still gains more than _RESTART_GAIN in the loss per data point.
# deliberate: restarts refresh the preconditioner diagonal (design/
# fit_preconditioning.md); the 2000-step round was used in its sweeps, which
# did not vary it. 1e-7 per point is a convention for "no further gain", not
# swept.
_LBFGS_ROUND = 2000
_RESTART_GAIN = 1e-7
# L-BFGS-B restarts (fresh memory) after an early stall at most this many
# times (NaN restarts are uncapped, as before): a budget cap, not a tolerance
# (#701).
# deliberate: each restart costs a few evaluations at a true noise-floor stall,
# so the cap bounds that waste; 5 is a budget convention, not swept.
_RESTART_MAX = 5
# float32 refits of "lm" and "lbfgs" (`_refit`), each twice as long as the one
# before after a gain.
# deliberate: 5 left 8 of 100 faint-companion LM fits reporting "stalled"; with
# 8 all converged. A budget cap, also bounded by max_steps.
_REFIT_MAX = 8


def _lm_fn(z, args):
    return _lm_residuals(z, args), None


def _lm_terminate(solver, y, args, state):
    """``(converged, finite)`` at ``y``, the test optimistix's loop makes."""
    converged, _ = solver.terminate(_lm_fn, y, args, {}, state, frozenset())
    finite = jax.tree.reduce(
        np.logical_and, jax.tree.map(lambda a: np.all(np.isfinite(a)), y)
    )
    return converged, finite


def _lm_init(solver, y, args):
    """LM's state at ``y`` before any step."""
    f_struct, _ = eqx.filter_eval_shape(_lm_fn, y, args)
    return solver.init(_lm_fn, y, args, {}, f_struct, None, frozenset())


@eqx.filter_jit
def _lm_start(problem, z0, scale, masks, tolerance, linear_solver):
    """``_lm_loop``'s carry at ``z0``, before any step."""
    solver = _GradientStoppedLM(tolerance, linear_solver)
    args = (problem, scale, masks)
    state = _lm_init(solver, z0, args)
    converged, finite = _lm_terminate(solver, z0, args, state)
    leaves = jax.tree.leaves(eqx.filter(state, eqx.is_array))
    return z0, np.asarray(0), leaves, converged, finite


@eqx.filter_jit
def _lm_loop(problem, carry, scale, masks, tolerance, linear_solver, stop_at):
    """LM steps from ``carry`` until step ``stop_at``, convergence, or a
    non-finite point.

    ``carry`` is ``(z, count, state, converged, finite)``, with the solver state
    (its damping included) as a flat list of arrays, so that a chunked fit
    resumes where it stopped; its static part (the Jacobian's trace) is rebuilt
    here, which keeps one compile for every chunk. The loop is the one
    ``optx.least_squares`` runs, with a traced step bound.
    """
    solver = _GradientStoppedLM(tolerance, linear_solver)
    args = (problem, scale, masks)
    y, count, leaves, converged, finite = carry
    dynamic, static = eqx.partition(_lm_init(solver, y, args), eqx.is_array)
    dynamic = jax.tree.unflatten(jax.tree.structure(dynamic), leaves)

    def keep_going(carry):
        _, count, _, converged, finite = carry
        return ~converged & finite & (count < stop_at)

    def step(carry):
        y, count, dynamic, _, _ = carry
        state = eqx.combine(static, dynamic)
        new_y, state, _ = solver.step(_lm_fn, y, args, {}, state, frozenset())
        # As optimistix does: the step's start point, with the new state.
        converged, finite = _lm_terminate(solver, y, args, state)
        dynamic = eqx.filter(state, eqx.is_array)
        return new_y, count + 1, dynamic, converged, finite

    y, count, dynamic, converged, finite = jax.lax.while_loop(
        keep_going, step, (y, count, dynamic, converged, finite)
    )
    return y, count, jax.tree.leaves(dynamic), converged, finite


def _lm(problem, z0, scale, max_steps, gtol, cg_steps, budget):
    """Levenberg–Marquardt, returning ``(z, steps, converged, stop)``.

    With a time limit or progress report (``budget.chunked``), the loop runs
    ``_LM_CHUNK`` steps per call, carrying the whole solver state, so the path
    is the unchunked one.
    """
    tolerance = _lm_tolerance(problem, z0, scale, gtol)
    # QR for a few coordinates, else CG on the normal equations, run for
    # exactly ``cg_steps`` steps (no more than the number of coordinates).
    n = sum(int(np.size(x)) for x in jax.tree.leaves(z0))
    if n <= _DENSE_LM:
        linear_solver = lx.QR()
    else:
        linear_solver = lx.Normal(
            lx.CG(rtol=0.0, atol=0.0, max_steps=min(cg_steps, n))
        )
    chunk = _LM_CHUNK if budget.chunked else max_steps
    fixed = (scale, _gauge_masks(problem), tolerance, linear_solver)
    carry = _lm_start(problem, z0, *fixed)
    while True:
        stop_at = np.asarray(min(int(carry[1]) + chunk, max_steps))
        carry = _lm_loop(problem, carry, *fixed, stop_at)
        y, steps, _, converged, finite = carry
        steps, converged, finite = int(steps), bool(converged), bool(finite)
        # Recentred for the report and result only: the loop carries y.
        z = _recentre(problem, y)
        if not finite or converged or steps >= max_steps:
            break
        if budget.check(steps, lambda: _loss_and_gradient(problem, z, scale)):
            return z, steps, False, "time"
    budget.finish(steps, lambda: _loss_and_gradient(problem, z, scale))
    if not finite:
        return z, steps, False, "failed"
    if converged:
        return z, steps, True, None
    return z, steps, False, "limit"


# L-BFGS keeps 2 * memory vectors of the problem's size.
# deliberate: the default memory 100 is cut to a 1 GiB history (above 6.7e5
# float64 coordinates), never below 5; the sweep behind 100 is in
# design/fit_preconditioning.md.
_LBFGS_BYTES = 2**30
_LBFGS_MEMORY = 100
_LBFGS_MIN_MEMORY = 5


# deliberate: history length 100 capped at 1 GiB by the widest leaf; pinned by the two test_the_lbfgs_history_* tests
def _lbfgs_memory(memory, z):
    """``memory`` if given, else 100 cut so that the tree ``z`` fits the budget."""
    if memory is not None:
        return int(memory)
    leaves = jax.tree.leaves(z)
    n = sum(int(leaf.size) for leaf in leaves)
    if n == 0:
        return _LBFGS_MEMORY
    itemsize = max(leaf.dtype.itemsize for leaf in leaves)
    cut = max(_LBFGS_MIN_MEMORY, _LBFGS_BYTES // (2 * n * itemsize))
    if cut < _LBFGS_MEMORY:
        warnings.warn(
            f"L-BFGS history cut to {cut} steps to stay under 1 GiB for {n} "
            "coordinates; pass lbfgs_memory to choose.",
            UserWarning,
            stacklevel=external_stacklevel(),
        )
    return min(_LBFGS_MEMORY, cut)


# Up to this many coordinates the Gauss–Newton diagonal is exact (one
# Jacobian-vector product each); above, it is estimated from _DIAG_PROBES probes.
_EXACT_DIAG = 1024
_DIAG_PROBES = 16
# When probing, every coordinate block of at most this size is still exact.
# deliberate: a small nuisance block (gain, offset, flux, position) gets its probe
# noise from cross-terms with every image pixel, so it is noisiest where its scale
# matters; exact entries cost one JVP each, cheap for a block this small. It
# shapes the preconditioner only, not the objective.
_EXACT_BLOCK = 64
# Exact columns run in vectorized chunks of this many; probes stay sequential,
# as each holds a full vjp or hvp in memory.
# deliberate: 16 columns per chunk is the batch size of h-greer/hubble precond.py;
# a column is one jvp, so the chunk's memory is that of 16 jvps, small beside the
# images that need probing.
_MAP_BATCH = 16
# A coordinate's curvature is floored at this fraction of its block's largest.
# deliberate: chosen from a sweep over 1e-3…1e-12 in design/fit_preconditioning.md
# ("Floor"): 1e-3 was the only floor at which every weight converged on both
# the AMI 32² and VLTI-like 41² images; ≤1e-6 let dead pixels stall the line
# search. It shapes the preconditioner only, not the objective.
_DIAG_FLOOR = 1e-3


# ``eager=True`` (the convergence certificate) maps outside a ``jit``: primitives
# are then cached by shape, whereas a ``lax.map`` of a fresh closure compiles
# again on every call, and so on every image fit. Probes stay one at a time,
# as each holds a full vjp or hvp in memory; columns go in chunks as before.
def _map(fn, xs, eager=False):
    """``lax.map`` of the column function ``fn`` over ``xs`` in chunks of ``_MAP_BATCH``."""
    if not eager:
        return jax.lax.map(fn, xs, batch_size=min(_MAP_BATCH, len(xs)))
    if len(xs) == 0:
        return jax.vmap(fn)(xs)
    return np.concatenate(
        [
            jax.vmap(fn)(xs[i : i + _MAP_BATCH])
            for i in range(0, len(xs), _MAP_BATCH)
        ]
    )


def _lmap(fn, keys, eager):
    """``lax.map`` of ``fn`` over ``keys`` one at a time, eagerly or not."""
    if not eager:
        return jax.lax.map(fn, keys)
    return np.stack([fn(k) for k in keys])


def _with_exact(estimate, exact, entry, eager=False):
    """``estimate`` with its entries at the NumPy indices ``exact`` replaced by
    ``entry`` mapped over them."""
    if exact is None or len(exact) == 0:
        return estimate
    return estimate.at[exact].set(_map(entry, np.asarray(exact), eager))


def _one_hot(i, n, dtype):
    # Built from the traced index: a constant tangent lets XLA fold through the jvp.
    return jax.nn.one_hot(i, n, dtype=dtype)


# Source: batched one-hot maps and small-block exact entries follow
# h-greer/hubble precond.py (coron branch), https://github.com/h-greer/hubble
def _gn_diagonal(rows, x, probes, key=None, exact=None, eager=False):
    """The diagonal of JᵀJ for the rows ``rows(x)``: exact (``probes=None``),
    or the mean of ``(Jᵀu)²`` over Rademacher ``u`` (±1) in row space, whose
    mean is the diagonal and which is never negative; for a diagonal J it is
    exact. When probing, the coordinates ``exact`` (NumPy indices) are exact."""
    n = x.size
    m = jax.eval_shape(rows, x).size
    if m == 0:
        return np.zeros(n, x.dtype)

    def column(i):
        e = _one_hot(i, n, x.dtype)
        return np.sum(jax.jvp(rows, (x,), (e,))[1] ** 2)

    if probes is None and n <= m:
        return _map(column, np.arange(n), eager)
    _, pull = jax.vjp(rows, x)
    if probes is None:

        def add(total, i):
            return total + pull(np.zeros(m, x.dtype).at[i].set(1.0))[
                0
            ] ** 2, None

        if eager:
            total = np.zeros(n, x.dtype)
            for i in range(m):
                total = add(total, i)[0]
            return total
        return jax.lax.scan(add, np.zeros(n, x.dtype), np.arange(m))[0]

    def squared(key):
        return pull(jax.random.rademacher(key, (m,), x.dtype))[0] ** 2

    keys = jax.random.split(jax.random.fold_in(key, 0), probes)
    return _with_exact(
        np.mean(_lmap(squared, keys, eager), axis=0), exact, column, eager
    )


# deliberate: Hutchinson estimate of the Hessian diagonal (mean of v*Hv over Rademacher v), exact by unit vectors when probes is None
def _hessian_diagonal(f, x, probes, key=None, exact=None, eager=False):
    """The diagonal of the Hessian of ``f`` at ``x``: exact (``probes=None``) or
    the mean of ``v ⊙ Hv`` over Rademacher ``v``, with the coordinates
    ``exact`` (NumPy indices) exact."""
    n = x.size
    grad = jax.grad(f)

    def product(v):
        return jax.jvp(grad, (x,), (v,))[1]

    def entry(i):
        return product(_one_hot(i, n, x.dtype))[i]

    if probes is None:
        return _map(entry, np.arange(n), eager)

    def estimate(key):
        v = jax.random.rademacher(key, (n,), x.dtype)
        return v * product(v)

    keys = jax.random.split(jax.random.fold_in(key, 1), probes)
    return _with_exact(
        np.mean(_lmap(estimate, keys, eager), axis=0), exact, entry, eager
    )


# deliberate: Gauss-Newton curvature JtHJ of a loss quadratic in its parameters, by linearize and Rademacher probes or exact unit vectors
def _gn_params_diagonal(
    params, loss, x, probes, key=None, exact=None, eager=False
):
    """The diagonal of JᵀHJ, J the Jacobian of ``params(x)`` and H the Hessian
    of ``loss`` at ``params(x)``: the Gauss–Newton curvature of a loss that is
    quadratic in its parameters. Exact (``probes=None``) or the mean of
    ``u ⊙ JᵀHJu`` over Rademacher ``u``, with the coordinates ``exact`` (NumPy
    indices) exact."""
    n = x.size
    theta, push = jax.linearize(params, x)
    grad = jax.grad(loss)

    def product(v):
        return jax.jvp(grad, (theta,), (v,))[1]

    def entry(i):
        v = push(_one_hot(i, n, x.dtype))
        leaves = jax.tree.leaves(jax.tree.map(np.vdot, v, product(v)))
        return np.real(sum(leaves))

    if probes is None:
        return _map(entry, np.arange(n), eager)
    pull = jax.linear_transpose(push, x)

    def estimate(key):
        u = jax.random.rademacher(key, (n,), x.dtype)
        return u * pull(product(push(u)))[0]

    keys = jax.random.split(jax.random.fold_in(key, 2), probes)
    return _with_exact(
        np.mean(_lmap(estimate, keys, eager), axis=0), exact, entry, eager
    )


@eqx.filter_jit
def _fisher_diagonal(problem, z, probes, round=0):
    """The diagonal of the Gauss–Newton curvature of ``problem.loss`` at ``z``,
    over the flat coordinates: JᵀJ of the data and likelihood rows, the
    curvature of the priors, the Hessian diagonal of the regularizers (floored
    at zero, as for ``gauss_newton_mass``) and, for scalar-χ² terms, JᵀHJ through
    their ``curvature_params`` (also floored). A regularizer with
    ``metric_rows`` (maximum entropy) adds its own positive curvature to the
    rest (replacing the data JᵀJ there froze faint pixels once the data
    curvature dominated, as for ALMA). Probes are drawn
    afresh in each ``round`` (deterministically), so that refreshes do not
    repeat an error."""
    key = jax.random.PRNGKey(round)
    flat, unravel = problem.ravel(z)
    exact = None
    if probes is not None:
        # Blocks of at most _EXACT_BLOCK coordinates, as static flat indices,
        # while the exact coordinates total at most _EXACT_DIAG (the cost cap).
        sizes = [int(onp.size(z[k])) for k in problem.coordinate_keys]
        starts = onp.cumsum([0, *sizes])
        small = [
            (a, k) for a, k in zip(starts, sizes) if 0 < k <= _EXACT_BLOCK
        ]
        budget = onp.cumsum([k for _, k in small]) <= _EXACT_DIAG
        exact = onp.concatenate(
            [onp.arange(a, a + k) for (a, k), ok in zip(small, budget) if ok]
            + [onp.zeros(0, int)]
        ).astype(onp.int32)
    diagonal = _gn_diagonal(
        lambda x: problem.curvature_rows(unravel(x), skip_scalar=True),
        flat,
        probes,
        key,
        exact,
    ) + problem.curvature_diag(z, False)
    scalar = [t for t in problem.likelihoods if _scalar(t)]
    if scalar:

        def params(x):
            values = problem.constrain(unravel(x))
            return [t.curvature_params(values) for t in scalar]

        def loss(theta):
            return sum(t.curvature_loss(p) for t, p in zip(scalar, theta))

        curvature = _gn_params_diagonal(params, loss, flat, probes, key, exact)
        diagonal = diagonal + np.maximum(curvature, 0.0)
    metric = [r for r in problem.regularizers if hasattr(r, "metric_rows")]
    plain = [r for r in problem.regularizers if not hasattr(r, "metric_rows")]
    if plain:
        penalty = _hessian_diagonal(
            lambda x: sum(
                r.value(_reference(problem.build(unravel(x)))) for r in plain
            ),
            flat,
            probes,
            key,
            exact,
        )
        diagonal = diagonal + np.maximum(penalty, 0.0)
    if metric:

        def rows(x):
            model = _reference(problem.build(unravel(x)))
            return np.concatenate([r.metric_rows(model) for r in metric])

        diagonal = diagonal + _gn_diagonal(rows, flat, probes, key, exact)
    return diagonal


def _diagonal_probes(n, n_probes):
    """``None`` for an exact diagonal of ``n`` coordinates, else the probes."""
    if n_probes is None:
        return None if n <= _EXACT_DIAG else _DIAG_PROBES
    return int(n_probes) or None


def gauss_newton_diag(
    model,
    priors,
    data,
    values,
    *,
    regularizers=(),
    likelihoods=(),
    noise=None,
    n_probes=None,
    dtype="float64",
):
    """The diagonal of the Gauss–Newton curvature of a fit's loss.

    !!! warning "Provisional"
        May change in any 0.4.x release without a deprecation cycle.

    The curvature is F = JᵀJ + diag(P) + diag(R) in the unconstrained
    coordinates [`fit`][virgil.fitting.fit] optimizes: J is the Jacobian of the
    whitened residuals, P the curvature of the priors and R the Hessian diagonal
    of the regularizers, floored at zero. On the pixels of a regularizer with
    ``metric_rows`` (maximum entropy) it adds that metric, ``weight * b *
    (1 - b)`` (the softmax's, unsmoothed pixels), to the data JᵀJ. It is the scale
    ``fit(..., precondition="diag")`` divides each coordinate by; see
    [`gauss_newton_mass`][virgil.fitting.gauss_newton_mass] for the dense matrix.

    Source: probes, [Bekas et al. (2007)](../references.md#bekas2007) and
    [Hutchinson (1989)](../references.md#hutchinson1989); curvature,
    [Skilling & Bryan (1984)](../references.md#skillingbryan1984),
    [Cornwell & Evans (1985)](../references.md#cornwellevans1985),
    [Martens (2010)](../references.md#martens2010),
    [Schraudolph (2002)](../references.md#schraudolph2002); small exact blocks,
    [h-greer/hubble](../references.md#hubble_precond).

    Parameters
    ----------
    model, priors, data, regularizers, noise, likelihoods, dtype
        As for [`fit`][virgil.fitting.fit].
    values : dict
        Parameter values at which to take the curvature (e.g. ``fit(...).values``).
    n_probes : int, optional
        Up to 1024 coordinates the diagonal is exact, one Jacobian-vector
        product per coordinate. Above, it is estimated: JᵀJ from the mean of
        ``(Jᵀu)²`` over 16 Rademacher vectors ``u``, R from 16 Rademacher
        Hessian-vector products, each good to a relative ``√(2 / probes)``;
        blocks of at most 64 coordinates (a gain, a flux, a position) stay exact.
        Give a number of probes to estimate at any size, or ``0`` for the exact
        diagonal at any size.

    Returns
    -------
    dict
        The diagonal by coordinate name, with each coordinate's shape.
    """
    with run_in(dtype):
        problem = cast_tree(
            _Objective(model, priors, data, regularizers, noise, likelihoods),
            dtype,
        )
        z = problem.init(cast_tree(values, dtype))
        n = sum(int(np.size(z[k])) for k in problem.coordinate_keys)
        flat = _fisher_diagonal(problem, z, _diagonal_probes(n, n_probes))
        _, unravel = problem.ravel(z)
        return {k: onp.asarray(v) for k, v in unravel(flat).items()}


class _Metric(eqx.Module):
    """A frozen change of variables ``z = z_ref + P(width ⊙ z̃)``.

    ``width`` is the reciprocal square root of the loss's curvature per data
    point (see ``gauss_newton_diag``), so L-BFGS in ``z̃`` starts from a
    diagonal Newton step. ``P`` removes the mean over the support from an
    image's log-brightness block (``gauge``: the support masks), the direction
    the loss does not depend on (a softmax image), which the scaling would
    otherwise let drift.
    """

    zref: dict
    width: dict
    gauge: dict

    def to_z(self, zt):
        return {
            k: self.zref[k] + self._project(k, self.width[k] * zt[k])
            for k in self.zref
        }

    def step(self, updates):
        """Steps of ``z̃`` in the coordinates of ``z``."""
        return {
            k: self._project(k, self.width[k] * u) for k, u in updates.items()
        }

    def gradient(self, gradient):
        """A gradient with respect to ``z̃`` as one with respect to ``z``."""
        return jax.tree.map(lambda g, w: g / w, gradient, self.width)

    def normalized(self):
        """The same, with each block's widest width scaled to one (so Adam's
        learning rate applies to the least-constrained coordinate of each
        block, and its better-determined ones step less)."""
        width = jax.tree.map(lambda w: w / np.max(w), self.width)
        return _Metric(self.zref, width, self.gauge)

    def _project(self, key, x):
        if key not in self.gauge:
            return x
        mask = self.gauge[key]
        mean = np.sum(np.where(mask, x, 0.0)) / np.sum(mask)
        return x - np.where(mask, mean, 0.0)


class _InMetric(eqx.Module):
    """A problem's loss as a function of ``z̃``, for ``_scaled_loss``."""

    problem: object
    metric: _Metric

    def loss(self, zt):
        return self.problem.loss(self.metric.to_z(zt))


def _gauge_masks(problem):
    """Support masks of the plain log-brightness arrays being fitted: an Image's
    brightness is a softmax of them, so adding a constant leaves it unchanged
    (if the prior is flat too)."""
    import numpyro.distributions as dist

    model = problem.model
    if not isinstance(model, SourceModel):
        return {}
    masks = {}
    for prefix, image in _scene_images(model):
        path = prefix + "log_brightness"
        prior = problem.priors.get(path)
        flat = prior is not None and isinstance(
            _base(prior), dist.ImproperUniform
        )
        if flat and not hasattr(image.log_brightness, "evaluate"):
            support = image.support
            masks[path] = (
                np.ones(np.shape(image.log_brightness), bool)
                if support is None
                else np.asarray(support != 0)
            )
    return masks


def _log_flux(mask, x):
    """The log of the total flux ``Σ exp(x)`` over the supported pixels."""
    used = mask & np.isfinite(x)
    return jax.nn.logsumexp(np.where(used, x, -np.inf))


def _initial_point(problem, init, dtype):
    """The recentred unconstrained start of ``problem``; warns about the funnel."""
    if any(
        getattr(spec, "centred", False)
        and hasattr(spec, "log_prior")
        and f"{spec.name}_spread" in problem.priors
        for spec, _, _ in problem.noise.values()
    ):
        warnings.warn(
            "fit() on centred hierarchical_scales: the joint MAP has no "
            "finite optimum (Neal's funnel), so the spread is driven to its "
            "lower bound and the member scales collapse onto the median. Sample "
            "with numpyro_model or variational, or use independent scales.",
            UserWarning,
            stacklevel=external_stacklevel(),
        )
    return _recentre(problem, problem.init(cast_tree(init, dtype)))


def _recentre(problem, z):
    """``z`` with each flat image's log-brightness gauge-fixed to the log of its
    pixel fluxes (``Σ exp(x) = 1``), so the lit pixels sit near 0.

    The loss does not depend on a constant added to the log-brightness of a
    softmax image (see ``Image``), which the optimizers leave to rounding
    noise (platform-dependent shifts of 1e5 or more). This changes no loss
    or image. Dark pixels, whose optimum is ``-inf``, are left to run.
    """
    out = dict(z)
    for key, mask in _gauge_masks(problem).items():
        out[key] = np.where(mask, z[key] - _log_flux(mask, z[key]), z[key])
    return out


def _impute(key, d):
    """``d`` with non-finite entries replaced by the largest finite entry of the
    block (the scale the floor is taken from; never zero), warning once."""
    finite = np.isfinite(d)
    if bool(np.all(finite)):
        return d
    replacement = (
        "the block's largest finite entry"
        if bool(np.any(finite))
        else "zero, so the block gets a flat scale"
    )
    warnings.warn(
        f"preconditioner diagonal of '{key}' has {int(np.sum(~finite))}/"
        f"{d.size} non-finite entries; replaced by {replacement}",
        RuntimeWarning,
        stacklevel=external_stacklevel(),
    )
    top = np.max(np.where(finite, d, -np.inf))
    return np.where(finite, d, top if np.isfinite(top) else 0.0)


def _metric(problem, z, scale, round=0):
    """``(metric, stats)`` at ``z`` for a loss per data point ``scale``.

    ``stats`` has the spread of the diagonal before the floor, in decades (the
    largest of any coordinate block), and the fraction of coordinates floored.
    """
    n = sum(int(np.size(z[k])) for k in problem.coordinate_keys)
    flat = _fisher_diagonal(problem, z, _diagonal_probes(n, None), round)
    _, unravel = problem.ravel(z)
    width, decades, floored = {}, 0.0, 0
    for key, d in unravel(flat).items():
        d = _impute(key, d)
        floor = _DIAG_FLOOR * np.max(d)
        usable = bool(floor > 0)
        if usable:
            floored += int(np.sum(d < floor))
            decades = max(
                decades, float(np.log10(np.max(d) / np.min(d[d > 0])))
            )
        d = np.maximum(d, floor) if usable else np.full_like(d, scale)
        width[key] = np.sqrt(scale / d)
    stats = {"decades": decades, "floored": floored / n}
    return _Metric(z, width, _gauge_masks(problem)), stats


def _scale_by_guarded_lbfgs(memory):
    """optax's ``scale_by_lbfgs``, skipping pairs that carry no curvature.

    A pair (s, y) is skipped, leaving the memory as it was, unless
    y·s > ε (−g·s), with g the gradient at the start of the step: the test of
    L-BFGS-B's ``mainlb``. optax drops only y·s = 0, and a negative one makes
    the next direction point uphill.

    Source: [Byrd et al. (1995)](../references.md#byrd1995), [Zhu et al. (1997)](../references.md#zhu1997).
    """
    inner = optax.scale_by_lbfgs(memory_size=memory)

    def update(grad, state, params):
        s = jax.tree.map(np.subtract, params, state.params)
        y = jax.tree.map(np.subtract, grad, state.updates)
        ys = optax.tree_utils.tree_vdot(y, s)
        slope = -optax.tree_utils.tree_vdot(state.updates, s)
        floor = np.finfo(ys.dtype).eps * np.maximum(slope, 0.0)
        skip = (state.count > 0) & ~(ys > floor)
        # To skip, ask optax for the previous step again: the last stored pair,
        # in its own slot (at count 0, its first step, a scaled gradient).
        last = (state.count - 2) % memory
        last_s, last_y = (
            jax.tree.map(lambda m: m[last], stored)
            for stored in (
                state.diff_params_memory,
                state.diff_updates_memory,
            )
        )
        again = state._replace(
            count=state.count - 1,
            params=jax.tree.map(np.zeros_like, params),
            updates=jax.tree.map(np.subtract, grad, last_y),
        )
        pick = lambda a, b: jax.tree.map(  # noqa: E731
            lambda u, v: np.where(skip, u, v), a, b
        )
        updates, new = inner.update(
            grad, pick(again, state), pick(last_s, params)
        )
        new = new._replace(
            params=params,
            updates=grad,
            diff_params_memory=pick(
                state.diff_params_memory, new.diff_params_memory
            ),
            diff_updates_memory=pick(
                state.diff_updates_memory, new.diff_updates_memory
            ),
            weights_memory=pick(state.weights_memory, new.weights_memory),
        )
        return updates, new

    return optax.GradientTransformation(inner.init, update)


def _capped_lbfgs(max_step_size, memory, metric=None):
    """optax's L-BFGS (see ``_scale_by_guarded_lbfgs``), with no coordinate
    moving more than ``max_step_size``.

    The whole direction is scaled down to the cap before the zoom line search (so
    the quasi-Newton direction is kept and the line search evaluates the points
    actually taken). With a ``metric`` the optimizer's coordinates are scaled and
    the cap acts on the step in the unscaled ones.
    """

    def cap(updates, state, params=None):
        step = updates if metric is None else metric.step(updates)
        factor = np.minimum(1.0, max_step_size / _largest(step))
        return jax.tree.map(lambda u: u * factor, updates), state

    return optax.chain(
        _scale_by_guarded_lbfgs(memory),
        optax.scale(-1.0),
        optax.GradientTransformation(lambda params: optax.EmptyState(), cap),
        optax.scale_by_zoom_linesearch(
            max_linesearch_steps=20,
            max_learning_rate=1.0,
            initial_guess_strategy="one",
        ),
    )


@eqx.filter_jit
def _lbfgs_loop(
    problem, carry, scale, stop_at, tolerance, step_size, memory, metric=None
):
    """L-BFGS steps from ``carry`` until step ``stop_at`` or a stop.

    ``carry`` is ``(count, z, optimizer state, loss, gradient, moved,
    behind)``, with ``gradient`` the largest gradient component at ``z`` and
    ``behind`` and ``loss`` those of the last step's start. Stops at
    ``stop_at`` steps, when the last step started within ``tolerance`` (so a
    step is taken past the first point that passes), when a step no longer
    moves the parameters, or when the loss or gradient is not finite (a
    non-finite step is not taken: ``z`` stays the last finite point, and the
    loss is NaN). ``stop_at`` is traced,
    so chunked fits compile the loop once. With a ``metric``, ``z`` is in its
    scaled coordinates, and ``gradient`` is still the unscaled one.
    """
    optimizer = _capped_lbfgs(step_size, memory, metric)
    loss = _scaled_loss(problem, scale)
    if metric is not None:
        loss = _scaled_loss(_InMetric(problem, metric), scale)
    value_and_grad = optax.value_and_grad_from_state(loss)

    def keep_going(carry):
        count, _, _, value, gradient, moved, behind = carry
        running = (count < stop_at) & (behind > tolerance) & moved
        return running & np.isfinite(value) & np.isfinite(gradient)

    def step(carry):
        count, z, state, *_ = carry
        value, grad = value_and_grad(z, state=state)
        updates, proposed = optimizer.update(
            grad, state, z, value=value, grad=grad, value_fn=loss
        )
        new = optax.apply_updates(z, updates)
        # A non-finite iterate is not accepted: keep the last finite point
        # and its optimizer state, and flag the stop through a NaN loss.
        sound = jax.tree.reduce(
            np.logical_and,
            jax.tree.map(lambda a: np.all(np.isfinite(a)), new),
        )
        new = jax.tree.map(lambda a, b: np.where(sound, a, b), new, z)
        state = jax.tree.map(
            lambda a, b: np.where(sound, a, b), proposed, state
        )
        moved = jax.tree.reduce(
            np.logical_or,
            jax.tree.map(lambda a, b: np.any(a != b), new, z),
        )
        # The gradient at the new point, which the line search holds (after
        # a rejected step, at the point kept).
        there = optax.tree_utils.tree_get(state, "grad")
        there = jax.tree.map(lambda a, b: np.where(sound, a, b), there, grad)
        size, behind = (
            _largest(g if metric is None else metric.gradient(g))
            for g in (there, grad)
        )
        value = np.where(sound, value, np.nan)
        return count + 1, new, state, value, size, moved, behind

    return jax.lax.while_loop(keep_going, step, carry)


@eqx.filter_jit
# deliberate: jit boundary; tests/test_fit_precondition.py counts its compiles
def _lbfgs_run(
    problem,
    z0,
    scale,
    max_steps,
    gtol,
    max_step_size,
    memory,
    tolerance=None,
    metric=None,
):
    # optax's L-BFGS (with a zoom line search, and capped steps; see
    # _capped_lbfgs), stopped on the gradient.
    # A gradient test suits log-brightness pixels: the gradient for a pixel
    # that should be dark vanishes with its flux, while its value keeps
    # drifting, and a test on the loss change can stop at the first short
    # line-search step. The gradient must also fall by a factor of 1000 from
    # where it started, so that a warm start (e.g. along an L-curve, whose
    # gradient is small from the outset) still converges rather than
    # stopping at once. The fit also stops, unconverged, when a step no
    # longer changes the parameters (the line search has run out of
    # precision, as can happen in float32). Returns the loop's carry (see
    # _lbfgs_loop) after at most max_steps steps, and the tolerance. With a
    # metric (see _Metric) the loop runs in its coordinates, from zero.
    loss = _scaled_loss(problem, scale)
    value, gradient = jax.value_and_grad(loss)(z0)
    # A restart passes the first round's tolerance, so that every round
    # meets the same test.
    if tolerance is None:
        tolerance = _tolerance(gradient, gtol)
    # The start itself may already be a stationary point.
    if metric is not None:
        z0 = jax.tree.map(np.zeros_like, z0)
    state = _capped_lbfgs(max_step_size, memory, metric).init(z0)
    size = _largest(gradient)
    start = (0, z0, state, value, size, np.asarray(True), size)
    carry = _lbfgs_loop(
        problem,
        start,
        scale,
        max_steps,
        tolerance,
        max_step_size,
        memory,
        metric,
    )
    return carry, tolerance


# The mark of a batch of fits (``_float32_warned_once``): non-empty once said
_FLOAT32_SAID = contextvars.ContextVar("virgil_float32_said", default=None)


@contextlib.contextmanager
def _float32_warned_once(said=None):
    """Within the block ``fit`` gives its ``float32`` caveat only once. Yields
    the batch's mark, to pass back for later fits of the same batch."""
    said = _FLOAT32_SAID.get() if said is None else said
    said = [] if said is None else said
    token = _FLOAT32_SAID.set(said)
    try:
        yield said
    finally:
        _FLOAT32_SAID.reset(token)


def _warn_verdict(converged, failure, softmax32):
    """``fit``'s warning on its verdict: ``failure()`` if it did not converge,
    else that a ``float32`` fit of softmax pixels can fall short."""
    if converged is False:
        warnings.warn(
            failure(), RuntimeWarning, stacklevel=external_stacklevel()
        )
        return
    said = _FLOAT32_SAID.get()
    if converged and softmax32 and "float32" not in (said or ()):
        warnings.warn(
            'fit(dtype="float32"): a softmax image fit can report convergence '
            "while still several nats short of the best answer; use "
            'dtype="float64" for final results.',
            UserWarning,
            stacklevel=external_stacklevel(),
        )
        if said is not None:
            said.append("float32")


def _shrunk_image(model, regularizers, likelihoods=()):
    """Whether a scene of only ``LinearImage``s (not ``regularize_unit_sum``)
    under TV, TSV, ``Laplacian``, ``LogSum`` or ``StarletL1`` ended with each
    below a tenth of its ``reference_flux``.

    The flux of such a scene shrinks freely: no ``OIData`` fixes it, DISCO
    included, because it is normalized to unit sum before the data see it, and
    the penalty rewards a smaller image. Radio terms, passed as
    ``likelihoods``, do fix it, and so does a star beside the image.
    """
    # imaging imports this module
    from .imaging import TSV, TV, Laplacian, LogSum, StarletL1
    from .models import Blurred, LinearImage, Rotated, System

    def shrunk(scene):
        while isinstance(scene, (Rotated, Blurred)):
            scene = scene.source
        if isinstance(scene, System):
            return all(map(shrunk, scene.components.values()))
        return (
            isinstance(scene, LinearImage)
            and not scene.regularize_unit_sum
            and bool(scene.total_flux < 0.1 * scene.reference_flux)
        )

    penalties = (TV, TSV, Laplacian, LogSum, StarletL1)
    return (
        isinstance(model, SourceModel)
        and any(isinstance(r, penalties) for r in regularizers)
        and not likelihoods
        and shrunk(model)
    )


def _warn_shrunk(shrunk):
    """Say once (once per batch of fits) that the penalty has shrunk the image."""
    said = _FLOAT32_SAID.get()
    if not shrunk or "shrink" in (said or ()):
        return
    warnings.warn(
        "fit: the image penalty has shrunk each LinearImage of this scene to "
        "under a tenth of its reference_flux, because these data "
        "do not fix the flux, so the penalty's weight means little. Try "
        "LinearImage(..., regularize_unit_sum=True).",
        UserWarning,
        stacklevel=external_stacklevel(),
    )
    if said is not None:
        said.append("shrink")


_UNIT_SUM_HINT = (
    " For V² and closure phases with nothing else to fix the flux, TV and TSV "
    "fits certify more often on `LinearImage(..., regularize_unit_sum=True)` "
    'with `fit(method="lbfgsb")`.'
)


# deliberate: message for an unconverged fit saying why; test_unconverged_lm_message_says_why calls it with raw stop codes
def _unconverged(certificate, method, stop, *run):
    """The warning text: a refusal's own reason, else why the solver stopped."""
    refused = bool(certificate) and certificate["certified"] is False
    if refused and "reason" in certificate:
        return f"fit(method={method!r}) did not converge: {certificate['reason']}."
    return _not_converged(method, stop, *run) + _certificate_note(certificate)


def _certificate_note(certificate):
    """What a failed certificate adds to the unconverged warning: its numbers,
    the pixels stuck near zero, and what to try."""
    if not certificate or certificate["certified"] is not False:
        return ""
    note = (
        f" The convergence certificate failed after {certificate['rounds']} "
        f"round(s): z_max = {certificate['z_max']:.3g} (limit "
        f"{certificate['z_tol']:g}), soft-mode guard {certificate['guard']}; "
        "see kkt_report."
    )
    if certificate.get("negative_pixels"):
        note += (
            f" {certificate['negative_pixels']} pixels are negative, which is "
            "not a sky: fit a log or square-root parametrization, or pass the "
            "pixels through the model function unchanged."
        )
    dead = certificate.get("dead_fraction", 0.0)
    if dead > 0:
        share = f"{dead:.0%}" if dead >= 0.005 else "fewer than 1%"
        note += (
            f" {share} of the pixels sit near zero where the data want them "
            f"lit, after {certificate.get('lifts', 0)} lifted round(s); try "
            "another start, such as one from starting_image(...)."
        )
    return note + " certify=False keeps the solver's verdict."


def _not_converged(method, stop, steps, limit, dtype, time_limit):
    """The warning for an unconverged fit, saying why it stopped."""
    if stop == "bound":
        return (
            f"fit(method={method!r}) did not converge: a parameter stopped at a "
            "prior bound with the loss still falling inward (its gradient is "
            "squashed to nothing there by the bounded-to-unbounded map; see "
            "info['bound_stall']); start it inside the bound."
        )
    if stop == "time":
        return (
            f"fit(method={method!r}) did not converge: it reached its "
            f"time_limit of {time_limit} s after {steps} steps."
        )
    if stop == "non-finite":
        return (
            f"fit(method={method!r}) did not converge: its loss or gradient "
            f"was not finite (NaN or inf) after {steps} steps; check the "
            "model and priors for invalid values."
        )
    if method == "lbfgsb":
        head = f"fit(method={method!r}) did not converge"
        if stop == "limit":
            return (
                f"{head} after {steps} steps: it reached max_steps or its "
                "limit of 3 * max_steps function evaluations; raise max_steps."
            )
        return f"{head}: the line search stopped after {steps} steps."
    if method == "lbfgs":
        head = f"fit(method={method!r}) did not converge"
        if stop == "limit":
            return f"{head} in {steps} steps, the step limit; raise max_steps."
        hint = "; dtype='float64' can go further" if dtype == "float32" else ""
        return (
            f"{head}: it stopped after {steps} of {limit} steps, when a step no "
            f"longer changed the parameters (the line search ran out of {dtype} "
            f"precision{hint})."
        )
    if stop == "failed":
        # The solver gave up before its step limit: no damping found a step
        # that lowers the loss, as at a minimum with a discontinuous or
        # flat loss, or when started on one.
        return (
            f"fit(method={method!r}) did not converge: the solver stopped "
            f"after {steps} steps, before its limit of {limit}, because no "
            "step lowered the loss (the start may already be at a minimum "
            "of a loss with jumps, such as a closure-phase flip)."
        )
    if stop == "limit":
        return (
            f"fit(method={method!r}) did not converge in {steps} steps, the "
            "step limit; raise max_steps."
        )
    return f"fit(method={method!r}) did not converge in {steps} steps."


def _get_or_none(model, path):
    """``model.get(path)``, or ``None`` where the model has no such path.

    zodiax 0.4 raises ``ValueError`` for a missing path, 0.5 ``KeyError``; the
    lookup only walks attributes, so neither can come from a computation.
    """
    try:
        return model.get(path)
    except (AttributeError, KeyError, ValueError):
        return None


class _NoBox(TypeError):
    """The problem has no box-constrained form."""


# deliberate: the bounds of an L-BFGS-B fit, kept apart from the host loop
def _box(problem, z, strict=True, pixels=None):
    """``(lower, upper)`` flat bounds of the coordinates of a boxed problem.

    From ``Uniform`` priors, and from the non-negative pixels of a linear
    ``LinearImage`` (``LinearImage.bounds``); the two are intersected. Other
    priors (``LogUniform``, isotropic angles, positive ``ImproperUniform``)
    raise ``TypeError``, as do angle vectors and error terms; a function model
    gets bounds only on pixels it passes through, else a warning if flat.
    With ``strict=False`` (``kkt_report``) a coordinate without a box is
    unbounded instead, so the others keep theirs. An unboxed problem (any
    method but ``lbfgsb``) fits in unconstrained coordinates: no box at all;
    only ``lbfgsb`` builds a boxed problem, so its ``strict=True`` caller never
    sees this branch. ``pixels``, a list, receives the image-bounded values.
    """
    import numpyro.distributions as dist

    if not problem.boxed:
        size = sum(onp.size(z[k]) for k in problem.coordinate_keys)
        return onp.full(size, -onp.inf), onp.full(size, onp.inf)
    if problem.noise and strict:
        raise _NoBox("method='lbfgsb' does not fit error terms.")
    lower, upper = [], []
    model = problem.model
    function = not isinstance(model, SourceModel)
    if function:
        model, values = problem.build(z), problem.constrain(z)
    for path, prior in problem.priors.items():
        base, shape = _base(prior), onp.shape(z[path])
        support = base.support
        while hasattr(support, "base_constraint"):  # independent(real, n)
            support = support.base_constraint
        flat_real = isinstance(support, type(dist.constraints.real))
        if is_angle_vector(prior):
            if strict:
                raise _NoBox(
                    f"method='lbfgsb' cannot fit angle vector {path!r}."
                )
            lower.append(onp.full(onp.size(z[path]), -onp.inf))
            upper.append(onp.full(onp.size(z[path]), onp.inf))
            continue
        if isinstance(base, dist.Uniform):
            lo, hi = (
                onp.broadcast_to(onp.asarray(b, float), shape)
                for b in (base.low, base.high)
            )
        elif isinstance(base, dist.ImproperUniform) and flat_real:
            lo, hi = onp.full(shape, -onp.inf), onp.full(shape, onp.inf)
        elif strict:
            raise _NoBox(
                f"method='lbfgsb' supports only Uniform priors and flat real "
                f"priors (ImproperUniform on the real line, as image_priors "
                f"gives); {path!r} has {type(base).__name__}."
            )
        else:
            lo, hi = onp.full(shape, -onp.inf), onp.full(shape, onp.inf)
            flat_real = False
        parent, _, name = path.rpartition(".")
        boxes = []
        # a function may return one model per dataset
        for one in model if isinstance(model, (list, tuple)) else [model]:
            # a function's parameter need not be in the model
            image = one if not parent else _get_or_none(one, parent)
            box = None if image is None else _box_bounds(image, name)
            # A function model gets the box only where the built model holds the
            # parameter itself at ``path``: a transform of it has its own bounds.
            if box is None or (
                function and not onp.array_equal(one.get(path), values[path])
            ):
                continue
            boxes.append(box)
            lo, hi = onp.maximum(lo, box[0]), onp.minimum(hi, box[1])
        if boxes:
            if pixels is not None:
                pixels.append(onp.ravel(z[path]))
        elif function and flat_real:
            warnings.warn(
                f"method='lbfgsb' cannot see inside a function model: "
                f"{path!r} is unbounded, so LinearImage pixels may go "
                "negative.",
                UserWarning,
                stacklevel=external_stacklevel(),
            )
        lower.append(onp.ravel(lo))
        upper.append(onp.ravel(hi))
    for site in problem.coordinate_keys[len(problem.priors) :]:  # error terms
        lower.append(onp.full(onp.size(z[site]), -onp.inf))
        upper.append(onp.full(onp.size(z[site]), onp.inf))
    return onp.concatenate(lower), onp.concatenate(upper)


def _projected_norm(x, grad, lower, upper):
    """∞-norm of the projected gradient ``x - P(x - grad)`` for box bounds."""
    return onp.max(onp.abs(x - onp.clip(x - grad, lower, upper)), initial=0.0)


@eqx.filter_jit
# deliberate: jit boundary of the L-BFGS-B host loop; the template z fixes the unravel
def _value_and_gradient(problem, template, scale, x):
    _, unravel = problem.ravel(template)
    return jax.value_and_grad(lambda x: problem.loss(unravel(x)) / scale)(x)


def _unit_sum_slices(problem, z):
    """Where the pixels of each linear ``regularize_unit_sum`` image sit in the
    flat coordinates, which are in ``coordinate_keys`` order."""
    model, out, start = problem.build(z), [], 0
    for key in problem.coordinate_keys:
        size = onp.size(z[key])
        parent, _, name = key.rpartition(".")
        if name == "pixels" and isinstance(model, SourceModel):
            image = model if not parent else _get_or_none(model, parent)
            # ``"sqrt"`` pixels are left alone: their fluxes are not ``x``
            if (
                getattr(image, "regularize_unit_sum", False)
                and image.parametrization == "linear"
            ):
                out.append(slice(start, start + size))
        start += size
    return out


def _hold_total(x, value, grad, total, slices, evaluate, box):
    """``(x, value, grad, held)`` with the unit-sum pixels rescaled, by one common
    factor, to ``total`` where the loss does not see it (V² and closure phases
    alone). The penalties never do, so each step raises the total, which shrinks
    the gradient until it passes the tolerance by itself."""
    now = sum(x[s].sum() for s in slices)
    if not (total > 0 and now > 0):
        return x, value, grad, False
    held = x.copy()
    for s in slices:
        held[s] *= total / now
    held = onp.clip(held, *box)
    there, slope = evaluate(held)
    # An invariant loss still moves by the round-off of its sum, at most n eps
    # for n terms (Higham 2002, ch. 4); 4096 covers the terms here. lbfgsb is
    # float64 whatever the global precision, so this is 9e-13 of the loss.
    noise = 4096 * onp.finfo(float).eps
    if not abs(there - value) <= noise * max(1.0, abs(value)):
        return x, value, grad, False
    return held, there, slope, True


# deliberate: the L-BFGS-B host loop, kept apart from fit
def _lbfgsb(problem, z0, scale, max_steps, gtol, memory, budget):
    """Box-constrained fit by scipy's L-BFGS-B (Byrd et al. 1995; Zhu et al. 1997).

    Returns ``(z, steps, converged, stop, pg_norm, extra)``: converged when the
    projected-gradient ∞-norm of the loss per data point is within ``_tolerance``.
    """
    from scipy.optimize import Bounds, minimize

    memory = 10 if memory is None else memory
    x0, unravel = problem.ravel(z0)
    pixels = []
    lower, upper = _box(problem, z0, pixels=pixels)
    x0 = onp.asarray(x0, float)
    if onp.any((x0 < lower) | (x0 > upper)):
        warnings.warn(
            "method='lbfgsb': the starting values are outside the bounds "
            "and are clipped to them.",
            UserWarning,
            stacklevel=external_stacklevel(),
        )
    x0 = onp.clip(x0, lower, upper)
    scale, gtol = np.asarray(scale), float(gtol)
    constant = float(problem.loss_constant)

    def evaluate(x):
        value, grad = _value_and_gradient(problem, z0, scale, np.asarray(x))
        return float(value), onp.asarray(grad, float)

    # scipy's first trial step has length about 1: enough to take every
    # pixel of a linear image, far smaller than 1, to 0, where the loss is
    # undefined. If every coordinate is such a pixel, it works in ``x /
    # unit``, the largest; that changes only a round's first step, and ``gtol
    # * unit`` there is ``gtol`` in ``x`` (stricter next to a bound). A fit
    # that mixes pixels with other parameters keeps the old first step:
    # rescaling it too changed fits that did not stall.
    largest = x0.max(initial=0.0)  # a pixel's, where unit uses it
    images_only = sum(p.size for p in pixels) == x0.size
    unit = float(min(largest, 1.0)) if images_only and largest > 0 else 1.0

    def evaluate_flagged(scaled):
        value, grad = evaluate(unit * scaled)
        if not (onp.isfinite(value) and onp.isfinite(grad).all()):
            undefined.append(True)
        return value, unit * grad

    def projected(x, grad):
        return _projected_norm(x, grad, lower, upper)

    start_value, g0 = evaluate(x0)
    tolerance = float(_tolerance(np.asarray(projected(x0, g0)), gtol))
    out_of_time, trace = [], []

    def callback(intermediate_result):
        x = unit * intermediate_result.x
        trace.append(1)

        def report():
            value, grad = evaluate(x)
            return value * float(scale) + constant, float(projected(x, grad))

        # A bar shows the iterate's loss, as ``fit`` reports it (with the
        # constants of its terms), and leaves the gradient to the end.
        fun = intermediate_result.fun * float(scale) + constant
        if budget.check(len(trace), report, fun, gradient=False):
            out_of_time.append(True)
            raise StopIteration

    undefined = []  # a trial point where the model is NaN (e.g. 0/0)
    slices = _unit_sum_slices(problem, z0)
    total = sum(x0[s].sum() for s in slices)
    nit = nfev = restarts = 0
    reasons = []
    stalls = 0
    hit, first_message = False, None
    while True:
        undefined.clear()
        res = minimize(
            evaluate_flagged,
            x0 / unit,
            jac=True,
            method="L-BFGS-B",
            bounds=Bounds(lower / unit, upper / unit),
            callback=callback,
            options={
                "maxiter": max_steps - nit,
                "maxfun": 3 * max_steps - nfev,
                "maxcor": memory,
                "ftol": 0.0,
                "gtol": tolerance * unit,
            },
        )
        nit, nfev = nit + int(res.nit), nfev + int(res.nfev)
        hit = hit or bool(undefined)
        if first_message is None:
            first_message = res.message
        x = onp.clip(unit * res.x, lower, upper)
        value, grad = evaluate(x)
        held = False
        if slices:  # judge the round at the starting total
            x, value, grad, held = _hold_total(
                x, value, grad, total, slices, evaluate, (lower, upper)
            )
        # A line search that meets a NaN, or stalls, ends the round early with
        # stale curvature pairs: scipy says "ABNORMAL", or (ftol=0) reports
        # success even above gtol. Either way restart from the last accepted
        # point with fresh memory, while the round gained loss, the projected
        # gradient is above the tolerance and the budgets and the cap remain.
        # ``_lbfgs`` restarts only a round that hit its step limit: no stall
        # mechanism is argued for optax (design D-I, 1.7).
        gain = start_value - value
        reason = "non-finite" if undefined else "stalled"
        floor = 0.0 if undefined else _RESTART_GAIN
        if (
            out_of_time
            or not gain > floor  # also true of a NaN
            or not projected(x, grad) > tolerance
            or nit >= max_steps
            or nfev >= 3 * max_steps
            # a held total ends rounds early by design: there the gain floor
            # and the budgets alone bound the restarts
            or (not (undefined or held) and stalls >= _RESTART_MAX)
        ):
            break
        reasons.append(reason)
        stalls += not undefined
        x0, start_value = x, value
        restarts += 1
    pg = float(projected(x, grad))
    if budget.wants_bar:  # callables keep their cadence
        budget.finish(nit, lambda: (value * float(scale) + constant, pg))
    finite = onp.isfinite(value) and onp.all(onp.isfinite(grad))
    converged = bool(finite and pg <= tolerance)
    steps = nit
    if converged:
        stop = None
    elif not finite:
        stop = "non-finite"
    elif out_of_time:
        stop = "time"
    elif steps >= max_steps or nfev >= 3 * max_steps:
        stop = "limit"
    else:
        stop = "stalled"
    # The first round's message: it says why the first line search ended.
    message = first_message
    message = message.decode() if isinstance(message, bytes) else str(message)
    extra = {
        "nit": steps,
        "message": message,
        "pg_norm": pg,
        "restarts": restarts,
        "restart_reasons": reasons,
        "undefined": hit,
    }
    return unravel(np.asarray(x)), steps, converged, stop, pg, extra


def _lbfgs(
    problem,
    z0,
    scale,
    max_steps,
    gtol,
    max_step_size,
    memory,
    budget,
    precondition=False,
):
    """L-BFGS in rounds, returning ``(z, steps, converged, stop, grad_norm)``.

    A round that ends at its step limit without converging restarts from its last
    point with fresh curvature memory, until a round gains less than
    ``_RESTART_GAIN`` in the loss per data point. With ``precondition``, each
    round runs in coordinates scaled by the diagonal curvature at its start
    (see ``_Metric``).
    """
    limit, total, z, tolerance = int(max_steps), 0, z0, None
    rounds = []
    size = _LBFGS_ROUND
    while True:
        before = float(_forward_summary(problem, z)[0])
        metric = None
        if precondition:
            metric, stats = _metric(problem, z, scale, len(rounds))
            rounds.append(stats)
        z, steps, converged, stop, tolerance, grad_norm = _lbfgs_round(
            problem,
            z,
            scale,
            min(size, limit - total),
            gtol,
            max_step_size,
            memory,
            budget,
            total,
            tolerance,
            metric,
        )
        total += steps
        # Only a round that used all its steps restarts: a stalled one
        # (the line search out of precision) or a timed-out or non-finite
        # one ends the fit.
        if converged or stop != "limit" or total >= limit:
            return z, total, converged, stop, grad_norm, rounds
        gain = before - float(_forward_summary(problem, z)[0])
        if not gain > _RESTART_GAIN:  # also true of a NaN
            size = limit  # little progress: the rest as one last round


# deliberate: four exits (non-finite, converged, time, limit or stalled) that flags would replace in the restart loop
def _lbfgs_round(
    problem,
    z0,
    scale,
    max_steps,
    gtol,
    max_step_size,
    memory,
    budget,
    offset,
    tolerance=None,
    metric=None,
):
    """One round of L-BFGS: ``(z, steps, converged, stop, tolerance, grad_norm)``.

    ``grad_norm`` is the gradient norm at ``z``, taken from the optimizer's state.

    ``tolerance`` is the first round's convergence test (``None`` there), kept by
    later rounds. ``stop`` is ``"limit"``, ``"time"``, ``"stalled"`` or
    ``"non-finite"`` for an unconverged fit, and ``None`` if it converged. With a
    time limit or progress report it runs up to ``_LBFGS_CHUNK`` steps per call (a bar grows them from 1, see ``_Pace``),
    carrying the whole optimizer state, so the path is the unchunked one.
    """
    limit = int(max_steps)
    # the first two chunks (``_lbfgs_run``, then ``_lbfgs_loop``) may compile
    pace = budget.pace(_LBFGS_CHUNK, ignore=2) if budget.chunked else None
    first = limit if pace is None else pace.next(limit)
    carry, traced_tolerance = _lbfgs_run(
        problem,
        z0,
        scale,
        np.asarray(first),
        gtol,
        max_step_size,
        memory,
        None if tolerance is None else np.asarray(tolerance),
        metric,
    )
    tolerance, stop = float(traced_tolerance), None
    to_z = (lambda x: x) if metric is None else metric.to_z
    done = 0
    while budget.chunked:
        count, _, _, value, gradient, moved, behind = carry
        count, value, gradient = int(count), float(value), float(gradient)
        pace.end(count - done)
        done = count
        behind = float(behind)
        running = count < limit and behind > tolerance and bool(moved)
        if not (running and math.isfinite(value) and math.isfinite(gradient)):
            break
        z = to_z(carry[1])
        if budget.check(
            offset + count,
            lambda: _loss_and_gradient(problem, z, scale, gradient),
            # the loss the step started from, as Adam's report is
            value * float(scale) + float(problem.loss_constant),
        ):
            stop = "time"
            break
        carry = _lbfgs_loop(
            problem,
            carry,
            scale,
            np.asarray(count + pace.next(limit - count)),
            traced_tolerance,
            max_step_size,
            memory,
            metric,
        )
    count, z, _, value, gradient, moved, behind = carry
    z = to_z(z)
    count, value, gradient = int(count), float(value), float(gradient)
    grad_norm = gradient  # at z: see _lbfgs_loop
    if budget.chunked:
        budget.finish(
            offset + count,
            lambda: _loss_and_gradient(problem, z, scale, grad_norm),
        )
    # A gradient seen only at the start (count 0) that is not finite gives
    # a non-finite tolerance too.
    finite = math.isfinite(tolerance) and math.isfinite(value)
    if not finite or (count > 0 and not math.isfinite(gradient)):
        return z, count, False, "non-finite", tolerance, grad_norm
    # Either end of the last step: the loop stops one step after the first
    # point that passes, and the step limit can fall on that point.
    if min(gradient, float(behind)) <= tolerance:
        return z, count, True, None, tolerance, grad_norm
    if stop == "time":
        return z, count, False, "time", tolerance, grad_norm
    stop = "limit" if bool(moved) else "stalled"
    return z, count, False, stop, tolerance, grad_norm


# deliberate: Adam's steps per jitted call, so also per time-limit and progress
# check; not swept. A smaller chunk only costs more host round trips.
_ADAM_CHUNK = 200


# deliberate: the window test of ``_adam_run``, kept out of its loop
def _plateau(losses, t, window, tol):
    """Indices into ``t`` where the last ``window`` losses up to ``t`` span
    less than ``tol`` and their mean is not below the previous window's by
    ``tol`` or more (the test of virgil-validation's ``convergence_window``)."""
    if not t.size:
        return t
    view = onp.lib.stride_tricks.sliding_window_view(losses, window)
    last, prev = view[t - window + 1], view[t - 2 * window + 1]
    flat = last.max(axis=1) - last.min(axis=1) < tol
    return onp.flatnonzero(
        flat & (last.mean(axis=1) > prev.mean(axis=1) - tol)
    )


@eqx.filter_jit
def _adam(
    problem, carry, scale, rates, count, chunk, metric=None, post_step=None
):
    """``count`` (at most ``chunk``, the buffer's static length) Adam steps from ``carry = (z, state)``:
    the new carry and the unscaled loss before each step (NaN after ``count``)."""
    # With a metric, Adam runs in its scaled coordinates: its rms divisor
    # follows the size of the gradient, the metric the width of the
    # coordinate, so each coordinate's step is the learning rate times its
    # width, the widest of its block taking the learning rate itself.
    # See design/fit_preconditioning.md.
    if metric is not None:
        problem = _InMetric(problem, metric)
    optimizer = optax.adam(rates[0], eps=rates[1])
    value_and_grad = jax.value_and_grad(_scaled_loss(problem, scale))

    def step(i, state):
        (z, opt), losses = state
        loss, grad = value_and_grad(z)
        updates, opt = optimizer.update(grad, opt, z)
        z = optax.apply_updates(z, updates)
        if post_step is not None:
            z = post_step(z)
        return (z, opt), losses.at[i].set(loss * scale)

    losses = np.full(chunk, np.nan, dtype=np.result_type(scale))
    return jax.lax.fori_loop(0, count, step, (carry, losses))


# deliberate: the chunk loop of ``fit``, kept out of its already long body
def _adam_run(
    problem, z0, scale, rates, limit, ftol, budget, metric, post_step=None
):
    """``(z, steps, converged, stop, loss_history)`` of Adam in jitted chunks.

    ``converged`` is ``True`` if the window stop ``ftol = (abs, window)``
    fired, else ``None`` (``fit`` tests the gradient); ``stop`` is ``"limit"``,
    ``"time"`` or ``"non-finite"`` or ``None``.
    """
    ftol_abs, window = ftol
    nan = float("nan")  # deliberate: Adam's progress reports no gradient norm
    start = z0 if metric is None else jax.tree.map(np.zeros_like, z0)
    carry, history, steps, stop = (
        (start, optax.adam(rates[0]).init(start)),
        [],
        0,
        None,
    )
    chunk = _ADAM_CHUNK  # the loss buffer's length, static
    pace = budget.pace(chunk, ignore=1)  # the first call may compile
    while steps < limit:
        count = pace.next(limit - steps)
        new, losses = _adam(
            problem,
            carry,
            scale,
            rates,
            np.asarray(count),
            chunk,
            metric,
            post_step,
        )
        new_losses = onp.asarray(losses)[:count] + float(problem.loss_constant)
        pace.end(count)
        if ftol_abs is not None:
            # exact: the first step t at which the window test holds
            losses_so_far = onp.concatenate([*history, new_losses])
            t = onp.arange(max(2 * window - 1, steps), steps + count)
            hit = _plateau(losses_so_far, t, window, ftol_abs)
            if hit.size:
                fired = int(t[hit[0]])
                if fired > steps:  # re-run the chunk's first steps only
                    carry, _ = _adam(
                        problem,
                        carry,
                        scale,
                        rates,
                        np.asarray(fired - steps),
                        chunk,
                        metric,
                        post_step,
                    )
                budget.finish(
                    fired, lambda: (float(losses_so_far[fired]), nan)
                )
                return (
                    carry[0] if metric is None else metric.to_z(carry[0]),
                    fired,
                    True,
                    None,
                    losses_so_far[:fired],
                )
        carry, steps = new, steps + count
        history.append(new_losses)
        if not onp.isfinite(new_losses[-1]):
            stop = "non-finite"
            if budget.wants_bar:  # the bar ends at the steps taken
                budget.finish(steps, lambda: (float(new_losses[-1]), nan))
            break
        if (
            budget.check(
                steps,
                lambda: (float(new_losses[-1]), nan),
                float(new_losses[-1]),
            )
            and steps < limit
        ):
            stop = "time"
            break
    z = carry[0] if metric is None else metric.to_z(carry[0])
    return (
        z,
        steps,
        None,
        stop,
        onp.concatenate(history) if history else onp.zeros(0),
    )
