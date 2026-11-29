"""Shared scikit-learn contract helpers for the spline transformers.

The spline families in this package differ in how they build a basis, but they
share the same scikit-learn plumbing: NaN-aware input validation, a fitted guard,
output feature names, and the estimator tag that lets missing values pass through
to a later imputer. That plumbing now lives in
:class:`pretab.core.base.BasePreTabTransformer`; ``SplineBasisMixin`` is a thin
shim that adapts it to the spline transformers (per-feature ``n_basis_`` output
sizes and the legacy ``_validate_allow_nan`` entry point) so each concrete
transformer only has to implement its own basis math.
"""

from collections.abc import Callable
from typing import Any, cast

import numpy as np
from numpy.typing import ArrayLike

from ...core.base import BasePreTabTransformer
from ...core.knots import generate_internal_knots, select_knots, spanning_knots, supplement_interior_knots
from ...core.validation import check_target_length, resolve_input_features
from ...exceptions import IncompatibleParamsError, PretabDataError, PretabNotFittedError, invalid_param_error
from .penalty import PenaltySpec


class SplineBasisMixin(BasePreTabTransformer):
    """Spline-specific adapter over :class:`BasePreTabTransformer`.

    Concrete transformers combine this with ``BaseEstimator`` and
    ``TransformerMixin`` and place it first in the base list so its
    ``get_feature_names_out`` and ``__sklearn_tags__`` take precedence::

        class MySpline(SplineBasisMixin, TransformerMixin, BaseEstimator):
            _feature_suffix_value = "ms"

    Subclasses expose one output size per input feature through the ``n_basis_``
    attribute (a list with one entry per column). Transformers whose output is not
    a simple per-feature concatenation, such as an interaction basis, can override
    ``_output_sizes`` or ``get_feature_names_out`` directly.
    """

    _feature_suffix_value = "spline"

    n_basis_: list[int]

    def _validate_allow_nan(self, X, *, reset: bool):
        """Validate ``X`` while letting NaN values pass through.

        Thin backward-compatible wrapper around
        :meth:`BasePreTabTransformer._validate`.
        """
        return self._validate(X, reset=reset)

    def _output_sizes(self) -> list[int]:
        """Number of output columns contributed by each input feature."""
        return [int(n) for n in self.n_basis_]

    def _curvature_penalty_spec(
        self,
        feature_index: int | np.integer[Any],
        diff_order: int | None,
        *,
        legacy_method: Callable[..., ArrayLike],
        kind: str,
        base_width: int,
        integration: str,
    ) -> PenaltySpec:
        estimator = type(self).__name__
        knot_counts: list[int] | None = getattr(self, "n_knots_", None)
        if knot_counts is None or len(self.n_basis_) != self.n_features_in_ or len(knot_counts) != len(self.n_basis_):
            raise PretabNotFittedError(f"{estimator} must be fitted before calling get_penalty_spec().")
        legacy_accessor = getattr(self, "get_penalty_matrix", None)
        if not callable(legacy_accessor) or getattr(legacy_accessor, "__func__", None) is not legacy_method:
            raise invalid_param_error(
                estimator, "get_penalty_spec", None, "the matrix convention is overridden; use get_penalty_matrix()"
            )
        if diff_order is not None:
            raise invalid_param_error(
                estimator,
                "diff_order",
                diff_order,
                "omit for a fixed second-derivative penalty, not a difference penalty",
            )
        sizes = self._output_sizes()
        if (
            isinstance(feature_index, (bool, np.bool_))
            or not isinstance(feature_index, (int, np.integer))
            or not 0 <= feature_index < len(sizes)
        ):
            raise invalid_param_error(estimator, "feature_index", feature_index, f"must be in [0, {len(sizes)})")
        include_bias = bool(getattr(self, "include_bias", False))
        if any(
            width != knot_count + base_width + include_bias
            for width, knot_count in zip(sizes, knot_counts, strict=True)
        ):
            raise invalid_param_error(
                estimator, "include_bias", include_bias, "refit after changing the fitted basis width"
            )

        index = int(feature_index)
        start = sum(sizes[:index])
        stop = start + sizes[index]
        return PenaltySpec(
            matrix=cast(ArrayLike, legacy_accessor(index)),
            kind=kind,
            order=2,
            axis=(str(resolve_input_features(self, None)[index]),),
            coordinate_system="output_coefficients",
            coefficient_names=tuple(self.get_feature_names_out()[start:stop]),
            coefficient_indices=range(start, stop),
            provenance={"transformer": estimator, "include_bias": include_bias, "integration": integration},
        )

    def _finite_column(self, x, y):
        """Drop NaN samples from one feature (aligning ``y``) before knot placement.

        Knots are placed from the finite values only, so a partially missing
        feature no longer poisons ``min`` / ``max`` / quantile knots with ``NaN``;
        the missing rows are still expanded to ``NaN`` basis rows at transform time
        (the "propagate" contract). A fully missing feature cannot yield knots and
        raises a :class:`~pretab.exceptions.PretabDataError`, as does a zero-range
        feature: a constant one, or one with a single observed value.
        """
        x = np.asarray(x, dtype=float)
        finite = ~np.isnan(x)
        if not finite.any():
            raise PretabDataError("Feature has only NaN values; a spline basis cannot be placed.")
        if not finite.all():
            x = x[finite]
            y = np.asarray(y)[finite] if y is not None else y
        if x.size == 1:
            # One observed value has no range either: the basis would silently
            # degenerate (all-zero rows, or fewer columns than requested).
            raise PretabDataError(
                f"Feature has only 1 sample with an observed (non-missing) value ({float(x[0])!r}); "
                "a spline basis cannot be constructed on a zero-range feature."
            )
        if np.ptp(x) == 0:
            raise PretabDataError(
                f"Feature is constant (all values equal {float(x[0])!r}); "
                "a spline basis cannot be constructed on a zero-range feature."
            )
        return x, y

    def _place_spanning_knots(self, x, y, n_basis, strategy, selector, task, min_interior=None, max_interior=None):
        """Return a spanning knot vector (endpoints included) for one feature.

        When ``selector`` is provided the internal knots come from the target-aware
        selector and are bracketed by the feature's min/max; otherwise
        ``n_basis`` knots are placed with :func:`pretab.core.knots.spanning_knots`.
        ``strategy="uniform"`` reproduces the legacy ``np.linspace(min, max, n_basis)``
        placement exactly. When ``min_interior`` / ``max_interior`` are given (the
        adaptive selector path) the number of interior knots is clamped into that
        window before bracketing.
        """
        if selector is None:
            y = None  # only the target-aware selector reads y
        elif y is not None:
            check_target_length(len(x), y, type(self).__name__)
        x, y = self._finite_column(x, y)
        x_min, x_max = x.min(), x.max()
        if selector is not None:
            interior = self._place_interior_knots(
                x, y, n_basis - 2, strategy, selector, task, min_interior, max_interior
            )
            return np.concatenate([[x_min], interior, [x_max]])
        knots = spanning_knots(x, n_basis, strategy)
        if len(knots) <= 2:
            return knots
        # On tied data quantile knots repeat or land on the endpoints; keep the
        # endpoints once and make the interior unique and strictly inside.
        interior = supplement_interior_knots(x, knots[1:-1], n_basis - 2)
        return np.concatenate([[x_min], interior, [x_max]])

    def _place_interior_knots(self, x, y, n_interior, strategy, selector, task, min_interior=None, max_interior=None):
        """Return the interior knots (endpoints excluded) for one feature.

        Unlike :meth:`_place_spanning_knots`, no boundary points are appended: the
        returned array holds only the strictly-interior knots that the B/M/I,
        cubic, p-spline and tensor-product families use to reach an exact
        ``output_dim``. When ``selector`` is provided the interior knots come from
        the target-aware selector. On the fixed (non-adaptive) path -- signalled by
        ``min_interior`` and ``max_interior`` both being ``None`` -- the selected
        knots are clamped to exactly ``n_interior`` so the output width stays
        ``output_dim``, matching the fixed-width contract of the B/M/I base class.
        On the adaptive selector path ``min_interior`` / ``max_interior`` clamp the
        data-driven count into that window instead. Without a ``selector``,
        ``n_interior`` knots are placed with
        :func:`pretab.core.knots.generate_internal_knots` and made unique and
        strictly interior (see :func:`pretab.core.knots.supplement_interior_knots`).
        """
        if selector is None:
            y = None  # only the target-aware selector reads y
        elif y is not None:
            check_target_length(len(x), y, type(self).__name__)
        x, y = self._finite_column(x, y)
        if selector is not None:
            if y is None:
                raise IncompatibleParamsError("A knot selector requires y during fit for target-aware knot placement.")
            if min_interior is None and max_interior is None:
                # Fixed (non-adaptive) selector path: force exactly ``n_interior``
                # interior knots so the width stays ``output_dim``.
                min_interior = max_interior = n_interior
            # Search exactly this window, so the selector's own importance ranking
            # picks the knots instead of a positional trim afterwards.
            selected = selector.get_knot_locations(
                x.reshape(-1, 1), y, task=task, min_knots=min_interior, max_knots=max_interior
            )
            selected = np.asarray(selected, dtype=float)
            x_min, x_max = x.min(), x.max()
            selected = np.unique(selected[(selected > x_min) & (selected < x_max)])
            selected = self._clamp_interior_knots(x, selected, min_interior, max_interior, strategy)
            return selected
        return supplement_interior_knots(x, generate_internal_knots(x, n_interior, strategy), n_interior)

    def _clamp_interior_knots(self, x, knots, min_count, max_count, strategy):
        """Clamp a data-driven set of interior knots into ``[min_count, max_count]``.

        Down-samples with :func:`pretab.core.knots.select_knots` when there are too
        many knots and supplements with quantile / uniform interior candidates when
        there are too few. Endpoints are never added -- the result stays strictly
        interior.
        """
        x = np.asarray(x)
        knots = np.unique(np.sort(np.asarray(knots, dtype=float)))
        if max_count is not None and len(knots) > max_count:
            knots = select_knots(knots, max_count)
        if min_count is not None and len(knots) < min_count:
            x_min, x_max = x.min(), x.max()
            candidates = [
                knots,
                generate_internal_knots(x, min_count, "quantile"),
                generate_internal_knots(x, min_count, "uniform"),
            ]
            combined = np.unique(np.concatenate(candidates))
            combined = combined[(combined > x_min) & (combined < x_max)]
            if len(combined) > min_count:
                combined = select_knots(combined, min_count)
            knots = combined
        return knots

    def _adaptive_interior_bounds(self, output_dim, selector, *, floor, offset):
        """Return ``(min_interior, max_interior)`` for the adaptive selector path.

        Adaptive sizing only takes effect on the target-aware selector path; on the
        fixed path (``adaptive`` False or no ``selector``) this returns
        ``(None, None)`` so knot placement reproduces the non-adaptive output. The
        ``[min_output_dim, max_output_dim]`` window (validated in output-dimension
        space via :meth:`_resolve_output_bounds`) is translated into interior-knot
        counts by subtracting the family ``offset`` (``output_dim - offset`` interior
        knots).
        """
        if not (self.adaptive and selector is not None):
            return None, None
        min_req = self._resolve_param("min_output_dim", default=None)
        max_req = self._resolve_param("max_output_dim", default=None)
        lo, hi = self._resolve_output_bounds(output_dim, min_req, max_req, floor=floor)
        return lo - offset, hi - offset

    def _place_bspline_knots(
        self, x, y, output_dim, degree, strategy, selector, task, min_interior=None, max_interior=None
    ):
        """Return the full padded B-spline knot vector for one feature.

        Places ``output_dim - degree - 1`` interior knots (via
        :meth:`_place_interior_knots`) and brackets them with ``degree + 1``
        repeated boundary knots on each side -- the B/M/I convention used by
        :class:`~pretab.expansion.spline.base.BaseSplineTransformer`.
        The resulting marginal B-spline basis then has exactly ``output_dim``
        (non-bias) columns: ``len(knots) - degree - 1 == output_dim``. On the
        adaptive selector path ``min_interior`` / ``max_interior`` clamp the
        interior-knot count.
        """
        x, y = self._finite_column(x, y)
        n_interior = output_dim - degree - 1
        interior = self._place_interior_knots(x, y, n_interior, strategy, selector, task, min_interior, max_interior)
        x_min, x_max = x.min(), x.max()
        boundary_left = np.repeat(x_min, degree + 1)
        boundary_right = np.repeat(x_max, degree + 1)
        return np.concatenate([boundary_left, interior, boundary_right])
