"""
Shared base class for spline basis expansions (B-spline, M-spline, I-spline).

The base class handles the parts that are common to every spline family:

- resolving the number of basis functions and the derived number of internal knots,
- placing knots per feature using one of three strategies with a fixed priority
  (``knot_locations`` > target-aware ``placement_strategy`` > automatic strategy),
- looping over columns so that multi-column input is supported,
- assembling the design matrix, optional bias column, penalty matrix and feature
  names.

Each concrete transformer only implements how a single column is turned into a
basis matrix through the ``_design_matrix`` hook.
"""

import warnings
from typing import ClassVar, Literal

import numpy as np
from sklearn.utils.validation import check_is_fitted

from ...core.base import BasePreTabTransformer
from ...core.knots import (
    basis_to_knots,
    generate_internal_knots,
    select_knots,
    supplement_interior_knots,
)
from ...core.parameters import UNSET, validate_placement, validate_task
from ...core.policy import RepresentationPolicy, resolve_out_of_range
from ...core.supervised import warn_target_leakage
from ...core.validation import check_target_length, resolve_input_features
from ...exceptions import (
    DataWarning,
    InvalidParamError,
    PretabDataError,
    PretabNotFittedError,
    invalid_param_error,
)
from ...placement.adapters import SplinePlacementAdapter
from .penalty import PenaltySpec


class BaseSplineTransformer(BasePreTabTransformer):
    """
    Base class for spline basis expansions with target-aware knot placement.

    Let ``p`` be the spline ``degree`` and ``m := output_dim`` the number of
    non-bias output columns produced per input feature. A B/M/I spline basis with
    ``K`` interior knots has ``m = K + p + 1`` columns, so the requested
    ``output_dim`` is inverted to ``K = output_dim - p - 1`` interior knots
    (bracketed by ``p + 1`` repeated boundary knots on each side). ``include_bias``
    adds one further intercept column on top of ``output_dim``.

    Parameters
    ----------
    output_dim : int, default=6
        Number of non-bias output columns per feature (``m``). The number of
        interior knots is derived as ``output_dim - degree - 1``. Must be at least
        ``degree + 1`` and at most 50. Ignored when ``knot_locations`` is provided.

    degree : int, default=3
        Degree of the spline (3 is cubic, 2 quadratic, 1 linear).

    include_bias : bool, default=False
        Whether to prepend a constant intercept column per feature.

    knot_locations : ndarray or None, default=None
        Explicit internal knot locations applied to every feature. Takes priority
        over ``target_aware`` placement and the automatic strategy, and overrides
        ``output_dim`` and the adaptive bounds. Repeated knots are merged; knots
        on or outside a feature's fitted range are dropped for that feature with
        a :class:`~pretab.exceptions.DataWarning`, without adding replacements.
        A feature with ``K`` retained unique interior knots gets
        ``K + degree + 1`` non-bias basis functions.

    target_aware : bool, default=False
        If True, knots are placed by a target-aware selector built from
        ``placement_strategy`` (requires a single-target ``y`` during fit; a
        multi-output ``y`` raises
        :class:`~pretab.exceptions.IncompatibleParamsError`). If False, knots are
        placed by the unsupervised ``placement_strategy`` spacing and ``y`` is
        ignored (as it is with explicit ``knot_locations``).

    placement_strategy : {"cart", "lightgbm", "uniform", "quantile"}, default="quantile"
        When ``target_aware=True``, the selector: ``"cart"`` or ``"lightgbm"``.
        When ``target_aware=False``, the spacing rule: ``"uniform"`` spaces knots
        evenly across the range, ``"quantile"`` places them at data quantiles.
        Interior knots are always unique and strictly inside the feature's range.
        On tied data (top-coded, zero-inflated or low-cardinality features)
        quantiles repeat or fall on the boundary; such knots are replaced by
        strictly interior quantile / uniform knots, so no basis function
        collapses to a point.

    task : {"regression", "classification"} or None, default=None
        Task passed to the target-aware selector when ``target_aware=True``. ``None`` is
        treated as ``"regression"``; any other value raises
        :class:`~pretab.exceptions.InvalidParamError` at ``fit``.

    adaptive : bool, default=False
        If True, the per-feature output dimension may vary within
        ``[min_output_dim, max_output_dim]``. When both bounds are set,
        ``output_dim`` is ignored entirely.
        A target-aware selector searches exactly this window (the width set by
        ``output_dim`` when ``adaptive=False``) and keeps its most informative
        splits.

    min_output_dim : int or None, default=None
        Lower bound on the per-feature output dimension used in adaptive mode.

    max_output_dim : int or None, default=None
        Upper bound on the per-feature output dimension used in adaptive mode.

    random_state : int or None, default=None
        Random state forwarded to the target-aware selector for reproducibility.

    policy : RepresentationPolicy, dict, or None, default=None
        Overrides this family's default ``out_of_range`` behavior (unconditional
        clipping to the fitted knot range). Pass e.g.
        ``RepresentationPolicy(out_of_range="error")`` to raise instead, or
        ``"warn"`` / ``"extrapolate"`` for the other supported reactions, which
        evaluate an out-of-range value on the extended boundary polynomial pieces
        of the B/M-spline basis (an I-spline stays at 0 below and 1 above the
        range). A mapping overrides only the axes it names, so ``{"constant": "warn"}``
        keeps the clipping. Leaving this at ``None`` preserves the historical
        clip-on-transform behavior.

    Attributes
    ----------
    knots_ : list of ndarray
        Full knot vector (with repeated boundary knots) for each feature.

    n_knots_ : list of int
        Number of interior knots placed for each feature
        (``output_dim - degree - 1`` on the default, non-selector path).

    n_basis_ : list of int
        Number of spline basis functions for each feature, excluding the bias term
        (equals ``output_dim`` on the default path).

    n_features_in_ : int
        Number of input features seen during ``fit``.

    feature_names_in_ : ndarray of str
        Names of the input columns seen during ``fit``. Defined only when ``X``
        was a DataFrame with string column names; ``transform`` then requires
        the same columns in the same order.

    total_output_dim_ : int
        Total number of output columns across all features (fitted).

    Notes
    -----
    Knot placement follows a fixed priority: explicit ``knot_locations`` take
    precedence over target-aware ``placement_strategy`` selection, which in turn
    takes precedence over the automatic ``output_dim`` strategy. Multi-column input
    is expanded column by column and stacked horizontally.

    Missing values are ignored for knot placement; at transform time a missing value
    expands to a row of NaN in its feature's basis block (an optional bias column
    stays 1), as in the other spline families.

    A feature needs at least two distinct observed values: ``fit`` raises a
    :class:`~pretab.exceptions.PretabDataError` for a constant feature and for a
    feature with a single observed value (a one-row ``X``, or one non-missing
    value), since no knot can be placed on a zero-range feature.

    Examples
    --------
    >>> import numpy as np
    >>> from pretab.transformers import BSplineTransformer
    >>> X = np.linspace(0, 1, 50).reshape(-1, 1)
    >>> BSplineTransformer(output_dim=8).fit_transform(X).shape
    (50, 8)
    """

    _representation_component_kind = "basis"
    _representation_supervision = "optional"
    _representation_local_support = True
    _out_of_range_policy: ClassVar[str | None] = "clip"

    def __init__(
        self,
        output_dim=UNSET,
        degree: int = 3,
        include_bias: bool = False,
        knot_locations: np.ndarray | None = None,
        target_aware: bool = False,
        placement_strategy: str = "quantile",
        task: Literal["regression", "classification"] | None = None,
        adaptive: bool = False,
        min_output_dim=UNSET,
        max_output_dim=UNSET,
        random_state: int | None = None,
        policy: RepresentationPolicy | dict | None = None,
    ):
        self.output_dim = output_dim
        self.degree = degree
        self.include_bias = include_bias
        self.knot_locations = knot_locations
        self.target_aware = target_aware
        self.placement_strategy = placement_strategy
        self.task: Literal["regression", "classification"] | None = task
        self.adaptive = adaptive
        self.min_output_dim = min_output_dim
        self.max_output_dim = max_output_dim
        self.random_state = random_state
        self.policy = policy

    _selector_spline_type: ClassVar[Literal["bspline", "mspline", "ispline"]] = "bspline"

    def _basis_to_knots(self, n_basis: int) -> int:
        """Convert a basis-function count to the number of internal knots."""
        return basis_to_knots(n_basis, self.degree)

    def _resolve_basis_bounds(
        self, n_basis: int, min_basis_req: int | None, max_basis_req: int | None
    ) -> tuple[int, int]:
        """Return the (min, max) number of basis functions to allow per feature."""
        return self._resolve_output_bounds(
            n_basis,
            min_basis_req,
            max_basis_req,
            floor=self.degree + 1,
            floor_label=f"degree + 1 = {self.degree + 1}",
            ceil=50,
        )

    def _generate_knots(self, x: np.ndarray, n_knots: int, strategy: str) -> np.ndarray:
        """Generate internal knots for a single feature using the chosen strategy."""
        return generate_internal_knots(x, n_knots, strategy)

    def _adjust_internal_knots(
        self, x: np.ndarray, internal_knots: np.ndarray, min_knots: int, max_knots: int
    ) -> np.ndarray:
        """Restrict, deduplicate and rebalance internal knots to the allowed count.

        Interior knots must lie strictly inside the data range and be unique: a
        knot on the boundary or a repeated knot collapses a basis function's
        support to a point, giving a dead column (and, at the boundary, all-zero
        B/M-spline rows at ``x_max``). Such knots are dropped and the set is
        topped up to ``min_knots`` before an overfull set is trimmed.
        """
        internal_knots = self._supplement_knots(x, internal_knots, min_knots)
        if len(internal_knots) > max_knots:
            internal_knots = select_knots(internal_knots, max_knots)
        return internal_knots

    def _supplement_knots(self, x: np.ndarray, internal_knots: np.ndarray, target_count: int) -> np.ndarray:
        """Keep the strictly interior, unique knots and top them up to ``target_count``."""
        return supplement_interior_knots(x, internal_knots, target_count)

    def _column_knots(
        self,
        x_valid: np.ndarray,
        y_valid: np.ndarray | None,
        n_basis: int,
        strategy: str,
        selector: SplinePlacementAdapter | None,
        min_basis_req: int | None,
        max_basis_req: int | None,
    ) -> np.ndarray:
        """Build the full knot vector for a single feature."""
        x_min = x_valid.min()
        x_max = x_valid.max()
        boundary_left = np.repeat(x_min, self.degree + 1)
        boundary_right = np.repeat(x_max, self.degree + 1)

        if self.knot_locations is not None:
            internal_knots = self._explicit_knots(x_min, x_max)
            return np.concatenate([boundary_left, internal_knots, boundary_right])

        min_basis, max_basis = self._resolve_basis_bounds(n_basis, min_basis_req, max_basis_req)
        min_knots = self._basis_to_knots(min_basis)
        max_knots = self._basis_to_knots(max_basis)
        if self.adaptive:
            max_knots = min(max_knots, max(0, np.unique(x_valid).size - 2))

        if selector is not None:
            # Search exactly the window this feature needs, so the selector's own
            # importance ranking picks the knots instead of a positional trim.
            min_knots = min(min_knots, max_knots)
            selected = selector.get_knot_locations(
                x_valid.reshape(-1, 1), y_valid, task=self.task, min_knots=min_knots, max_knots=max_knots
            )
            internal_knots = self._adjust_internal_knots(x_valid, np.asarray(selected), min_knots, max_knots)
        else:
            n_internal = self._basis_to_knots(n_basis)
            internal_knots = self._generate_knots(x_valid, n_internal, strategy)
            internal_knots = self._adjust_internal_knots(x_valid, internal_knots, min_knots, max_knots)

        return np.concatenate([boundary_left, internal_knots, boundary_right])

    def _explicit_knots(self, x_min: float, x_max: float) -> np.ndarray:
        """Return the user's ``knot_locations`` that are valid interior knots for one feature.

        Repeated knots are merged. A knot on or beyond the fitted range would give
        a basis function with zero-width support, so such knots are dropped with
        a :class:`~pretab.exceptions.DataWarning` instead of being replaced.
        """
        requested = np.unique(np.asarray(self.knot_locations, dtype=float))
        inside = (requested > x_min) & (requested < x_max)
        if not inside.all():
            warnings.warn(
                f"knot_locations {requested[~inside].tolist()} lie outside the open feature range "
                f"({float(x_min)!r}, {float(x_max)!r}) and were dropped: a knot on or beyond the "
                "boundary gives a basis function with zero-width support.",
                DataWarning,
                stacklevel=4,
            )
        return requested[inside]

    def _validate_knot_locations(self) -> None:
        """Reject ``knot_locations`` that are not a 1-D sequence of finite numbers."""
        try:
            knots = np.asarray(self.knot_locations, dtype=float)
        except (TypeError, ValueError):
            knots = None
        if knots is None or knots.ndim != 1 or not np.isfinite(knots).all():
            raise invalid_param_error(
                type(self).__name__,
                "knot_locations",
                self.knot_locations,
                "must be a 1-D sequence of finite numbers (the interior knots shared by every feature)",
            )

    def fit(self, X, y=None):
        """Determine per-feature knot vectors.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data. Missing values are skipped when placing the knots.
        y : array-like of shape (n_samples,), default=None
            Target values, read only by target-aware knot placement
            (``target_aware=True`` without ``knot_locations``).

        Returns
        -------
        self : object
            Fitted transformer.

        Raises
        ------
        PretabDataError
            If a feature is entirely missing or has zero range, or if target-aware
            placement gets a ``y`` whose length differs from the number of rows.
        """
        warn_target_leakage(self, y)
        validate_placement(self.target_aware, self.placement_strategy)
        validate_task(self.task, type(self).__name__, allow_none=True)
        n_basis = self._resolve_param("output_dim", default=6)
        min_basis_req = self._resolve_param("min_output_dim", default=None)
        max_basis_req = self._resolve_param("max_output_dim", default=None)
        if self.knot_locations is not None:
            # Explicit knots fix the width; output_dim and the adaptive bounds are ignored.
            self._validate_knot_locations()
        elif n_basis < self.degree + 1:
            raise InvalidParamError(f"output_dim must be >= degree + 1 = {self.degree + 1}, got {n_basis}")
        elif n_basis > 50:
            raise InvalidParamError(f"output_dim should be <= 50, got {n_basis}")

        X = self._validate(X, reset=True)

        # Knot placement priority: explicit knot_locations win, then a target-aware
        # selector built from placement_strategy, then the automatic (unsupervised)
        # spacing named by placement_strategy.
        if self.target_aware and self.knot_locations is None:
            selector = SplinePlacementAdapter(
                placement_strategy=self.placement_strategy,
                degree=self.degree,
                spline_type=self._selector_spline_type,
                random_state=self.random_state,
            )
            strategy = "quantile"
        else:
            selector = None
            strategy = self.placement_strategy if not self.target_aware else "quantile"
        # Only the target-aware selector reads y; the unsupervised and explicit-knot
        # paths ignore it, so any target shape (e.g. multi-output) can pass through
        # a Pipeline. For the selector, y is sliced by rows like X, not flattened.
        y_arr = None if y is None or selector is None else np.asarray(y)
        if y_arr is not None:
            check_target_length(X.shape[0], y_arr, type(self).__name__)

        self.knots_ = []
        for i in range(X.shape[1]):
            xi = X[:, i]
            valid_mask = ~np.isnan(xi)
            xi_valid = xi[valid_mask]
            if xi_valid.size == 0:
                raise PretabDataError(f"Feature at index {i} has only NaN values")
            if xi_valid.size == 1:
                # One observed value has no range either: no interior knot fits
                # between the coinciding boundary knots, and evaluating the basis
                # at transform would fail inside SciPy.
                raise PretabDataError(
                    f"Feature at index {i} has only 1 sample with an observed (non-missing) value "
                    f"({float(xi_valid[0])!r}); a spline basis cannot be constructed on a zero-range feature."
                )
            if np.ptp(xi_valid) == 0:
                raise PretabDataError(
                    f"Feature at index {i} is constant (all values equal {float(xi_valid[0])!r}); "
                    "a spline basis cannot be constructed on a zero-range feature."
                )
            yi_valid = y_arr[valid_mask] if y_arr is not None else None
            self.knots_.append(
                self._column_knots(xi_valid, yi_valid, n_basis, strategy, selector, min_basis_req, max_basis_req)
            )

        self.n_basis_ = [len(knots) - self.degree - 1 for knots in self.knots_]
        self.n_knots_ = [len(knots) - 2 * (self.degree + 1) for knots in self.knots_]
        return self

    def transform(self, X):
        """Expand each feature into its spline basis and stack the results."""
        check_is_fitted(self, "knots_")
        X = self._validate(X, reset=False)

        transformed = []
        for i in range(X.shape[1]):
            knots = self.knots_[i]
            xi = resolve_out_of_range(X[:, i], knots[0], knots[-1], self._resolved_policy(), estimator=self)
            # A missing value has no position on the basis: only the observed rows
            # are evaluated and the missing ones stay NaN (the "propagate" contract
            # of the other spline families) instead of becoming a finite basis row.
            observed = ~np.isnan(xi)
            design = np.full((len(xi), self.n_basis_[i]), np.nan)
            design[observed] = self._design_matrix(xi[observed], knots)
            if self.include_bias:
                design = np.hstack([np.ones((design.shape[0], 1)), design])
            transformed.append(design)

        return np.hstack(transformed)

    def fit_transform(self, X, y=None):
        """Fit to the data then return the transformed features."""
        return self.fit(X, y).transform(X)

    def _design_matrix(self, x: np.ndarray, knots: np.ndarray) -> np.ndarray:
        """Return the basis matrix for a single feature (without the bias column).

        ``x`` holds only the observed (non-missing) values, already resolved
        against the out-of-range policy; :meth:`transform` fills the rows of
        missing values with NaN.
        """
        raise NotImplementedError

    def _feature_suffix(self) -> str:
        """Suffix used when generating output feature names."""
        return "spline"

    def _output_sizes(self) -> list[int]:
        """Number of output columns per feature, including the optional bias."""
        bias = 1 if self.include_bias else 0
        return [int(n) + bias for n in self.n_basis_]

    def get_n_features_out(self) -> int:
        """Total number of output columns across all features."""
        check_is_fitted(self, "n_basis_")
        return int(sum(self._output_sizes()))

    def get_penalty_matrix(self, feature_index: int = 0, diff_order: int = 2):
        """
        Return a difference penalty matrix for the given feature.

        The penalty is ``D^T D`` where ``D`` is the ``diff_order`` difference
        operator on the spline coefficients. When ``include_bias`` is enabled the
        bias column is left unpenalized (a leading zero row and column).
        """
        check_is_fitted(self, "n_basis_")

        n_basis = self.n_basis_[feature_index]
        D = np.eye(n_basis)
        for _ in range(diff_order):
            D = np.diff(D, n=1, axis=0)
        penalty = D.T @ D

        if self.include_bias:
            full = np.zeros((n_basis + 1, n_basis + 1))
            full[1:, 1:] = penalty
            return full
        return penalty

    def get_penalty_spec(self, feature_index: int = 0, *, diff_order: int | None = None) -> PenaltySpec:
        """Return the base difference penalty in the selected feature's output coordinates.

        ``diff_order=None`` selects the legacy default of two. An explicit order
        must be positive and smaller than the selected basis width without bias.
        Output indices refer to this transformer's full output, including any
        unpenalized bias column. Subclasses with a different matrix convention
        must provide their own typed accessor.

        Raises
        ------
        PretabNotFittedError
            If the transformer has not been fitted.
        InvalidParamError
            If a feature index or difference order is invalid, or the subclass
            overrides the legacy matrix without a typed convention.
        """
        estimator = type(self).__name__
        if not hasattr(self, "n_basis_"):
            raise PretabNotFittedError(f"{estimator} must be fitted before calling get_penalty_spec().")
        legacy_accessor = self.get_penalty_matrix
        if getattr(legacy_accessor, "__func__", None) is not BaseSplineTransformer.get_penalty_matrix:
            raise invalid_param_error(
                estimator,
                "get_penalty_spec",
                None,
                "this penalty convention is not supported; use get_penalty_matrix() for the legacy matrix",
            )
        if (
            isinstance(feature_index, (bool, np.bool_))
            or not isinstance(feature_index, (int, np.integer))
            or not 0 <= feature_index < len(self.n_basis_)
        ):
            raise invalid_param_error(
                estimator, "feature_index", feature_index, f"must be in [0, {len(self.n_basis_)})"
            )
        index = int(feature_index)
        order = 2 if diff_order is None else diff_order
        if (
            isinstance(order, (bool, np.bool_))
            or not isinstance(order, (int, np.integer))
            or order < 1
            or (diff_order is not None and order >= self.n_basis_[index])
        ):
            raise invalid_param_error(
                estimator, "diff_order", diff_order, f"must be an integer in [1, {self.n_basis_[index]})"
            )
        sizes = self._output_sizes()
        start = sum(sizes[:index])
        stop = start + sizes[index]
        axis = str(resolve_input_features(self, None)[index])
        return PenaltySpec(
            matrix=legacy_accessor(feature_index=index, diff_order=int(order)),
            kind="coefficient_difference",
            order=int(order),
            axis=(axis,),
            coordinate_system="output_coefficients",
            coefficient_names=tuple(self.get_feature_names_out()[start:stop]),
            coefficient_indices=range(start, stop),
            provenance={"transformer": estimator, "include_bias": bool(self.include_bias)},
        )
