"""Count-based, target-aware location selectors.

A *location selector* looks at a single feature and its target and returns a
sorted array of interesting locations along that feature -- places where the
relationship between the feature and the target changes. It is deliberately
degree-agnostic: callers ask for a number of locations (``min_count`` /
``max_count``) rather than a number of spline basis functions, so the same
selector can drive spline knots, feature-map centers, or PLE thresholds.

Two strategies are provided:

- :class:`CARTLocationSelector` fits a single decision tree and needs only
  scikit-learn, so it is always available.
- :class:`LightGBMLocationSelector` fits a gradient boosted ensemble and requires
  the optional ``lightgbm`` dependency (``pip install pretab[lightgbm]``).

Both share the :class:`BaseLocationSelector` template, which handles input
validation, small-sample fallbacks, minimum spacing, and topping up or trimming
the candidate set to fit within ``[min_count, max_count]``. Fallback and top-up
locations are distinct and strictly inside the feature's range, also on tied or
discrete features.
"""

from abc import ABC, abstractmethod
from typing import Literal, cast

import numpy as np
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from ..exceptions import IncompatibleParamsError, OptionalDependencyError
from .knots import quantile_knots, select_knots, uniform_knots
from .parameters import validate_task
from .validation import check_target_length, single_target

Task = Literal["regression", "classification"]

# Magnitude bound of LightGBM's "split at zero" sentinel threshold (its
# ``kZeroThreshold`` is 1e-35, reported as the float32 value ~1.0000000180e-35).
_LIGHTGBM_ZERO_THRESHOLD = 1e-34


class BaseLocationSelector(ABC):
    """Abstract base class for count-based, target-aware location selectors.

    Subclasses implement :meth:`_ordered_candidates` (fit a model and return the
    candidate locations in the selector's preferred order together with any
    context needed for trimming) and :meth:`_trim_over_max` (reduce an overfull
    candidate set to ``max_count`` using the selector's importance ranking).

    The shared :meth:`select` template validates and cleans the inputs, falls
    back to unsupervised locations when there are too few samples or no
    candidates, enforces a minimum spacing, and tops up or trims the result so it
    lands inside ``[min_count, max_count]``. Fallback and top-up locations are
    distinct, strictly interior points: spaced quantile locations first, then
    uniform ones, so a tied or discrete feature still gets the requested count.

    The following attributes are expected to be set by every subclass:
    ``min_location_spacing`` and ``min_samples_floor``.
    """

    min_location_spacing: float
    min_samples_floor: int

    def select(
        self,
        x: np.ndarray,
        y: np.ndarray | None,
        *,
        task: Task | None = "regression",
        min_count: int,
        max_count: int,
    ) -> np.ndarray:
        """Return sorted target-aware locations for a single feature.

        Parameters
        ----------
        x : np.ndarray of shape (n_samples,) or (n_samples, 1)
            Input feature values for one feature.
        y : np.ndarray of shape (n_samples,) or (n_samples, 1)
            Target values. Required -- these selectors are target aware and fit a
            single target; a multi-output ``y`` raises
            :class:`~pretab.exceptions.IncompatibleParamsError`.
        task : {"regression", "classification"} or None, default="regression"
            Type of prediction task. ``None`` is treated as ``"regression"``.
        min_count : int
            Minimum number of locations to return.
        max_count : int
            Maximum number of locations to return.

        Returns
        -------
        locations : np.ndarray
            Sorted array of between ``min_count`` and ``max_count`` distinct
            locations strictly inside the range of the non-missing ``x`` values.
            A feature with a single distinct value has no interior; its value
            is then repeated ``min_count`` times.

        Raises
        ------
        InvalidParamError
            If ``task`` is not ``"regression"``, ``"classification"`` or ``None``.
        IncompatibleParamsError
            If ``y`` is missing or has more than one output column.
        """
        if y is None:
            raise IncompatibleParamsError(f"{type(self).__name__} requires y to select locations.")
        task = validate_task(task, type(self).__name__, allow_none=True) or "regression"

        x = np.asarray(x)
        if x.ndim == 1:
            x = x.reshape(-1, 1)
        y = single_target(y, type(self).__name__)
        check_target_length(len(x), y, type(self).__name__)

        # Only float targets can carry NaN; for integer / object (e.g. string
        # class label) targets, leave the target validation to the fitted model.
        y_missing = np.isnan(y) if y.dtype.kind == "f" else np.zeros(len(y), dtype=bool)
        valid_mask = ~(np.isnan(x).any(axis=1) | y_missing)
        x_valid = x[valid_mask]
        y_valid = y[valid_mask]

        if len(x_valid) < self.min_samples_floor:
            return np.array(self._supplement([], x_valid, min_count))

        points, context = self._ordered_candidates(x_valid, y_valid, task)
        if len(points) == 0:
            return np.array(self._supplement([], x_valid, min_count))

        locations = self._enforce_spacing(points, x_valid)

        if len(locations) < min_count:
            locations = self._supplement(locations, x_valid, min_count)
        elif len(locations) > max_count:
            locations = self._trim_over_max(locations, context, max_count)

        return np.array(sorted(locations))

    @abstractmethod
    def _ordered_candidates(self, x_valid: np.ndarray, y_valid: np.ndarray, task: Task) -> tuple[list[float], object]:
        """Fit a model and return candidate locations plus trimming context.

        The candidates must be returned in the selector's preferred order -- the
        order :meth:`_enforce_spacing` honours, which keeps the earlier of two
        candidates that are too close: impurity-decrease order for a single tree,
        gain-descending order for a boosted ensemble. ``context`` is an opaque
        object passed straight through to :meth:`_trim_over_max`.
        """
        raise NotImplementedError

    @abstractmethod
    def _trim_over_max(self, points: list[float], context: object, max_count: int) -> list[float]:
        """Reduce ``points`` to ``max_count`` using the selector's ranking."""
        raise NotImplementedError

    def _enforce_spacing(self, split_points: list[float], x: np.ndarray) -> list[float]:
        """Drop locations closer than ``min_location_spacing`` of the range.

        Compares each candidate against every already-kept location, so of two
        candidates that are too close the one earlier in ``split_points`` -- the
        more important one, given the importance-descending order both selectors
        produce -- is kept.
        """
        if len(split_points) <= 1:
            return split_points

        x_range = float(x.max() - x.min())
        min_distance = self.min_location_spacing * x_range

        spaced = [split_points[0]]
        for point in split_points[1:]:
            if all(abs(point - kept) >= min_distance for kept in spaced):
                spaced.append(point)

        return spaced

    def _supplement(self, existing: list[float], x: np.ndarray, target_count: int) -> list[float]:
        """Top up an under-filled location set to ``target_count`` distinct locations.

        Keeps every existing (selector-found) location and fills only the
        shortfall, rather than truncating the union (which would preferentially
        drop the largest existing values). Candidates lie strictly inside the
        range of ``x`` and keep ``min_location_spacing`` from every kept location:
        evenly spread quantile locations first, then uniform ones. On a tied or
        discrete feature the quantiles collapse onto a few values (often the range
        boundary), and the uniform candidates still provide distinct interior
        locations for any feature with a positive range. Only when the requested
        count is too dense for the spacing are the remaining uniform locations
        added without it.
        """
        missing = target_count - len(existing)
        if missing <= 0:
            return existing

        x = np.asarray(x, dtype=float).ravel()
        x_min, x_max = float(x.min()), float(x.max())
        if x_max <= x_min:
            # A zero-range feature has no interior; keep the historical repeated
            # location so the requested count (and output width) still holds.
            return sorted([*existing, *quantile_knots(x, missing).tolist()])

        min_distance = self.min_location_spacing * (x_max - x_min)
        kept = sorted(float(location) for location in existing)
        for candidates in (quantile_knots(x, target_count), uniform_knots(x, target_count)):
            eligible = []
            for candidate in np.unique(candidates[(candidates > x_min) & (candidates < x_max)]):
                if all(abs(candidate - other) >= min_distance for other in (*kept, *eligible)):
                    eligible.append(float(candidate))
            kept = sorted(kept + select_knots(np.array(eligible), missing).tolist())
            missing = target_count - len(kept)
            if missing <= 0:
                return kept

        leftovers = np.setdiff1d(uniform_knots(x, target_count), kept)
        return sorted(kept + select_knots(leftovers, missing).tolist())


class CARTLocationSelector(BaseLocationSelector):
    """Select locations from the split points of a single decision tree.

    A ``DecisionTreeRegressor`` or ``DecisionTreeClassifier`` is fitted to the
    feature against the target, and its split thresholds become the candidate
    locations. Candidates are ranked by weighted impurity decrease, so the most
    informative splits are kept both when two candidates are too close to each
    other and when there are too many.

    Parameters
    ----------
    max_tree_depth : int, default=6
        Maximum depth of the decision tree.
    min_samples_split : int, default=20
        Minimum samples required to split a node. Also the small-sample floor
        below which quantile locations are returned.
    min_samples_leaf : int, default=10
        Minimum samples required in a leaf.
    min_location_spacing : float, default=0.01
        Minimum distance between adjacent locations, as a fraction of the range.
    random_state : int or None, default=51
        Random state for reproducibility.
    """

    def __init__(
        self,
        max_tree_depth: int = 6,
        min_samples_split: int = 20,
        min_samples_leaf: int = 10,
        min_location_spacing: float = 0.01,
        random_state: int | None = 51,
    ):
        self.max_tree_depth = max_tree_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.min_location_spacing = min_location_spacing
        self.random_state = random_state
        self.min_samples_floor = min_samples_split

    def _ordered_candidates(self, x_valid: np.ndarray, y_valid: np.ndarray, task: Task) -> tuple[list[float], object]:
        tree_class = DecisionTreeClassifier if task == "classification" else DecisionTreeRegressor
        tree = tree_class(
            max_depth=self.max_tree_depth,
            min_samples_split=self.min_samples_split,
            min_samples_leaf=self.min_samples_leaf,
            random_state=self.random_state,
        )

        tree.fit(x_valid, y_valid)
        importance = self._split_importance(tree, x_valid)
        # Most informative split first, so that when two candidates are closer
        # than ``min_location_spacing`` the spacing filter keeps the stronger one.
        return self._rank(importance, importance), importance

    def _trim_over_max(self, points: list[float], context: object, max_count: int) -> list[float]:
        importance = cast(dict[float, float], context)
        return sorted(self._rank(points, importance)[:max_count])

    @staticmethod
    def _rank(points, importance: dict[float, float]) -> list[float]:
        """Order ``points`` by decreasing impurity decrease (ties by location)."""
        return sorted(points, key=lambda point: (-importance[point], point))

    def _split_importance(self, tree, x: np.ndarray) -> dict[float, float]:
        """Map each in-range split threshold to its weighted impurity decrease.

        In a single-feature tree every threshold occurs at most once: after a split
        at ``t`` no descendant holds samples on both sides of ``t``.
        """
        tree_structure = tree.tree_
        x_min, x_max = float(x.min()), float(x.max())
        split_importance: dict[float, float] = {}

        for node_id in range(tree_structure.node_count):
            left_child = tree_structure.children_left[node_id]
            right_child = tree_structure.children_right[node_id]
            if left_child == right_child or tree_structure.feature[node_id] != 0:
                continue
            threshold = float(tree_structure.threshold[node_id])
            if not x_min < threshold < x_max:
                continue

            n_samples = tree_structure.n_node_samples[node_id]
            impurity = tree_structure.impurity[node_id]
            n_left = tree_structure.n_node_samples[left_child]
            n_right = tree_structure.n_node_samples[right_child]
            impurity_left = tree_structure.impurity[left_child]
            impurity_right = tree_structure.impurity[right_child]
            split_importance[threshold] = float(
                n_samples * impurity - (n_left * impurity_left + n_right * impurity_right)
            )

        return split_importance


class LightGBMLocationSelector(BaseLocationSelector):
    """Select locations from the split points of a LightGBM ensemble.

    A gradient boosted ensemble is fitted to the feature against the target, and
    split thresholds are ranked by their cumulative gain across all trees. This
    tends to find informative locations that a single tree can miss.

    For ``task="classification"`` the target is label-encoded first, so any class
    labels work (for example ``{1, 2}`` or strings, as with the CART selector).
    Two classes are fitted with LightGBM's ``binary`` objective, more with its
    ``multiclass`` objective; a target with a single class has no split to learn
    and falls back to unsupervised locations.

    Requires the optional ``lightgbm`` dependency, installable with
    ``pip install pretab[lightgbm]``.

    Parameters
    ----------
    n_estimators : int, default=100
        Number of boosting rounds.
    max_depth : int, default=3
        Maximum depth of each tree.
    learning_rate : float, default=0.1
        Boosting learning rate.
    min_child_samples : int, default=20
        Minimum samples in a leaf. Also the small-sample floor below which
        quantile locations are returned.
    min_location_spacing : float, default=0.01
        Minimum distance between adjacent locations, as a fraction of the range.
    random_state : int or None, default=51
        Random state for reproducibility.
    """

    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int = 3,
        learning_rate: float = 0.1,
        min_child_samples: int = 20,
        min_location_spacing: float = 0.01,
        random_state: int | None = 51,
    ):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.min_child_samples = min_child_samples
        self.min_location_spacing = min_location_spacing
        self.random_state = random_state
        self.min_samples_floor = min_child_samples

    @staticmethod
    def _import_lightgbm():
        try:
            import lightgbm as lgb  # type: ignore[import-untyped]
        except ImportError as exc:
            raise OptionalDependencyError(
                "LightGBMLocationSelector requires the optional 'lightgbm' dependency. "
                "Install it with: pip install pretab[lightgbm]"
            ) from exc
        return lgb

    def _ordered_candidates(self, x_valid: np.ndarray, y_valid: np.ndarray, task: Task) -> tuple[list[float], object]:
        lgb = self._import_lightgbm()

        if task == "regression":
            objective = {"objective": "regression", "metric": "rmse"}
        else:
            # LightGBM needs integer class codes: its binary objective treats every
            # label > 0 as positive and it cannot read string labels.
            classes, y_valid = np.unique(y_valid, return_inverse=True)
            if len(classes) < 2:
                return [], None
            if len(classes) == 2:
                objective = {"objective": "binary", "metric": "binary_logloss"}
            else:
                objective = {"objective": "multiclass", "metric": "multi_logloss", "num_class": len(classes)}

        params = {
            **objective,
            "num_leaves": 2**self.max_depth,
            "max_depth": self.max_depth,
            "learning_rate": self.learning_rate,
            "min_child_samples": self.min_child_samples,
            "verbose": -1,
            "random_state": self.random_state,
        }

        train_data = lgb.Dataset(x_valid, label=y_valid)
        model = lgb.train(
            params,
            train_data,
            num_boost_round=self.n_estimators,
            callbacks=[lgb.log_evaluation(period=0)],
        )

        split_points = self._extract_split_points_with_gains(model, x_valid)
        if len(split_points) == 0:
            return [], None

        sorted_splits = sorted(split_points.items(), key=lambda item: item[1], reverse=True)
        thresholds = [split for split, _ in sorted_splits]
        return thresholds, None

    def _trim_over_max(self, points: list[float], context: object, max_count: int) -> list[float]:
        return points[:max_count]

    def _extract_split_points_with_gains(self, model, x: np.ndarray) -> dict[float, float]:
        """Collect split thresholds and their cumulative gains from a model."""
        x = np.asarray(x, dtype=float).ravel()
        x_min, x_max = float(x.min()), float(x.max())
        split_importance: dict[float, float] = {}

        # LightGBM reports a split at zero as the sentinel threshold +/-1e-35
        # rather than as a bin midpoint. Map it to the midpoint between the
        # values the split separates, the location CART would report.
        zero_splits = {
            1.0: self._midpoint(x[x <= 0], x[x > 0]),
            -1.0: self._midpoint(x[x < 0], x[x >= 0]),
        }

        model_dict = model.dump_model()
        for tree_info in model_dict["tree_info"]:
            self._traverse_tree(tree_info["tree_structure"], split_importance, x_min, x_max, zero_splits)

        return split_importance

    @staticmethod
    def _midpoint(left: np.ndarray, right: np.ndarray) -> float | None:
        """Midpoint between the largest ``left`` and the smallest ``right`` value."""
        if left.size == 0 or right.size == 0:
            return None
        return float((left.max() + right.min()) / 2.0)

    def _traverse_tree(
        self,
        node: dict,
        split_importance: dict,
        x_min: float,
        x_max: float,
        zero_splits: dict[float, float | None] | None = None,
    ):
        """Recursively accumulate split gains for the single feature."""
        if "split_feature" not in node:
            return

        if node["split_feature"] == 0:
            threshold = node["threshold"]
            gain = node.get("split_gain", 0.0)
            if zero_splits is not None and abs(threshold) <= _LIGHTGBM_ZERO_THRESHOLD:
                threshold = zero_splits[1.0 if threshold >= 0 else -1.0]
            if threshold is not None and x_min < threshold < x_max:
                split_importance[threshold] = split_importance.get(threshold, 0.0) + gain

        if "left_child" in node:
            self._traverse_tree(node["left_child"], split_importance, x_min, x_max, zero_splits)
        if "right_child" in node:
            self._traverse_tree(node["right_child"], split_importance, x_min, x_max, zero_splits)
