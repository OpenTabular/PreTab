"""Single source of NaN-aware 2D input validation.

Every transformer routes ``X`` through :func:`validate_2d_allow_nan` so the
"dropped columns" warning is emitted from exactly one place -- letting Python's
warning registry de-duplicate it instead of re-firing per transformer per
``transform`` -- and so ``n_features_in_`` is recorded consistently.
"""

import sys
import warnings
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Literal, cast

import numpy as np
import pandas as pd
from sklearn.utils.multiclass import type_of_target
from sklearn.utils.validation import _check_feature_names, _check_feature_names_in, check_array

from ..exceptions import ConfigWarning, DataWarning, IncompatibleParamsError, PretabDataError, invalid_param_error

__all__ = ["is_polars_frame", "polars_to_pandas", "resolve_input_features", "single_target", "validate_2d_allow_nan"]


def resolve_input_features(estimator, input_features) -> list:
    """Return the input feature names that a transformer's output names are built from.

    Follows scikit-learn's ``get_feature_names_out`` contract: explicit
    ``input_features`` need one entry per input feature and, when the estimator was
    fitted on named (DataFrame) columns, must equal ``feature_names_in_``; ``None``
    falls back to ``feature_names_in_``, else to ``x0, x1, ...``.
    """
    n_features_in_ = getattr(estimator, "n_features_in_", None)
    if input_features is not None and n_features_in_ is not None and len(input_features) != n_features_in_:
        raise invalid_param_error(
            type(estimator).__name__,
            "get_feature_names_out.input_features",
            len(input_features),
            f"must have exactly {n_features_in_} entries (one per input feature)",
        )
    names = cast(np.ndarray, _check_feature_names_in(estimator, input_features))
    return [str(name) for name in names]


def single_target(y, estimator: str, *, fix: str | None = None) -> np.ndarray:
    """Return the target that target-aware placement fits on, as a 1D array.

    Locations are placed by one decision tree or boosting model fitted on a single
    target: a column vector is flattened, while a multi-output ``y`` raises instead
    of being flattened into ``n_samples * n_outputs`` values.

    Parameters
    ----------
    y : array-like
        Target values.
    estimator : str
        Class name used in the error message.
    fix : str, optional
        How to resolve a multi-output ``y``, appended to the error message.
        Defaults to fitting on one target column or switching to unsupervised
        placement (``target_aware=False``).

    Returns
    -------
    np.ndarray of shape (n_samples,)
        The flattened single target.

    Raises
    ------
    IncompatibleParamsError
        If ``y`` has more than one output column.
    """
    y = np.asarray(y)
    if y.ndim > 1 and int(np.prod(y.shape[1:])) != 1:
        if fix is None:
            fix = (
                "fit on one target column, or use unsupervised placement (target_aware=False) "
                "for a multi-output target."
            )
        raise IncompatibleParamsError(
            f"{estimator} places locations against a single target, but y has shape {y.shape}.\nFix: {fix}"
        )
    return y.ravel()


_TaskValidationMode = Literal["off", "warn", "raise"]


def _validate_task_validation(mode: object, estimator: str) -> _TaskValidationMode:
    """Validate the requested consistency policy without normalizing it."""
    if not isinstance(mode, str) or mode not in ("off", "warn", "raise"):
        raise invalid_param_error(estimator, "task_validation", mode, "must be 'off', 'warn', or 'raise'")
    return cast(_TaskValidationMode, mode)


_TaskTargetContract = tuple[str, _TaskValidationMode, str]
_task_target_context: ContextVar[tuple[object, set[_TaskTargetContract]] | None] = ContextVar(
    "_task_target_context", default=None
)


@contextmanager
def _task_target_scope(y: object, receipts: set[_TaskTargetContract] | None = None):
    """Bind completed checks only to this target or an explicitly related fold."""
    active = _task_target_context.get()
    if receipts is None and active is not None and active[0] is y:
        yield active[1]
        return
    if receipts is None:
        receipts = set()
    token = _task_target_context.set((y, receipts))
    try:
        yield receipts
    finally:
        _task_target_context.reset(token)


def _check_task_target_once(
    y: object,
    *,
    task: str,
    mode: _TaskValidationMode,
    estimator: str,
    role: str,
    n_samples: int,
) -> None:
    if mode == "off" or y is None:
        return
    active = _task_target_context.get()
    receipts = active[1] if active is not None and active[0] is y else None
    contract = (task, mode, role)
    if receipts is not None and contract in receipts:
        return
    _validate_task_target(y, task=task, mode=mode, estimator=estimator, role=role, n_samples=n_samples)
    if receipts is not None:
        receipts.add(contract)


def _validate_task_target(
    y: object,
    *,
    task: str,
    mode: _TaskValidationMode,
    estimator: str,
    role: str,
    n_samples: int | None = None,
) -> None:
    """Diagnose clear mismatches for a validated task, mode and target-consuming role.

    Inspect only supported single-output targets. The caller retains ownership
    of target validation and passes the original target on to fitting.
    """
    if mode == "off" or not isinstance(y, (np.ndarray, pd.Series, pd.DataFrame, pd.Index, list, tuple)):
        return
    try:
        values = np.asarray(y, dtype=object) if isinstance(y, (list, tuple)) else np.asarray(y)
    except (TypeError, ValueError, OverflowError):
        return
    if (
        values.size == 0
        or values.ndim not in (1, 2)
        or (n_samples is not None and values.shape[0] != n_samples)
        or (values.ndim == 2 and values.shape[-1] != 1)
        or values.dtype.kind not in "biufOU"
        or pd.isna(values).any()
    ):
        return

    text_labels = values.dtype.kind == "U" or (
        values.dtype.kind == "O" and all(isinstance(value, str) for value in values.flat)
    )
    if values.dtype.kind == "O" and not text_labels:
        if not all(isinstance(value, (bool, int, float, np.bool_, np.integer, np.floating)) for value in values.flat):
            return
        values = np.asarray(values.tolist())
        if values.dtype.kind not in "biuf":
            return
    integer_limit = -int(np.iinfo(np.int64).min)
    if values.dtype.kind == "f" and not (-integer_limit <= float(values.min()) and float(values.max()) < integer_limit):
        return

    try:
        observed = type_of_target(y)
    except (TypeError, ValueError, OverflowError):
        return
    if task == "classification" and observed == "continuous":
        suggested = "regression"
    elif task == "regression" and observed in ("binary", "multiclass") and text_labels:
        try:
            np.asarray(values, dtype=np.float64)
        except ValueError:
            suggested = "classification"
        else:
            return
    else:
        return

    detail = f"{role} uses task={task!r}, but y has target type {observed!r}"
    fix = f"use task={suggested!r} or set task_validation='off' if this is intentional"
    if mode == "raise":
        raise invalid_param_error(estimator, "task", task, f"{detail}; {fix}.")
    warnings.warn(f"{estimator}: {detail}; {fix}.", ConfigWarning, stacklevel=2)


def is_polars_frame(X) -> bool:
    """Return True if ``X`` is a polars DataFrame, without importing polars.

    A polars object can only exist once polars has been imported, so when the
    module is absent from ``sys.modules`` ``X`` cannot be a polars frame.
    """
    polars = sys.modules.get("polars")
    return polars is not None and isinstance(X, polars.DataFrame)


def polars_to_pandas(X) -> pd.DataFrame:
    """Convert a polars DataFrame to pandas, keeping column names, order and dtypes.

    ``polars.DataFrame.to_pandas`` requires pyarrow, which neither polars nor
    PreTab depends on, so each column goes through ``Series.to_numpy`` instead:
    integer, unsigned, float, boolean and temporal columns keep their NumPy
    dtype (an integer column with nulls becomes float with NaN, as in pandas),
    while string, categorical and enum columns -- and boolean columns with nulls
    -- become ``object`` columns. Their nulls arrive as ``None`` and are mapped
    to ``NaN``, the missing marker the imputers and missing indicators recognize.
    Categorical and enum columns are first cast to strings so the native NumPy
    export also works on older Polars releases.

    Convert a frame once and take row subsets of the result: converted on its
    own, a subset can get another dtype (an integer column with a null is float
    as a whole, but int in a subset without the null).
    """
    polars = sys.modules["polars"]
    columns = {}
    for column in X.get_columns():
        if column.dtype in (polars.Categorical, polars.Enum):
            column = column.cast(str)
        values = column.to_numpy()
        if column.dtype == polars.Boolean and column.null_count() == 0:
            values = values.astype(bool, copy=False)
        if values.dtype == object:
            values = np.where(pd.isna(values), np.nan, values)
        columns[column.name] = values
    return pd.DataFrame(columns)


def reject_non_finite(X: np.ndarray, *, allow_nan: bool, estimator) -> None:
    """Raise :class:`~pretab.exceptions.PretabDataError` for non-finite values in ``X``.

    Infinite values always raise; NaN raises unless ``allow_nan``. The message names
    the estimator and the affected columns (by ``feature_names_in_`` when the
    estimator has them, else by position). ``PretabDataError`` subclasses
    ``ValueError``, the error scikit-learn's own finiteness check raises.

    Parameters
    ----------
    X : ndarray of shape (n_samples, n_features)
        Validated float input.
    allow_nan : bool
        Whether missing values (NaN) are accepted.
    estimator : object
        The calling transformer, named in the message.

    Raises
    ------
    PretabDataError
        If ``X`` contains infinite values, or NaN when ``allow_nan`` is False.
    """
    name = type(estimator).__name__
    labels = getattr(estimator, "feature_names_in_", None)

    def columns(mask: np.ndarray) -> list:
        positions = np.flatnonzero(mask.any(axis=0)).tolist()
        return [str(labels[j]) for j in positions] if labels is not None else positions

    infinite = np.isinf(X)
    if infinite.any():
        raise PretabDataError(
            f"{name} received infinite values in column(s) {columns(infinite)}, which have no "
            "finite representation. Clean or clip the input first."
        )
    if not allow_nan:
        missing = np.isnan(X)
        if missing.any():
            raise PretabDataError(
                f"{name} received missing values (NaN) in column(s) {columns(missing)}, but it needs "
                "finite input: expanding an undefined value has no meaning for this representation. "
                "Impute them first, for example with the Preprocessor's imputation parameters or "
                "missing_policy='impute'."
            )


def validate_2d_allow_nan(X, *, allow_nan: bool = True, reset: bool, estimator):
    """Coerce ``X`` to a 2D float array, optionally letting NaNs pass through.

    Parameters
    ----------
    X : array-like
        Input data.
    allow_nan : bool, default=True
        When True, missing values are preserved so a later imputer can handle
        them; when False, NaN raises. Infinite values always raise. Both raise a
        :class:`~pretab.exceptions.PretabDataError` (a ``ValueError``) naming the
        columns, see :func:`reject_non_finite`.
    reset : bool
        When True (during ``fit``) record ``estimator.n_features_in_`` and, for a
        DataFrame, ``estimator.feature_names_in_``; when False (during
        ``transform``) verify the feature count matches the value seen at ``fit``
        and raise otherwise, and check the column names as scikit-learn does
        (renamed or reordered columns raise).
    estimator : object
        The calling transformer; used for the ``n_features_in_`` side effect and
        the transform-time feature-count check.

    Returns
    -------
    X : ndarray of shape (n_samples, n_features)
        The validated float array.
    """
    _check_feature_names(estimator, X, reset=reset)
    input_shape = getattr(X, "shape", None)
    original_dim = input_shape[1] if input_shape is not None and len(input_shape) == 2 else None
    X = check_array(
        X,
        dtype=np.float64,  # type: ignore
        ensure_2d=True,
        ensure_all_finite=False,  # type: ignore
    )
    reject_non_finite(X, allow_nan=allow_nan, estimator=estimator)
    if original_dim is not None and X.shape[1] < original_dim:
        warnings.warn(
            "Some input features were dropped during check_array validation.",
            DataWarning,
            stacklevel=2,
        )
    if reset:
        estimator.n_features_in_ = X.shape[1]
    else:
        n_features_in_ = getattr(estimator, "n_features_in_", None)
        if n_features_in_ is not None and X.shape[1] != n_features_in_:
            raise PretabDataError(
                f"X has {X.shape[1]} features, but {type(estimator).__name__} "
                f"is expecting {n_features_in_} features as input."
            )
    return X
