import copy
import hashlib
import json
import logging
import os
import time
import warnings
from dataclasses import fields
from typing import cast

import numpy as np
from scipy import sparse as sp
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.utils._set_output import _get_output_config
from sklearn.utils.validation import check_is_fitted

from .compose.config import PreprocessorConfig
from .compose.factory import build_column_transformer
from .compose.feature_detection import (
    bool_columns_as_object,
    detect_column_types,
    has_column_labels,
    to_dataframe,
    with_string_labels,
)
from .compose.inspection import (
    _block_uses_task,
    _build_effective_settings_summary,
    _iter_fitted_blocks,
    block_uses_target,
    build_feature_info,
    build_feature_lineage,
    build_transformer_summary,
    feature_names_out,
    get_output_slices,
    refit_block_representation,
    representation_leaf,
)
from .compose.output import (
    compute_output_report,
    format_output,
    resolve_embedding_dimensions,
    resolve_output_format,
    to_dataframe_output,
    validate_embedding_request,
)
from .compose.serialize import (
    SCHEMA_VERSION,
    _canonicalize_feature_fingerprint,
    _repair_legacy_sparse_feature_counts,
    preprocessor_from_spec,
    preprocessor_to_spec,
)
from .core._typing import TransformerLike
from .core.logging import configure_logging, get_logger
from .core.parameters import UNSET, validate_task
from .core.policy import RepresentationPolicy, apply_constant_policy
from .core.validation import _check_task_target_once, _validate_task_validation
from .exceptions import (
    ConfigWarning,
    DataWarning,
    FrozenRepresentationError,
    IncompatibleParamsError,
    OutputBudgetError,
    PretabConfigError,
    PretabDataError,
    PretabSerializationError,
    invalid_param_error,
)
from .expansion.spline.multivariate.tensor_product import TensorProductSplineTransformer

logger = get_logger(__name__)

#: Named parameter bundles exposed through ``Preprocessor(preset=...)``. Each
#: preset supplies values only for the listed parameters; any parameter the caller
#: sets explicitly overrides the preset. ``__init__`` defaults every parameter listed
#: here to :data:`~pretab.core.parameters.UNSET` (rather than its ordinary value) so
#: "left unset" can be told apart from "explicitly passed the same value the default
#: happens to have" -- see :meth:`Preprocessor._resolved_params`. ``numerical_method``
#: is deliberately absent here: every preset resolves it from ``task`` instead, via
#: :func:`_preset_numerical_method`.
PRESETS = {
    "standard": {
        "categorical_method": "int",
        "output_dim": 7,
        "adaptive": False,
    },
    "expanded": {
        "categorical_method": "one-hot",
        "output_dim": 10,
        "adaptive": False,
    },
    "adaptive": {
        "categorical_method": "int",
        "adaptive": True,
        "min_output_dim": 7,
        "max_output_dim": 15,
    },
}


def _preset_numerical_method(task) -> str:
    """Return the preset numerical method for a given ``task``.

    Splines (``"bspline"``) are the preset default for regression, and piecewise-linear
    encoding (``"ple"``) remains the default for classification. ``task`` must already
    be validated (see :meth:`Preprocessor._resolved_params`).
    """
    return "bspline" if task == "regression" else "ple"


#: True ``__init__`` defaults for the parameters presets may override. These are
#: substituted back in by :meth:`Preprocessor._resolved_params` wherever the
#: constructor received :data:`~pretab.core.parameters.UNSET`.
_PRESET_PARAM_DEFAULTS = {
    "numerical_method": "ple",
    "categorical_method": "int",
    "output_dim": 7,
    "adaptive": False,
    "min_output_dim": 7,
    "max_output_dim": 10,
}


def _spec_json(spec: dict, **kwargs) -> str:
    """Serialize a spec to strict JSON, raising a typed error for unsupported state."""
    try:
        return json.dumps(spec, allow_nan=False, **kwargs)
    except (TypeError, ValueError) as exc:
        raise PretabSerializationError(f"The fitted state cannot be written as JSON: {exc}") from exc


def _method_summary(features, *, is_numerical: bool, config: PreprocessorConfig) -> str:
    """Summarize the resolved method(s) actually used across ``features``.

    Returns the single method name when every feature resolves to the same one
    (the common case, and historically what the fit-summary log line showed).
    When ``feature_preprocessing`` overrides make features of the same kind
    resolve to different methods, returns a "mixed: ..." listing instead of
    silently reporting just the global default.
    """
    methods = sorted({config.method_for(feature, is_numerical=is_numerical) for feature in features})
    if len(methods) <= 1:
        return methods[0] if methods else "none"
    return "mixed: " + ", ".join(methods)


class Preprocessor(TransformerMixin, BaseEstimator):
    r"""
    Preprocessor class for automated tabular feature preprocessing using scikit-learn-compatible pipelines.

    This class provides a flexible interface for preprocessing tabular datasets containing numerical and
    categorical features. It automatically detects feature types, applies user-defined or default preprocessing
    strategies, and supports both dictionary and array-style outputs. It also supports integration with external
    embedding vectors.

    Features
    --------
    - Supports a wide range of preprocessing methods for numerical and categorical features.
    - Automatically detects feature types (numerical vs. categorical).
    - Compatible with pandas and polars DataFrames and NumPy arrays (a polars frame is read
      through pandas, so it gets the same column-type detection).
    - Handles external embedding arrays for models that require learned representations.
    - Returns either a dictionary of transformed feature blocks or a single NumPy array.
    - Fully compatible with scikit-learn transformers and pipelines.

    Parameters
    ----------
    numerical_method : str, default="ple"
        Preprocessing strategy applied to every numerical column unless overridden per feature.
        Common choices: ``"ple"`` (piecewise-linear encoding), ``"minmax"`` / ``"standardization"``
        / ``"robust"`` (scaling), ``"quantile"`` (rank transform), ``"rbf"`` / ``"relu"`` /
        ``"sigmoid"`` / ``"tanh"`` (feature maps), and ``"cubicspline"`` / ``"naturalspline"`` /
        ``"pspline"`` / ``"bspline"`` (spline bases). Pass ``None`` (resolved to ``"none"``) to leave
        numerical columns unchanged. See *Notes* for the complete list.
    categorical_method : str, default="int"
        Preprocessing strategy applied to every categorical column unless overridden per feature.
        Choices: ``"int"`` (contiguous integer codes), ``"one-hot"`` (dummy columns),
        ``"onehot_from_ordinal"`` (one-hot from an already integer-coded column; raises if the
        input is not already ordinal-encoded), and ``"pretrained"`` (sentence-transformer
        language embeddings). Pass ``None`` (resolved to ``"none"``) to leave categorical
        columns unchanged.
    feature_preprocessing : dict, optional
        Mapping of column names to method strings, mappings with a ``method`` key, or
        :class:`~pretab.RepresentationConfig` values. Forms may be mixed, for example
        ``{"age": {"method": "rbf", "output_dim": 3, "params": {"gamma": 0.5}}, "city": "one-hot"}``.
        Local settings override applicable constructor-wide controls; omitted columns use the
        global methods. A local explicit width disables inherited adaptive sizing unless
        local ``adaptive=True`` also opts in. Imputation, scaling, and output formatting remain
        run-wide. Raw mappings stay live until normalization or fit; typed values detach on
        construction. See :meth:`get_resolved_config` for detached effective declarations,
        not learned state or realized widths.
    output_dim : int, default=7
        The single width knob shared by every numerical method: the number of non-bias output
        columns produced per input feature (bins for PLE/binning, centers for the feature maps,
        basis functions for the splines). The B/M/I splines clamp it into their supported
        ``[5, 50]`` range. Used as the fixed per-feature width when ``adaptive`` is False.
        When ``adaptive`` is True *and* both ``min_output_dim`` and ``max_output_dim`` are
        set, ``output_dim`` is ignored entirely: the per-feature width is chosen freely within
        ``[min_output_dim, max_output_dim]``.
    degree : int, default=3
        Polynomial / spline basis degree, used by ``"polynomial"`` and the spline methods
        (``"cubicspline"``, ``"pspline"``, ``"bspline"``, ...). Ignored by methods without a degree.
    target_aware : bool, default=True
        Whether target-aware methods (feature maps and splines) use ``y`` to place their basis
        units, e.g. decision-tree knot/center selection. Requires ``y`` to be passed to ``fit``;
        set to False for a purely unsupervised, ``y``-free fit. Pairs with ``placement_strategy``:
        when True the strategy must be ``"cart"`` or ``"lightgbm"``; when False it must be
        ``"uniform"`` or ``"quantile"``.
    placement_strategy : str, default="cart"
        How basis units / knots are placed, interpreted according to ``target_aware``. When
        ``target_aware`` is True: ``"cart"`` (a single decision tree, always available) or
        ``"lightgbm"`` (a gradient-boosted ensemble, requires the optional ``lightgbm``
        dependency). When ``target_aware`` is False: ``"uniform"`` (evenly spaced across the
        feature range) or ``"quantile"`` (spaced by the data quantiles). Applies to the feature
        maps, PLE, and the knot-based splines (``"bspline"`` / ``"mspline"`` / ``"ispline"`` /
        ``"cubicspline"`` / ``"naturalspline"``); the always-target-aware ``"ple"`` only honors the
        supervised strategies, while the penalized ``"pspline"`` only honors uniform placement.
        Multivariate tensor-product and thin-plate splines are available as standalone transformers.
    task : str, default="regression"
        Supervised task (``"regression"`` or ``"classification"``) used by target-aware methods to
        place basis units / knots against ``y``. Only consulted when ``target_aware`` is True (and
        by ``preset`` to pick ``numerical_method``). Matched exactly: any other value, e.g.
        ``"Regression"``, raises :class:`~pretab.exceptions.InvalidParamError` at ``fit``.
    adaptive : bool, default=False
        Whether adaptive-capable methods size each feature's output dimension from the data
        (within ``[min_output_dim, max_output_dim]``) instead of using the fixed ``output_dim``.
        Fixed-width methods (e.g. plain scalers) ignore this flag. When True and both bounds
        are set, ``output_dim`` itself has no effect (see above).
    min_output_dim : int, default=7
        Lower bound on the per-feature output dimension when ``adaptive`` is True. Ignored by
        fixed-width methods and when ``adaptive`` is False.
    max_output_dim : int, default=10
        Upper bound on the per-feature output dimension when ``adaptive`` is True. Ignored by
        fixed-width methods and when ``adaptive`` is False.
    random_state : int or None, default=None
        Global seed forwarded to every stochastic numerical method (PLE and feature-map
        decision trees, the ``quantile`` transformer, and target-aware spline knot
        selectors) to make ``fit`` reproducible. When ``None`` (the default) each transformer
        keeps its own default seed, so the value is only propagated when explicitly set --
        preserving prior behavior while giving a single knob to pin reproducibility. Forwarded
        by ``get_params`` / ``clone`` so an embedding host (e.g. DeepTab) can pass it through.
    scaling : str, default="minmax"
        Optional scaler inserted *before* the numerical method: ``"minmax"`` (rescale to ``[-1, 1]``)
        or ``"standardization"`` (zero mean, unit variance). Skipped automatically when the chosen
        method already scales (e.g. ``numerical_method="minmax"``).
    cat_cutoff : float or int, default=0.03
        Threshold deciding whether an integer column is treated as categorical. A float is a
        unique-ratio cutoff (``n_unique / n_rows < cat_cutoff`` -> categorical); an int is an
        absolute unique-count cutoff (``n_unique < cat_cutoff`` -> categorical). NumPy scalars
        such as ``np.int64`` or ``np.float32`` are read the same way; a boolean is rejected.
    treat_all_integers_as_numerical : bool, default=False
        If True, every integer-typed column is treated as numerical regardless of cardinality,
        bypassing the ``cat_cutoff`` heuristic.
    numerical_imputation : str or None, default="median"
        Strategy for the ``SimpleImputer`` that runs *before* every numerical method. Accepts
        any ``sklearn`` strategy (``"median"``, ``"mean"``, ``"most_frequent"``, ``"constant"``).
        ``None`` disables imputation, so NaNs reach the numerical transformers unchanged: the
        scalers, splines and ``rbf`` / ``relu`` / ``sigmoid`` / ``tanh`` feature maps propagate a
        missing value as NaN in that feature's output, while the finite-input methods
        (``"ple"``, ``"custombin"``, ``"fourier"``, ``"polynomial"``) raise.
    categorical_imputation : str or None, default="most_frequent"
        Strategy for the ``SimpleImputer`` that runs *before* every categorical method. ``None``
        disables imputation for categorical columns.
    add_missing_indicator : bool, default=False
        If True, append a binary (0/1) missing-value indicator column for each imputed feature
        that has missing values at ``fit`` (scikit-learn's ``MissingIndicator``, computed on the raw
        input next to the representation, so it never passes through the scaler or basis; a
        standalone :class:`~pretab.transformers.MissingStateIndicator` is used instead when
        imputation is disabled for that column kind). Applies to both numerical and categorical
        pipelines.
    missing_policy : {"error", "propagate", "impute", "impute_with_indicator", "separate_state"} or None, default=None
        High-level missing-value strategy. ``None`` (default) keeps the explicit
        ``numerical_imputation`` / ``categorical_imputation`` / ``add_missing_indicator``
        parameters authoritative. When set it overrides them:

        - ``"error"`` -- raise :class:`~pretab.exceptions.PretabDataError` if any missing
          value is present at ``fit`` or ``transform``.
        - ``"propagate"`` -- disable imputation so NaNs reach the transformers unchanged
          (each family applies its own missing-value contract).
        - ``"impute"`` -- impute with the configured strategy (no indicator).
        - ``"impute_with_indicator"`` -- impute and append a raw 0/1 missing indicator column,
          as ``add_missing_indicator=True`` does.
        - ``"separate_state"`` -- impute for the representation *and* emit a dedicated
          ``__missing`` column per feature that stays outside the ordinary basis, so a
          downstream model can learn a separate response to missingness.
    policy : RepresentationPolicy or dict or None, default=None
        Central edge-case policy (see :class:`~pretab.RepresentationPolicy`) governing how
        constant columns, out-of-range values, missing values, and non-finite inputs are
        handled. ``None`` uses the default policy, which reproduces the library's historical
        behaviour. Pass a mapping such as ``{"constant": "error"}`` to tighten a single axis.
    max_output_features : int or None, default=None
        Upper bound on the total number of output columns produced across all input
        features. ``None`` disables the check. A violation is handled per
        ``overflow_policy``.
    max_features_per_input : int or None, default=None
        Upper bound on the actual output width of each single feature or joint
        feature group, including raw missing indicators. A group counts as one
        unit; its width is not divided among sources. ``None`` disables the check.
        A violation is handled per ``overflow_policy``.
    max_dense_memory : int or None, default=None
        Upper bound, in bytes, on the estimated dense output footprint
        (``n_rows * total_output_dim_ * itemsize``) evaluated against the training
        data at ``fit``. ``None`` disables the check. A violation is handled per
        ``overflow_policy``. See :meth:`estimate_memory` to estimate this for any
        input.
    overflow_policy : {"error", "warn", "ignore"}, default="error"
        What to do when a configured output budget is exceeded: ``"error"`` raises
        :class:`~pretab.exceptions.OutputBudgetError`, ``"warn"`` emits a
        :class:`~pretab.exceptions.ConfigWarning`, ``"ignore"`` proceeds silently.
        Only takes effect when at least one budget parameter above is set.
    output_structure : {"matrix", "blocks"}, default="matrix"
        Top-level shape ``transform`` / ``fit_transform`` return when ``return_array`` is not
        passed explicitly. ``"matrix"`` (the default) returns a single stacked array, so a
        plain ``sklearn.pipeline.Pipeline([("pretab", Preprocessor(...)), ("model",
        estimator)])`` composes like any other transformer. ``"blocks"`` returns the dict of
        per-feature blocks instead (the library's pre-1.0 default), useful for inspection or
        when a downstream step consumes named blocks directly. Passing ``return_array``
        explicitly to ``transform`` / ``fit_transform`` always overrides this setting.
    output_format : {"dense", "sparse", "auto"}, default="dense"
        Container used for the transformed output. ``"dense"`` (the default, for
        backward compatibility) returns NumPy arrays; ``"sparse"`` returns SciPy
        CSR matrices (a single stacked CSR when ``return_array=True``, otherwise CSR
        blocks in the output dict); ``"auto"`` selects ``"sparse"`` when the density of
        the training output falls below ``0.3`` and ``"dense"`` otherwise. The choice is
        made once at ``fit`` (stored in ``output_format_``), so every ``transform``
        returns the same container regardless of the batch. Ignored when
        :meth:`set_output` requests a pandas or polars DataFrame. Every ``transform``
        records the format and its memory footprint in ``output_report_``.
    dtype : numpy dtype or None, default=None
        Optional dtype to cast the transformed output to (e.g. ``numpy.float32`` to
        halve memory). ``None`` keeps the native ``float64`` output. A builtin
        specifier such as ``float`` is stored in a spec as the numpy dtype it denotes.
    verbose : int, default=0
        Verbosity level controlling ``fit``-time logging, applied through the shared
        ``"pretab"`` logger so a single setting on this entry point governs the whole
        package (including the individual numerical/categorical transformers). Accepts an
        int ``0``-``3`` and also ``bool`` (``True`` -> ``1``, ``False`` -> ``0``):

        - ``0`` -- silent on the happy path (only :class:`~pretab.PretabWarning` data warnings).
        - ``1`` -- one fit-summary line (feature counts, resolved methods, total output width, duration).
        - ``2`` -- the per-feature table that :meth:`get_feature_info` builds.
        - ``3`` -- internal decisions (fitted bins / knots / centers).

        A value above ``3`` logs like ``3``.

        Stored verbatim and forwarded by ``get_params`` / ``clone``, so an embedding host
        (e.g. DeepTab) can pass it straight through ``Preprocessor(**kwargs)``. PreTab never
        configures the root logger or attaches a handler when the host already owns one (on
        the ``"pretab"`` logger or on an ancestor, such as a root handler from
        :func:`logging.basicConfig`), so ``verbose=0`` keeps PreTab silent under a host's own
        logging and every message is printed once. Each fit applies its own level, so a later
        fit with a higher ``verbose`` logs more.
    preset : {"standard", "expanded", "adaptive"} or None, default=None
        Optional named configuration bundle applied as a transparent alias. A preset only
        fills in parameters left at their defaults; any parameter set explicitly always wins.
        Every preset resolves ``numerical_method`` from ``task``: ``"bspline"`` for
        ``task="regression"``, ``"ple"`` for ``task="classification"``.
        ``"standard"`` is the balanced baseline, ``"expanded"`` widens the numerical basis
        and one-hot encodes categoricals, and ``"adaptive"`` sizes each feature's width
        from the data within ``[7, 15]``. Call :meth:`get_resolved_config` to see the
        effective parameters. ``None`` (default) uses the individual parameters unchanged.
    feature_groups : mapping or sequence, default=None
        Ordered named declarations of source columns and representation settings.
        Constructor inputs remain unchanged; :meth:`get_resolved_config` returns
        detached declarations with canonical methods and applicable settings.
        ``None`` or an empty collection keeps single-column processing. Each
        nonempty declaration fits one joint block over its ordered sources.

    Attributes
    ----------
    column_transformer\_ : ColumnTransformer
        The internal scikit-learn column transformer that handles feature-wise preprocessing.
        Set when the preprocessor is fitted. Each column gets one step, named ``num_<col>``
        / ``cat_<col>`` whenever scikit-learn accepts that name; a label scikit-learn
        cannot embed in a step name (one starting with ``_`` or containing ``__``) gets a
        positional step name such as ``num_col0`` instead. Block keys, feature names and
        lineage always use the column label. It is fitted on the string form of every column
        label (scikit-learn reads an integer column selector as a position), so a column
        labelled ``1`` appears there as ``"1"``.
    n_features_in\_ : int
        Number of input features seen during ``fit``.
    feature_names_in\_ : ndarray of str
        Names of the input features seen during ``fit``. Defined only when every
        column label of ``X`` is a string (a DataFrame or dict); a NumPy array has
        no feature names.
    total_output_dim\_ : int
        Total number of output columns produced across all input features
        (equals the width of ``transform(..., return_array=True)``).
    output_dims\_ : dict
        Per-feature expanded output-column counts, keyed by input feature name.
        The values sum to ``total_output_dim_``.
    output_format\_ : {"dense", "sparse"}
        The output container resolved at ``fit`` from ``output_format`` (``"auto"``
        is decided from the training output's density).
    output_report\_ : dict
        Memory report for the most recent ``transform``, with keys ``format``
        (``"dense"`` or ``"sparse"``), ``shape``, ``density``, ``dense_bytes``,
        ``actual_bytes``, and ``memory_saved_bytes``. Set on every ``transform``.
    embeddings\_ : bool
        Whether embedding vectors were provided at ``fit`` time and are expected in transformation.
    embedding_dimensions\_ : dict
        Dictionary of embedding feature names to their expected dimensionality.

    Notes
    -----
    Available ``numerical_method`` values: ``"none"``, ``"minmax"``, ``"standardization"``,
    ``"robust"``, ``"quantile"``, ``"polynomial"``, ``"box-cox"``, ``"yeo-johnson"``, ``"ple"``,
    ``"custombin"``, ``"rbf"``, ``"relu"``, ``"sigmoid"``, ``"tanh"``, ``"cubicspline"``,
    ``"naturalspline"``, ``"pspline"``, ``"bspline"``, ``"mspline"``, ``"ispline"``,
    ``"fourier"``.

    Box-Cox requires strictly positive input, so ``"box-cox"`` first rescales each column into
    ``[1e-3, 1]`` with a min-max scaler fitted on the training data. That scaler's output is
    floored at ``1e-3``: a value below the training minimum transforms like the minimum, while
    values above the training maximum still extrapolate.

    Available ``categorical_method`` values: ``"int"``, ``"one-hot"``, ``"onehot_from_ordinal"``,
    ``"pretrained"``, ``"none"``. The ``"pretrained"`` method requires the optional
    ``sentence-transformers`` dependency (``pip install "pretab[embeddings]"``).

    Method names are resolved case-insensitively and ignore ``-`` / ``_`` / space separators, so
    ``"one-hot"``, ``"one_hot"`` and ``"OneHot"`` are equivalent. Common synonyms and abbreviations
    are also accepted, e.g. ``"std"`` / ``"standard"`` -> ``"standardization"``, ``"ohe"`` /
    ``"dummy"`` -> ``"one-hot"``, ``"ordinal"`` / ``"label"`` -> ``"int"``, ``"poly"`` ->
    ``"polynomial"``, and ``"passthrough"`` -> ``"none"``.

    A column with no observed value at ``fit`` keeps its block: the imputers fill it with ``0``
    (or ``fill_value`` for ``strategy="constant"``), so it is fitted as a constant column, and
    ``fit`` emits a :class:`~pretab.exceptions.DataWarning` naming it. A method that cannot be
    fitted on such a column raises a :class:`~pretab.exceptions.PretabDataError` naming it.

    Boolean columns (``bool`` and pandas' nullable ``boolean``) are categorical and are encoded
    like any other binary categorical column, with the categories ``False`` and ``True``; a
    missing value of the nullable ``boolean`` dtype is treated as missing (``NaN``).

    ``transform`` returns a single stacked array by default (``output_structure="matrix"``),
    or a dict of per-feature blocks keyed ``num_<col>`` / ``cat_<col>`` when
    ``output_structure="blocks"``. Passing ``return_array`` explicitly to ``transform`` /
    ``fit_transform`` always overrides ``output_structure`` for that call.

    Examples
    --------
    Basic usage -- PLE for numerics and integer codes for categoricals (the defaults):

    >>> import pandas as pd
    >>> from pretab import Preprocessor
    >>> df = pd.DataFrame({"age": [25, 32, 47, 51], "gender": ["M", "F", "F", "M"]})
    >>> y = [0.1, 0.4, 0.9, 1.2]
    >>> pre = Preprocessor()
    >>> out = pre.fit_transform(df, y)
    >>> out.ndim
    2

    Cubic-spline basis for numerics with one-hot encoded categoricals:

    >>> pre = Preprocessor(numerical_method="cubicspline", categorical_method="one-hot",
    ...                    output_dim=10, degree=3)
    >>> out = pre.fit_transform(df, y)

    Radial-basis feature maps with target-aware center placement:

    >>> pre = Preprocessor(numerical_method="rbf", target_aware=True, task="regression",
    ...                    output_dim=8)
    >>> out = pre.fit_transform(df, y)

    A different method per column via ``feature_preprocessing``:

    >>> pre = Preprocessor(feature_preprocessing={"age": "pspline", "gender": "one-hot"})
    >>> out = pre.fit_transform(df, y)

    Data-driven (adaptive) width:

    >>> pre = Preprocessor(numerical_method="ple", adaptive=True,
    ...                    min_output_dim=4, max_output_dim=12)
    >>> arr = pre.fit_transform(df, y)
    >>> arr.ndim
    2

    Per-feature blocks instead of a single matrix:

    >>> pre = Preprocessor(output_structure="blocks")
    >>> out = pre.fit_transform(df, y)
    >>> sorted(out.keys())
    ['cat_gender', 'num_age']
    """

    def __init__(
        self,
        numerical_method=UNSET,
        categorical_method=UNSET,
        feature_preprocessing=None,
        output_dim=UNSET,
        degree=3,
        target_aware=True,
        placement_strategy="cart",
        task="regression",
        adaptive=UNSET,
        min_output_dim=UNSET,
        max_output_dim=UNSET,
        random_state=None,
        scaling="minmax",
        cat_cutoff=0.03,
        treat_all_integers_as_numerical=False,
        numerical_imputation: str | None = "median",
        categorical_imputation: str | None = "most_frequent",
        add_missing_indicator=False,
        missing_policy=None,
        policy=None,
        max_output_features=None,
        max_features_per_input=None,
        max_dense_memory=None,
        overflow_policy="error",
        output_structure="matrix",
        output_format="dense",
        dtype=None,
        verbose=0,
        preset=None,
        *,
        feature_groups=None,
        task_validation="off",
    ):
        """
        Initialize the Preprocessor with various transformation options for tabular data.

        See the :class:`Preprocessor` class docstring for the full parameter reference,
        available ``numerical_method`` / ``categorical_method`` values, and usage examples.
        """

        self.numerical_method = numerical_method
        self.categorical_method = categorical_method
        self.feature_preprocessing = feature_preprocessing
        self.output_dim = output_dim
        self.degree = degree
        self.target_aware = target_aware
        self.placement_strategy = placement_strategy
        self.task = task
        self.adaptive = adaptive
        self.min_output_dim = min_output_dim
        self.max_output_dim = max_output_dim
        self.random_state = random_state
        self.scaling = scaling
        self.cat_cutoff = cat_cutoff
        self.treat_all_integers_as_numerical = treat_all_integers_as_numerical
        self.numerical_imputation = numerical_imputation
        self.categorical_imputation = categorical_imputation
        self.add_missing_indicator = add_missing_indicator
        self.missing_policy = missing_policy
        self.policy = policy
        self.max_output_features = max_output_features
        self.max_features_per_input = max_features_per_input
        self.max_dense_memory = max_dense_memory
        self.overflow_policy = overflow_policy
        self.output_structure = output_structure
        self.output_format = output_format
        self.dtype = dtype
        self.verbose = verbose
        self.preset = preset
        self.feature_groups = feature_groups
        self.task_validation = task_validation

    def __setstate__(self, state):
        super().__setstate__(state)
        if not hasattr(self, "feature_groups"):
            self.feature_groups = None
        self.__dict__.setdefault("task_validation", "off")
        _repair_legacy_sparse_feature_counts(self)

    def fit(self, X, y=None, embeddings=None):
        """
        Fit the preprocessor to the input data and target labels.

        Parameters
        ----------
        X : pandas.DataFrame, polars.DataFrame, numpy.ndarray, or dict
            The input features. A polars frame is converted to pandas with the same column
            names, order and dtypes (no ``pyarrow`` needed); an array (or a list of rows) has
            its columns named ``feature_0``, ``feature_1``, ...., and the numeric columns of
            an object array are re-inferred before the column types are detected.
            A frame or dict is matched by column name, an array (or a list of rows) by position.
        y : array-like, default=None
            Target values (used for decision tree-based methods).
        embeddings : np.ndarray or list of np.ndarray, optional
            External embedding arrays to be passed and validated.

        Returns
        -------
        self : Preprocessor
            Fitted instance of the preprocessor.

        Raises
        ------
        PretabDataError
            If a column has no observed (non-missing) value and its method cannot be
            fitted on such a column (e.g. the splines or Box-Cox on the imputed constant).
            The message names the column.
            Also if ``X`` has a duplicate column label, or two column labels share a string
            form (e.g. ``1`` and ``"1"``): every column is routed by the string form of
            its label, so such columns could not be told apart.
        EmptyDataError
            If ``X`` has columns but no rows (a subclass of ``PretabDataError`` and
            ``ValueError``).

        Warns
        -----
        DataWarning
            If a column has no observed (non-missing) value. Its block is kept and fitted
            on the entirely missing column, a single constant once imputed.
        """

        if self.is_frozen():
            raise FrozenRepresentationError(
                f"Cannot fit a frozen {type(self).__name__}. Use refit() to fit a fresh copy."
            )

        verbose = int(self.verbose or 0)
        if verbose > 0:
            configure_logging(verbose)
        start_time = time.perf_counter()

        resolved = self._resolved_params()
        config = self._fit_config(resolved)

        if config.feature_groups:
            group_frame = to_dataframe(X)
            group_numerical, _ = detect_column_types(
                group_frame,
                cat_cutoff=resolved["cat_cutoff"],
                treat_all_integers_as_numerical=resolved["treat_all_integers_as_numerical"],
                estimator_name=type(self).__name__,
            )
            config.validate_feature_groups(group_frame.columns, group_numerical, y=y)
            with_string_labels(group_frame)

        fitted_on_array = not has_column_labels(X)
        X = to_dataframe(X)

        self._validate_feature_overrides(X)

        if self.missing_policy == "error":
            self._reject_missing(X)

        self.embeddings_ = False
        self.embedding_dimensions_ = {}
        if embeddings is not None:
            self.embeddings_ = True
            self.embedding_dimensions_ = resolve_embedding_dimensions(embeddings, n_samples=len(X))

        numerical_features, categorical_features = detect_column_types(
            X,
            cat_cutoff=resolved["cat_cutoff"],
            treat_all_integers_as_numerical=resolved["treat_all_integers_as_numerical"],
            estimator_name=type(self).__name__,
        )

        self.policy_ = RepresentationPolicy.resolve(self.policy)
        self.numerical_features_ = list(numerical_features)
        self.categorical_features_ = list(categorical_features)
        # A feature without any observed value (e.g. an optional field that is empty
        # in this training window or CV fold) still gets its block, fitted on a
        # column that is missing throughout (a single constant once imputed).
        empty_features = list(X.columns[X.isna().to_numpy().all(axis=0)]) if len(X) else []
        if empty_features:
            warnings.warn(
                f"{type(self).__name__} received column(s) {empty_features} with no observed (non-missing) "
                "value at fit. Their blocks are kept but fitted on an entirely missing column (a single "
                "constant value once imputed), so they carry no information until the preprocessor is "
                "refit on data where those columns are observed.",
                DataWarning,
                stacklevel=2,
            )
        if numerical_features and self.policy_.constant != "allow":
            numeric_values = X[numerical_features].to_numpy(dtype=np.float64, na_value=np.nan, copy=True)
            # An empty column is represented by one constant value, so the policy
            # treats it like any other constant column.
            numeric_values[:, np.isnan(numeric_values).all(axis=0)] = 0.0
            apply_constant_policy(numeric_values, self.policy_, estimator=self)

        self._validate_fit_output()
        fit_summary = self._resolved_config_summary(resolved, config, numerical_features=numerical_features)

        # Ask ColumnTransformer to assemble the representation in the requested
        # container whenever its component outputs permit it. In particular,
        # explicit sparse output must not densely stack sparse one-hot blocks.
        sparse_threshold = {"dense": 0.0, "auto": 0.3, "sparse": 1.0}[self.output_format]
        self.column_transformer_ = build_column_transformer(
            config,
            numerical_features,
            categorical_features,
            sparse_threshold=sparse_threshold,
        )
        vars(self).pop("_fit_config_", None)
        # The Preprocessor wraps its own output (set_output / output_format), so the
        # internal steps always produce plain arrays. Otherwise a global
        # ``sklearn.set_config(transform_output="pandas")`` reaches them and the
        # sparse OneHotEncoder refuses pandas output.
        self.column_transformer_.set_output(transform="default")
        # ColumnTransformer.fit runs fit_transform internally; keep the training
        # output to resolve output_format="auto" once, from the training density.
        X_ct = self._column_transformer_input(X)
        self._check_placement_target(self.column_transformer_, y, config.task, resolved["task_validation"], len(X_ct))
        try:
            training_output = self.column_transformer_.fit_transform(X_ct, y)
        except ValueError as exc:
            if empty_features and not isinstance(exc, PretabConfigError):
                self._raise_for_empty_features(X_ct, y, empty_features, config)
            raise
        if not sp.issparse(training_output):
            training_output = np.asarray(training_output)
        self.output_format_ = resolve_output_format(training_output, self.output_format)
        self.n_features_in_ = X.shape[1]
        # scikit-learn convention: feature names are recorded only for named input.
        if not fitted_on_array and all(isinstance(label, str) for label in X.columns):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        elif hasattr(self, "feature_names_in_"):
            del self.feature_names_in_

        self._enforce_output_budget(X.shape[0])

        if config.feature_groups:
            for block in _iter_fitted_blocks(self.column_transformer_):
                if block.group_id is not None:
                    leaf = representation_leaf(block.transformer)
                    if isinstance(leaf, TensorProductSplineTransformer):
                        leaf._penalty_source_axes_ = tuple(block.columns)

        if verbose >= 1:
            numerical_summary = _method_summary(numerical_features, is_numerical=True, config=config)
            categorical_summary = _method_summary(categorical_features, is_numerical=False, config=config)
            logger.info(
                "fit complete: %d numerical (%s) + %d categorical (%s) feature(s) -> %d output columns in %.3fs",
                len(numerical_features),
                numerical_summary,
                len(categorical_features),
                categorical_summary,
                len(self.get_feature_names_out()),
                time.perf_counter() - start_time,
            )
        if verbose >= 2:
            info = self.get_feature_info(verbose=False)
            for line in build_transformer_summary(*info):
                logger.debug(line)
        if verbose >= 3:
            self._log_internal_decisions()

        self._fit_config_ = fit_summary
        self.__dict__.pop("_stale_reason", None)
        return self

    def transform(self, X, embeddings=None, return_array=None):
        """
        Transform the input data using the fitted column transformer.

        Parameters
        ----------
        X : pandas.DataFrame, polars.DataFrame, numpy.ndarray, or dict
            Input features to transform. A DataFrame or dict is matched to the fitted
            columns by label, integer labels included. An array (or a list of rows) is matched by
            position: after a fit on string-labelled columns it takes those names
            (numeric columns of an object array are
            re-inferred), with scikit-learn's usual warning that ``X`` does not have
            valid feature names. Likewise, a DataFrame passed after a fit on an array
            is matched by position, with a warning that ``X`` has feature names when
            its labels differ from the fitted synthetic labels. After a fit on
            non-string labels, an array is matched by position without a feature-name
            warning.
        embeddings : np.ndarray or list of np.ndarray, optional
            External embeddings to attach to dictionary output. Required when
            embeddings were supplied during ``fit`` and unsupported when the
            resolved output is a single array or :meth:`set_output` requests a DataFrame.
        return_array : bool or None, default=None
            If True, return a single stacked NumPy array; if False, return a dict of
            transformed arrays. ``None`` (the default) resolves from ``output_structure``:
            ``"matrix"`` behaves like ``True``, ``"blocks"`` like ``False``. Pass this
            explicitly to override ``output_structure`` for a single call.

        Returns
        -------
        dict, np.ndarray, scipy.sparse matrix, or DataFrame
            Transformed data. A single stacked array by default (``output_structure=
            "matrix"``); a dict of per-feature blocks when ``output_structure="blocks"``
            (or ``return_array=False``); a SciPy CSR matrix (or CSR blocks) when
            ``output_format`` resolves to ``"sparse"``; or a pandas / polars DataFrame
            when configured via :meth:`set_output` or a global
            ``sklearn.set_config(transform_output=...)``. That setting applies to this
            output only: the internal per-column steps always produce arrays.
            A pandas DataFrame keeps the index of ``X``.

        Raises
        ------
        PretabDataError
            If input matched by position has a different number of columns than
            ``n_features_in_``, or named input is missing a fitted group source.
        """

        check_is_fitted(self)

        X = self._align_input(X)

        if self.missing_policy == "error":
            self._reject_missing(X)

        resolved_return_array = (self.output_structure == "matrix") if return_array is None else return_array

        container = _get_output_config("transform", self)["dense"]
        output_kind = container if container in ("pandas", "polars") else ("array" if resolved_return_array else "dict")
        validate_embedding_request(embeddings, expected=self.embeddings_, output_kind=output_kind)

        transformed_X = self.column_transformer_.transform(self._column_transformer_input(X))
        if not sp.issparse(transformed_X):
            transformed_X = np.asarray(transformed_X)
        if self.dtype is not None:
            transformed_X = transformed_X.astype(self.dtype, copy=False)

        # Spec files written before output_format_ existed keep the per-call choice.
        output_format = getattr(self, "output_format_", self.output_format)
        fmt, self.output_report_ = compute_output_report(transformed_X, output_format)

        if container in ("pandas", "polars"):
            # Pass X's index explicitly: sklearn's set_output wrapper keeps the index of
            # a returned DataFrame instead of restoring the input's.
            return to_dataframe_output(transformed_X, self.get_feature_names_out(), container, index=X.index)

        slices = None if resolved_return_array else get_output_slices(self.column_transformer_)
        return format_output(
            transformed_X,
            return_array=resolved_return_array,
            slices=slices,
            embeddings=embeddings,
            embeddings_expected=self.embeddings_,
            embedding_dimensions=self.embedding_dimensions_,
            output_format=fmt,
        )

    def fit_transform(self, X, y=None, embeddings=None, return_array=None):
        """
        Convenience method that fits the preprocessor and transforms the data.

        Parameters
        ----------
        X : pandas.DataFrame, polars.DataFrame, numpy.ndarray, or dict
            Input features.
        y : array-like, optional
            Target values.
        embeddings : np.ndarray or list of np.ndarray, optional
            Optional embedding arrays.
        return_array : bool or None, default=None
            Whether to return a stacked NumPy array or a dictionary of arrays. ``None``
            (the default) resolves from ``output_structure``.

        Returns
        -------
        dict or np.ndarray
            Transformed dataset in the specified output format.
        """

        return self.fit(X, y, embeddings=embeddings).transform(X, embeddings, return_array)

    @staticmethod
    def _fit_config(resolved):
        return PreprocessorConfig.from_params(
            **{field.name: resolved[field.name] for field in fields(PreprocessorConfig)}
        )

    def _validate_feature_overrides(self, frame):
        if self.feature_preprocessing:
            unknown_features = set(self.feature_preprocessing) - set(frame.columns)
            if unknown_features:
                raise invalid_param_error(
                    type(self).__name__,
                    "feature_preprocessing",
                    sorted(unknown_features),
                    "every key must name a column present in X",
                    valid=frame.columns,
                )

    def _validate_fit_output(self):
        valid_formats = ("auto", "dense", "sparse")
        if self.output_format not in valid_formats:
            raise invalid_param_error(
                type(self).__name__,
                "output_format",
                self.output_format,
                "must be one of 'auto', 'dense', 'sparse'",
                valid=set(valid_formats),
            )

        valid_structures = ("matrix", "blocks")
        if self.output_structure not in valid_structures:
            raise invalid_param_error(
                type(self).__name__,
                "output_structure",
                self.output_structure,
                "must be one of 'matrix', 'blocks'",
                valid=set(valid_structures),
            )

    def _check_placement_target(self, transformer, y, task, mode, n_samples, *, estimator=None):
        if mode == "off" or y is None:
            return
        blocks = transformer.get_params(deep=False)["transformers"]
        if any(_block_uses_task(block) for _, block, _ in blocks):
            _check_task_target_once(
                y,
                task=task,
                mode=mode,
                estimator=estimator or type(self).__name__,
                role="target-aware placement",
                n_samples=n_samples,
            )

    def _preflight_task_target(self, X, y, *, outer_mode="off", owner=None):
        """Check active placement contracts on a wrapper's full input before it fits clones."""
        _validate_task_validation(self.task_validation, type(self).__name__)
        if y is None or (self.task_validation == "off" and outer_mode == "off"):
            return
        resolved = self._resolved_params()
        config = self._fit_config(resolved)
        frame = to_dataframe(X)
        self._validate_feature_overrides(frame)
        if self.missing_policy == "error":
            self._reject_missing(frame)
        numerical, categorical = detect_column_types(
            frame,
            cat_cutoff=config.cat_cutoff,
            treat_all_integers_as_numerical=config.treat_all_integers_as_numerical,
            estimator_name=type(self).__name__,
        )
        if config.feature_groups:
            config.validate_feature_groups(frame.columns, numerical, y=y)
        with_string_labels(frame)
        self._validate_fit_output()
        transformer = build_column_transformer(config, numerical, categorical)
        self._check_placement_target(transformer, y, config.task, outer_mode, len(frame), estimator=owner)
        self._check_placement_target(transformer, y, config.task, resolved["task_validation"], len(frame))

    def _resolved_params(self):
        """Return the effective parameters after expanding ``preset``.

        Parameters that presets can fill in default to :data:`UNSET` in
        ``__init__`` rather than to their ordinary value, so a caller who
        explicitly passes that same ordinary value (e.g. ``adaptive=False``,
        which is also the plain constructor default) is still recognized as
        having set it -- an explicit value always takes precedence over the
        preset, no matter what it equals. Parameters left at ``UNSET`` fall
        back to the preset's value, or to their ordinary default when no
        preset supplies one. The ``preset`` key is dropped from the returned
        mapping.

        Raises
        ------
        InvalidParamError
            If ``task`` or ``preset`` is invalid. ``task`` is validated before a
            preset derives ``numerical_method`` from it.
        """
        params = self.get_params(deep=False)
        preset = params.pop("preset", None)
        _validate_task_validation(params["task_validation"], type(self).__name__)
        resolved = {key: (_PRESET_PARAM_DEFAULTS[key] if value is UNSET else value) for key, value in params.items()}
        validate_task(resolved["task"], type(self).__name__)
        if preset is None:
            return resolved
        if preset not in PRESETS:
            raise invalid_param_error(
                type(self).__name__,
                "preset",
                preset,
                "must be one of " + ", ".join(repr(name) for name in sorted(PRESETS)),
                valid=set(PRESETS),
            )
        for key, preset_value in PRESETS[preset].items():
            if params.get(key, UNSET) is UNSET:
                resolved[key] = preset_value
        if params.get("numerical_method", UNSET) is UNSET:
            resolved["numerical_method"] = _preset_numerical_method(resolved["task"])
        return resolved

    def get_resolved_config(self):
        """Return the effective parameter mapping after ``preset`` expansion.

        When ``preset`` is set, its bundled values fill in every parameter the
        caller left at its default while explicitly-set parameters win; the
        ``preset`` key itself is removed. Declared ``feature_preprocessing``
        entries become ordinary mappings with canonical methods and applicable
        inherited settings, using the same resolver as fitting. Explicit
        ``feature_groups`` become an ordered list of mappings with original
        source labels and resolved representation settings. Other global keys
        retain their preset-expanded values.

        The result is detached from caller-owned containers and resolves current
        parameters before or after fit. It does not describe the last fitted
        graph, infer an input schema, or guarantee realized output widths.

        Returns
        -------
        dict
            The resolved parameter mapping.

        Raises
        ------
        InvalidParamError
            If ``task``, ``task_validation``, ``preset``, or a declared representation is invalid.
        """
        resolved = self._resolved_params()
        if resolved["feature_preprocessing"] or resolved["feature_groups"] is not None:
            return self._resolved_config_summary(resolved, self._fit_config(resolved))
        return copy.deepcopy(resolved)

    @staticmethod
    def _resolved_config_summary(resolved, config: PreprocessorConfig, *, numerical_features=None):
        resolved = dict(resolved)
        if resolved["feature_preprocessing"]:
            numerical = None if numerical_features is None else set(numerical_features)
            resolved["feature_preprocessing"] = {
                feature: config.representation_for(
                    feature, is_numerical=None if numerical is None else feature in numerical
                ).to_dict()
                for feature in config.feature_preprocessing
            }
        if resolved["feature_groups"] is not None:
            resolved["feature_groups"] = [
                {
                    "name": group.name,
                    "columns": list(group.columns),
                    "representation": config.group_representation_for(group).to_dict(),
                }
                for group in config.feature_groups
            ]
        return copy.deepcopy(resolved)

    def get_feature_names_out(self, input_features=None):
        """
        Get output feature names for transformation.

        Delegates to the fitted internal :class:`~sklearn.compose.ColumnTransformer`,
        returning one name per output column of the stacked array produced by
        ``transform(..., return_array=True)``.

        Parameters
        ----------
        input_features : array-like or None, default=None
            Input feature names, following scikit-learn's convention. When the
            preprocessor was fitted on named (string-labelled) columns they must equal
            ``feature_names_in_``. When it was fitted without feature names (a NumPy
            array, a list of rows or a frame with non-string column labels), any
            ``n_features_in_`` names are accepted and used in place of the fitted
            ones, so names propagate through a ``Pipeline`` whose upstream steps
            output arrays. Non-string labels are converted to strings in the output
            names, so the labels seen at fit (e.g. ``[0, 1]``) are accepted as given.

        Returns
        -------
        feature_names_out : numpy.ndarray of str
            Transformed feature names.

        Raises
        ------
        ValueError
            If ``input_features`` does not have ``n_features_in_`` entries, or differs
            from ``feature_names_in_`` when that is defined.
        """

        check_is_fitted(self)
        if input_features is not None:
            input_features = np.asarray(input_features, dtype=object)
            if len(input_features) != self.n_features_in_:
                raise ValueError(
                    f"input_features should have length equal to number of features "
                    f"({self.n_features_in_}), got {len(input_features)}"
                )
            fitted_names = getattr(self, "feature_names_in_", None)
            if fitted_names is not None:
                if not np.array_equal(fitted_names, input_features):
                    raise ValueError("input_features is not equal to feature_names_in_")
                input_features = None
        return np.array(feature_names_out(self.column_transformer_, input_features))

    def get_feature_lineage(self):
        """Return per-output-column provenance for the fitted preprocessor.

        Each :class:`~pretab.core.representation.FeatureLineage` record maps one
        output column back to its source feature(s), representation family, and
        component, covering 100% of the columns produced by
        :meth:`get_feature_names_out` (and in the same order).

        Returns
        -------
        lineage : list of FeatureLineage
            One record per output column of the transformed array.
        """
        check_is_fitted(self)
        return build_feature_lineage(self.column_transformer_)

    @property
    def total_output_dim_(self) -> int:
        """Total number of output columns produced across all input features.

        Fitted attribute (available only after ``fit``). Defined as
        ``len(self.get_feature_names_out())`` so it always equals the true width
        of the array returned by ``transform(..., return_array=True)``.
        """
        check_is_fitted(self)
        return len(self.get_feature_names_out())

    @property
    def output_dims_(self) -> dict:
        """Expanded output-column counts per single feature or group.

        Fitted attribute (available only after ``fit``). Maps each input feature
        (by name), or each ``group_<name>`` block, to its actual transformed width,
        complementing the scalar :attr:`total_output_dim_`. Group members do not
        receive separate widths. The values sum
        to :attr:`total_output_dim_`. Useful when features get different
        ``output_dim`` values (via ``feature_preprocessing``) or expand to a
        non-uniform width (e.g. one-hot encoded categoricals).
        """
        check_is_fitted(self)
        column_transformer = self.column_transformer_
        input_labels = self._input_labels()
        dims: dict = {}
        for block in _iter_fitted_blocks(column_transformer):
            span = block.span
            width = span.stop - span.start
            if width == 0:
                continue
            if block.group_id is not None:
                dims[block.group_id] = width
            elif block.step_name == "remainder":
                # Passthrough columns: one output column per untransformed feature.
                for full in column_transformer.get_feature_names_out()[span]:
                    feature = full.split("__", 1)[-1] if "__" in full else full
                    dims[feature] = dims.get(feature, 0) + 1
            else:
                columns = block.columns
                dims[input_labels.get(columns[0], columns[0])] = width
        return dims

    def _align_input(self, X):
        """Return ``X`` as a DataFrame whose columns line up with the fitted columns.

        An array (or a list of rows) is matched by position. Once the preprocessor was fitted on
        named columns, an array of the fitted width takes those column labels
        (numeric columns of an object array are re-inferred), and a DataFrame
        passed to a preprocessor fitted on an array is matched by position too --
        with scikit-learn's usual warning about missing or unexpected feature
        names. A fit on non-string labels accepts arrays without a feature-name
        warning. Any other DataFrame is matched by column label, even when its
        fitted labels are literally ``feature_0``, ``feature_1``, ....

        Raises
        ------
        PretabDataError
            If array-like input matched by position has a different number of
            columns than seen during ``fit``, or named input omits a fitted group
            source. Group errors identify the group and original missing labels.
        """
        # Synthetic labels mark an array fit only when no input feature names were recorded.
        fitted_labels = getattr(self.column_transformer_, "feature_names_in_", None)
        has_feature_names = hasattr(self, "feature_names_in_")
        positional_labels = [f"feature_{i}" for i in range(self.n_features_in_)]
        fitted_on_array = (
            not has_feature_names and fitted_labels is not None and list(fitted_labels) == positional_labels
        )

        is_array = not has_column_labels(X)
        X = to_dataframe(X, copy=True)
        if not (is_array or (fitted_on_array and list(X.columns) != positional_labels)):
            available = {str(column) for column in X.columns}
            for block in _iter_fitted_blocks(self.column_transformer_):
                if block.group_id is None:
                    continue
                missing = tuple(column for column in block.columns if str(column) not in available)
                if missing:
                    labels = self._input_labels()
                    sources = tuple(labels.get(column, column) for column in missing)
                    raise PretabDataError(
                        f"Feature group {block.group_id!r} is missing sources {sources!r} "
                        "required by the fitted representation."
                    )
            return X
        if X.shape[1] != self.n_features_in_:
            raise PretabDataError(
                f"X has {X.shape[1]} features, but {type(self).__name__} is expecting "
                f"{self.n_features_in_} features as input."
            )
        if is_array and has_feature_names:
            warnings.warn(
                f"X does not have valid feature names, but {type(self).__name__} was fitted with feature names",
                UserWarning,
                stacklevel=3,
            )
        elif not is_array and fitted_on_array:
            warnings.warn(
                f"X has feature names, but {type(self).__name__} was fitted without feature names",
                UserWarning,
                stacklevel=3,
            )
        if fitted_labels is not None and list(X.columns) != list(fitted_labels):
            X = X.set_axis(list(fitted_labels), axis=1)
        return X

    @staticmethod
    def _column_transformer_input(X):
        """Adapt a frame to what the internal ColumnTransformer expects.

        Column labels become strings, because scikit-learn reads an integer
        column selector as a position (see
        :func:`~pretab.compose.feature_detection.with_string_labels`). Boolean
        columns become ``object`` columns, because the categorical imputer rejects
        ``bool`` (see :func:`~pretab.compose.feature_detection.bool_columns_as_object`). The
        caller's frame is never modified.
        """
        return bool_columns_as_object(with_string_labels(X))

    def _input_labels(self) -> dict:
        """Map each ColumnTransformer column back to the label it has in the input.

        The ColumnTransformer is fitted on the string form of every label (see
        :func:`~pretab.compose.feature_detection.with_string_labels`), so a
        non-string label such as ``1`` appears there as ``"1"``.
        """
        return {str(label): label for label in (*self.numerical_features_, *self.categorical_features_)}

    def _output_itemsize(self) -> int:
        """Bytes per element of the dense transformed array.

        Reflects the configured ``dtype`` when set (the cast :meth:`transform`
        actually applies); falls back to ``float64``, the natural output dtype
        of most representations when no cast is requested.
        """
        return np.dtype(self.dtype if self.dtype is not None else np.float64).itemsize

    def estimate_output_shape(self, X) -> tuple:
        """Estimate the shape of the dense transformed array for ``X``.

        Fitted method. Returns ``(n_rows, total_output_dim_)`` where ``n_rows`` is
        the number of rows in ``X`` and the column count is the fitted output width
        (the same width :meth:`transform` would produce with ``return_array=True``).

        Parameters
        ----------
        X : pandas.DataFrame, polars.DataFrame, numpy.ndarray, or dict
            Input whose row count drives the estimate; not transformed.

        Returns
        -------
        tuple of int
            ``(n_rows, n_output_columns)``.
        """
        check_is_fitted(self)
        n_rows = to_dataframe(X).shape[0]
        return (int(n_rows), int(self.total_output_dim_))

    def estimate_memory(self, X) -> int:
        """Estimate the dense-array memory footprint (in bytes) of transforming ``X``.

        Fitted method. Computed as ``n_rows * total_output_dim_ * itemsize`` for the
        dense output dtype, without materialising the transform.

        Parameters
        ----------
        X : pandas.DataFrame, polars.DataFrame, numpy.ndarray, or dict
            Input whose row count drives the estimate; not transformed.

        Returns
        -------
        int
            Estimated number of bytes for the dense transformed array.
        """
        n_rows, n_cols = self.estimate_output_shape(X)
        return int(n_rows * n_cols * self._output_itemsize())

    def _cross_fit_fold(self, X, y):
        """Return a copy of this fit whose target-aware representations are refit on ``(X, y)``.

        Used by :class:`~pretab.CrossFittedTransformer` for its out-of-fold
        features. Only the representations that consume the target are refit on
        the fold. Column types, target-free blocks and their vocabularies, and
        preprocessing before the representation (imputers and scalers) are
        shared with this all-data fit. Missing-indicator branches are shared too.
        A feature group is one block: its ordered source columns use the same
        fitted prefix, and only its target-consuming joint representation is
        refit for the fold.
        An out-of-fold row is encoded exactly like
        ``transform`` encodes it, except that no target-aware placement has seen
        that row's target. Refitting the whole preprocessor per fold would
        re-detect column types and relearn categories on fewer rows, shifting
        integer codes and one-hot columns between the folds and ``transform``;
        refitting a block's missing indicator would drop its column on a fold
        without missing values.
        """
        check_is_fitted(self)
        # Each block sees the fold rows exactly as the internal ColumnTransformer
        # routed the training rows to it in ``fit``.
        X_ct = self._column_transformer_input(self._align_input(X))
        column_transformer = copy.copy(self.column_transformer_)
        column_transformer.transformers_ = []
        for block in _iter_fitted_blocks(self.column_transformer_):
            name, transformer, columns = block.step_name, block.transformer, block.columns
            fold_transformer = transformer
            if name != "remainder" and block_uses_target(transformer):
                fold_transformer = refit_block_representation(transformer, X_ct[list(columns)], y)
                span = block.span
                expected_width = span.stop - span.start
                width = len(fold_transformer.get_feature_names_out(list(columns)))
                if width != expected_width:
                    raise IncompatibleParamsError(
                        f"Cross-fitting requires a fixed output width for block {block.public_name!r}; "
                        f"expected {expected_width}, got {width}. The block's width depends on the training rows; "
                        "configure the representation to produce the same columns on every fold."
                    )
            column_transformer.transformers_.append((name, fold_transformer, columns))
        fold = copy.copy(self)
        fold.column_transformer_ = column_transformer
        return fold

    def _reject_missing(self, X) -> None:
        """Raise when ``missing_policy="error"`` but ``X`` contains missing values."""
        na_columns = [col for col in X.columns if X[col].isna().any()]
        if na_columns:
            raise PretabDataError(
                f"missing_policy='error' but missing values were found in columns {na_columns}.\n"
                "Fix: impute the data first, or choose a different missing_policy "
                "('propagate', 'impute', 'impute_with_indicator', 'separate_state')."
            )

    def _raise_for_empty_features(self, X, y, empty_features, config) -> None:
        """Name the empty sources behind a failed ``fit``, if they are to blame.

        Called when fitting the ColumnTransformer failed. Each block containing
        a source without an observed value is refitted on its own, and the first
        that fails raises a :class:`~pretab.exceptions.PretabDataError` naming its
        empty sources and, for a group, the declared group and representation,
        chained to the block's own error: methods that cannot be fitted on a
        constant column (e.g. the B/M/I and cubic splines, Box-Cox) otherwise only
        report "the feature at index 0". A block is only blamed when it fits a
        stand-in frame with distinct observed values for all empty sources and the same ``y``, so a
        failure with another cause (e.g. a ``y`` of the wrong length) is not
        attributed to the empty column. Returns without raising when no empty
        column is to blame, so the caller re-raises the original error.
        """
        empty = {str(feature): feature for feature in empty_features}
        groups = {tuple(str(column) for column in group.columns): group for group in config.feature_groups}
        for _name, transformer, columns in self.column_transformer_.transformers:
            empty_columns = tuple(column for column in columns if column in empty)
            if not empty_columns:
                continue
            try:
                cast(TransformerLike, clone(transformer)).fit(X[columns], y)
            except PretabConfigError:
                continue  # a configuration problem, not one of the empty column
            except ValueError as exc:
                stand_in = X[columns].copy()
                for column in empty_columns:
                    stand_in[column] = (
                        np.linspace(1.0, 2.0, len(X))
                        if empty[column] in self.numerical_features_
                        else np.resize(np.array(["a", "b"], dtype=object), len(X))
                    )
                try:
                    cast(TransformerLike, clone(transformer)).fit(stand_in, y)
                except ValueError:
                    continue  # the block fails with observed values too: not the emptiness
                group = groups.get(tuple(columns))
                if group is not None:
                    labels = self._input_labels()
                    sources = tuple(labels.get(column, column) for column in columns)
                    missing = tuple(empty[column] for column in empty_columns)
                    raise PretabDataError(
                        f"Feature group {'group_' + group.name!r} with sources {sources!r} has no observed "
                        f"(non-missing) value at fit for sources {missing!r}, and its {group.representation.method!r} "
                        f"representation cannot be fitted on such data: {exc}\n"
                        "Fix: fit on data where these sources are observed, or change the group's columns or "
                        "representation via feature_groups."
                    ) from exc
                feature = empty[empty_columns[0]]
                is_numerical = feature in self.numerical_features_
                method = config.method_for(feature, is_numerical=is_numerical)
                raise PretabDataError(
                    f"Column {feature!r} has no observed (non-missing) value at fit, and its {method!r} "
                    "representation cannot be fitted on such a column (entirely missing, or a single "
                    f"constant once imputed): {exc}\n"
                    "Fix: drop the column, fit on data where it is observed, or select a method that "
                    "accepts a constant column for it via feature_preprocessing."
                ) from exc

    def _enforce_output_budget(self, n_rows: int) -> None:
        """Check the fitted output width against the configured output budget.

        Runs at the end of :meth:`fit`. When no budget parameter is set this is a
        no-op (the historical behaviour). Any violation is handled according to
        ``overflow_policy``: ``"error"`` raises
        :class:`~pretab.exceptions.OutputBudgetError`, ``"warn"`` emits a
        :class:`~pretab.exceptions.ConfigWarning`, and ``"ignore"`` proceeds
        silently.
        """
        valid_policies = ("error", "warn", "ignore")
        if self.overflow_policy not in valid_policies:
            raise invalid_param_error(
                type(self).__name__,
                "overflow_policy",
                self.overflow_policy,
                "must be one of 'error', 'warn', 'ignore'",
                valid=set(valid_policies),
            )

        violations: list[str] = []

        total = int(self.total_output_dim_)
        if self.max_output_features is not None and total > self.max_output_features:
            violations.append(f"total output columns ({total}) exceed max_output_features ({self.max_output_features})")

        if self.max_features_per_input is not None:
            input_labels = self._input_labels()
            group_sources = {
                block.group_id: tuple(input_labels.get(column, column) for column in block.columns)
                for block in _iter_fitted_blocks(self.column_transformer_)
                if block.group_id is not None
            }
            for feature, width in self.output_dims_.items():
                if width > self.max_features_per_input:
                    unit = (
                        f"group {feature!r} with sources {group_sources[feature]!r}"
                        if feature in group_sources
                        else f"feature {feature!r}"
                    )
                    violations.append(
                        f"{unit} expands to {width} columns, "
                        f"exceeding max_features_per_input ({self.max_features_per_input})"
                    )

        if self.max_dense_memory is not None:
            estimated = n_rows * total * self._output_itemsize()
            if estimated > self.max_dense_memory:
                violations.append(
                    f"dense output for {n_rows} row(s) needs ~{estimated} bytes, "
                    f"exceeding max_dense_memory ({self.max_dense_memory})"
                )

        if not violations:
            return

        message = "Output budget exceeded: " + "; ".join(violations) + "."
        if self.overflow_policy == "error":
            raise OutputBudgetError(message)
        if self.overflow_policy == "warn":
            warnings.warn(message, ConfigWarning, stacklevel=2)

    def get_feature_info(self, verbose=True):
        """
        Retrieves metadata about the transformed features.

        Provides detailed information for each input feature, including:
        - preprocessing applied
        - output dimensionality
        - number of categories (for categorical features)
        - embedding dimensions (if any)

        Parameters
        ----------
        verbose : bool, default=True
            If True, renders an aligned per-feature table through the ``pretab``
            logger (attaching a stream handler when no host handler receives its
            records), without lowering a more verbose level set earlier. The
            table is followed by the recorded fit-time settings for declared
            feature overrides and groups, or an explicit notice for older fits
            without that record. If False, the info dicts are returned silently.

        Returns
        -------
        tuple of dicts
            numerical_feature_info : dict
                Metadata for numerical singles and groups. Each group appears
                once under ``group_<name>`` with its actual joint dimension,
                ``group`` name, and ordered original-label ``source_features``.
            categorical_feature_info : dict
                Metadata for categorical features.
            embedding_feature_info : dict
                Metadata for embedding features, if used.
        """

        check_is_fitted(self)

        numerical_feature_info, categorical_feature_info, embedding_feature_info = build_feature_info(
            self.column_transformer_,
            embeddings=self.embeddings_,
            embedding_dimensions=self.embedding_dimensions_,
        )
        input_labels = self._input_labels()
        numerical_feature_info = {input_labels.get(key, key): info for key, info in numerical_feature_info.items()}
        for info in numerical_feature_info.values():
            if "group" in info:
                info["source_features"] = tuple(input_labels.get(column, column) for column in info["source_features"])
        categorical_feature_info = {input_labels.get(key, key): info for key, info in categorical_feature_info.items()}

        if verbose:
            # Render at INFO without lowering a more verbose level set earlier.
            configure_logging(2 if logger.isEnabledFor(logging.DEBUG) else 1)
            for line in build_transformer_summary(
                numerical_feature_info,
                categorical_feature_info,
                embedding_feature_info,
            ):
                logger.info(line)
            for line in _build_effective_settings_summary(getattr(self, "_fit_config_", None)):
                logger.info(line)

        return numerical_feature_info, categorical_feature_info, embedding_feature_info

    def _log_internal_decisions(self):
        """Log fitted internal decisions (bins / knots / centers) at DEBUG."""
        for block in _iter_fitted_blocks(self.column_transformer_):
            name = block.public_name
            last_step = representation_leaf(block.transformer)
            for attr in (
                "thresholds_",
                "knots_",
                "centers_",
                "n_knots_",
                "total_output_dim_",
            ):
                if hasattr(last_step, attr):
                    logger.debug("%s.%s = %r", name, attr, getattr(last_step, attr))

    # --- Portable serialization ---
    def to_spec(self, path=None) -> dict:
        """Serialize the fitted preprocessor to a portable, versioned spec.

        Produces a self-describing JSON-compatible dictionary (schema version,
        PreTab / numpy / scipy / scikit-learn versions, resolved parameters, a
        per-representation summary, the output-column order, and the encoded
        fitted state) that reconstructs this estimator bit-for-bit via
        :meth:`from_spec` in the same environment. Loading bypasses estimator
        initialization and pickle hooks, but library imports can execute code.
        Only load specs from trusted sources. Third-party representations and
        pretrained language models are not supported by this serializer.

        ``params`` describes the current constructor request. When recorded at
        fit, ``resolved_config`` describes the settings used for the fitted
        graph. Output dimensions and lineage describe fitted output, including
        indicator columns. Supported fitted penalties are summarized without
        their matrices; the encoded ``state`` remains the source for replay.

        Parameters
        ----------
        path : str, os.PathLike, or None, default=None
            When given, the spec is also written to this path as strict UTF-8 JSON:
            non-finite floats are stored as ``{"__float__": "nan"}`` (or ``"inf"`` /
            ``"-inf"``), so the file contains no ``NaN`` / ``Infinity`` tokens and
            any standard JSON parser reads it.

        Returns
        -------
        dict
            The spec dictionary (always returned, whether or not ``path`` is set).

        Raises
        ------
        PretabSerializationError
            If the fitted state holds a value or type that a spec cannot store or
            load (for example a type outside ``pretab``, ``sklearn``, ``numpy`` and
            ``scipy``). The error is raised before ``path`` is opened, so an
            existing file at ``path`` is left untouched.
        """
        check_is_fitted(self)
        spec = preprocessor_to_spec(self)
        # Serialize before opening the file, so a failure never truncates an
        # existing spec at ``path``.
        text = _spec_json(spec, indent=2)
        if path is not None:
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(text)
        return spec

    @classmethod
    def from_spec(cls, source) -> "Preprocessor":
        """Reconstruct a fitted preprocessor from a spec created by :meth:`to_spec`.

        Parameters
        ----------
        source : str, os.PathLike, or dict
            A path to a JSON spec file, or the spec dictionary itself. Specs written
            by PreTab 1.0.0, which store non-finite floats as bare ``NaN`` tokens,
            still load.

        Returns
        -------
        Preprocessor
            A fitted preprocessor equivalent to the one that produced the spec;
            ``transform`` reproduces the original output bit-for-bit.

        Raises
        ------
        PretabSerializationError
            If recorded widths, configuration, or group layout disagree with
            the stored state or feature names. These checks do not authenticate
            the spec; only load specs from trusted sources.
        OptionalDependencyError
            If the spec explicitly requests Polars output and Polars is unavailable.
        """
        if isinstance(source, dict):
            data = source
        elif isinstance(source, (str, os.PathLike)):
            with open(source, encoding="utf-8") as handle:
                data = json.load(handle)
        else:
            raise PretabSerializationError("from_spec expects a spec dict or a path to a JSON spec file.")
        obj = preprocessor_from_spec(data)
        if not isinstance(obj, cls):
            raise PretabSerializationError(f"Spec reconstructed a {type(obj).__name__}, expected {cls.__name__}.")
        return obj

    # --- Fingerprint & reproducibility ---
    def _canonical_spec(self) -> dict:
        """Deterministic subset of the spec used for fingerprinting."""
        spec = preprocessor_to_spec(self, include_fitted_metadata=False)
        # Runtime reports and advisory lifecycle flags do not change the fitted
        # representation. Keep them in serialization, but out of its identity.
        state = {
            key: value
            for key, value in spec["state"].items()
            if key not in {"output_report_", "_frozen", "_stale_reason"}
        }
        if not getattr(self, "feature_groups", None):
            state.pop("feature_groups", None)
        if state.get("task_validation") == "off":
            state.pop("task_validation")
        _canonicalize_feature_fingerprint(state, self.feature_preprocessing)
        return {
            "schema_version": spec["schema_version"],
            "pretab_version": spec["pretab_version"],
            "library_versions": spec["library_versions"],
            "feature_names_out": spec["feature_names_out"],
            "state": state,
        }

    @property
    def fingerprint_(self) -> str:
        """Stable SHA-256 digest identifying this fitted preprocessor.

        Fitted attribute. Computed over a canonical JSON view of the resolved
        configuration, dependency versions, output-column order, random seeds, and
        the fitted state (knot / center / bin locations, scaler statistics, encoder
        categories). The digest is deterministic across processes and machines, so
        the same fitted state and configuration produce the same fingerprint.

        A method-only per-feature mapping or :class:`RepresentationConfig` can
        match its legacy string when the spelling, override order, and fitted
        settings agree. Named fields within a structured override are unordered;
        the order of per-feature overrides and of group declarations still matters.

        Raises
        ------
        PretabSerializationError
            If the fitted state cannot be written as a spec (see :meth:`to_spec`).
        """
        check_is_fitted(self)
        canonical = _spec_json(self._canonical_spec(), sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def reproducibility_report(self) -> dict:
        """Return a machine-readable reproducibility summary for this fitted preprocessor.

        Returns
        -------
        dict
            Fingerprint, schema / library versions, random seed, output dtype and
            format, input/output widths, and representation families keyed by
            source or public group key. The values are JSON-serializable: the
            seed is a Python int (or None), ``dtype`` is the NumPy dtype name
            (e.g. ``"float32"``, or None for the native ``float64`` output), and
            ``output_format`` is the format resolved at ``fit`` (``"dense"`` or
            ``"sparse"``, so ``"auto"`` is reported as what it chose). Active
            groups also have a ``feature_groups``
            mapping with canonical string ``source_features``, actual full-block
            ``dimension`` (including raw indicators), and half-open ``output_slice``.
            Group metadata comes from the fitted graph, not current requests.
        """
        check_is_fitted(self)
        spec = preprocessor_to_spec(self, include_fitted_metadata=False)
        representations = {
            entry.get("group_id", entry["columns"][0]): entry.get("family")
            for entry in spec["representations"]
            if entry.get("columns")
        }
        groups = {
            entry["group_id"]: {
                "source_features": entry["columns"],
                "dimension": entry["dimension"],
                "output_slice": entry["output_slice"],
            }
            for entry in spec["representations"]
            if "group_id" in entry
        }
        report = {
            "fingerprint": self.fingerprint_,
            "schema_version": SCHEMA_VERSION,
            "pretab_version": spec["pretab_version"],
            "library_versions": spec["library_versions"],
            # Report the effective values, so the summary is JSON-loggable and the
            # same before and after a spec round trip (which stores np.dtype objects).
            "random_state": (
                self.random_state.item() if isinstance(self.random_state, np.generic) else self.random_state
            ),
            # Spec files written before output_format_ existed keep the requested format.
            "output_format": getattr(self, "output_format_", self.output_format),
            "dtype": None if self.dtype is None else str(np.dtype(self.dtype)),
            "n_features_in": int(self.n_features_in_),
            "n_output_features": len(spec["feature_names_out"]),
            "representations": representations,
        }
        if groups:
            report["feature_groups"] = groups
        return report

    # --- Immutable lifecycle ---
    @property
    def lifecycle_state_(self) -> str:
        """Current lifecycle state: ``UNFITTED``, ``FITTED``, ``FROZEN``, or ``STALE``."""
        try:
            check_is_fitted(self)
        except Exception:
            return "UNFITTED"
        if getattr(self, "_frozen", False):
            return "FROZEN"
        if getattr(self, "_stale_reason", None) is not None:
            return "STALE"
        return "FITTED"

    def is_frozen(self) -> bool:
        """Return whether this preprocessor has been frozen against mutation."""
        return bool(getattr(self, "_frozen", False))

    def freeze(self) -> "Preprocessor":
        """Freeze the fitted preprocessor against mutation.

        Blocks ``fit``, ``set_params``, and changes through ``set_output``.
        ``set_output(transform=None)`` and repeating an explicitly configured
        output format remain no-ops.

        Returns ``self`` for chaining. A frozen preprocessor is intended as an
        immutable deployment artifact; use :meth:`clone_unfitted` or :meth:`refit`
        to obtain a fresh, mutable estimator.

        Global sklearn output configuration remains external to the frozen state:
        it can change the returned container without changing the fingerprint.
        Call ``set_output(transform="default")`` (or another supported format)
        before freezing to pin the container independently of global settings.
        """
        check_is_fitted(self)
        self._frozen = True
        return self

    def mark_stale(self, reason: str) -> "Preprocessor":
        """Mark this fitted preprocessor as stale (its inputs/assumptions changed).

        Records ``reason`` and flips :attr:`lifecycle_state_` to ``STALE`` (unless
        already ``FROZEN``). Purely advisory: it does not alter the fitted state.
        A later successful :meth:`fit` of this object replaces that state, so it
        clears the mark and the state returns to ``FITTED``; a ``fit`` that raises
        leaves the mark in place. Returns ``self`` for chaining.
        """
        check_is_fitted(self)
        self._stale_reason = reason
        return self

    @property
    def stale_reason_(self):
        """The reason recorded by :meth:`mark_stale`, or ``None``."""
        return getattr(self, "_stale_reason", None)

    def clone_unfitted(self) -> "Preprocessor":
        """Return a fresh, unfitted, mutable copy carrying the same constructor params."""
        return cast("Preprocessor", clone(self))

    def refit(self, X, y=None, embeddings=None) -> "Preprocessor":
        """Fit a fresh copy on new data and return it, leaving ``self`` untouched.

        Enables re-fitting a frozen or deployed preprocessor without mutating the
        original: returns a new, unfrozen, fitted :class:`Preprocessor`.
        """
        return self.clone_unfitted().fit(X, y, embeddings=embeddings)

    def set_params(self, **params):
        """Set parameters, refusing to mutate a frozen preprocessor."""
        if params and self.is_frozen():
            raise FrozenRepresentationError(
                f"Cannot set_params({', '.join(sorted(params))}) on a frozen {type(self).__name__}. "
                "Use clone_unfitted() for a mutable copy, or refit() to fit fresh data."
            )
        return super().set_params(**params)

    def set_output(self, *, transform=None):
        """Set sklearn output wrapping, refusing changes on a frozen preprocessor.

        ``transform`` accepts ``"default"``, ``"pandas"``, ``"polars"``, or
        ``None`` with sklearn's usual semantics. ``None`` leaves the setting
        unchanged; repeating an explicit instance setting is also a no-op.
        """
        if transform is not None and self.is_frozen():
            configured = getattr(self, "_sklearn_output_config", {}).get("transform")
            if transform != configured:
                raise FrozenRepresentationError(
                    f"Cannot set_output(transform={transform!r}) on a frozen {type(self).__name__}. "
                    "Use clone_unfitted() for a mutable copy, or refit() to fit fresh data."
                )
            transform = None
        return super().set_output(transform=transform)
