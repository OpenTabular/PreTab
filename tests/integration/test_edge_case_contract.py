"""Edge-case contract for every transformer family (roadmap Phase 8, P8.2).

These tests pin down how each numerical representation family reacts to the
degenerate inputs that show up in real tabular data: a constant column, a fully
missing column, partially missing values, out-of-range values at transform time,
non-finite values, duplicate support points, and too few samples. The behaviour
asserted here *is* the public contract -- if a change makes a family behave
differently on one of these inputs, that is an intentional contract change and
this file must be updated alongside it.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from pretab import CrossFittedTransformer, Preprocessor, RepresentationPolicy
from pretab.exceptions import DataWarning, IncompatibleParamsError, InsufficientSamplesError, PretabDataError
from pretab.transformers import (
    BSplineTransformer,
    CubicRegressionSplineTransformer,
    ISplineTransformer,
    MSplineTransformer,
    NaturalCubicSplineTransformer,
    NumericBinningTransformer,
    PLETransformer,
    PSplineTransformer,
    RBFExpansionTransformer,
    ReLUExpansionTransformer,
    SigmoidExpansionTransformer,
    TanhExpansionTransformer,
    TensorProductSplineTransformer,
    ThinPlateSplineTransformer,
)

pytestmark = pytest.mark.filterwarnings("ignore::pretab.exceptions.LeakageWarning")


def _factory(name):
    """Build a transformer configured for an unsupervised (y-optional) fit."""
    return {
        "BSpline": lambda: BSplineTransformer(target_aware=False),
        "MSpline": lambda: MSplineTransformer(target_aware=False),
        "ISpline": lambda: ISplineTransformer(target_aware=False),
        "RBF": lambda: RBFExpansionTransformer(target_aware=False),
        "ReLU": lambda: ReLUExpansionTransformer(target_aware=False),
        "Sigmoid": lambda: SigmoidExpansionTransformer(target_aware=False),
        "Tanh": lambda: TanhExpansionTransformer(target_aware=False),
        "NaturalCubic": lambda: NaturalCubicSplineTransformer(target_aware=False),
        "CubicReg": lambda: CubicRegressionSplineTransformer(target_aware=False),
        "PSpline": lambda: PSplineTransformer(),
        "TensorProduct": lambda: TensorProductSplineTransformer(),
        "ThinPlate": lambda: ThinPlateSplineTransformer(),
        "Binning": lambda: NumericBinningTransformer(output_dim=5),
        "PLE": lambda: PLETransformer(output_dim=5),
    }[name]()


# Families that cannot build a basis on a zero-range (constant) column and must
# say so with a typed :class:`PretabDataError`.
CONSTANT_RAISES = [
    "BSpline",
    "MSpline",
    "ISpline",
    "NaturalCubic",
    "CubicReg",
    "PSpline",
    "TensorProduct",
]

# Families that degrade gracefully on a constant column (single bin / collapsed
# basis) and still return a finite design matrix.
CONSTANT_GRACEFUL = [
    "RBF",
    "ReLU",
    "Sigmoid",
    "Tanh",
    "ThinPlate",
    "Binning",
    "PLE",
]

ALL_FAMILIES = CONSTANT_RAISES + CONSTANT_GRACEFUL

# Families that let missing values pass through the basis (NaN in -> NaN row out).
NAN_PROPAGATING = [
    "BSpline",
    "MSpline",
    "ISpline",
    "RBF",
    "ReLU",
    "Sigmoid",
    "Tanh",
    "NaturalCubic",
    "CubicReg",
    "PSpline",
    "TensorProduct",
]


@pytest.fixture
def rng():
    return np.random.default_rng(0)


# --------------------------------------------------------------------------- #
# Constant column
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("name", CONSTANT_RAISES)
def test_constant_column_raises_typed_error(name, rng):
    X = np.full((40, 1), 3.14)
    y = rng.normal(size=40)
    with pytest.raises(PretabDataError, match="constant"):
        _factory(name).fit(X, y)


@pytest.mark.parametrize("name", CONSTANT_GRACEFUL)
def test_constant_column_degrades_gracefully(name, rng):
    X = np.full((40, 1), 3.14)
    y = rng.normal(size=40)
    transformer = _factory(name)
    out = transformer.fit(X, y).transform(X)
    assert out.shape[0] == 40
    assert np.isfinite(out).all()


# --------------------------------------------------------------------------- #
# Single observed value
# --------------------------------------------------------------------------- #
def _single_value_inputs():
    """A one-row column, and a column whose only non-missing value sits among NaNs."""
    mostly_missing = np.full((40, 1), np.nan)
    mostly_missing[7, 0] = 3.14
    return {"one_row": np.array([[3.14]]), "one_observed": mostly_missing}


@pytest.mark.parametrize("shape", ["one_row", "one_observed"])
@pytest.mark.parametrize("name", CONSTANT_RAISES)
def test_single_observed_value_raises_typed_error(name, shape):
    """One observed value is a zero-range feature, like a constant column.

    It used to pass ``fit``: the B/M/I splines then failed inside SciPy at
    ``transform``, the P-spline / tensor-product bases were all zero, and the
    cubic families emitted fewer columns than requested.
    """
    X = _single_value_inputs()[shape]
    if name == "TensorProduct":
        X = np.hstack([X, X])
    with pytest.raises(PretabDataError, match=r"only 1 sample with an observed .* zero-range feature"):
        _factory(name).fit(X)


@pytest.mark.parametrize("name", ["BSpline", "MSpline", "ISpline"])
def test_single_observed_value_error_names_the_feature(name):
    X = np.column_stack([np.linspace(0.0, 1.0, 40), np.full(40, np.nan)])
    X[3, 1] = 2.5
    with pytest.raises(PretabDataError, match="Feature at index 1 has only 1 sample"):
        _factory(name).fit(X)


@pytest.mark.parametrize("name", CONSTANT_RAISES)
def test_two_distinct_values_still_fit(name):
    """The smallest feature with spread keeps fitting and gives a finite basis."""
    X = np.array([[0.0], [1.0]])
    if name == "TensorProduct":
        X = np.hstack([X, X])
    out = _factory(name).fit(X).transform(X)
    assert out.shape[0] == 2
    assert np.isfinite(out).all()


@pytest.mark.parametrize("method", ["bspline", "pspline", "cubicspline", "naturalspline"])
def test_preprocessor_single_row_spline_fit_raises_typed_error(method):
    """A one-row fit reports the zero-range column instead of failing at transform."""
    df = pd.DataFrame({"x": [1.5]})
    pre = Preprocessor(numerical_method=method, target_aware=False, placement_strategy="uniform")
    with pytest.raises(PretabDataError, match="only 1 sample with an observed"):
        pre.fit(df)


# --------------------------------------------------------------------------- #
# Fully-missing column
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("name", ALL_FAMILIES)
def test_all_missing_column_is_rejected(name, rng):
    X = np.full((40, 1), np.nan)
    y = rng.normal(size=40)
    # PretabDataError (typed) for the families that own their validation, plain
    # ValueError for the ones that delegate to scikit-learn -- both are ValueError.
    with pytest.raises(ValueError):
        _factory(name).fit(X, y)


# --------------------------------------------------------------------------- #
# Partially-missing column: missing values propagate, they do not poison knots
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("name", NAN_PROPAGATING)
def test_partial_missing_propagates_only_on_missing_rows(name, rng):
    X = rng.normal(size=(40, 1))
    X[7, 0] = np.nan
    y = rng.normal(size=40)
    transformer = _factory(name).fit(X, y)
    out = transformer.transform(X)
    missing_rows = np.isnan(out).any(axis=1)
    # Exactly the one missing input row is missing in the output; the fitted
    # support points stay finite (the NaN never reached min/max/quantiles).
    assert missing_rows.sum() == 1
    assert missing_rows[7]


# --------------------------------------------------------------------------- #
# Non-finite (infinity) input
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("name", ALL_FAMILIES)
def test_infinite_values_are_rejected(name, rng):
    X = rng.normal(size=(40, 1))
    X[0, 0] = np.inf
    y = rng.normal(size=40)
    with pytest.raises(ValueError):
        _factory(name).fit(X, y)


@pytest.mark.parametrize("name", ALL_FAMILIES)
def test_infinite_values_raise_a_typed_error_naming_the_column(name, rng):
    X = pd.DataFrame({"age": rng.normal(size=40), "income": rng.normal(size=40)})
    X.loc[0, "income"] = np.inf
    y = rng.normal(size=40)
    with pytest.raises(PretabDataError, match="infinite values") as failure:
        _factory(name).fit(X, y)
    if name != "Binning":  # binning validates its input itself, without column names
        assert "column(s) ['income']" in str(failure.value)


def _finite_only():
    from pretab.transformers import (
        FourierFeatureTransformer,
        NystroemFeaturesTransformer,
        PeriodicEncodingTransformer,
        RandomFourierFeaturesTransformer,
    )

    return {
        "PLE": lambda: PLETransformer(output_dim=4),
        "Binning": lambda: NumericBinningTransformer(output_dim=4),
        "Periodic": lambda: PeriodicEncodingTransformer(period=10.0),
        "Fourier": lambda: FourierFeatureTransformer(),
        "RFF": lambda: RandomFourierFeaturesTransformer(random_state=0),
        "Nystroem": lambda: NystroemFeaturesTransformer(n_components=10, random_state=0),
    }


@pytest.mark.parametrize("name", list(_finite_only()))
@pytest.mark.parametrize("stage", ["fit", "transform"])
def test_missing_values_into_a_finite_only_method_raise_a_typed_error(name, stage, rng):
    """The docs promise a typed error; only binning raised PretabDataError, the others
    let scikit-learn's check_array raise a plain ValueError("Input contains NaN.")."""
    X = pd.DataFrame({"age": rng.uniform(0, 10, 40), "income": rng.uniform(0, 10, 40)})
    y = rng.normal(size=40)
    broken = X.copy()
    broken.loc[3, "income"] = np.nan
    transformer = _finite_only()[name]()
    if stage == "transform":
        transformer.fit(X, y)
    with pytest.raises(PretabDataError, match=r"NaN") as failure:
        transformer.fit(broken, y) if stage == "fit" else transformer.transform(broken)
    if name != "Binning":
        assert "['income']" in str(failure.value)


def test_preprocessor_without_imputation_raises_a_typed_error_for_ple(rng):
    X = pd.DataFrame({"age": rng.normal(size=40)})
    X.loc[0, "age"] = np.nan
    with pytest.raises(PretabDataError, match=r"PLETransformer received missing values \(NaN\)"):
        Preprocessor(numerical_imputation=None).fit(X, rng.normal(size=40))


# --------------------------------------------------------------------------- #
# Out-of-range values at transform time stay finite (clip / clamp / evaluate)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("name", ALL_FAMILIES)
def test_out_of_range_transform_stays_finite(name, rng):
    X = np.linspace(0.0, 1.0, 40).reshape(-1, 1)
    y = rng.normal(size=40)
    transformer = _factory(name).fit(X, y)
    out_of_range = np.array([[-5.0], [5.0]])
    out = transformer.transform(out_of_range)
    assert out.shape[0] == 2
    assert np.isfinite(out).all()


# --------------------------------------------------------------------------- #
# Duplicate support points (few distinct values) do not crash
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("name", ALL_FAMILIES)
def test_duplicate_support_points_do_not_crash(name, rng):
    # 40 rows but only five distinct values -> many duplicate knot / center / edge
    # candidates that must be de-duplicated instead of raising.
    X = np.repeat(np.linspace(0.0, 1.0, 5), 8).reshape(-1, 1)
    y = rng.normal(size=40)
    out = _factory(name).fit(X, y).transform(X)
    assert out.shape[0] == 40
    assert np.isfinite(out).all()


# --------------------------------------------------------------------------- #
# Too few samples
# --------------------------------------------------------------------------- #
def test_binning_rejects_too_few_samples(rng):
    X = rng.normal(size=(2, 1))
    with pytest.raises(InsufficientSamplesError):
        NumericBinningTransformer(output_dim=5).fit(X)


# --------------------------------------------------------------------------- #
# Feature-count mismatch between fit and transform
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("name", ["BSpline", "RBF", "Binning"])
def test_feature_count_mismatch_raises(name, rng):
    X = rng.normal(size=(40, 2))
    y = rng.normal(size=40)
    transformer = _factory(name).fit(X, y)
    with pytest.raises((ValueError, PretabDataError)):
        transformer.transform(rng.normal(size=(40, 3)))


# --------------------------------------------------------------------------- #
# Central RepresentationPolicy wiring on the Preprocessor
# --------------------------------------------------------------------------- #
def _frame_with_constant(rng):
    return pd.DataFrame(
        {
            "a": rng.normal(size=60),
            "const": np.full(60, 2.0),
            "c": rng.normal(size=60),
        }
    )


def test_preprocessor_default_policy_allows_constant(rng):
    df = _frame_with_constant(rng)
    y = rng.normal(size=60)
    # Default policy reproduces the historical behaviour: a constant column is fine.
    Preprocessor(numerical_method="standardization").fit(df, y)


def test_preprocessor_policy_errors_on_constant(rng):
    df = _frame_with_constant(rng)
    y = rng.normal(size=60)
    with pytest.raises(PretabDataError):
        Preprocessor(numerical_method="standardization", policy={"constant": "error"}).fit(df, y)


def test_preprocessor_policy_warns_on_constant(rng):
    df = _frame_with_constant(rng)
    y = rng.normal(size=60)
    with pytest.warns(DataWarning):
        Preprocessor(numerical_method="standardization", policy={"constant": "warn"}).fit(df, y)


def test_preprocessor_stores_resolved_policy(rng):
    df = _frame_with_constant(rng)
    y = rng.normal(size=60)
    pre = Preprocessor(policy={"constant": "warn"})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pre.fit(df, y)
    assert isinstance(pre.policy_, RepresentationPolicy)
    assert pre.policy_.constant == "warn"


# --------------------------------------------------------------------------- #
# Multi-output target
# --------------------------------------------------------------------------- #
def _target_aware_factory(name, strategy):
    """Build a transformer that places its units against the target."""
    if strategy == "lightgbm":
        pytest.importorskip("lightgbm")
    options = {"target_aware": True, "placement_strategy": strategy}
    return {
        "BSpline": lambda: BSplineTransformer(**options),
        "MSpline": lambda: MSplineTransformer(**options),
        "ISpline": lambda: ISplineTransformer(**options),
        "NaturalCubic": lambda: NaturalCubicSplineTransformer(**options),
        "CubicReg": lambda: CubicRegressionSplineTransformer(**options),
        "RBF": lambda: RBFExpansionTransformer(**options),
        "ReLU": lambda: ReLUExpansionTransformer(**options),
        "Sigmoid": lambda: SigmoidExpansionTransformer(**options),
        "Tanh": lambda: TanhExpansionTransformer(**options),
        "PLE": lambda: PLETransformer(output_dim=5, placement_strategy=strategy),
    }[name]()


TARGET_AWARE = ["BSpline", "MSpline", "ISpline", "NaturalCubic", "CubicReg", "RBF", "ReLU", "Sigmoid", "Tanh", "PLE"]


@pytest.mark.parametrize("strategy", ["cart", "lightgbm"])
@pytest.mark.parametrize("name", TARGET_AWARE)
@pytest.mark.parametrize("n_samples", [5, 200])
def test_target_aware_placement_rejects_a_multi_output_target(name, strategy, n_samples, rng):
    """Target-aware placement fits one model on one target. A 2-D target was flattened
    into twice as many values and failed with an IndexError (B/M/I), a broadcasting
    ValueError (natural-cubic, cubic-regression, feature maps) or a misleading length
    mismatch (PLE) instead of saying so."""
    X = rng.normal(size=(n_samples, 1))
    Y = np.column_stack([np.sin(X[:, 0]), np.cos(X[:, 0])])
    with pytest.raises(IncompatibleParamsError, match=rf"single target, but y has shape \({n_samples}, 2\)"):
        _target_aware_factory(name, strategy).fit(X, Y)
    # A column vector is a single target and places the same units as the flat target.
    flat = _target_aware_factory(name, strategy).fit(X, Y[:, 0]).transform(X)
    column = _target_aware_factory(name, strategy).fit(X, Y[:, :1]).transform(X)
    np.testing.assert_array_equal(column, flat)


def test_multi_output_error_suggests_a_fix_the_estimator_supports(rng):
    """PLE has no ``target_aware`` option, so its error must not suggest switching it
    off; the spline and feature-map selectors do support it."""
    X = rng.normal(size=(200, 1))
    Y = np.column_stack([X[:, 0], -X[:, 0]])
    with pytest.raises(IncompatibleParamsError) as ple_error:
        PLETransformer(output_dim=5).fit(X, Y)
    assert "target_aware" not in str(ple_error.value)
    assert "unsupervised placement" in str(ple_error.value)
    with pytest.raises(IncompatibleParamsError, match=r"target_aware=False"):
        BSplineTransformer(output_dim=6, target_aware=True, placement_strategy="cart").fit(X, Y)


# --------------------------------------------------------------------------- #
# Column with no observed value at fit, through the Preprocessor
# --------------------------------------------------------------------------- #
def _frame_with_empty_column(rng, kind, n=60):
    """A frame whose ``empty`` column (numerical or categorical) is missing on every row."""
    empty = np.full(n, np.nan) if kind == "numerical" else pd.Series([np.nan] * n, dtype=object)
    return pd.DataFrame({"age": rng.normal(40, 10, n), "city": rng.choice(["a", "b", "c"], n), "empty": empty})


def _observed(X, kind, rng):
    """``X`` with its ``empty`` column observed on every row (as later data may be)."""
    values = rng.normal(size=len(X)) if kind == "numerical" else rng.choice(["p", "q"], len(X))
    return X.assign(empty=values)


def _fit_empty(pre, X, y):
    with pytest.warns(DataWarning, match=r"\['empty'\] with no observed"):
        return pre.fit(X, y)


def _assert_metadata_matches_output(pre, X, X_later):
    """Every detected feature has a block, and every metadata view agrees with the output."""
    out = pre.transform(X, return_array=True)
    width = out.shape[1]
    assert pre.n_features_in_ == 3
    assert set(pre.output_dims_) == {"age", "city", "empty"}
    assert pre.output_dims_["empty"] >= 1
    assert sum(pre.output_dims_.values()) == width == pre.total_output_dim_
    assert len(pre.get_feature_names_out()) == width
    lineage = pre.get_feature_lineage()
    assert len(lineage) == width
    assert sum(record.source_features == ("empty",) for record in lineage) == pre.output_dims_["empty"]
    blocks = pre.transform(X, return_array=False)
    assert {name.split("_", 1)[1] for name in blocks} == {"age", "city", "empty"}
    numerical, categorical, _ = pre.get_feature_info(verbose=False)
    assert set(numerical) | set(categorical) == {"age", "city", "empty"}
    info = {**numerical, **categorical}["empty"]
    assert info["dimension"] == pre.output_dims_["empty"]
    # Data where the column is observed later is transformed with the fitted width.
    assert pre.transform(X_later, return_array=True).shape == (len(X_later), width)


# Numerical methods that fit a constant column, with (target_aware, placement_strategy).
_EMPTY_NUMERICAL_CASES = [
    (method, target_aware, "cart" if target_aware else "uniform")
    for method in [
        "ple",
        "minmax",
        "standardization",
        "robust",
        "quantile",
        "yeo-johnson",
        "rbf",
        "relu",
        "sigmoid",
        "tanh",
        "binning",
        "fourier",
        "polynomial",
        "none",
    ]
    for target_aware in (True, False)
    if not (method == "ple" and not target_aware)
]


@pytest.mark.parametrize(("method", "target_aware", "placement"), _EMPTY_NUMERICAL_CASES)
def test_empty_numerical_column_keeps_its_block(method, target_aware, placement, rng):
    X = _frame_with_empty_column(rng, "numerical")
    y = rng.normal(size=len(X))
    pre = Preprocessor(numerical_method=method, target_aware=target_aware, placement_strategy=placement)
    _fit_empty(pre, X, y)
    _assert_metadata_matches_output(pre, X, _observed(X, "numerical", rng))
    if method == "minmax":
        blocks = pre.transform(X, return_array=False)
        assert isinstance(blocks, dict)
        np.testing.assert_array_equal(blocks["num_empty"], np.zeros((len(X), 1)))


# The methods that cannot be fitted on a constant column (see CONSTANT_RAISES).
@pytest.mark.parametrize(
    "method", ["bspline", "mspline", "ispline", "pspline", "naturalspline", "cubicspline", "box-cox"]
)
@pytest.mark.parametrize("column", ["empty", 0, None, "_empty"])
def test_empty_numerical_column_names_the_column_when_the_method_needs_spread(method, column, rng):
    X = _frame_with_empty_column(rng, "numerical").rename(columns={"empty": column})
    y = rng.normal(size=len(X))
    pre = Preprocessor(numerical_method=method, target_aware=False, placement_strategy="uniform")
    with pytest.warns(DataWarning), pytest.raises(PretabDataError, match=f"Column {column!r} .* {method!r}") as info:
        pre.fit(X, y)
    assert info.value.__cause__ is not None  # chained to the method's own error


@pytest.mark.parametrize(
    ("method", "y_kind", "message"),
    [
        ("ple", "short", "same length"),
        ("bspline", "strings", "could not convert string to float"),
        ("rbf", "strings", "could not convert string to float"),
    ],
)
def test_empty_column_is_not_blamed_for_an_unrelated_fit_failure(method, y_kind, message, rng):
    """A failure the block also hits with observed values (here a bad ``y``) keeps
    its own error instead of being attributed to the empty column."""
    X = _frame_with_empty_column(rng, "numerical")
    y = rng.normal(size=len(X) - 3) if y_kind == "short" else rng.choice(["p", "q"], len(X))
    params = {"target_aware": True, "placement_strategy": "cart"} if method != "ple" else {}
    with pytest.warns(DataWarning), pytest.raises(ValueError, match=message) as info:
        Preprocessor(numerical_method=method, **params).fit(X, y)
    assert "has no observed" not in str(info.value)


@pytest.mark.parametrize(
    "params",
    [
        {"missing_policy": "impute"},
        {"missing_policy": "impute_with_indicator"},
        {"missing_policy": "separate_state"},
        {"missing_policy": "propagate"},
        {"add_missing_indicator": True},
        {"numerical_imputation": None},
        {"numerical_imputation": None, "add_missing_indicator": True},
        {"numerical_imputation": "constant"},
    ],
)
def test_empty_numerical_column_under_missing_value_settings(params, rng):
    X = _frame_with_empty_column(rng, "numerical")
    y = rng.normal(size=len(X))
    pre = Preprocessor(numerical_method="minmax", **params)
    with warnings.catch_warnings():
        # The all-NaN column reaches MinMaxScaler when imputation is disabled.
        warnings.filterwarnings("ignore", "All-NaN slice", RuntimeWarning)
        _fit_empty(pre, X, y)
    _assert_metadata_matches_output(pre, X, _observed(X, "numerical", rng))


@pytest.mark.parametrize("method", ["int", "one-hot", "none"])
@pytest.mark.parametrize("marker", [None, pd.NA, np.nan], ids=["None", "pd.NA", "NaN"])
@pytest.mark.parametrize(
    "params",
    [
        {},
        {"missing_policy": "impute_with_indicator"},
        {"missing_policy": "separate_state"},
        {"missing_policy": "propagate"},
        {"add_missing_indicator": True},
        {"categorical_imputation": None},
        {"categorical_imputation": "constant"},
    ],
)
def test_empty_categorical_column_keeps_its_block(method, marker, params, rng):
    X = _frame_with_empty_column(rng, "categorical")
    X["empty"] = pd.Series([marker] * len(X), dtype=object)
    y = rng.normal(size=len(X))
    pre = Preprocessor(numerical_method="minmax", categorical_method=method, **params)
    _fit_empty(pre, X, y)
    _assert_metadata_matches_output(pre, X, _observed(X, "categorical", rng))


def test_empty_numerical_column_counts_as_constant_for_the_policy(rng):
    X = _frame_with_empty_column(rng, "numerical")
    y = rng.normal(size=len(X))
    with pytest.warns(DataWarning), pytest.raises(PretabDataError, match="constant"):
        Preprocessor(numerical_method="minmax", policy={"constant": "error"}).fit(X, y)


def test_column_empty_in_a_cross_fitting_fold_keeps_the_width(rng):
    n = 60
    X = _frame_with_empty_column(rng, "numerical", n=n)
    X.loc[n - 6 :, "empty"] = rng.normal(size=6)  # observed only in the last fold
    y = rng.normal(size=n)
    cross_fitted = CrossFittedTransformer(Preprocessor(numerical_method="rbf"), n_folds=10, shuffle=False)
    out_of_fold = np.asarray(cross_fitted.fit_transform(X, y))
    assert out_of_fold.shape == cross_fitted.transform(X).shape
