import warnings

import numpy as np
import pytest

from pretab.transformers import (
    BSplineTransformer,
    CubicRegressionSplineTransformer,
    ISplineTransformer,
    MSplineTransformer,
    NaturalCubicSplineTransformer,
    RBFExpansionTransformer,
    ReLUExpansionTransformer,
    SigmoidExpansionTransformer,
    TanhExpansionTransformer,
)


@pytest.fixture
def data():
    rng = np.random.RandomState(0)
    X = rng.uniform(-3, 3, size=(200, 1))
    y = np.sin(X[:, 0]) + 0.1 * rng.randn(200)
    return X, y


def test_bspline_shape_with_bias(data):
    X, _ = data
    transformer = BSplineTransformer(output_dim=8, include_bias=True)
    Xt = transformer.fit_transform(X)
    assert Xt.shape == (200, 9)  # 8 basis + 1 bias
    assert np.isfinite(Xt).all()


def test_bspline_shape_without_bias(data):
    X, _ = data
    transformer = BSplineTransformer(output_dim=8, include_bias=False)
    Xt = transformer.fit_transform(X)
    assert Xt.shape == (200, 8)
    assert transformer.get_n_features_out() == 8


def test_bspline_multi_feature_shape():
    rng = np.random.RandomState(1)
    X = rng.uniform(0, 1, size=(120, 3))
    transformer = BSplineTransformer(output_dim=6, include_bias=False)
    Xt = transformer.fit_transform(X)
    assert Xt.shape == (120, 18)  # 6 basis per feature, 3 features
    assert transformer.get_n_features_out() == 18


def test_bspline_reproducible(data):
    X, _ = data
    a = BSplineTransformer(output_dim=7).fit_transform(X)
    b = BSplineTransformer(output_dim=7).fit_transform(X)
    np.testing.assert_allclose(a, b, rtol=1e-6)


def test_bspline_default_design_is_full_rank(data):
    """Regression guard for issue #33: the default basis must not be rank-deficient."""
    X, _ = data
    Xt = BSplineTransformer(output_dim=8).fit_transform(X)
    assert np.linalg.matrix_rank(Xt) == Xt.shape[1]
    assert np.linalg.cond(Xt) < 1e6


def test_bspline_basis_is_a_partition_of_unity(data):
    """Every row of the (bias-free) basis sums to 1, so a prepended bias column

    would be an exact linear combination of the rest -- the root cause of #33.
    """
    X, _ = data
    Xt = BSplineTransformer(output_dim=8, include_bias=False).fit_transform(X)
    np.testing.assert_allclose(Xt.sum(axis=1), 1.0, atol=1e-9)


def test_bspline_include_bias_still_available_opt_in(data):
    X, _ = data
    Xt = BSplineTransformer(output_dim=8, include_bias=True).fit_transform(X)
    assert Xt.shape == (200, 9)


def test_bspline_feature_names_out(data):
    X, _ = data
    transformer = BSplineTransformer(output_dim=8, include_bias=True).fit(X)
    names = transformer.get_feature_names_out(["age"])
    assert len(names) == transformer.get_n_features_out()
    assert names[0] == "age_bs0"


def test_bspline_removed_count_names_raise():
    with pytest.raises(TypeError):
        BSplineTransformer(n_basis_functions=8)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        BSplineTransformer(n_knots=8)  # type: ignore[call-arg]


def test_bspline_rejects_small_basis():
    X = np.linspace(0, 1, 30).reshape(-1, 1)
    with pytest.raises(ValueError, match="output_dim must be >= degree"):
        BSplineTransformer(output_dim=3).fit(X)


def test_bspline_rejects_large_basis():
    X = np.linspace(0, 1, 60).reshape(-1, 1)
    with pytest.raises(ValueError, match="<= 50"):
        BSplineTransformer(output_dim=60).fit(X)


def test_mspline_non_negative(data):
    X, _ = data
    transformer = MSplineTransformer(output_dim=8)
    Xt = transformer.fit_transform(X)
    assert Xt.shape == (200, 8)
    assert np.all(Xt >= -1e-9)


def test_mspline_handles_nan():
    """A missing value is left out of knot placement and expands to a NaN row."""
    X = np.linspace(0, 1, 50).reshape(-1, 1)
    X[5] = np.nan
    transformer = MSplineTransformer(output_dim=6)
    Xt = transformer.fit_transform(X)
    assert Xt.shape == (50, 6)
    assert np.isnan(Xt[5]).all()
    assert np.isfinite(np.delete(Xt, 5, axis=0)).all()


# --- missing values expand to NaN basis rows -------------------------------------------


@pytest.mark.parametrize("cls", [BSplineTransformer, MSplineTransformer, ISplineTransformer])
@pytest.mark.parametrize("include_bias", [False, True])
@pytest.mark.parametrize("out_of_range", ["clip", "extrapolate", "warn", "error"])
def test_bmi_spline_missing_value_expands_to_a_nan_row(cls, include_bias, out_of_range):
    """A missing value became a finite all-zero basis row: impossible data for the
    B/M-spline and, for the I-spline, the exact encoding of the training minimum."""
    X = np.linspace(0.0, 10.0, 50).reshape(-1, 1)
    transformer = cls(output_dim=5, include_bias=include_bias, policy={"out_of_range": out_of_range}).fit(X)
    observed = np.array([[0.0], [2.5], [10.0]])
    if out_of_range in ("clip", "extrapolate"):
        observed = np.vstack([observed, [[-3.0], [14.0]]])
    expected = transformer.transform(observed)

    probe = np.insert(observed, [0, 2], np.nan, axis=0)
    with warnings.catch_warnings():
        # A missing value is not out of range: it must not trigger "warn" / "error".
        warnings.simplefilter("error")
        out = transformer.transform(probe)

    missing = np.isnan(probe[:, 0])
    basis = slice(1, None) if include_bias else slice(None)
    assert np.isnan(out[missing, basis]).all()
    if include_bias:
        np.testing.assert_array_equal(out[:, 0], 1.0)
    np.testing.assert_array_equal(out[~missing], expected)


@pytest.mark.parametrize("cls", [BSplineTransformer, MSplineTransformer, ISplineTransformer])
def test_bmi_spline_missing_value_only_affects_its_own_feature_block(cls):
    rng = np.random.default_rng(0)
    X = rng.uniform(0.0, 10.0, size=(60, 2))
    X[4, 0] = np.nan
    X[9, 1] = np.nan
    transformer = cls(output_dim=6).fit(X)
    out = transformer.transform(X)
    np.testing.assert_array_equal(np.isnan(out[:, :6]).any(axis=1), np.isnan(X[:, 0]))
    np.testing.assert_array_equal(np.isnan(out[:, 6:]).any(axis=1), np.isnan(X[:, 1]))
    assert np.isnan(out[4, :6]).all() and np.isnan(out[9, 6:]).all()


@pytest.mark.parametrize("scale", [1.0, 1e-2, 1e-3, 1e-7])
def test_mspline_basis_integrates_to_one_at_any_feature_scale(scale):
    """Regression guard for issue #63: absolute clipping thresholds flattened the
    basis on small-scale features and zeroed it on tiny-range ones."""
    from scipy.integrate import trapezoid

    X = np.random.default_rng(0).uniform(0, 1, (2000, 1)) * scale
    transformer = MSplineTransformer(output_dim=8, placement_strategy="uniform").fit(X)
    grid = np.linspace(X.min(), X.max(), 200_001)
    integrals = trapezoid(transformer.transform(grid.reshape(-1, 1)), grid, axis=0)
    np.testing.assert_allclose(integrals, 1.0, atol=1e-3)


def test_mspline_basis_is_scale_equivariant():
    X = np.random.default_rng(0).lognormal(0, 2, (2000, 1))
    unit = MSplineTransformer(output_dim=8).fit(X).transform(X)
    scaled = MSplineTransformer(output_dim=8).fit(X * 1e-4).transform(X * 1e-4)
    # M-spline values scale like 1 / span, so rescaling x by c rescales M by 1 / c.
    np.testing.assert_allclose(scaled * 1e-4, unit, rtol=1e-8)


def test_mspline_basis_is_not_clipped_after_the_preprocessor_scaling():
    """Tight quantile knots on a skewed feature, after the default min-max scaling to
    [-1, 1], pushed M-spline peaks above the absolute clip at 1000."""
    import pandas as pd
    from scipy.integrate import trapezoid

    from pretab import Preprocessor

    x = np.random.default_rng(0).lognormal(0, 2, 2000)
    pre = Preprocessor(numerical_method="mspline", target_aware=False, placement_strategy="quantile")
    pre.fit(pd.DataFrame({"x": x}))
    grid = np.linspace(x.min(), x.max(), 200_001)
    basis = np.asarray(pre.transform(pd.DataFrame({"x": grid})))
    scaled = (grid - x.min()) / (x.max() - x.min()) * 2.0 - 1.0
    assert basis.max() > 1000.0
    np.testing.assert_allclose(trapezoid(basis, scaled, axis=0), 1.0, atol=1e-3)


def test_ispline_monotonic_increasing():
    X = np.linspace(0, 10, 200).reshape(-1, 1)
    transformer = ISplineTransformer(output_dim=8, include_bias=False)
    Xt = transformer.fit_transform(X)
    # Each basis column is monotonically non-decreasing in x
    for j in range(Xt.shape[1]):
        assert np.all(np.diff(Xt[:, j]) >= -1e-9)


def test_ispline_bounded_unit_interval():
    X = np.linspace(0, 10, 200).reshape(-1, 1)
    Xt = ISplineTransformer(output_dim=8).fit_transform(X)
    assert np.all(Xt >= -1e-9)
    assert np.all(Xt <= 1.0 + 1e-9)


def _exact_ispline(x, knots, degree):
    """Reference I-spline: the normalized antiderivative of each B-spline basis function."""
    from scipy.interpolate import BSpline

    n_coef = len(knots) - degree - 1
    columns = []
    for i in range(n_coef):
        antiderivative = BSpline(knots, np.eye(n_coef)[i], degree).antiderivative()
        lower, upper = antiderivative(knots[0]), antiderivative(knots[-1])
        columns.append((antiderivative(x) - lower) / (upper - lower))
    return np.column_stack(columns)


@pytest.mark.parametrize(
    ("draw", "output_dim"),
    [
        ("lognormal(0, 2)", 6),
        ("lognormal(0, 2)", 10),
        ("lognormal(0, 2)", 30),
        ("normal", 20),
        ("normal", 50),
        ("lognormal(0, 1)", 20),
        ("exponential", 20),
    ],
)
def test_ispline_matches_exact_integral_on_tight_knots(draw, output_dim):
    """Regression guard for issue #53: knot spans narrower than a fixed quadrature
    grid step produced all-zero and misplaced columns."""
    rng = np.random.default_rng(0)
    X = {
        "lognormal(0, 2)": lambda: rng.lognormal(0, 2, (2000, 1)),
        "lognormal(0, 1)": lambda: rng.lognormal(0, 1, (2000, 1)),
        "normal": lambda: rng.normal(size=(2000, 1)),
        "exponential": lambda: rng.exponential(size=(2000, 1)),
    }[draw]()
    transformer = ISplineTransformer(output_dim=output_dim).fit(X)
    Xt = transformer.transform(X)

    exact = _exact_ispline(X[:, 0], transformer.knots_[0], transformer.degree)
    np.testing.assert_allclose(Xt, exact, atol=1e-10)
    assert (Xt.max(axis=0) > 0).all()
    # Every I-spline row is ordered I_0 >= I_1 >= ... >= I_{K-1}.
    assert (np.diff(Xt, axis=1) <= 1e-12).all()


def test_ispline_reaches_zero_and_one_at_the_range_boundaries():
    """Every column, including those with very narrow support on skewed data, rises
    from exactly 0 at the left boundary to exactly 1 at the right boundary."""
    X = np.random.default_rng(1).lognormal(0, 2, (2000, 1))
    transformer = ISplineTransformer(output_dim=10).fit(X)
    boundary = transformer.transform(np.array([[X.min()], [X.max()]]))
    np.testing.assert_allclose(boundary[0], 0.0, atol=1e-12)
    np.testing.assert_allclose(boundary[1], 1.0, atol=1e-12)


def test_ispline_shape_multi_feature():
    rng = np.random.RandomState(2)
    X = rng.uniform(0, 5, size=(100, 2))
    transformer = ISplineTransformer(output_dim=7, include_bias=False)
    Xt = transformer.fit_transform(X)
    assert Xt.shape == (100, 14)


def test_spline_with_cart_knot_selector(data):
    X, y = data
    transformer = BSplineTransformer(output_dim=8, include_bias=False, target_aware=True, placement_strategy="cart")
    Xt = transformer.fit_transform(X, y)
    assert Xt.shape == (200, 8)
    assert np.isfinite(Xt).all()


def test_spline_penalty_matrix_symmetric(data):
    X, _ = data
    transformer = BSplineTransformer(output_dim=8, include_bias=True).fit(X)
    P = transformer.get_penalty_matrix()
    assert P.shape[0] == P.shape[1]
    assert np.allclose(P, P.T, atol=1e-9)


# --- explicit knot_locations ----------------------------------------------------------


@pytest.mark.parametrize("cls", [BSplineTransformer, MSplineTransformer, ISplineTransformer])
@pytest.mark.parametrize("knots", [[5.0], [2.0, 4.0, 6.0, 8.0], list(np.linspace(1, 9, 12))])
def test_knot_locations_set_the_width_regardless_of_output_dim(cls, knots):
    """knot_locations raised unless its length matched the default output_dim, although
    the docstring says output_dim is ignored when knots are given."""
    X = np.linspace(0, 10, 50).reshape(-1, 1)
    transformer = cls(knot_locations=knots).fit(X)
    np.testing.assert_allclose(transformer.knots_[0][4:-4], knots)
    assert transformer.transform(X).shape == (50, len(knots) + 4)


@pytest.mark.parametrize(
    ("knots", "min_output_dim", "max_output_dim"),
    [([2.0, 4.0, 6.0, 8.0], 5, 6), ([5.0], 7, 8)],
    ids=["not-trimmed", "not-padded"],
)
def test_knot_locations_are_kept_in_adaptive_mode(knots, min_output_dim, max_output_dim):
    X = np.linspace(0, 10, 50).reshape(-1, 1)
    transformer = BSplineTransformer(
        knot_locations=np.array(knots), adaptive=True, min_output_dim=min_output_dim, max_output_dim=max_output_dim
    )
    np.testing.assert_array_equal(transformer.fit(X).knots_[0][4:-4], knots)


def test_knot_locations_outside_the_range_are_dropped_with_a_warning():
    from pretab.exceptions import DataWarning

    X = np.linspace(0, 10, 50).reshape(-1, 1)
    with pytest.warns(DataWarning, match=r"\[-5\.0, 15\.0\] lie outside"):
        transformer = BSplineTransformer(knot_locations=np.array([-5.0, 3.0, 3.0, 15.0])).fit(X)
    np.testing.assert_array_equal(transformer.knots_[0][4:-4], [3.0])


def test_knot_locations_on_the_boundary_are_dropped_instead_of_giving_a_dead_column():
    """A knot on the boundary was kept and repeated the boundary knot, so one basis
    function had zero-width support and was zero on all of the training data."""
    from pretab.exceptions import DataWarning

    X = np.linspace(0, 10, 50).reshape(-1, 1)
    with pytest.warns(DataWarning, match=r"\[0\.0\] lie outside"):
        transformer = BSplineTransformer(knot_locations=np.array([0.0, 5.0])).fit(X)
    np.testing.assert_array_equal(transformer.knots_[0][4:-4], [5.0])
    assert (transformer.transform(X).max(axis=0) > 0).all()


@pytest.mark.parametrize("knots", [[[1.0, 2.0]], ["a"], [np.nan], [np.inf], [-np.inf], 5.0])
def test_invalid_knot_locations_raise_a_typed_error(knots):
    from pretab.exceptions import InvalidParamError

    with pytest.raises(InvalidParamError, match="knot_locations"):
        BSplineTransformer(knot_locations=knots).fit(np.linspace(0, 10, 50).reshape(-1, 1))


# --- y is only read by the target-aware selector -------------------------------------


@pytest.mark.parametrize("cls", [BSplineTransformer, MSplineTransformer, ISplineTransformer])
@pytest.mark.parametrize(
    "params",
    [
        {},
        {"placement_strategy": "uniform"},
        {"target_aware": True, "placement_strategy": "cart", "knot_locations": [-0.5, 0.5]},
    ],
)
def test_unsupervised_bmi_spline_ignores_a_multi_output_target(cls, params):
    """The target was flattened and masked even when no selector used it, so a 2-D y
    of n rows (2n values) raised an IndexError in fit."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 2))
    X[3, 0] = np.nan
    Y = np.column_stack([np.sin(X[:, 0]), np.cos(X[:, 1])])
    reference = cls(**params).fit(X)
    fitted = cls(**params).fit(X, Y)
    for knots, expected in zip(fitted.knots_, reference.knots_, strict=True):
        np.testing.assert_array_equal(knots, expected)
    np.testing.assert_array_equal(fitted.transform(X), reference.transform(X))


@pytest.mark.parametrize("cls", [BSplineTransformer, MSplineTransformer, ISplineTransformer])
@pytest.mark.parametrize("params", [{}, {"placement_strategy": "uniform"}])
def test_unsupervised_bmi_spline_never_reads_y(cls, params):
    X = np.linspace(0.0, 1.0, 50).reshape(-1, 1)
    X[3, 0] = np.nan
    reference = cls(**params).fit(X)
    fitted = cls(**params).fit(X, np.zeros(10))  # a y that cannot be row-aligned with X
    np.testing.assert_array_equal(fitted.knots_[0], reference.knots_[0])


@pytest.mark.parametrize("cls", [BSplineTransformer, MSplineTransformer, ISplineTransformer])
def test_bmi_spline_fits_in_a_multi_output_pipeline(cls):
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline

    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 1))
    Y = np.column_stack([np.sin(X[:, 0]), np.cos(X[:, 0])])
    assert make_pipeline(cls(), Ridge()).fit(X, Y).predict(X).shape == (200, 2)


@pytest.mark.parametrize("cls", [BSplineTransformer, MSplineTransformer, ISplineTransformer])
def test_target_aware_bmi_spline_accepts_a_column_vector_target(cls):
    rng = np.random.default_rng(1)
    X = rng.uniform(0, 10, (1000, 1))
    y = np.where(X[:, 0] > 5.0, 1.0, 0.0) + 0.3 * rng.normal(size=1000)
    X[::50, 0] = np.nan
    flat = cls(output_dim=6, target_aware=True, placement_strategy="cart").fit(X, y)
    column = cls(output_dim=6, target_aware=True, placement_strategy="cart").fit(X, y.reshape(-1, 1))
    np.testing.assert_array_equal(column.knots_[0], flat.knots_[0])


# --- target-aware splines search their own knot window (issue #69) ------------


def _step_data(seed=1):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 10, 1000)
    y = np.where(x > 5.0, 1.0, 0.0) + 0.3 * rng.normal(size=1000)
    return x.reshape(-1, 1), y


@pytest.mark.parametrize("cls", [BSplineTransformer, MSplineTransformer, ISplineTransformer])
@pytest.mark.parametrize("output_dim", [5, 6])
def test_target_aware_bmi_spline_keeps_the_dominant_split(cls, output_dim):
    """Regression guard for issue #69: selector knots were trimmed by position, so
    the split where the target changes was routinely discarded."""
    X, y = _step_data()
    transformer = cls(output_dim=output_dim, target_aware=True, placement_strategy="cart").fit(X, y)
    interior = transformer.knots_[0][transformer.degree + 1 : -(transformer.degree + 1)]
    assert len(interior) == output_dim - transformer.degree - 1
    assert np.abs(interior - 5.0).min() < 0.1, interior


@pytest.mark.parametrize("cls", [CubicRegressionSplineTransformer, NaturalCubicSplineTransformer])
def test_target_aware_cubic_families_keep_the_dominant_split(cls):
    X, y = _step_data()
    knots = cls(output_dim=5, target_aware=True, placement_strategy="cart").fit(X, y).knots_[0]
    assert np.abs(knots - 5.0).min() < 0.1, knots


@pytest.mark.parametrize("cls", [BSplineTransformer, CubicRegressionSplineTransformer, NaturalCubicSplineTransformer])
@pytest.mark.parametrize(("low", "high"), [(5, 40), (20, 50)])
def test_adaptive_spline_width_is_not_capped_at_the_legacy_window(cls, low, high):
    """The fixed 3-15 selector window capped the width at 15 (14 / 12 for the cubic
    families), and a window entirely above it collapsed to ``min_output_dim``."""
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 10, 3000)
    y = np.sin(2 * x) * 3 + rng.normal(0, 0.3, 3000)
    transformer = cls(
        adaptive=True, min_output_dim=low, max_output_dim=high, target_aware=True, placement_strategy="cart"
    ).fit(x.reshape(-1, 1), y)
    assert max(15, low) < transformer.total_output_dim_ <= high


@pytest.mark.parametrize("cls", [BSplineTransformer, MSplineTransformer, ISplineTransformer])
@pytest.mark.parametrize(
    "params",
    [
        {"output_dim": 1},
        {"output_dim": 100},
        {"adaptive": True, "output_dim": 1, "min_output_dim": 100, "max_output_dim": 1},
    ],
)
def test_explicit_knots_ignore_output_dim_and_adaptive_range_checks(cls, params):
    X = np.linspace(0, 10, 50).reshape(-1, 1)
    transformer = cls(knot_locations=[2.0, 4.0, 6.0, 8.0], **params).fit(X)
    assert transformer.transform(X).shape == (50, 8)


@pytest.mark.parametrize("cls", [BSplineTransformer, MSplineTransformer, ISplineTransformer])
@pytest.mark.parametrize("placement_strategy", ["cart", "lightgbm"])
def test_explicit_knots_fit_in_a_multi_output_pipeline_without_a_selector(cls, placement_strategy):
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline

    X = np.linspace(0, 10, 200).reshape(-1, 1)
    y = np.column_stack([np.sin(X[:, 0]), np.cos(X[:, 0])])
    transformer = cls(
        knot_locations=np.array([2.0, 4.0, 6.0, 8.0]),
        output_dim=1,
        target_aware=True,
        placement_strategy=placement_strategy,
    )
    pipe = make_pipeline(transformer, Ridge()).fit(X, y)
    assert pipe.predict(X).shape == (200, 2)
    assert pipe.named_steps["ridge"].n_features_in_ == 8


@pytest.mark.parametrize("cls", [BSplineTransformer, MSplineTransformer, ISplineTransformer])
@pytest.mark.parametrize("degree", [1, 3])
@pytest.mark.parametrize("knots", [[], [8.0, 2.0, 5.0, 5.0], list(np.linspace(1, 9, 60))])
def test_explicit_knots_are_sorted_merged_and_never_refilled_or_capped(cls, degree, knots):
    X = np.linspace(0, 10, 201).reshape(-1, 1)
    requested = np.asarray(knots)
    original = requested.copy()
    expected = np.unique(requested)
    transformer = cls(knot_locations=requested, degree=degree).fit(X)
    boundary = degree + 1

    np.testing.assert_array_equal(transformer.knots_[0][boundary:-boundary], expected)
    assert transformer.transform(X).shape == (201, len(expected) + boundary)
    np.testing.assert_array_equal(requested, original)


@pytest.mark.parametrize("cls", [BSplineTransformer, MSplineTransformer, ISplineTransformer])
@pytest.mark.parametrize("degree", [1, 3])
@pytest.mark.parametrize("include_bias", [False, True])
def test_explicit_knots_size_metadata_penalties_and_missing_blocks_per_feature(cls, degree, include_bias):
    import pickle

    from pretab.exceptions import DataWarning

    X = np.column_stack([np.linspace(0, 10, 201), np.linspace(2, 8, 201), np.linspace(20, 30, 201)])
    requested = [0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 4.0]
    with pytest.warns(DataWarning) as caught:
        transformer = cls(knot_locations=requested, degree=degree, include_bias=include_bias).fit(X)
    assert len(caught) == 3
    np.testing.assert_array_equal(transformer.n_knots_, [4, 2, 0])
    sizes = [count + degree + 1 + int(include_bias) for count in [4, 2, 0]]
    out = transformer.transform(X)
    assert out.shape == (201, sum(sizes))
    assert np.isfinite(out).all()
    assert transformer.get_n_features_out() == sum(sizes)
    spec = transformer.get_representation_spec(["a", "b", "c"])
    assert spec.output_dim == sum(sizes)
    assert spec.output_features == tuple(transformer.get_feature_names_out(["a", "b", "c"]))
    restored = pickle.loads(pickle.dumps(transformer))  # noqa: S301 - only locally generated test data
    np.testing.assert_array_equal(restored.transform(X), out)

    probe = X.copy()
    probe[7, 1] = np.nan
    probe[9, 0] = np.nan
    missing_out = transformer.transform(probe)
    offset = 0
    for i, size in enumerate(sizes):
        basis = slice(offset + int(include_bias), offset + size)
        assert (out[:, basis].max(axis=0) > 0).all()
        missing = np.isnan(probe[:, i])
        assert np.isnan(missing_out[missing, basis]).all()
        np.testing.assert_array_equal(missing_out[~missing, basis], out[~missing, basis])
        penalty = transformer.get_penalty_matrix(feature_index=i)
        assert penalty.shape == (size, size)
        np.testing.assert_array_equal(penalty, penalty.T)
        if include_bias:
            np.testing.assert_array_equal(missing_out[:, offset], 1.0)
            np.testing.assert_array_equal(penalty[0], 0.0)
        offset += size


_TARGET_AWARE = {
    "bspline": lambda **kw: BSplineTransformer(output_dim=5, **kw),
    "mspline": lambda **kw: MSplineTransformer(output_dim=5, **kw),
    "ispline": lambda **kw: ISplineTransformer(output_dim=5, **kw),
    "naturalspline": lambda **kw: NaturalCubicSplineTransformer(output_dim=5, **kw),
    "cubicspline": lambda **kw: CubicRegressionSplineTransformer(output_dim=5, **kw),
    "rbf": lambda **kw: RBFExpansionTransformer(output_dim=5, **kw),
    "relu": lambda **kw: ReLUExpansionTransformer(output_dim=5, **kw),
    "sigmoid": lambda **kw: SigmoidExpansionTransformer(output_dim=5, **kw),
    "tanh": lambda **kw: TanhExpansionTransformer(output_dim=5, **kw),
}


@pytest.mark.parametrize("family", list(_TARGET_AWARE))
@pytest.mark.parametrize("n_targets", [60, 120])
def test_target_aware_fit_rejects_a_target_of_another_length(family, n_targets):
    """A y of the wrong length failed with a raw IndexError (B/M/I) or a NumPy broadcast
    ValueError naming no estimator; PLE already raised PretabDataError."""
    from pretab.exceptions import PretabDataError

    rng = np.random.default_rng(0)
    X = rng.normal(size=(100, 1))
    y = rng.normal(size=n_targets)
    transformer = _TARGET_AWARE[family](target_aware=True, placement_strategy="cart")
    with pytest.raises(PretabDataError, match=rf"{type(transformer).__name__}: X and y must have same length"):
        transformer.fit(X, y)


@pytest.mark.parametrize("family", list(_TARGET_AWARE))
def test_unsupervised_fit_ignores_the_length_of_y(family):
    """Only the target-aware selector reads y; with a missing value the natural and
    cubic-regression splines still aligned an unused y and raised IndexError."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(100, 1))
    X[3, 0] = np.nan
    reference = _TARGET_AWARE[family](target_aware=False, placement_strategy="uniform").fit(X)
    fitted = _TARGET_AWARE[family](target_aware=False, placement_strategy="uniform").fit(X, rng.normal(size=60))
    probe = np.linspace(-1.0, 1.0, 7).reshape(-1, 1)
    np.testing.assert_array_equal(fitted.transform(probe), reference.transform(probe))
