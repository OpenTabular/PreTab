import numpy as np
import pytest
from sklearn.exceptions import NotFittedError

from pretab.exceptions import ConfigWarning, InsufficientSamplesError, InvalidParamError
from pretab.transformers import ThinPlateSplineTransformer


def test_tprs_output_shape_and_values():
    X = np.linspace(0, 1, 30).reshape(-1, 1)
    transformer = ThinPlateSplineTransformer(n_components=6, random_state=0)
    Xt = transformer.fit_transform(X)

    assert Xt.shape == (30, 6)
    assert transformer.total_output_dim_ == 6
    assert np.isfinite(Xt).all()


def test_tprs_output_consistency():
    X = np.random.rand(20, 1)
    transformer = ThinPlateSplineTransformer(n_components=5, random_state=0)
    transformer.fit(X)
    Xt1 = transformer.transform(X)
    Xt2 = transformer.fit_transform(X)

    np.testing.assert_allclose(Xt1, Xt2, rtol=1e-5)


def test_tprs_penalty_shape_and_symmetry():
    X = np.random.rand(25, 1)
    transformer = ThinPlateSplineTransformer(n_components=7, random_state=0)
    transformer.fit(X)
    with pytest.warns(ConfigWarning, match="experimental"):
        P = transformer.get_penalty_matrix()

    assert P.shape[0] == P.shape[1]
    assert np.allclose(P, P.T, atol=1e-6)


def test_tprs_penalty_matrix_warns_experimental():
    # Regression test: the retained eigenvalues used as the penalty diagonal are
    # not guaranteed non-negative (confirmed non-PSD in 10/10 random trials by
    # the external audit), so this is marked experimental with a warning rather
    # than silently returned as if it were a safe, PSD smoothing penalty.
    rng = np.random.RandomState(0)
    X = rng.uniform(size=(60, 3))
    transformer = ThinPlateSplineTransformer(n_components=6, random_state=0).fit(X)
    with pytest.warns(ConfigWarning, match="experimental"):
        transformer.get_penalty_matrix()


def test_tprs_multivariate_is_supported():
    rng = np.random.RandomState(0)
    X = rng.uniform(size=(60, 3))
    transformer = ThinPlateSplineTransformer(n_components=5, random_state=0)
    Xt = transformer.fit_transform(X)

    assert Xt.shape == (60, 5)
    assert transformer.n_features_in_ == 3
    assert np.isfinite(Xt).all()


def test_tprs_feature_count_mismatch_raises():
    rng = np.random.RandomState(0)
    transformer = ThinPlateSplineTransformer(n_components=4, random_state=0)
    transformer.fit(rng.uniform(size=(40, 1)))
    with pytest.raises(ValueError, match="is expecting 1 features"):
        transformer.transform(rng.uniform(size=(10, 2)))


def test_tprs_insufficient_samples_raises():
    X = np.random.rand(5, 2)
    transformer = ThinPlateSplineTransformer(n_components=10, random_state=0)
    with pytest.raises(InsufficientSamplesError, match="needs at least"):
        transformer.fit(X)


def test_tprs_rejects_invalid_strategies():
    X = np.random.rand(40, 1)
    with pytest.raises(InvalidParamError, match="landmark_strategy"):
        ThinPlateSplineTransformer(n_components=4, landmark_strategy="bogus").fit(X)
    with pytest.raises(InvalidParamError, match="rank_strategy"):
        ThinPlateSplineTransformer(n_components=4, rank_strategy="bogus").fit(X)


def test_tprs_nystroem_rank_strategy():
    rng = np.random.RandomState(0)
    X = rng.uniform(size=(50, 2))
    transformer = ThinPlateSplineTransformer(n_components=6, rank_strategy="nystroem", random_state=0)
    Xt = transformer.fit_transform(X)

    assert Xt.shape == (50, 6)
    assert np.isfinite(Xt).all()


def test_tprs_feature_names_out():
    X = np.random.rand(20, 1)
    transformer = ThinPlateSplineTransformer(n_components=6, random_state=0)
    Xt = transformer.fit_transform(X)

    names = transformer.get_feature_names_out(["a"])
    assert len(names) == Xt.shape[1]
    assert names[0] == "a_tps0"
    assert all(name.startswith("a_tps") for name in names)


def test_tprs_feature_names_out_default_input():
    X = np.random.rand(15, 1)
    transformer = ThinPlateSplineTransformer(n_components=5, random_state=0).fit(X)

    names = transformer.get_feature_names_out()
    assert len(names) == transformer.n_basis_[0]
    assert names[0].startswith("x0_tps")


def test_tprs_allow_nan_tag():
    tags = ThinPlateSplineTransformer().__sklearn_tags__()
    assert tags.input_tags.allow_nan is True


def test_tprs_transform_requires_fit():
    transformer = ThinPlateSplineTransformer()
    with pytest.raises(NotFittedError):
        transformer.transform(np.random.rand(5, 1))
    with pytest.raises(NotFittedError):
        transformer.get_penalty_matrix()


@pytest.mark.parametrize("n_features", [1, 2, 3])
def test_tprs_expands_a_missing_value_to_a_nan_row(n_features):
    """The two-feature kernel used to map a NaN distance to 0, turning a missing
    coordinate into an all-zero row; every input dimension now gives NaN, as the
    other spline families do."""
    rng = np.random.default_rng(0)
    X = rng.uniform(size=(80, n_features))
    transformer = ThinPlateSplineTransformer(n_components=5, random_state=0).fit(X)
    probe = X[:3].copy()
    probe[1, 0] = np.nan

    out = transformer.transform(probe)

    assert np.isnan(out[1]).all()
    np.testing.assert_allclose(out[[0, 2]], transformer.transform(X[[0, 2]]), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("landmark_strategy", ["kmeans", "subsample"])
@pytest.mark.parametrize("n_features", [1, 2, 3])
def test_tprs_fits_on_rows_with_missing_values(landmark_strategy, n_features):
    """The class allows NaN, so fit chooses its landmarks from the complete rows
    instead of failing in k-means or producing a NaN landmark."""
    rng = np.random.default_rng(3)
    X = rng.uniform(size=(80, n_features))
    missing = rng.random(80) < 0.3
    X[missing, 0] = np.nan
    params = {"n_components": 5, "landmark_strategy": landmark_strategy, "random_state": 0}

    transformer = ThinPlateSplineTransformer(**params).fit(X)
    reference = ThinPlateSplineTransformer(**params).fit(X[~missing])
    out = transformer.transform(X)

    assert np.isfinite(transformer.landmarks_).all()
    np.testing.assert_array_equal(transformer.landmarks_, reference.landmarks_)
    assert np.isnan(out[missing]).all()
    np.testing.assert_allclose(out[~missing], reference.transform(X[~missing]), rtol=1e-12, atol=1e-12)


def test_tprs_missing_rows_keep_the_bias_column():
    rng = np.random.default_rng(4)
    X = rng.uniform(size=(40, 2))
    X[0, 1] = np.nan
    out = ThinPlateSplineTransformer(n_components=4, include_bias=True, random_state=0).fit_transform(X)
    np.testing.assert_array_equal(out[:, 0], np.ones(40))
    assert np.isnan(out[0, 1:]).all()
    assert np.isfinite(out[1:]).all()


def test_tprs_counts_only_complete_rows_towards_the_minimum_sample_size():
    X = np.random.default_rng(5).uniform(size=(10, 2))
    X[:3, 0] = np.nan
    # n_components=5 on 2 features needs 8 landmarks; only 7 rows are complete.
    with pytest.raises(InsufficientSamplesError, match=r"needs at least 8 samples without a missing value \(3 of 10"):
        ThinPlateSplineTransformer(n_components=5).fit(X)
