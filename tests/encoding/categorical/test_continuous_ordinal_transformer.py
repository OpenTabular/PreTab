import numpy as np
import pandas as pd

from pretab.transformers import ContinuousOrdinalTransformer


def test_continuous_ordinal_fit_transform_handles_nan():
    # Regression test: np.unique() on an object column crashes when it mixes
    # strings with NaN/None, despite the transformer declaring allow_nan=True.
    X = np.array([["a"], ["b"], [np.nan], ["a"]], dtype=object)
    transformer = ContinuousOrdinalTransformer()
    Xt = transformer.fit_transform(X)

    assert Xt.ravel().tolist() == [1, 2, 0, 1]


def test_continuous_ordinal_fit_transform_handles_none():
    X = np.array([["a"], ["b"], [None], ["a"]], dtype=object)
    transformer = ContinuousOrdinalTransformer()
    Xt = transformer.fit_transform(X)

    assert Xt.ravel().tolist() == [1, 2, 0, 1]


def test_continuous_ordinal_handles_pandas_categorical_export():
    # A realistic pandas categorical export: object dtype, mixed strings and a
    # missing marker (NaN), round-tripping through fit/transform without error.
    df = pd.DataFrame({"col": pd.Categorical(["x", "y", None, "x", "z"])})
    X = df["col"].to_numpy(dtype=object).reshape(-1, 1)

    transformer = ContinuousOrdinalTransformer()
    Xt = transformer.fit(X).transform(X)

    assert Xt.shape == (5, 1)
    assert Xt[2, 0] == 0  # the missing row maps to the reserved code


def test_continuous_ordinal_allow_nan_tag_is_exercised():
    tags = ContinuousOrdinalTransformer().__sklearn_tags__()
    assert tags.input_tags.allow_nan is True

    # Not just declared: actually fitting/transforming NaN must not raise.
    X = np.array([["a"], [np.nan], ["b"]], dtype=object)
    ContinuousOrdinalTransformer().fit_transform(X)


def test_continuous_ordinal_unseen_category_maps_to_zero():
    transformer = ContinuousOrdinalTransformer().fit(np.array([["a"], ["b"]], dtype=object))
    Xt = transformer.transform(np.array([["c"]], dtype=object))
    assert Xt.ravel().tolist() == [0]


def test_continuous_ordinal_handles_nullable_pandas_strings():
    frame = pd.DataFrame({"c": ["red", None, "blue", "red"]}).convert_dtypes()

    transformed = ContinuousOrdinalTransformer().fit_transform(frame)

    assert transformed.ravel().tolist() == [2, 0, 1, 2]


def test_continuous_ordinal_all_missing_and_transform_time_missing():
    missing = pd.DataFrame({"c": [None, pd.NA, np.nan]}, dtype=object)
    all_missing = ContinuousOrdinalTransformer().fit(missing)
    np.testing.assert_array_equal(all_missing.transform(missing), np.zeros((3, 1), dtype=int))

    clean = ContinuousOrdinalTransformer().fit(pd.DataFrame({"c": ["a", "b"]}))
    transformed = clean.transform(pd.DataFrame({"c": [pd.NA, "unseen", "a"]}))
    assert transformed.ravel().tolist() == [0, 0, 1]


def test_continuous_ordinal_numbers_mixed_type_categories():
    """np.unique cannot sort ints next to strings, so fit raised TypeError."""
    X = pd.DataFrame({"c": pd.Series([10, "b", 2, "a", np.nan, 2], dtype=object)})
    transformer = ContinuousOrdinalTransformer().fit(X)

    assert transformer.mapping_[0] == {2: 1, 10: 2, "a": 3, "b": 4, None: 0}
    transformed = transformer.transform(pd.DataFrame({"c": pd.Series([2, "a", 10, "unseen", None], dtype=object)}))
    assert transformed.ravel().tolist() == [1, 3, 2, 0, 0]


def test_continuous_ordinal_keeps_the_sorted_order_of_one_type():
    X = pd.DataFrame({"c": [10, 2, 1, 2]})
    assert ContinuousOrdinalTransformer().fit_transform(X).ravel().tolist() == [3, 2, 1, 2]


def test_preprocessor_encodes_a_mixed_type_categorical_column():
    import json

    from pretab import Preprocessor

    rng = np.random.default_rng(0)
    # One most frequent category: scikit-learn 1.6's SimpleImputer cannot break a
    # most-frequent tie between an int and a str (later versions can).
    X = pd.DataFrame({"code": pd.Series([1, "a", "a", 2, "b", 10] * 10, dtype=object), "x": rng.normal(size=60)})
    pre = Preprocessor(numerical_method="minmax").fit(X, rng.normal(size=60))

    assert pre.categorical_features_ == ["code"]
    out = pre.transform(X, return_array=True)
    restored = Preprocessor.from_spec(json.loads(json.dumps(pre.to_spec())))
    np.testing.assert_array_equal(restored.transform(X, return_array=True), out)
