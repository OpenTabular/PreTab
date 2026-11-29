"""Tests for first-class output format control (P8.4).

Covers ``output_format`` (dense/sparse/auto), ``dtype`` casting, the
``output_report_`` memory report, and ``set_output`` pandas / polars DataFrame
wrapping.
"""

from typing import Any, cast

import numpy as np
import pandas as pd
import pytest
from scipy import sparse as sp
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import FeatureUnion
from sklearn.preprocessing import StandardScaler

from pretab import Preprocessor
from pretab.exceptions import OptionalDependencyError


@pytest.fixture
def frame():
    rng = np.random.default_rng(0)
    return pd.DataFrame({"a": rng.random(30), "b": rng.random(30)})


@pytest.fixture
def indexed_frame(frame):
    # Non-default, non-monotonic index, like the one train_test_split leaves behind.
    return frame.set_axis(np.arange(len(frame))[::-1] + 100)


@pytest.fixture
def y():
    rng = np.random.default_rng(1)
    return rng.random(30)


def _bspline(**kwargs):
    return Preprocessor(
        numerical_method="bspline",
        output_dim=8,
        target_aware=False,
        placement_strategy="quantile",
        **kwargs,
    )


# --- default (dense) behaviour -------------------------------------------------


def _grouped_format_processor(method, **kwargs):
    representation = (
        {"method": method, "output_dim": 3, "degree": 2}
        if method == "tensorspline"
        else {"method": method, "n_components": 3, "landmark_strategy": "subsample", "random_state": 0}
    )
    return Preprocessor(
        numerical_method="none",
        categorical_method="one-hot",
        target_aware=False,
        placement_strategy="uniform",
        feature_groups={"location": {"columns": ["b", "a"], "representation": representation}},
        **kwargs,
    )


@pytest.mark.parametrize("method", ["tensorspline", "tprs"])
@pytest.mark.parametrize("output_format", ["dense", "sparse", "auto"])
@pytest.mark.parametrize("many_categories", [False, True])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_grouped_output_negotiates_format_once_without_changing_values(
    frame, method, output_format, many_categories, dtype
):
    frame = frame.assign(city=[f"city_{index}" for index in range(len(frame))] if many_categories else "same")
    expected_preprocessor = _grouped_format_processor(method, dtype=dtype).fit(frame)
    expected = expected_preprocessor.transform(frame)
    preprocessor = _grouped_format_processor(method, output_format=output_format, dtype=dtype).fit(frame)
    resolved = ("sparse" if many_categories else "dense") if output_format == "auto" else output_format
    assert preprocessor.output_format_ == resolved
    fingerprint = preprocessor.fingerprint_
    native_group = preprocessor.column_transformer_.named_transformers_["group_location"].transform(frame[["b", "a"]])
    assert isinstance(native_group, np.ndarray)
    for batch in (frame, frame.iloc[:1]):
        matrix = preprocessor.transform(batch)
        assert not isinstance(matrix, dict)
        assert sp.issparse(matrix) == (resolved == "sparse")
        assert matrix.dtype == dtype
        if sp.issparse(matrix):
            assert matrix.format == "csr"
        values = matrix.toarray() if sp.issparse(matrix) else np.asarray(matrix)
        if method == "tprs" and batch is not frame:
            np.testing.assert_array_equal(values, expected_preprocessor.transform(batch))
            tolerance = 8 * np.finfo(dtype).eps
            np.testing.assert_allclose(values, expected[: len(batch)], rtol=tolerance, atol=tolerance)
        else:
            np.testing.assert_array_equal(values, expected[: len(batch)])
        report = preprocessor.output_report_
        assert report["format"] == resolved
        assert report["shape"] == values.shape
        assert report["dense_bytes"] == values.nbytes
        blocks = preprocessor.transform(batch, return_array=False)
        assert isinstance(blocks, dict)
        assert list(blocks) == ["group_location", "cat_city"]
        assert all(sp.issparse(block) == (resolved == "sparse") for block in blocks.values())
        stacked = np.hstack([block.toarray() if sp.issparse(block) else np.asarray(block) for block in blocks.values()])
        np.testing.assert_array_equal(stacked, values)
    assert preprocessor.fingerprint_ == fingerprint


@pytest.mark.parametrize("method", ["tensorspline", "tprs"])
@pytest.mark.parametrize("output_format", ["dense", "sparse", "auto"])
@pytest.mark.parametrize("container", ["pandas", "polars"])
@pytest.mark.parametrize("configuration", ["local", "global"])
def test_grouped_dataframe_output_keeps_names_dtype_and_index(frame, method, output_format, container, configuration):
    from sklearn import config_context

    polars = pytest.importorskip("polars") if container == "polars" else None
    frame = frame.assign(city=[f"city_{index}" for index in range(len(frame))])
    frame.index = pd.Index(np.arange(len(frame)) % 7, name="row")
    expected_preprocessor = _grouped_format_processor(method, dtype=np.float32).fit(frame)
    expected = expected_preprocessor.transform(frame)
    assert isinstance(expected, np.ndarray)
    preprocessor = _grouped_format_processor(method, output_format=output_format, dtype=np.float32)
    if configuration == "local":
        actual = preprocessor.set_output(transform=container).fit_transform(frame)
    else:
        with config_context(transform_output=container):
            actual = preprocessor.fit_transform(frame)
    if container == "pandas":
        assert isinstance(actual, pd.DataFrame)
        pd.testing.assert_index_equal(actual.index, frame.index)
        assert all(column_dtype == np.float32 for column_dtype in actual.dtypes)
    else:
        assert polars is not None
        assert isinstance(actual, polars.DataFrame)
        actual = cast(Any, actual)
        assert actual.dtypes == [polars.Float32] * expected.shape[1]
    assert list(actual.columns) == list(preprocessor.get_feature_names_out())
    np.testing.assert_array_equal(actual.to_numpy(), expected)
    assert preprocessor.output_format_ == ("dense" if output_format == "dense" else "sparse")
    assert preprocessor.output_report_["format"] == preprocessor.output_format_
    assert preprocessor.output_dims_ == expected_preprocessor.output_dims_


@pytest.mark.parametrize("method", ["tensorspline", "tprs"])
def test_grouped_sparse_intermediate_is_not_densified(frame, monkeypatch, method):
    frame = frame.assign(city=[f"city_{index}" for index in range(len(frame))])
    preprocessor = _grouped_format_processor(method, output_format="sparse").fit(frame)
    raw = preprocessor.column_transformer_.transform(frame)
    assert sp.issparse(raw)

    class NoDensifyCSR(sp.csr_matrix):
        def toarray(self, *args, **kwargs):
            pytest.fail("Grouped sparse intermediate must not be densified")

    monkeypatch.setattr(preprocessor.column_transformer_, "transform", lambda X: NoDensifyCSR(raw))
    actual = preprocessor.transform(frame)
    assert isinstance(actual, sp.csr_matrix)
    blocks = preprocessor.transform(frame, return_array=False)
    assert isinstance(blocks, dict)
    assert all(sp.issparse(block) for block in blocks.values())
    assert actual.shape == (len(frame), preprocessor.total_output_dim_)


def test_default_output_format_is_dense(frame, y):
    p = _bspline().fit(frame, y)
    arr = p.transform(frame, return_array=True)
    assert isinstance(arr, np.ndarray)
    assert p.output_report_["format"] == "dense"


def test_default_dict_blocks_are_dense(frame, y):
    p = _bspline().fit(frame, y)
    out = p.transform(frame, return_array=False)
    assert isinstance(out, dict)
    assert all(isinstance(v, np.ndarray) for v in out.values())


# --- sparse --------------------------------------------------------------------


def test_sparse_return_array_is_csr(frame, y):
    p = _bspline(output_format="sparse").fit(frame, y)
    arr = p.transform(frame, return_array=True)
    assert sp.issparse(arr)
    assert isinstance(arr, sp.csr_matrix)
    assert arr.format == "csr"
    dense = _bspline().fit(frame, y).transform(frame, return_array=True)
    assert isinstance(dense, np.ndarray)
    np.testing.assert_allclose(arr.toarray(), dense)


def test_sparse_dict_blocks_are_csr(frame, y):
    p = _bspline(output_format="sparse").fit(frame, y)
    out = p.transform(frame, return_array=False)
    assert isinstance(out, dict)
    assert all(sp.issparse(v) for v in out.values())


def test_sparse_report_saves_memory(frame, y):
    p = _bspline(output_format="sparse").fit(frame, y)
    p.transform(frame, return_array=True)
    report = p.output_report_
    assert report["format"] == "sparse"
    assert report["actual_bytes"] < report["dense_bytes"]
    assert report["memory_saved_bytes"] == report["dense_bytes"] - report["actual_bytes"]


def test_sparse_intermediate_is_never_densified(monkeypatch):
    """A sparse ColumnTransformer result must remain sparse through formatting."""
    cats = pd.DataFrame({"c": [f"value-{i}" for i in range(100)]})
    p = Preprocessor(categorical_method="one-hot", output_format="sparse").fit(cats)
    raw = p.column_transformer_.transform(cats)
    assert sp.issparse(raw)

    class NoDensifyCSR(sp.csr_matrix):
        def toarray(self, *args, **kwargs):
            raise AssertionError("sparse intermediate was densified")

    guarded = NoDensifyCSR(raw)
    monkeypatch.setattr(p.column_transformer_, "transform", lambda X: guarded)

    out = p.transform(cats, return_array=True)
    assert isinstance(out, sp.csr_matrix)
    assert out.shape == (100, 100)
    assert out.nnz == 100
    assert p.output_report_["density"] == pytest.approx(0.01)


# --- auto ----------------------------------------------------------------------


def test_auto_picks_sparse_for_low_density(frame, y):
    # One-hot output on a high-cardinality categorical is very sparse.
    cats = pd.DataFrame({"c": [f"v{i % 15}" for i in range(30)]})
    p = Preprocessor(categorical_method="one-hot", output_format="auto").fit(cats)
    p.transform(cats, return_array=True)
    assert p.output_report_["format"] == "sparse"


def test_auto_picks_dense_for_high_density(frame, y):
    p = _bspline(output_format="auto").fit(frame, y)
    p.transform(frame, return_array=True)
    assert p.output_report_["format"] == "dense"


# --- dtype ---------------------------------------------------------------------


def test_dtype_casts_output(frame, y):
    p = _bspline(dtype=np.float32).fit(frame, y)
    arr = p.transform(frame, return_array=True)
    assert isinstance(arr, np.ndarray)
    assert arr.dtype == np.float32


def test_dtype_none_keeps_float64(frame, y):
    p = _bspline().fit(frame, y)
    arr = p.transform(frame, return_array=True)
    assert isinstance(arr, np.ndarray)
    assert arr.dtype == np.float64


def test_dtype_with_sparse(frame, y):
    p = _bspline(dtype=np.float32, output_format="sparse").fit(frame, y)
    arr = p.transform(frame, return_array=True)
    assert sp.issparse(arr)
    assert isinstance(arr, sp.csr_matrix)
    assert arr.dtype == np.float32


# --- output_report_ ------------------------------------------------------------


def test_output_report_shape_and_keys(frame, y):
    p = _bspline().fit(frame, y)
    arr = p.transform(frame, return_array=True)
    assert isinstance(arr, np.ndarray)
    report = p.output_report_
    assert set(report) == {
        "format",
        "shape",
        "density",
        "dense_bytes",
        "actual_bytes",
        "memory_saved_bytes",
    }
    assert report["shape"] == arr.shape
    assert 0.0 <= report["density"] <= 1.0


@pytest.mark.parametrize("return_array", [True, False])
@pytest.mark.parametrize("output_format", ["dense", "auto"])
def test_object_output_density_keeps_raw_missing_markers(return_array, output_format):
    frame = pd.DataFrame({"c": ["a", pd.NA, None, np.nan, 0, False, ""]}, dtype=object)
    original = frame.copy(deep=True)
    fitted = Preprocessor(categorical_method="none", missing_policy="propagate", output_format=output_format).fit(frame)
    assert fitted.output_format_ == "dense"

    transformed = fitted.transform(frame, return_array=return_array)
    result = transformed if return_array else transformed["cat_c"]

    assert fitted.output_report_["density"] == pytest.approx(3 / 7)
    assert result[0, 0] == "a"
    assert result[1, 0] is pd.NA
    assert result[2, 0] is None
    assert np.isnan(result[3, 0])
    assert result[4, 0] == 0
    assert result[5, 0] is False
    assert result[6, 0] == ""
    pd.testing.assert_frame_equal(frame, original)


# --- set_output ----------------------------------------------------------------


def test_set_output_pandas_returns_dataframe(frame, y):
    p = _bspline().fit(frame, y)
    p.set_output(transform="pandas")
    out = p.transform(frame)
    assert isinstance(out, pd.DataFrame)
    assert list(out.columns) == list(p.get_feature_names_out())
    assert out.shape == (len(frame), p.total_output_dim_)


def test_set_output_pandas_fit_transform(frame, y):
    p = _bspline()
    p.set_output(transform="pandas")
    out = p.fit_transform(frame, y)
    assert isinstance(out, pd.DataFrame)
    assert out.shape[1] == p.total_output_dim_


@pytest.mark.parametrize("index_name", [None, "row_id"])
@pytest.mark.parametrize("duplicate_index", [False, True])
def test_set_output_pandas_preserves_input_index(indexed_frame, y, index_name, duplicate_index):
    """Regression guard for issue #60: the DataFrame keeps X's index, as sklearn's transformers do."""
    labels = indexed_frame.index.to_numpy()
    if duplicate_index:
        labels = labels // 2
    indexed_frame = indexed_frame.set_axis(pd.Index(labels, name=index_name))
    expected_index = indexed_frame.index.copy(deep=True)
    expected = np.asarray(_bspline().fit_transform(indexed_frame, y))
    fitted = _bspline()
    fitted.set_output(transform="pandas")
    for output in (fitted.fit_transform(indexed_frame, y), fitted.transform(indexed_frame)):
        assert isinstance(output, pd.DataFrame)
        pd.testing.assert_index_equal(output.index, expected_index)
        assert output.shape == expected.shape
        assert list(output.columns) == list(fitted.get_feature_names_out())
        np.testing.assert_array_equal(output.to_numpy(), expected)


def test_set_output_pandas_inside_column_transformer(indexed_frame):
    """Regression guard for issue #60: a reset index made the concatenation raise."""
    ct = ColumnTransformer(
        [("pre", Preprocessor(numerical_method="minmax"), ["a"]), ("sc", StandardScaler(), ["b"])]
    ).set_output(transform="pandas")
    out = ct.fit_transform(indexed_frame)
    assert isinstance(out, pd.DataFrame)
    assert out.shape[0] == len(indexed_frame)
    pd.testing.assert_index_equal(out.index, indexed_frame.index)


def test_set_output_pandas_inside_feature_union(indexed_frame):
    """Regression guard for issue #60: a reset index made FeatureUnion return 2n NaN-padded rows."""
    fu = FeatureUnion([("pre", Preprocessor(numerical_method="minmax")), ("sc", StandardScaler())])
    out = fu.set_output(transform="pandas").fit_transform(indexed_frame)
    assert isinstance(out, pd.DataFrame)
    assert out.shape[0] == len(indexed_frame)
    assert not out.isna().to_numpy().any()
    pd.testing.assert_index_equal(out.index, indexed_frame.index)


def test_set_output_default_still_array(frame, y):
    # set_output(transform="default") only opts out of pandas/polars wrapping; it
    # does not override output_structure, which still resolves to an array.
    p = _bspline().fit(frame, y)
    p.set_output(transform="default")
    out = p.transform(frame)
    assert isinstance(out, np.ndarray)


def test_set_output_default_with_blocks_structure_is_dict(frame, y):
    p = _bspline(output_structure="blocks").fit(frame, y)
    p.set_output(transform="default")
    out = p.transform(frame)
    assert isinstance(out, dict)


def test_set_output_polars_without_polars_raises(frame, y):
    # Unit-test to_dataframe_output directly (rather than through the full
    # Preprocessor.set_output stack): sklearn's own polars detection elsewhere
    # in that stack also probes sys.modules and breaks under a blanket
    # sys.modules["polars"] = None patch, unrelated to the behavior under test.
    import unittest.mock

    from pretab.compose.output import to_dataframe_output

    with unittest.mock.patch.dict("sys.modules", {"polars": None}):
        with pytest.raises(OptionalDependencyError, match="polars"):
            to_dataframe_output(np.zeros((2, 2)), ["a", "b"], "polars")


def test_set_output_polars_dataframe_is_correct(frame, y):
    pytest.importorskip("polars")
    import polars as pl  # type: ignore

    arr = _bspline().fit(frame, y).transform(frame, return_array=True)
    assert isinstance(arr, np.ndarray)

    p = _bspline().fit(frame, y)
    p.set_output(transform="polars")
    out = p.transform(frame)

    assert isinstance(out, pl.DataFrame)
    assert out.shape == (len(frame), p.total_output_dim_)  # type: ignore
    assert out.columns == list(p.get_feature_names_out())  # type: ignore
    np.testing.assert_allclose(out.to_numpy(), arr)  # type: ignore


# --- validation ----------------------------------------------------------------


def test_invalid_output_format_raises(frame, y):
    from pretab.exceptions import InvalidParamError

    with pytest.raises(InvalidParamError):
        _bspline(output_format="nope").fit(frame, y)


# --- "auto" is resolved once per fit (issue #73) ----------------------------------


@pytest.mark.parametrize("return_array", [True, False])
def test_auto_object_output_keeps_dense_format_for_low_density_batch(return_array):
    training = pd.DataFrame({"c": ["a", pd.NA]}, dtype=object)
    pre = Preprocessor(categorical_method="none", missing_policy="propagate", output_format="auto").fit(training)
    assert pre.output_format_ == "dense"
    frame = pd.DataFrame({"c": [pd.NA, None, 0, False, ""]}, dtype=object)

    transformed = pre.transform(frame, return_array=return_array)
    result = transformed if return_array else transformed["cat_c"]

    assert isinstance(result, np.ndarray)
    assert pre.output_report_["format"] == "dense"
    assert pre.output_report_["shape"] == frame.shape
    assert pre.output_report_["density"] == pytest.approx(1 / 5)
    assert result[0, 0] is pd.NA
    assert result[1, 0] is None
    pd.testing.assert_frame_equal(pd.DataFrame(result, columns=frame.columns), frame)


def test_auto_format_is_fixed_at_fit_for_dense_training_output():
    """Regression guard for issue #73: low-density single rows came back sparse."""
    from sklearn.datasets import load_diabetes

    X, y = cast("tuple[pd.DataFrame, pd.Series]", load_diabetes(return_X_y=True, as_frame=True))
    pre = Preprocessor(output_format="auto", random_state=0).fit(X, y)
    assert pre.output_format_ == "dense"
    for i in range(len(X)):
        assert isinstance(pre.transform(X.iloc[[i]]), np.ndarray)
    # The report still describes each call's own density.
    pre.transform(X.iloc[[0]])
    assert pre.output_report_["format"] == "dense"
    assert pre.output_report_["shape"] == (1, pre.total_output_dim_)


def test_auto_format_is_fixed_at_fit_for_sparse_training_output():
    rng = np.random.default_rng(0)
    frame = pd.DataFrame({"city": rng.choice([f"c{i}" for i in range(20)], 200)})
    pre = Preprocessor(categorical_method="one-hot", output_format="auto").fit(frame)
    assert pre.output_format_ == "sparse"
    assert sp.issparse(pre.transform(frame.iloc[:1]))
    assert sp.issparse(pre.transform(frame))


def test_auto_sparse_format_remains_sparse_for_a_dense_single_row():
    frame = pd.DataFrame(np.zeros((40, 3)), columns=pd.Index(["a", "b", "c"]))
    frame.iloc[0] = [1.0, 2.0, 3.0]
    pre = Preprocessor(numerical_method="none", output_format="auto").fit(frame)
    assert pre.output_format_ == "sparse"
    assert sp.issparse(pre.transform(frame))
    assert pre.output_report_["density"] == pytest.approx(1.0 / 40)
    row = pre.transform(frame.iloc[:1])
    assert isinstance(row, sp.csr_matrix)
    np.testing.assert_array_equal(row.toarray(), [[1.0, 2.0, 3.0]])
    assert pre.output_report_["format"] == "sparse"
    assert pre.output_report_["density"] == 1.0


@pytest.mark.parametrize("output_format", ["dense", "sparse"])
def test_explicit_formats_are_stored_as_resolved(frame, y, output_format):
    pre = Preprocessor(numerical_method="minmax", output_format=output_format).fit(frame, y)
    assert pre.output_format_ == output_format


# --- global scikit-learn output config ----------------------------------------------


@pytest.fixture
def mixed_frame():
    rng = np.random.default_rng(0)
    a = rng.normal(size=40)
    a[:4] = np.nan
    return pd.DataFrame({"a": a, "color": rng.choice(["red", "green", "blue"], 40)}), rng.normal(size=40)


@pytest.mark.parametrize("fit_before_config", [False, True])
@pytest.mark.parametrize("output_format", ["dense", "sparse", "auto"])
@pytest.mark.parametrize(
    "options",
    [
        {"categorical_method": "one-hot"},
        {"preset": "expanded"},
        {"feature_preprocessing": {"color": "one-hot"}},
    ],
)
def test_one_hot_works_under_a_global_pandas_output_config(mixed_frame, options, fit_before_config, output_format):
    """The global transform_output reached the inner sparse OneHotEncoder, which refused it."""
    import sklearn

    X, y = mixed_frame
    X = X.set_axis(pd.Index(np.arange(len(X))[::-1] + 100, name="row_id"))
    pre = Preprocessor(output_format=output_format, **options).fit(X, y)
    expected_output = pre.transform(X)
    expected = expected_output.toarray() if isinstance(expected_output, sp.csr_matrix) else np.asarray(expected_output)
    expected_format = pre.output_format_
    with sklearn.config_context(transform_output="pandas"):
        if not fit_before_config:
            pre = Preprocessor(output_format=output_format, **options).fit(X, y)
        out = pre.transform(X)
    assert isinstance(out, pd.DataFrame)
    assert pre.output_format_ == expected_format
    assert pre.output_report_["format"] == expected_format
    pd.testing.assert_index_equal(out.index, X.index)
    assert list(out.columns) == list(pre.get_feature_names_out())
    assert set(map(str, out.dtypes)) == {"float64"}
    np.testing.assert_allclose(out.to_numpy(), expected)


@pytest.mark.parametrize("fit_before_config", [False, True])
def test_global_polars_output_config_is_honoured(mixed_frame, fit_before_config):
    import sklearn

    pl = pytest.importorskip("polars")
    X, y = mixed_frame
    pre = Preprocessor(categorical_method="one-hot").fit(X, y)
    expected = np.asarray(pre.transform(X))
    with sklearn.config_context(transform_output="polars"):
        if not fit_before_config:
            pre = Preprocessor(categorical_method="one-hot").fit(X, y)
        out = pre.transform(X)
    assert isinstance(out, pl.DataFrame)
    assert out.columns == list(pre.get_feature_names_out())  # type: ignore
    np.testing.assert_allclose(np.asarray(out), expected)


def _passthrough_frame():
    return pd.DataFrame({"age": [21.0, 35.0, 48.0, 52.0, 60.0], "city": ["Oslo", "Lima", "Oslo", "Perth", "Lima"]})


def _passthrough_processor(**kwargs):
    return Preprocessor(
        numerical_method="bspline",
        output_dim=5,
        target_aware=False,
        placement_strategy="uniform",
        categorical_method="none",
        **kwargs,
    )


def test_pandas_output_keeps_numeric_dtypes_next_to_passed_through_categories():
    """The stacked array is object as soon as raw categories pass through, and every
    pandas column was object too: select_dtypes("number") found nothing."""
    frame = _passthrough_frame()
    pre = _passthrough_processor().fit(frame)
    out = pre.set_output(transform="pandas").transform(frame)

    numeric = [name for name in out.columns if name.startswith("num_")]
    assert list(out.select_dtypes("number").columns) == numeric
    assert out["cat_city"].dtype == object
    assert out["cat_city"].tolist() == frame["city"].tolist()
    expected = pre.set_output(transform="default").transform(frame, return_array=True)
    np.testing.assert_allclose(out[numeric].to_numpy(), expected[:, : len(numeric)].astype(float))


def test_polars_output_keeps_numeric_dtypes_next_to_passed_through_categories():
    pl = pytest.importorskip("polars")
    frame = _passthrough_frame()
    out = _passthrough_processor().fit(frame).set_output(transform="polars").transform(frame)

    assert all(out.schema[name] == pl.Float64 for name in out.columns if name.startswith("num_"))
    assert out.schema["cat_city"] == pl.String
    assert out["num_age_bs0"].mean() is not None


def test_dense_blocks_keep_numeric_dtypes_next_to_passed_through_categories():
    frame = _passthrough_frame()
    blocks = _passthrough_processor(output_structure="blocks").fit(frame).transform(frame)

    assert blocks["num_age"].dtype == np.float64
    assert blocks["cat_city"].dtype == object


@pytest.mark.parametrize("dtype", [None, np.float32])
def test_numeric_outputs_keep_their_dtype(dtype):
    frame = _passthrough_frame()[["age"]]
    pre = _passthrough_processor(dtype=dtype, output_structure="blocks").fit(frame)
    expected = np.dtype(dtype or np.float64)
    assert pre.transform(frame)["num_age"].dtype == expected
    assert set(pre.set_output(transform="pandas").transform(frame).dtypes) == {expected}
