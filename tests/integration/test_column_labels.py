"""Column labels the ColumnTransformer cannot take verbatim.

Regression guards for issue #71: labels starting with ``_`` or containing ``__``
were embedded into estimator names that scikit-learn rejects.
Regression guards for issue #55: integer labels were read as *positions* by
scikit-learn's ColumnTransformer, silently swapping columns.
"""

import warnings
from copy import deepcopy
from typing import cast
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline

from pretab import Preprocessor, RepresentationConfig
from pretab.compose.inspection import refit_block_representation
from pretab.core.supervised import CrossFittedTransformer
from pretab.exceptions import PretabDataError


@pytest.fixture
def int_labelled():
    # Labels are a permutation of the positions: label 1 sits at position 0.
    return pd.DataFrame({1: [10.0, 20, 30, 40, 50, 60], 0: [1.0, 2, 3, 4, 5, 6]})


def _passthrough(**kwargs):
    return Preprocessor(numerical_method="none", scaling="none", output_structure="blocks", **kwargs)


def _blocks(out):
    return cast("dict[str, np.ndarray]", out)


@pytest.mark.parametrize("input_kind", ["pandas", "numpy", "polars"])
@pytest.mark.parametrize("typed", [False, True], ids=["mapping", "value"])
@pytest.mark.parametrize("reverse_settings", [False, True], ids=["forward", "reversed"])
@pytest.mark.parametrize("output_format", ["dense", "sparse"])
def test_mixed_structured_inputs_keep_feature_order(input_kind, typed, reverse_settings, output_format):
    from scipy import sparse

    frame = pd.DataFrame(
        {
            "feature_0": np.resize([3, 1, 2, 1], 80),
            "feature_1": np.arange(18, 98),
            "feature_2": np.resize([1, 0], 80),
            "feature_3": np.arange(80),
            "feature_4": np.resize([10, 20, 30, 10], 80),
        }
    )
    settings = {
        "feature_0": "one-hot",
        "feature_1": {"method": "rbf", "output_dim": 2, "params": {"gamma": 0.25}},
        "feature_2": "int",
        "feature_3": "rbf",
        "feature_4": {"method": "one-hot", "params": {"drop": "first", "sparse_output": False}},
    }
    parameters = {
        "numerical_method": "none",
        "output_dim": 3,
        "target_aware": False,
        "placement_strategy": "uniform",
        "scaling": "none",
        "cat_cutoff": 5,
        "random_state": 17,
    }
    reference = Preprocessor(feature_preprocessing=settings, **parameters).fit(frame)
    expected = reference.transform(frame, return_array=True)
    entries = list(settings.items())[::-1] if reverse_settings else list(settings.items())
    overrides = {
        feature: RepresentationConfig.from_dict(options) if typed and isinstance(options, dict) else options
        for feature, options in entries
    }
    if input_kind == "polars":
        polars = pytest.importorskip("polars")
        incoming = polars.DataFrame(frame.to_dict(orient="list"))
    elif input_kind == "numpy":
        incoming = frame.to_numpy()
    else:
        incoming = frame
    original = deepcopy(incoming)
    preprocessor = Preprocessor(feature_preprocessing=overrides, output_format=output_format, **parameters)
    transformed = preprocessor.fit_transform(incoming)
    assert not isinstance(transformed, dict)
    assert sparse.issparse(transformed) == (output_format == "sparse")
    actual = transformed.toarray() if sparse.issparse(transformed) else np.asarray(transformed)
    np.testing.assert_array_equal(actual, expected)
    assert preprocessor.numerical_features_ == ["feature_1", "feature_3"]
    assert preprocessor.categorical_features_ == ["feature_0", "feature_2", "feature_4"]
    dimensions = {"feature_1": 2, "feature_3": 3, "feature_0": 3, "feature_2": 1, "feature_4": 2}
    assert preprocessor.output_dims_ == dimensions
    assert list(preprocessor.output_dims_) == list(dimensions)
    assert preprocessor.total_output_dim_ == 11
    assert preprocessor.get_feature_info(verbose=False) == reference.get_feature_info(verbose=False)
    assert preprocessor.get_feature_lineage() == reference.get_feature_lineage()
    np.testing.assert_array_equal(preprocessor.get_feature_names_out(), reference.get_feature_names_out())
    blocks = preprocessor.transform(incoming, return_array=False)
    assert isinstance(blocks, dict)
    assert list(blocks) == ["num_feature_1", "num_feature_3", "cat_feature_0", "cat_feature_2", "cat_feature_4"]
    assert [np.shape(block)[1] for block in blocks.values()] == list(dimensions.values())
    stacked = np.hstack([block.toarray() if sparse.issparse(block) else np.asarray(block) for block in blocks.values()])
    np.testing.assert_array_equal(stacked, expected)
    if isinstance(incoming, np.ndarray):
        with pytest.raises(PretabDataError, match="X has 4 features, but Preprocessor is expecting 5"):
            preprocessor.transform(incoming[:, :-1])
        np.testing.assert_array_equal(incoming, original)
    else:
        if isinstance(incoming, pd.DataFrame):
            reordered = incoming.iloc[:, ::-1]
            assert isinstance(original, pd.DataFrame)
            pd.testing.assert_frame_equal(incoming, original)
        else:
            reordered = incoming.select(incoming.columns[::-1])
            assert incoming.equals(original)
        result = preprocessor.transform(reordered, return_array=True)
        assert not isinstance(result, dict)
        np.testing.assert_array_equal(result.toarray() if sparse.issparse(result) else np.asarray(result), expected)


@pytest.mark.parametrize("method", ["tensorspline", "tprs"])
@pytest.mark.parametrize("labels", ["string", "integer"])
@pytest.mark.parametrize("missing_indices", [(0,), (1,), (0, 1)])
@pytest.mark.parametrize("input_kind", ["pandas", "dict"])
def test_missing_group_sources_name_fitted_group_and_original_labels(
    int_labelled, method, labels, missing_indices, input_kind
):
    frame = int_labelled if labels == "integer" else int_labelled.set_axis(["north", "east"], axis=1)
    sources = list(frame.columns[::-1])
    representation = (
        {"method": method, "output_dim": 3, "degree": 2}
        if method == "tensorspline"
        else {"method": method, "n_components": 3, "landmark_strategy": "subsample", "random_state": 0}
    )
    preprocessor = Preprocessor(
        numerical_method="none",
        target_aware=False,
        placement_strategy="uniform",
        feature_groups={"location": {"columns": sources, "representation": representation}},
    ).fit(frame)
    preprocessor.set_params(feature_groups=None)
    missing = tuple(sources[index] for index in missing_indices)
    incoming = frame.drop(columns=list(missing))
    original = incoming.copy(deep=True)
    values = incoming.to_dict(orient="list") if input_kind == "dict" else incoming
    with pytest.raises(PretabDataError) as failure:
        preprocessor.transform(values)
    assert "group 'group_location'" in str(failure.value)
    assert f"missing sources {missing!r}" in str(failure.value)
    pd.testing.assert_frame_equal(incoming, original)


def _grouped_input_processor(method, columns, **kwargs):
    representation = (
        {"method": method, "output_dim": 3, "degree": 2}
        if method == "tensorspline"
        else {"method": method, "n_components": 3, "landmark_strategy": "subsample", "random_state": 0}
    )
    return Preprocessor(
        numerical_method="none",
        target_aware=False,
        placement_strategy="uniform",
        missing_policy="separate_state",
        feature_groups={"location": {"columns": columns, "representation": representation}},
        **kwargs,
    )


@pytest.mark.parametrize("method", ["tensorspline", "tprs"])
@pytest.mark.parametrize("input_kind", ["pandas", "numpy", "polars"])
@pytest.mark.parametrize("output_format", ["dense", "sparse", "auto"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_grouped_inputs_preserve_order_missing_state_and_values(method, input_kind, output_format, dtype):
    from scipy import sparse

    frame = pd.DataFrame(
        np.random.default_rng(42).normal(size=(40, 3)), columns=pd.Index(["feature_0", "feature_1", "feature_2"])
    )
    frame.iloc[7, 0] = np.nan
    sources = ["feature_1", "feature_0"]
    expected_preprocessor = _grouped_input_processor(method, sources, dtype=dtype).fit(frame)
    expected = expected_preprocessor.transform(frame)
    if input_kind == "polars":
        polars = pytest.importorskip("polars")
        incoming = polars.DataFrame(frame.to_dict(orient="list")).fill_nan(None)
    else:
        incoming = frame.to_numpy() if input_kind == "numpy" else frame
    original = deepcopy(incoming)
    preprocessor = _grouped_input_processor(method, sources, output_format=output_format, dtype=dtype)
    transformed = preprocessor.fit_transform(incoming)
    assert not isinstance(transformed, dict)
    assert sparse.issparse(transformed) == (preprocessor.output_format_ == "sparse")
    assert transformed.dtype == dtype
    values = transformed.toarray() if sparse.issparse(transformed) else np.asarray(transformed)
    np.testing.assert_array_equal(values, expected)
    np.testing.assert_array_equal(preprocessor.get_feature_names_out(), expected_preprocessor.get_feature_names_out())
    assert preprocessor.get_feature_info(verbose=False) == expected_preprocessor.get_feature_info(verbose=False)
    assert preprocessor.get_feature_lineage() == expected_preprocessor.get_feature_lineage()
    assert list(preprocessor.output_dims_) == ["feature_2", "group_location"]
    fingerprint = preprocessor.fingerprint_
    blocks = preprocessor.transform(incoming, return_array=False)
    assert isinstance(blocks, dict)
    assert list(blocks) == ["num_feature_2", "group_location"]
    assert all(sparse.issparse(block) == (preprocessor.output_format_ == "sparse") for block in blocks.values())
    stacked = np.hstack([block.toarray() if sparse.issparse(block) else np.asarray(block) for block in blocks.values()])
    np.testing.assert_array_equal(stacked, expected)
    np.testing.assert_array_equal(values[:, -2:], frame[sources].isna().astype(dtype))
    if input_kind == "numpy":
        assert isinstance(incoming, np.ndarray)
        for wrong in (incoming[:, :-1], np.column_stack((incoming, np.ones(len(incoming))))):
            with pytest.raises(PretabDataError, match=r"X has [24] features, but Preprocessor is expecting 3"):
                preprocessor.transform(wrong)
        np.testing.assert_array_equal(incoming, original)
    else:
        assert not isinstance(incoming, np.ndarray)
        reordered = (
            incoming.iloc[:, ::-1] if isinstance(incoming, pd.DataFrame) else incoming.select(incoming.columns[::-1])
        )
        result = preprocessor.transform(reordered)
        assert not isinstance(result, dict)
        np.testing.assert_array_equal(result.toarray() if sparse.issparse(result) else np.asarray(result), expected)
        if isinstance(incoming, pd.DataFrame):
            assert isinstance(original, pd.DataFrame)
            pd.testing.assert_frame_equal(incoming, original)
        else:
            assert incoming.equals(original)
    assert preprocessor.fingerprint_ == fingerprint


@pytest.mark.parametrize("method", ["tensorspline", "tprs"])
@pytest.mark.parametrize("input_kind", ["pandas", "dict", "numpy", "list"])
def test_grouped_integer_labels_keep_named_and_positional_routes(int_labelled, method, input_kind):
    preprocessor = _grouped_input_processor(method, [0, 1]).fit(int_labelled)
    expected = preprocessor.transform(int_labelled)
    reordered = int_labelled.iloc[:, ::-1]
    incoming = {
        "pandas": reordered,
        "dict": reordered.to_dict(orient="list"),
        "numpy": int_labelled.to_numpy(),
        "list": int_labelled.to_numpy().tolist(),
    }[input_kind]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        actual = preprocessor.transform(incoming)
    assert not caught
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("method", ["tensorspline", "tprs"])
def test_array_fitted_groups_accept_differently_named_frames_positionally(method):
    frame = pd.DataFrame(np.random.default_rng(42).normal(size=(40, 3)), columns=pd.Index(["north", "east", "spare"]))
    preprocessor = _grouped_input_processor(method, ["feature_1", "feature_0"]).fit(frame.to_numpy())
    expected = preprocessor.transform(frame.to_numpy())
    with pytest.warns(UserWarning, match="was fitted without feature names"):
        actual = preprocessor.transform(frame)
    np.testing.assert_array_equal(actual, expected)
    with pytest.raises(PretabDataError, match="X has 2 features, but Preprocessor is expecting 3"):
        preprocessor.transform(frame.iloc[:, :-1])


@pytest.mark.parametrize("method", ["tensorspline", "tprs"])
@pytest.mark.parametrize("input_kind", ["numpy", "list"])
def test_named_fitted_groups_accept_positional_inputs_with_existing_warning(method, input_kind):
    frame = pd.DataFrame(np.random.default_rng(42).normal(size=(40, 3)), columns=pd.Index(["north", "east", "spare"]))
    preprocessor = _grouped_input_processor(method, ["east", "north"]).fit(frame)
    expected = preprocessor.transform(frame)
    incoming = frame.to_numpy() if input_kind == "numpy" else frame.to_numpy().tolist()
    with pytest.warns(UserWarning, match="does not have valid feature names") as caught:
        actual = preprocessor.transform(incoming)
    assert len(caught) == 1
    np.testing.assert_array_equal(actual, expected)
    wrong = frame.iloc[:, :-1].to_numpy()
    with pytest.raises(PretabDataError, match="X has 2 features, but Preprocessor is expecting 3"):
        preprocessor.transform(wrong if input_kind == "numpy" else wrong.tolist())


@pytest.fixture(params=["string", "integer"])
def input_route_frame(request):
    frame = pd.DataFrame(
        {1: [True, False, True, False, True, True], 0: [10.0, 20, 30, 40, 50, 60]},
        index=pd.Index([8, 3, 8, 2, 7, 5]),
    )
    if request.param == "string":
        frame.columns = ["flag", "value"]
    return frame


@pytest.fixture
def input_route_spies(monkeypatch):
    def install(preprocessor):
        align = Mock(wraps=preprocessor._align_input)
        adapt = Mock(wraps=preprocessor._column_transformer_input)
        route = Mock()
        route.attach_mock(align, "align")
        route.attach_mock(adapt, "adapt")
        monkeypatch.setattr(preprocessor, "_align_input", align)
        monkeypatch.setattr(preprocessor, "_column_transformer_input", adapt)
        return route, align, adapt

    return install


@pytest.mark.parametrize("operation", ["fit", "fit_transform"])
def test_fitting_uses_shared_input_adaptation(input_route_spies, input_route_frame, operation):
    frame = input_route_frame
    original = frame.copy(deep=True)
    preprocessor = _passthrough(categorical_method="int", target_aware=False, placement_strategy="uniform")
    route, align, adapt = input_route_spies(preprocessor)

    result = getattr(preprocessor, operation)(frame)

    expected_route = ["adapt"] if operation == "fit" else ["adapt", "align", "adapt"]
    assert [call[0] for call in route.mock_calls] == expected_route
    assert align.call_count == int(operation == "fit_transform")
    assert adapt.call_count == (1 if operation == "fit" else 2)
    for call in adapt.call_args_list:
        pd.testing.assert_frame_equal(call.args[0], original)
    assert vars(preprocessor.column_transformer_)["feature_names_in_"].tolist() == [
        str(label) for label in frame.columns
    ]
    if operation == "fit":
        assert result is preprocessor
    else:
        blocks = _blocks(result)
        np.testing.assert_array_equal(blocks[f"num_{frame.columns[1]}"].ravel(), frame.iloc[:, 1])
        np.testing.assert_array_equal(blocks[f"cat_{frame.columns[0]}"].ravel(), [2.0, 1.0, 2.0, 1.0, 2.0, 2.0])
    pd.testing.assert_frame_equal(frame, original)


@pytest.mark.parametrize("input_kind", ["frame", "reordered", "array", "list"])
def test_transform_aligns_before_shared_input_adaptation(input_route_spies, input_route_frame, input_kind):
    frame = input_route_frame.astype(float) if input_kind == "list" else input_route_frame
    original = frame.copy(deep=True)
    preprocessor = _passthrough(categorical_method="int", target_aware=False, placement_strategy="uniform").fit(frame)
    expected = _blocks(preprocessor.transform(frame))
    incoming = {
        "frame": frame,
        "reordered": frame.iloc[:, ::-1],
        "array": frame.to_numpy(),
        "list": frame.to_numpy().tolist(),
    }[input_kind]
    original_incoming = deepcopy(incoming)
    route, align, adapt = input_route_spies(preprocessor)

    if input_kind in ("array", "list") and hasattr(preprocessor, "feature_names_in_"):
        with pytest.warns(UserWarning, match="does not have valid feature names"):
            actual = _blocks(preprocessor.transform(incoming))
    else:
        actual = _blocks(preprocessor.transform(incoming))

    assert [call[0] for call in route.mock_calls] == ["align", "adapt"]
    align.assert_called_once()
    adapt.assert_called_once()
    assert align.call_args.args[0] is incoming
    expected_frame = frame.iloc[:, ::-1] if input_kind == "reordered" else frame
    if input_kind in ("array", "list"):
        expected_frame = frame.set_axis([str(label) for label in frame.columns], axis=1).reset_index(drop=True)
    pd.testing.assert_frame_equal(adapt.call_args.args[0], expected_frame)
    assert list(actual) == list(expected)
    for name in expected:
        np.testing.assert_array_equal(actual[name], expected[name])
    if isinstance(incoming, pd.DataFrame):
        pd.testing.assert_frame_equal(incoming, original_incoming)
    else:
        np.testing.assert_array_equal(incoming, original_incoming)
    pd.testing.assert_frame_equal(frame, original)


@pytest.mark.parametrize("input_kind", ["reordered", "array"])
def test_fold_refit_aligns_and_adapts_before_routing_to_representations(
    input_route_spies, input_route_frame, monkeypatch, input_kind
):
    frame = pd.concat([input_route_frame] * 10, ignore_index=True)
    original = frame.copy(deep=True)
    target = frame.iloc[:, 1].to_numpy() + np.random.default_rng(0).normal(size=len(frame))
    preprocessor = Preprocessor(
        numerical_method="ple",
        categorical_method="int",
        output_dim=4,
        adaptive=False,
        target_aware=True,
        placement_strategy="cart",
        scaling="none",
        random_state=0,
    ).fit(frame, target)
    original_output = preprocessor.transform(frame)
    train = frame.iloc[12:]
    train_target = target[12:]
    incoming = train.iloc[:, ::-1] if input_kind == "reordered" else train.to_numpy()
    route, align, adapt = input_route_spies(preprocessor)
    refit = Mock(wraps=refit_block_representation)
    monkeypatch.setattr("pretab.preprocessor.refit_block_representation", refit)

    if input_kind == "array" and hasattr(preprocessor, "feature_names_in_"):
        with pytest.warns(UserWarning, match="does not have valid feature names"):
            fold = preprocessor._cross_fit_fold(incoming, train_target)
    else:
        fold = preprocessor._cross_fit_fold(incoming, train_target)

    assert [call[0] for call in route.mock_calls] == ["align", "adapt"]
    align.assert_called_once()
    adapt.assert_called_once()
    assert align.call_args.args[0] is incoming
    refit.assert_called_once()
    numerical_name = f"num_{frame.columns[1]}"
    categorical_name = f"cat_{frame.columns[0]}"
    expected_frame = train.iloc[:, [1]].set_axis([str(frame.columns[1])], axis=1)
    if input_kind == "array":
        expected_frame = expected_frame.reset_index(drop=True)
    assert refit.call_args.args[0] is preprocessor.column_transformer_.named_transformers_[numerical_name]
    pd.testing.assert_frame_equal(refit.call_args.args[1], expected_frame)
    assert refit.call_args.args[2] is train_target
    assert fold.column_transformer_ is not preprocessor.column_transformer_
    assert fold.column_transformer_.named_transformers_[numerical_name] is not refit.call_args.args[0]
    assert (
        fold.column_transformer_.named_transformers_[categorical_name]
        is preprocessor.column_transformer_.named_transformers_[categorical_name]
    )
    np.testing.assert_array_equal(preprocessor.transform(frame), original_output)
    pd.testing.assert_frame_equal(frame, original)


def test_feature_info_uses_fitted_metadata_without_input_routing_or_transform(
    input_route_spies, input_route_frame, monkeypatch
):
    frame = input_route_frame
    preprocessor = _passthrough(categorical_method="int", target_aware=False, placement_strategy="uniform").fit(frame)
    expected = preprocessor.get_feature_info(verbose=False)
    route, align, adapt = input_route_spies(preprocessor)
    reject_transform = Mock(side_effect=AssertionError("Feature metadata must not transform synthetic input"))
    monkeypatch.setattr(preprocessor.column_transformer_, "transform", reject_transform)

    actual = preprocessor.get_feature_info(verbose=False)

    assert actual == expected
    assert list(actual[0]) == [frame.columns[1]]
    assert list(actual[1]) == [frame.columns[0]]
    assert actual[2] == {}
    assert route.mock_calls == []
    align.assert_not_called()
    adapt.assert_not_called()
    reject_transform.assert_not_called()


@pytest.mark.parametrize("label", ["_score", "income__log", "__index_level_0__", "trailing__"])
def test_numerical_labels_with_underscores_fit(label):
    values = np.random.default_rng(0).normal(size=50)
    frame = pd.DataFrame({label: values})
    pre = Preprocessor(numerical_method="minmax").fit(frame)
    assert pre.get_feature_names_out().tolist() == [f"num_{label}"]
    blocks = _blocks(pre.transform(frame, return_array=False))
    assert list(blocks) == [f"num_{label}"]
    np.testing.assert_allclose(blocks[f"num_{label}"].ravel(), (values - values.min()) / np.ptp(values))
    assert pre.output_dims_ == {label: 1}


def test_categorical_and_expanded_labels_with_underscores_fit():
    rng = np.random.default_rng(0)
    frame = pd.DataFrame({"_city": rng.choice(["a", "b"], 50), "x__y": rng.normal(size=50)})
    pre = Preprocessor(categorical_method="one-hot", output_dim=3).fit(frame, rng.normal(size=50))
    names = pre.get_feature_names_out().tolist()
    assert names == ["num_x__y_ple0", "num_x__y_ple1", "num_x__y_ple2", "cat__city_a", "cat__city_b"]
    assert [record.output_feature for record in pre.get_feature_lineage()] == names
    assert list(_blocks(pre.transform(frame, return_array=False))) == ["num_x__y", "cat__city"]
    assert pre.output_dims_ == {"x__y": 3, "_city": 2}


def test_positional_step_names_do_not_leak_into_names_or_block_keys():
    rng = np.random.default_rng(0)
    frame = pd.DataFrame({"_city": rng.choice(["a", "b"], 50), "x": rng.normal(size=50)})
    pre = Preprocessor(numerical_method="minmax", categorical_method="one-hot", missing_policy="separate_state")
    pre.fit(frame)
    # "_city" runs under an internal positional step name; every public name uses the label.
    assert [name for name, _, _ in pre.column_transformer_.transformers_] == ["num_x", "cat_col1"]
    names = [
        "num_x__representation__x",
        "num_x__missing__x__missing",
        "cat__city__representation___city_a",
        "cat__city__representation___city_b",
        "cat__city__missing___city__missing",
    ]
    assert pre.get_feature_names_out().tolist() == names
    assert [record.output_feature for record in pre.get_feature_lineage()] == names
    assert list(_blocks(pre.transform(frame, return_array=False))) == ["num_x", "cat__city"]


def test_underscore_labels_do_not_collide_with_other_steps():
    rng = np.random.default_rng(0)
    # "_col0" would map to the fallback name of the first step without collision handling.
    frame = pd.DataFrame({"_a": rng.normal(size=30), "col0": rng.normal(size=30)})
    pre = Preprocessor(numerical_method="minmax").fit(frame)
    assert pre.get_feature_names_out().tolist() == ["num__a", "num_col0"]


def test_preprocessor_chains_after_a_pandas_column_transformer():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"age": rng.normal(40, 10, 50), "income": rng.normal(50, 10, 50)})
    upstream = ColumnTransformer([("imp", SimpleImputer(), ["age", "income"])]).set_output(transform="pandas")
    pipe = make_pipeline(upstream, Preprocessor(numerical_method="minmax")).fit(X, rng.normal(size=50))
    assert cast(Preprocessor, pipe[-1]).get_feature_names_out().tolist() == ["num_imp__age", "num_imp__income"]
    assert np.asarray(pipe.transform(X)).shape == (50, 2)


@pytest.mark.parametrize("method", ["ple", "rbf", "bspline"])
@pytest.mark.parametrize("numerical_imputation", [None, "median"])
def test_named_representation_paths_align_columns_without_feature_name_warnings(method, numerical_imputation):
    rng = np.random.default_rng(0)
    X = pd.DataFrame(
        {
            "age": rng.normal(40, 10, 120),
            "income": rng.normal(50, 10, 120),
            "city": rng.choice(["a", "b", "c"], 120),
        }
    )
    y = X["age"].to_numpy() + rng.normal(size=len(X))
    if numerical_imputation is not None:
        X.loc[::7, "age"] = np.nan
    reordered = X[["city", "income", "age"]]
    pre = Preprocessor(
        numerical_method=method,
        categorical_method="one-hot",
        output_dim=5,
        scaling="none",
        numerical_imputation=numerical_imputation,
        add_missing_indicator=True,
        random_state=0,
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        pre.fit(X, y)
        expected = np.asarray(pre.transform(X, return_array=True))
        np.testing.assert_allclose(np.asarray(pre.transform(reordered, return_array=True)), expected)
        numerical, categorical, _ = pre.get_feature_info(verbose=False)
        dimensions = [info["dimension"] for info in [*numerical.values(), *categorical.values()]]
        assert sum(dimensions) == expected.shape[1]
        assert [record.output_feature for record in pre.get_feature_lineage()] == list(pre.get_feature_names_out())
        restored = Preprocessor.from_spec(pre.to_spec())
        np.testing.assert_allclose(np.asarray(restored.transform(reordered, return_array=True)), expected)
        cross_fitted = CrossFittedTransformer(pre, n_folds=3, random_state=0)
        assert cross_fitted.fit_transform(X, y).shape == expected.shape
        assert cross_fitted.get_representation_spec().input_features == tuple(X.columns)
        np.testing.assert_allclose(cross_fitted.transform(reordered), expected)


def test_integer_labels_route_each_column_to_its_own_block(int_labelled):
    out = _blocks(_passthrough().fit_transform(int_labelled))
    np.testing.assert_array_equal(out["num_1"].ravel(), int_labelled[1].to_numpy())
    np.testing.assert_array_equal(out["num_0"].ravel(), int_labelled[0].to_numpy())
    # The ColumnTransformer works on a relabelled copy; the caller's frame keeps its labels.
    assert list(int_labelled.columns) == [1, 0]


def test_feature_preprocessing_with_integer_keys_targets_the_labelled_column(int_labelled):
    pre = Preprocessor(feature_preprocessing={1: "minmax", 0: "none"}, scaling="none", output_structure="blocks")
    out = _blocks(pre.fit_transform(int_labelled))
    np.testing.assert_allclose(out["num_1"].ravel(), np.linspace(0.0, 1.0, 6))
    np.testing.assert_array_equal(out["num_0"].ravel(), int_labelled[0].to_numpy())


def test_non_contiguous_integer_labels_fit_and_transform():
    frame = pd.DataFrame(np.random.default_rng(0).normal(size=(20, 3))).drop(columns=[0])
    pre = Preprocessor(numerical_method="minmax").fit(frame)
    assert pre.get_feature_names_out().tolist() == ["num_1", "num_2"]
    out = np.asarray(pre.transform(frame))
    assert out.shape == (20, 2)
    np.testing.assert_allclose(out[:, 0], (frame[1] - frame[1].min()) / np.ptp(frame[1]))


def test_integer_labels_of_different_column_types_reach_their_own_pipeline():
    # Routed by position, the string column landed in the numerical pipeline and fit
    # failed with "Cannot use median strategy with non-numeric data".
    frame = pd.DataFrame({1: list("abcabc"), 0: [1.0, 2, 3, 4, 5, 6]})
    pre = Preprocessor(numerical_method="minmax", scaling="none", categorical_method="int").fit(frame)
    assert pre.get_feature_names_out().tolist() == ["num_0", "cat_1"]
    out = np.asarray(pre.transform(frame), dtype=float)
    np.testing.assert_allclose(out[:, 0], np.linspace(0.0, 1.0, 6))
    np.testing.assert_array_equal(out[:, 1], [1.0, 2.0, 3.0, 1.0, 2.0, 3.0])
    default = Preprocessor().fit(frame, np.arange(6.0))
    assert (default.numerical_features_, default.categorical_features_) == ([0], [1])
    np.testing.assert_array_equal(np.asarray(default.transform(frame))[:, -1], [1.0, 2.0, 3.0, 1.0, 2.0, 3.0])


@pytest.mark.parametrize(
    ("dtype", "missing_policy", "expected_codes"),
    [
        ("bool", "impute", [2.0, 1.0, 2.0, 1.0, 2.0, 2.0]),
        ("boolean", "impute", [2.0, 1.0, 2.0, 1.0, 2.0, 2.0]),
        ("boolean", "propagate", [2.0, 1.0, 0.0, 1.0, 2.0, 2.0]),
    ],
)
def test_boolean_columns_with_integer_labels_keep_routing_and_encoding(dtype, missing_policy, expected_codes):
    frame = pd.DataFrame({1: pd.array([True, False, True, False, True, True], dtype=dtype), 0: [1.0, 2, 3, 4, 5, 6]})
    if dtype == "boolean":
        frame.loc[2, 1] = pd.NA
    original = frame.copy(deep=True)
    pre = _passthrough(categorical_method="int", missing_policy=missing_policy).fit(frame)
    assert pre.numerical_features_ == [0]
    assert pre.categorical_features_ == [1]
    assert pre.output_dims_ == {0: 1, 1: 1}
    for data in (frame, frame[[0, 1]], frame.to_numpy(na_value=np.nan)):
        out = _blocks(pre.transform(data))
        np.testing.assert_array_equal(out["num_0"].ravel(), frame[0].to_numpy())
        np.testing.assert_array_equal(out["cat_1"].ravel(), expected_codes)
    pd.testing.assert_frame_equal(frame, original)


def test_integer_labels_are_matched_by_label_at_transform(int_labelled):
    pre = _passthrough(output_format="dense").fit(int_labelled)
    reordered = int_labelled[[0, 1]]
    np.testing.assert_array_equal(
        _blocks(pre.transform(reordered))["num_1"], _blocks(pre.transform(int_labelled))["num_1"]
    )


@pytest.mark.filterwarnings("error:.*feature names.*:UserWarning")
def test_array_input_after_an_integer_labelled_fit_is_matched_by_position(int_labelled):
    pre = _passthrough().fit(int_labelled)
    out = _blocks(pre.transform(int_labelled.to_numpy()))
    np.testing.assert_array_equal(out["num_1"].ravel(), int_labelled[1].to_numpy())
    np.testing.assert_array_equal(out["num_0"].ravel(), int_labelled[0].to_numpy())


def test_integer_label_metadata_uses_the_input_labels(int_labelled):
    pre = Preprocessor(numerical_method="minmax").fit(int_labelled)
    assert pre.get_feature_names_out().tolist() == ["num_1", "num_0"]
    assert pre.output_dims_ == {1: 1, 0: 1}
    numerical, _, _ = pre.get_feature_info(verbose=False)
    assert list(numerical) == [1, 0]
    lineage = [(record.output_feature, record.source_features) for record in pre.get_feature_lineage()]
    assert lineage == [("num_1", ("1",)), ("num_0", ("0",))]


def test_labels_colliding_as_strings_are_rejected():
    frame = pd.DataFrame({1: [1.0, 2.0, 3.0], "1": [4.0, 5.0, 6.0]})
    with pytest.raises(PretabDataError, match="unique when converted to strings"):
        Preprocessor(numerical_method="minmax").fit(frame)


def test_get_feature_names_out_accepts_the_integer_labels_seen_at_fit():
    """The ColumnTransformer is fitted on string labels, so ``input_features`` given as
    the original integer labels must still be accepted (it already was before)."""
    X = pd.DataFrame(np.random.default_rng(0).normal(size=(40, 2)))
    pre = Preprocessor(numerical_method="minmax").fit(X)
    np.testing.assert_array_equal(pre.get_feature_names_out([0, 1]), pre.get_feature_names_out())


@pytest.mark.parametrize("missing_policy", ["impute", "separate_state"])
def test_non_string_label_fit_renames_fallback_steps_without_mutating_the_fit(missing_policy):
    frame = pd.DataFrame(np.random.default_rng(0).normal(size=(30, 3)), columns=pd.Index(["_score", 1, "col0"]))
    pre = Preprocessor(numerical_method="minmax", missing_policy=missing_policy).fit(frame)
    assert not hasattr(pre, "feature_names_in_")
    assert pre.column_transformer_.transformers_[0][0] == "num_col0_1"
    original_names = pre.get_feature_names_out()
    original_output = pre.transform(frame)
    np.testing.assert_array_equal(pre.get_feature_names_out(frame.columns), original_names)
    input_features = ["renamed__score", "value", "_col0"]
    expected = (
        Preprocessor(numerical_method="minmax", missing_policy=missing_policy)
        .fit(frame.set_axis(input_features, axis=1))
        .get_feature_names_out()
    )
    np.testing.assert_array_equal(pre.get_feature_names_out(input_features), expected)
    np.testing.assert_array_equal(pre.get_feature_names_out(), original_names)
    np.testing.assert_array_equal(pre.transform(frame), original_output)


def test_underscore_and_integer_labels_preserve_routing_and_public_metadata():
    frame = pd.DataFrame(
        {
            "_score": [10.0, 20, 30, 40, 50, 60],
            1: [1.0, 2, 3, 4, 5, 6],
            "col0": [6.0, 5, 4, 3, 2, 1],
            0: pd.array([True, False, None, False, True, True], dtype="boolean"),
        }
    )
    original = frame.copy(deep=True)
    pre = _passthrough(categorical_method="int").fit(frame)
    labels = ["_score", 1, "col0", 0]
    names = ["num__score", "num_1", "num_col0", "cat_0"]
    assert pre.column_transformer_.transformers_[0][0] == "num_col0_1"
    assert pre.get_feature_names_out().tolist() == names
    assert pre.output_dims_ == dict.fromkeys(labels, 1)
    numerical, categorical, _ = pre.get_feature_info(verbose=False)
    assert list(numerical) == labels[:-1]
    assert list(categorical) == [0]
    assert [(record.output_feature, record.source_features) for record in pre.get_feature_lineage()] == [
        (name, (str(label),)) for name, label in zip(names, labels, strict=True)
    ]
    for data in (frame, frame[[0, "col0", 1, "_score"]], frame.to_numpy(na_value=np.nan)):
        out = _blocks(pre.transform(data))
        assert list(out) == names
        for label in labels[:-1]:
            np.testing.assert_array_equal(out[f"num_{label}"].ravel(), frame[label].to_numpy())
        np.testing.assert_array_equal(out["cat_0"].ravel(), [2.0, 1.0, 2.0, 1.0, 2.0, 2.0])
    pd.testing.assert_frame_equal(frame, original)


def _mixed_label_frame():
    rng = np.random.default_rng(0)
    named = pd.DataFrame({"age": rng.uniform(20, 70, 60)})
    return pd.concat([named, pd.DataFrame(rng.normal(size=(60, 2)))], axis=1), rng.normal(size=60)


@pytest.mark.parametrize(
    "options",
    [
        {"feature_preprocessing": {"agee": "rbf"}},
        {"feature_preprocessing": {"agee": "rbf", 5: "rbf"}},
        {"feature_groups": [{"name": "pair", "columns": ["age", 3], "representation": "tensorspline"}]},
    ],
    ids=["override", "two-overrides", "group-source"],
)
def test_unknown_column_with_mixed_labels_raises_invalid_param_error(options):
    """With mixed int/str labels, sorting the valid labels for the message raised a
    TypeError instead of the actionable InvalidParamError."""
    from pretab.exceptions import InvalidParamError

    X, y = _mixed_label_frame()
    assert list(X.columns) == ["age", 0, 1]
    with pytest.raises(InvalidParamError, match=r"Valid values: \[0, 1, 'age'\]"):
        Preprocessor(**options).fit(X, y)
