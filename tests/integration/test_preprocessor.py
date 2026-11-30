import importlib.util

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.utils.validation import check_is_fitted

from pretab import RepresentationConfig
from pretab.core.parameters import UNSET
from pretab.exceptions import IncompatibleParamsError, InvalidParamError, PretabDataError
from pretab.expansion.functional.rbf import RBFExpansionTransformer
from pretab.preprocessor import Preprocessor  # Adjust the import as needed


@pytest.fixture
def sample_data():
    df = pd.DataFrame(
        {
            "num1": np.linspace(0, 1, 100),
            "num2": np.random.randn(100),
            "cat1": np.random.choice(["A", "B", "C"], size=100),
            "cat2": np.random.randint(0, 5, size=100),
        }
    )
    y = df["num1"] * 2 + df["num2"] + np.random.randn(100) * 0.1
    return df, y


def test_fit_transform_returns_array_by_default(sample_data):
    X, y = sample_data
    pre = Preprocessor()
    out = pre.fit_transform(X, y)
    assert isinstance(out, np.ndarray)
    assert out.shape[0] == len(X)
    assert out.ndim == 2


def test_fit_transform_returns_dict_with_blocks_structure(sample_data):
    X, y = sample_data
    pre = Preprocessor(output_structure="blocks")
    out = pre.fit_transform(X, y)
    assert isinstance(out, dict)
    assert all(isinstance(k, str) for k in out)
    assert all(isinstance(v, np.ndarray) for v in out.values())
    assert sum(v.shape[0] for v in out.values()) == 4 * len(X)


def test_transform_array_output(sample_data):
    X, y = sample_data
    pre = Preprocessor()
    pre.fit(X, y)
    out = pre.transform(X, return_array=True)
    assert isinstance(out, np.ndarray)
    assert out.shape[0] == len(X)
    assert out.ndim == 2


def test_transform_raises_before_fit(sample_data):
    X, _ = sample_data
    pre = Preprocessor()
    with pytest.raises(NotFittedError):
        _ = pre.transform(X)


def test_embedding_integration(sample_data):
    X, y = sample_data
    embed = np.random.rand(len(X), 10)
    pre = Preprocessor(output_structure="blocks")
    out = pre.fit_transform(X, y, embeddings=embed)
    assert "embedding_1" in out
    assert out["embedding_1"].shape == (len(X), 10)


def test_multiple_embeddings(sample_data):
    X, y = sample_data
    embeds = [np.random.rand(len(X), 3), np.random.rand(len(X), 7)]
    pre = Preprocessor(output_structure="blocks")
    out = pre.fit_transform(X, y, embeddings=embeds)
    assert "embedding_1" in out and "embedding_2" in out
    assert out["embedding_1"].shape[1] == 3
    assert out["embedding_2"].shape[1] == 7


def test_fit_rejects_embeddings_with_mismatched_row_count(sample_data):
    """Regression guard: a row-count mismatch must raise at fit, not later at transform."""
    X, y = sample_data
    embeddings = np.random.rand(len(X) // 2, 4)

    with pytest.raises(PretabDataError, match="row"):
        Preprocessor().fit(X, y, embeddings=embeddings)


def test_fit_rejects_1d_embeddings(sample_data):
    """Regression guard: 1D embeddings must raise PretabDataError, not a bare IndexError."""
    X, y = sample_data
    embeddings = np.ones(len(X))

    with pytest.raises(PretabDataError, match="2D"):
        Preprocessor().fit(X, y, embeddings=embeddings)


def test_fit_rejects_one_mismatched_array_in_a_list(sample_data):
    """Regression guard: each array in a list of embeddings is checked against len(X)."""
    X, y = sample_data
    embeddings = [np.random.rand(len(X), 3), np.random.rand(len(X) - 1, 7)]

    with pytest.raises(PretabDataError, match="row"):
        Preprocessor().fit(X, y, embeddings=embeddings)


def test_embeddings_are_required_after_embedding_aware_fit(sample_data):
    X, y = sample_data
    embeddings = np.random.rand(len(X), 4)
    pre = Preprocessor().fit(X, y, embeddings=embeddings)

    with pytest.raises(PretabDataError, match="required during transform"):
        pre.transform(X)


def test_embeddings_are_rejected_with_array_output(sample_data):
    X, y = sample_data
    embeddings = np.random.rand(len(X), 4)
    pre = Preprocessor().fit(X, y, embeddings=embeddings)

    with pytest.raises(IncompatibleParamsError, match="only with dictionary output"):
        pre.transform(X, embeddings=embeddings, return_array=True)


def test_embeddings_are_rejected_with_dataframe_output(sample_data):
    X, y = sample_data
    embeddings = np.random.rand(len(X), 4)
    pre = Preprocessor().fit(X, y, embeddings=embeddings).set_output(transform="pandas")

    with pytest.raises(IncompatibleParamsError, match="only with dictionary output"):
        pre.transform(X, embeddings=embeddings)


def test_feature_info_returns_three_dicts(sample_data):
    X, y = sample_data
    pre = Preprocessor()
    pre.fit(X, y)
    info = pre.get_feature_info(verbose=False)
    assert isinstance(info, tuple)
    assert len(info) == 3
    assert all(isinstance(d, dict) for d in info)


def test_dict_output_shapes_add_up(sample_data):
    X, y = sample_data
    pre = Preprocessor(output_structure="blocks")
    out = pre.fit_transform(X, y)
    assert isinstance(out, dict)
    shapes = [v.shape for v in out.values()]
    assert all(s[0] == len(X) for s in shapes)


def test_dict_keys_reflect_column_names(sample_data):
    X, y = sample_data
    pre = Preprocessor(output_structure="blocks")
    out = pre.fit_transform(X, y)
    assert isinstance(out, dict)
    expected_prefixes = ["num_", "cat_"]
    for k in out:
        if "embedding" not in k:
            assert any(k.startswith(p) for p in expected_prefixes)


# --- sklearn estimator-contract compliance (Phase 11) ---

EXPECTED_PARAMS = {
    "numerical_method",
    "categorical_method",
    "feature_preprocessing",
    "output_dim",
    "adaptive",
    "min_output_dim",
    "max_output_dim",
    "task",
    "target_aware",
    "placement_strategy",
    "degree",
    "scaling",
    "cat_cutoff",
    "treat_all_integers_as_numerical",
    "random_state",
    "numerical_imputation",
    "categorical_imputation",
    "add_missing_indicator",
    "missing_policy",
    "policy",
    "max_output_features",
    "max_features_per_input",
    "max_dense_memory",
    "overflow_policy",
    "output_structure",
    "output_format",
    "dtype",
    "verbose",
    "preset",
    "feature_groups",
    "task_validation",
}


def test_get_params_is_complete():
    assert set(Preprocessor().get_params()) == EXPECTED_PARAMS


def test_init_stores_params_verbatim():
    # __init__ must not mutate constructor args (sklearn clone invariant).
    pre = Preprocessor(numerical_method="PLE", feature_preprocessing=None, verbose=2)
    assert pre.numerical_method == "PLE"
    assert pre.feature_preprocessing is None
    assert pre.verbose == 2


def test_clone_preserves_every_param():
    pre = Preprocessor(
        numerical_method="cubicspline",
        output_dim=8,
        adaptive=True,
        feature_preprocessing={"a": "pspline"},
        verbose=1,
        task_validation="warn",
    )
    cloned = clone(pre)
    assert isinstance(cloned, Preprocessor)
    assert cloned.get_params() == pre.get_params()


@pytest.mark.parametrize("mode", ["off", "warn", "raise"])
def test_task_validation_resolves_after_set_params(mode):
    processor = Preprocessor(task="classification")
    assert processor.get_params(deep=False)["task_validation"] == "off"
    processor.set_params(task_validation=mode)
    resolved = processor.get_resolved_config()
    assert resolved["task_validation"] == mode
    assert resolved["task"] == "classification"


@pytest.mark.parametrize("mode", [None, "WARN", UNSET])
def test_invalid_facade_task_validation_rejected(sample_data, mode):
    frame, target = sample_data
    processor = Preprocessor(task_validation=mode)
    assert processor.get_params(deep=False)["task_validation"] is mode
    with pytest.raises(InvalidParamError, match=r"Preprocessor\.task_validation"):
        processor.get_resolved_config()
    with pytest.raises(InvalidParamError, match=r"Preprocessor\.task_validation"):
        processor.fit(frame, target)


@pytest.mark.parametrize(
    ("task", "target", "target_type"),
    [
        ("classification", np.linspace(0, 1, 24), "continuous"),
        ("regression", np.resize(["first", "second", "third"], 24), "multiclass"),
    ],
)
def test_task_diagnostic_requires_active_placement(task, target, target_type):
    frame = pd.DataFrame({"value": np.linspace(0, 1, 24)})
    target = pd.Series(target)
    processor = Preprocessor(numerical_method="rbf", task=task, task_validation="raise")
    with pytest.raises(InvalidParamError, match=rf"target-aware placement.*task='{task}'.*'{target_type}'"):
        processor.fit(frame, target)

    processor.set_params(feature_preprocessing={"value": "minmax"})
    processor.fit(frame, target)


@pytest.mark.parametrize(
    ("task", "pattern"),
    [
        pytest.param("regression", [0, 1], id="binary-counts"),
        pytest.param("regression", [0, 1, 2], id="multiclass-counts"),
        pytest.param("regression", np.linspace(0.25, 1, 24), id="continuous"),
        pytest.param("classification", ["first", "second"], id="binary-labels"),
        pytest.param("classification", ["first", "second", "third"], id="multiclass-labels"),
    ],
)
def test_task_diagnostic_preserves_valid_placement_outputs(task, pattern):
    frame = pd.DataFrame({"value": np.linspace(0, 1, 24)})
    target = pd.Series(np.resize(pattern, len(frame)))
    strict = Preprocessor(numerical_method="rbf", task=task, task_validation="raise", output_dim=3, random_state=0)
    baseline = clone(strict)
    assert isinstance(baseline, Preprocessor)
    baseline.set_params(task_validation="off")

    np.testing.assert_array_equal(
        strict.fit_transform(frame, target, return_array=True),
        baseline.fit_transform(frame, target, return_array=True),
    )


@pytest.mark.parametrize("typed", [False, True], ids=["mapping", "value"])
@pytest.mark.parametrize("fitted", [False, True], ids=["unfitted", "fitted"])
def test_structured_feature_params_survive_fit_and_clone(sample_data, typed, fitted):
    frame, target = sample_data
    frame = frame[["num1"]]
    settings = {"method": "RBF", "output_dim": 3, "params": {"gamma": 0.5}}
    representation = RepresentationConfig.from_dict(settings) if typed else settings
    overrides = {"num1": representation}
    processor = Preprocessor(
        numerical_method="none",
        feature_preprocessing=overrides,
        output_dim=9,
        target_aware=False,
        placement_strategy="quantile",
        scaling="none",
    )
    if fitted:
        processor.fit(frame, target)
    for deep in (False, True):
        assert processor.get_params(deep=deep)["feature_preprocessing"] is overrides
        assert overrides["num1"] is representation

    fresh = clone(processor)
    assert isinstance(fresh, Preprocessor)
    assert fresh.get_params() == processor.get_params()
    assert isinstance(fresh.feature_preprocessing, dict)
    assert fresh.feature_preprocessing is not overrides
    assert fresh.feature_preprocessing["num1"] == representation
    assert fresh.lifecycle_state_ == "UNFITTED"
    if not typed:
        assert fresh.feature_preprocessing["num1"] is not representation
        settings["params"]["gamma"] = 2.0
        assert fresh.feature_preprocessing["num1"]["params"]["gamma"] == 0.5

    fresh.fit(frame, target)
    basis = fresh.column_transformer_.named_transformers_["num_num1"].named_steps["rbf"]
    assert basis.gamma == 0.5
    transformed = fresh.transform(frame, return_array=True)
    assert isinstance(transformed, np.ndarray)
    assert transformed.shape == (len(frame), 3)


@pytest.mark.parametrize("typed", [False, True], ids=["mapping", "value"])
@pytest.mark.parametrize("missing_policy", [None, "separate_state"])
@pytest.mark.parametrize("target_aware", [False, True], ids=["quantile", "cart"])
def test_same_method_features_keep_independent_fitted_state(typed, missing_policy, target_aware):
    values = np.linspace(1.0, 9.0, 80)
    frame = pd.DataFrame({"first": values, "second": values**2 + 20.0})
    frame.loc[3, "first"] = np.nan
    frame.loc[7, "second"] = np.nan
    target = np.sin(values)
    settings = {
        "first": {"method": "rbf", "output_dim": 3, "params": {"gamma": 0.25}},
        "second": {"method": "rbf", "output_dim": 5, "params": {"gamma": 0.75}},
    }
    processor = Preprocessor(
        feature_preprocessing={
            feature: RepresentationConfig.from_dict(options) if typed else options
            for feature, options in settings.items()
        },
        target_aware=target_aware,
        placement_strategy="cart" if target_aware else "quantile",
        scaling="standardization",
        random_state=17,
        missing_policy=missing_policy,
        output_structure="blocks",
    ).fit(frame, target)
    pipelines = []
    missing_states = []
    for feature in settings:
        block = processor.column_transformer_.named_transformers_[f"num_{feature}"]
        if missing_policy == "separate_state":
            assert isinstance(block, FeatureUnion)
            branches = dict(block.transformer_list)
            missing_states.append(branches["missing"])
            block = branches["representation"]
        assert isinstance(block, Pipeline)
        pipelines.append(block)
    first, second = pipelines
    assert first is not second
    if missing_states:
        assert missing_states[0] is not missing_states[1]
    for name in first.named_steps:
        assert first.named_steps[name] is not second.named_steps[name]
    first_basis = first.named_steps["rbf"]
    second_basis = second.named_steps["rbf"]
    assert isinstance(first_basis, RBFExpansionTransformer)
    assert isinstance(second_basis, RBFExpansionTransformer)
    assert (first_basis.output_dim, first_basis.gamma) == (3, 0.25)
    assert (second_basis.output_dim, second_basis.gamma) == (5, 0.75)
    assert first_basis.centers_ is not second_basis.centers_
    assert not np.shares_memory(first_basis.centers_[0], second_basis.centers_[0])
    for step, attribute in (("imputer", "statistics_"), ("scaler", "mean_"), ("scaler", "scale_")):
        assert not np.shares_memory(
            getattr(first.named_steps[step], attribute), getattr(second.named_steps[step], attribute)
        )
    sibling_centers = second_basis.centers_[0].copy()
    sibling_statistics = second.named_steps["imputer"].statistics_.copy()
    sibling_mean = second.named_steps["scaler"].mean_.copy()
    sibling_scale = second.named_steps["scaler"].scale_.copy()
    reference = processor.transform(frame)
    assert isinstance(reference, dict)
    indicator = int(missing_policy == "separate_state")
    assert processor.output_dims_ == {"first": 3 + indicator, "second": 5 + indicator}

    first_basis.centers_[0] += 0.25
    first.named_steps["imputer"].statistics_ += 1.0
    first.named_steps["scaler"].mean_ += 0.5
    changed = processor.transform(frame)
    assert isinstance(changed, dict)
    assert not np.array_equal(changed["num_first"], reference["num_first"])
    np.testing.assert_array_equal(changed["num_second"], reference["num_second"])

    first.fit(frame[["first"]] ** 2, target)
    refitted = processor.transform(frame)
    assert isinstance(refitted, dict)
    np.testing.assert_array_equal(refitted["num_second"], reference["num_second"])
    np.testing.assert_array_equal(second_basis.centers_[0], sibling_centers)
    np.testing.assert_array_equal(second.named_steps["imputer"].statistics_, sibling_statistics)
    np.testing.assert_array_equal(second.named_steps["scaler"].mean_, sibling_mean)
    np.testing.assert_array_equal(second.named_steps["scaler"].scale_, sibling_scale)


@pytest.mark.parametrize("typed", [False, True], ids=["mapping", "value"])
@pytest.mark.parametrize("missing_policy", [None, "separate_state"])
def test_one_hot_features_keep_independent_fitted_state(typed, missing_policy):
    frame = pd.DataFrame({"first": ["a", "b", "a", None] * 20, "second": ["x", "y", "z", "x"] * 20})
    settings = {
        "first": {"method": "one-hot", "params": {"drop": "first", "sparse_output": False}},
        "second": {"method": "one-hot", "params": {"drop": None, "sparse_output": False}},
    }
    processor = Preprocessor(
        feature_preprocessing={
            feature: RepresentationConfig.from_dict(options) if typed else options
            for feature, options in settings.items()
        },
        missing_policy=missing_policy,
        output_structure="blocks",
    ).fit(frame)
    pipelines = []
    for feature in settings:
        block = processor.column_transformer_.named_transformers_[f"cat_{feature}"]
        if missing_policy == "separate_state":
            assert isinstance(block, FeatureUnion)
            block = dict(block.transformer_list)["representation"]
        assert isinstance(block, Pipeline)
        pipelines.append(block)
    first, second = pipelines
    assert first is not second
    for name in first.named_steps:
        assert first.named_steps[name] is not second.named_steps[name]
    first_encoder = first.named_steps["onehot"]
    second_encoder = second.named_steps["onehot"]
    assert first_encoder.drop == "first"
    assert second_encoder.drop is None
    assert first_encoder.categories_ is not second_encoder.categories_
    assert not np.shares_memory(first_encoder.categories_[0], second_encoder.categories_[0])
    assert not np.shares_memory(first.named_steps["imputer"].statistics_, second.named_steps["imputer"].statistics_)
    sibling_categories = second_encoder.categories_[0].copy()
    sibling_statistics = second.named_steps["imputer"].statistics_.copy()
    sibling_block = processor.column_transformer_.named_transformers_["cat_second"]
    reference = sibling_block.transform(frame[["second"]])
    indicator = int(missing_policy == "separate_state")
    assert processor.output_dims_ == {"first": 1 + indicator, "second": 3 + indicator}

    first_encoder.categories_[0][0] = "changed"
    first.named_steps["imputer"].statistics_[0] = "changed"
    np.testing.assert_array_equal(second_encoder.categories_[0], sibling_categories)
    np.testing.assert_array_equal(second.named_steps["imputer"].statistics_, sibling_statistics)
    np.testing.assert_array_equal(sibling_block.transform(frame[["second"]]), reference)

    first.fit(frame[["first"]].replace({"a": "q", "b": "r"}))
    np.testing.assert_array_equal(first_encoder.categories_[0], ["q", "r"])
    np.testing.assert_array_equal(second_encoder.categories_[0], sibling_categories)
    np.testing.assert_array_equal(second.named_steps["imputer"].statistics_, sibling_statistics)
    np.testing.assert_array_equal(sibling_block.transform(frame[["second"]]), reference)


@pytest.mark.parametrize("typed", [False, True], ids=["mapping", "value"])
@pytest.mark.parametrize("fitted", [False, True], ids=["unfitted", "fitted"])
def test_pipeline_set_params_replaces_structured_feature_settings(sample_data, typed, fitted):
    frame, target = sample_data
    frame = frame[["num1"]]
    processor = Preprocessor(numerical_method="none", target_aware=False, placement_strategy="quantile", scaling="none")
    pipeline = Pipeline([("pre", processor)])
    if fitted:
        pipeline.fit(frame, target)
    settings = {"method": "rbf", "output_dim": 5, "params": {"gamma": 0.75}}
    overrides = {"num1": RepresentationConfig.from_dict(settings) if typed else settings}

    assert pipeline.set_params(pre__feature_preprocessing=overrides) is pipeline
    assert processor.get_params()["feature_preprocessing"] is overrides
    if fitted:
        assert pipeline.transform(frame).shape == (len(frame), 1)

    pipeline.fit(frame, target)
    basis = processor.column_transformer_.named_transformers_["num_num1"].named_steps["rbf"]
    assert basis.gamma == 0.75
    assert pipeline.transform(frame).shape == (len(frame), 5)
    assert processor.get_params()["feature_preprocessing"] is overrides


@pytest.mark.parametrize("n_jobs", [1, 2], ids=["serial", "processes"])
def test_grid_search_consumes_structured_feature_settings(sample_data, n_jobs):
    frame, target = sample_data
    frame = frame[["num1"]]
    candidates = [
        {"num1": {"method": "RBF", "output_dim": 2, "params": {"gamma": 0.25}}},
        {"num1": RepresentationConfig(method="rbf", output_dim=5, params={"gamma": 0.75})},
    ]
    processor = Preprocessor(
        numerical_method="none", output_dim=9, target_aware=False, placement_strategy="quantile", scaling="none"
    )

    def fitted_width(estimator, frame, target):
        fitted = estimator.named_steps["pre"]
        requested = fitted.feature_preprocessing["num1"]
        settings = requested.to_dict() if isinstance(requested, RepresentationConfig) else requested
        basis = fitted.column_transformer_.named_transformers_["num_num1"].named_steps["rbf"]
        transformed = fitted.transform(frame, return_array=True)
        assert transformed.shape[1] == settings["output_dim"]
        assert basis.gamma == settings["params"]["gamma"]
        assert estimator.named_steps["model"].n_features_in_ == settings["output_dim"]
        assert np.isfinite(estimator.predict(frame)).all()
        return float(transformed.shape[1])

    search = GridSearchCV(
        Pipeline([("pre", processor), ("model", Ridge())]),
        {"pre__feature_preprocessing": candidates},
        scoring=fitted_width,
        cv=2,
        n_jobs=n_jobs,
    )
    search.set_params(error_score="raise")
    search.fit(frame, target)

    np.testing.assert_array_equal(search.cv_results_["mean_test_score"], [2.0, 5.0])
    assert search.best_params_["pre__feature_preprocessing"] == candidates[1]
    assert search.best_estimator_.named_steps["pre"].transform(frame, return_array=True).shape == (len(frame), 5)
    assert processor.lifecycle_state_ == "UNFITTED"
    assert processor.feature_preprocessing is None
    assert candidates[0]["num1"] == {"method": "RBF", "output_dim": 2, "params": {"gamma": 0.25}}
    assert candidates[1]["num1"].to_dict() == {
        "method": "rbf",
        "output_dim": 5,
        "params": {"gamma": 0.75},
        "name": None,
    }


def test_set_params_roundtrip():
    pre = Preprocessor()
    pre.set_params(output_dim=11, numerical_method="rbf")
    assert pre.get_params()["output_dim"] == 11
    assert pre.get_params()["numerical_method"] == "rbf"


def test_set_params_rejects_unknown_key():
    with pytest.raises(ValueError):
        Preprocessor().set_params(not_a_param=1)


def test_check_is_fitted_before_and_after(sample_data):
    X, y = sample_data
    pre = Preprocessor()
    with pytest.raises(NotFittedError):
        check_is_fitted(pre)
    pre.fit(X, y)
    check_is_fitted(pre)  # no raise
    assert pre.n_features_in_ == X.shape[1]


def test_get_feature_names_out_matches_array_width(sample_data):
    X, y = sample_data
    pre = Preprocessor()
    pre.fit(X, y)
    names = pre.get_feature_names_out()
    arr = pre.transform(X, return_array=True)
    assert isinstance(arr, np.ndarray)
    assert len(names) == arr.shape[1]


def test_get_feature_names_out_before_fit_raises():
    with pytest.raises(NotFittedError):
        Preprocessor().get_feature_names_out()


def test_get_feature_names_out_does_not_duplicate_feature_name(sample_data):
    """Regression guard: output names must not repeat as num_<feat>__<feat>_... ."""
    X, y = sample_data
    pre = Preprocessor()
    pre.fit(X, y)
    names = list(pre.get_feature_names_out())
    assert names
    assert all("__" not in name for name in names)
    assert "num_num1_ple0" in names
    lineage_names = [record.output_feature for record in pre.get_feature_lineage()]
    assert lineage_names == names


def test_lowercase_and_none_method_resolution(sample_data):
    X, y = sample_data
    # Mixed-case / None methods are resolved at fit time, not stored on the instance.
    pre = Preprocessor(numerical_method="PLE", categorical_method=None, output_structure="blocks")  # type: ignore[arg-type]
    out = pre.fit_transform(X, y)
    assert isinstance(out, dict)
    assert pre.numerical_method == "PLE"  # unchanged on the instance
    assert pre.categorical_method is None


def test_total_output_dim_matches_array_width(sample_data):
    X, y = sample_data
    pre = Preprocessor().fit(X, y)
    arr = pre.transform(X, return_array=True)
    assert isinstance(arr, np.ndarray)
    assert pre.total_output_dim_ == arr.shape[1]


def test_output_dims_keys_are_input_features(sample_data):
    X, y = sample_data
    pre = Preprocessor().fit(X, y)
    assert set(pre.output_dims_) == set(X.columns)


def test_output_dims_sum_to_total_output_dim(sample_data):
    X, y = sample_data
    pre = Preprocessor().fit(X, y)
    assert sum(pre.output_dims_.values()) == pre.total_output_dim_


def test_output_dims_reflects_per_feature_widths():
    X = pd.DataFrame(
        {
            "a": np.linspace(0, 1, 60),
            "b": np.linspace(-1, 1, 60),
        }
    )
    y = pd.Series(np.random.randn(60))
    # 'a' uses the rbf feature map (output_dim columns); 'b' is overridden to
    # plain min-max scaling (a single column) via feature_preprocessing.
    pre = Preprocessor(
        numerical_method="rbf",
        output_dim=5,
        feature_preprocessing={"b": "minmax"},
    ).fit(X, y)
    dims = pre.output_dims_
    assert dims["a"] == 5
    assert dims["b"] == 1
    assert sum(dims.values()) == pre.total_output_dim_


def test_output_dims_nonuniform_for_one_hot_categorical():
    X = pd.DataFrame(
        {
            "num": np.linspace(0, 1, 30),
            "cat": ["A", "B", "C"] * 10,
        }
    )
    y = pd.Series(np.random.randn(30))
    pre = Preprocessor(numerical_method="minmax", categorical_method="one-hot").fit(X, y)
    dims = pre.output_dims_
    assert dims["num"] == 1
    assert dims["cat"] == 3  # one-hot of three categories
    assert sum(dims.values()) == pre.total_output_dim_


def test_output_dims_and_total_before_fit_raise():
    with pytest.raises(NotFittedError):
        _ = Preprocessor().output_dims_
    with pytest.raises(NotFittedError):
        _ = Preprocessor().total_output_dim_


# --- Documented categorical_method values are actually accepted (docstring/registry drift) ---

_DOCUMENTED_CATEGORICAL_METHODS = ["int", "one-hot", "onehot_from_ordinal", "pretrained", "none"]


@pytest.mark.parametrize("method", _DOCUMENTED_CATEGORICAL_METHODS)
def test_documented_categorical_method_is_accepted(sample_data, method):
    # Regression guard: the docstring's categorical_method list once claimed
    # "custombin" was valid, but the registry rejected it (numerical-only).
    if method == "pretrained":
        pytest.importorskip("sentence_transformers")
    X, y = sample_data
    if method == "onehot_from_ordinal":
        # Requires already-integer-coded categorical input.
        X = X.assign(cat1=pd.factorize(X["cat1"])[0], cat2=pd.factorize(X["cat2"])[0])
    Preprocessor(numerical_method="none", categorical_method=method).fit(X, y)


def test_numerical_method_none_leaves_values_untouched():
    # Regression test: numerical_method="none" used to still run MinMaxScaler
    # before the no-op, contradicting the documented "leave unchanged" meaning.
    X = pd.DataFrame({"a": [1.0, 2.0, 3.0, 100.0]})
    pre = Preprocessor(numerical_method="none").fit(X)
    out = pre.transform(X)
    assert isinstance(out, np.ndarray)
    np.testing.assert_array_equal(out.ravel(), X["a"].to_numpy())


def test_unknown_feature_preprocessing_key_raises(sample_data):
    X, y = sample_data
    with pytest.raises(InvalidParamError, match="feature_preprocessing"):
        Preprocessor(feature_preprocessing={"nnum1": "minmax"}).fit(X, y)


@pytest.mark.parametrize("operation", ["fit", "fit_transform"])
@pytest.mark.parametrize("syntax", ["shorthand", "nested", "value"])
@pytest.mark.parametrize(
    ("feature", "settings", "option", "constraint"),
    [
        pytest.param(
            "color", {"method": "one-hot", "degree": 3}, "degree", "is not applicable", id="categorical-degree"
        ),
        pytest.param("num1", {"method": "rbf", "degree": 3}, "degree", "is not applicable", id="rbf-degree"),
        pytest.param("num1", {"method": "minmax", "gamma": 0.5}, "gamma", "is not applicable", id="scaler-gamma"),
        pytest.param("color", {"method": "OHE", "gamma": 0.5}, "gamma", "is not applicable", id="alias-gamma"),
        pytest.param(
            "color", {"method": "one-hot", "output_dim": 3}, "output_dim", "is not applicable", id="categorical-width"
        ),
        pytest.param(
            "color",
            {"method": "one-hot", "adaptive": True},
            "adaptive",
            "method 'one-hot' does not support adaptive resolution",
            id="categorical-adaptive",
        ),
        pytest.param(
            "color",
            {"method": "one-hot", "target_aware": True},
            "target_aware",
            "method 'one-hot' cannot use the target",
            id="forbidden-target",
        ),
        pytest.param(
            "num1",
            {"method": "ple", "target_aware": False},
            "target_aware",
            "method 'ple' requires the target",
            id="required-target",
        ),
        pytest.param(
            "num1",
            {"method": "pspline", "placement_strategy": "quantile"},
            "placement_strategy",
            "is not supported by method 'pspline'",
            id="unsupported-placement",
        ),
    ],
)
def test_inapplicable_feature_options_report_feature_path(
    sample_data, operation, syntax, feature, settings, option, constraint
):
    X, y = sample_data
    X = X.rename(columns={"cat1": "color"})
    if syntax == "shorthand":
        representation = settings
    elif syntax == "nested":
        representation = RepresentationConfig.from_dict(settings).to_dict()
    else:
        representation = RepresentationConfig.from_dict(settings)
    pre = Preprocessor(feature_preprocessing={feature: representation})

    with pytest.raises(InvalidParamError) as error:
        getattr(pre, operation)(X, y)

    message = str(error.value)
    heading = message.splitlines()[0]
    assert f"feature_preprocessing[{feature!r}]." in heading
    assert option in heading
    assert f"Constraint: {constraint}" in message


# --- positional width check at transform (issue #72) ------------------------------


@pytest.mark.parametrize("as_list", [False, True], ids=["ndarray", "list"])
@pytest.mark.parametrize("width", [2, 4])
def test_transform_rejects_positional_input_of_a_different_width(width, as_list):
    """Regression guard for issue #72: an extra array column silently shifted features."""
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(60, 3)), rng.normal(size=60)
    pre = Preprocessor(random_state=0).fit(X, y)
    incoming = rng.normal(size=(5, width))
    with pytest.raises(
        PretabDataError, match=rf"^X has {width} features, but Preprocessor is expecting 3 features as input\.$"
    ):
        pre.transform(incoming.tolist() if as_list else incoming)


@pytest.mark.parametrize("as_list", [False, True], ids=["ndarray", "list"])
def test_transform_accepts_positional_input_of_the_fitted_width(as_list):
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(60, 3)), rng.normal(size=60)
    pre = Preprocessor(random_state=0).fit(X, y)
    expected = np.asarray(pre.transform(X))
    actual = np.asarray(pre.transform(X.tolist() if as_list else X))
    assert actual.shape == (len(X), pre.total_output_dim_)
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("method", ["bspline", "mspline", "ispline", "pspline", "naturalspline", "rbf"])
@pytest.mark.parametrize("task", ["regression", "classification"])
def test_unsupervised_numerical_method_accepts_a_multi_output_target(method, task):
    """The B/M/I splines flattened y even when target_aware=False, so a 2-D target
    raised an IndexError in fit while the other methods ignored it."""
    rng = np.random.default_rng(0)
    frame = pd.DataFrame({"a": rng.normal(size=200), "b": rng.normal(size=200)})
    if task == "classification":
        targets = np.column_stack([frame["a"] > 0, frame["b"] > 0])
    else:
        targets = np.column_stack([np.sin(frame["a"]), np.cos(frame["b"])])
    options = {
        "numerical_method": method,
        "target_aware": False,
        "placement_strategy": "uniform",
        "task": task,
    }
    reference = Preprocessor(**options).fit(frame).transform(frame)
    strict = Preprocessor(**options).set_params(task_validation="raise")
    np.testing.assert_array_equal(strict.fit(frame, targets).transform(frame), reference)


@pytest.mark.parametrize("method", ["bspline", "mspline", "ispline"])
def test_multi_output_pipeline_imputes_before_unsupervised_spline(method):
    from sklearn.linear_model import Ridge

    rng = np.random.default_rng(0)
    frame = pd.DataFrame({"a": rng.normal(size=200), "b": rng.normal(size=200)})
    targets = np.column_stack([np.sin(frame["a"]), np.cos(frame["b"])])
    frame.iloc[::10, 0] = np.nan
    pipeline = Pipeline(
        [
            ("pre", Preprocessor(numerical_method=method, target_aware=False, placement_strategy="uniform")),
            ("model", Ridge()),
        ]
    ).fit(frame, targets)
    predictions = pipeline.predict(frame)
    assert predictions.shape == targets.shape
    assert np.isfinite(predictions).all()
    assert np.isfinite(pipeline.named_steps["pre"].transform(frame)).all()


@pytest.mark.parametrize("method", ["bspline", "naturalspline", "rbf", "ple"])
@pytest.mark.parametrize("mode", ["off", "raise"])
def test_target_aware_numerical_method_rejects_a_multi_output_target(method, mode):
    """Target-aware placement fits one model on one target. A 2-D target was
    flattened into twice as many values and failed with an unrelated IndexError /
    broadcasting error; it now raises a clear error pointing to target_aware=False."""
    rng = np.random.default_rng(0)
    frame = pd.DataFrame({"a": rng.normal(size=200), "b": rng.normal(size=200)})
    Y = np.column_stack([np.sin(frame["a"]), np.cos(frame["b"])])
    processor = Preprocessor(numerical_method=method, task_validation=mode)

    with pytest.raises(IncompatibleParamsError, match=r"single target, but y has shape \(200, 2\)"):
        processor.fit(frame, Y)
    # A column vector is a single target.
    processor.fit(frame, Y[:, :1])


@pytest.mark.parametrize(
    "options", [{}, {"preset": "standard", "task": "regression"}], ids=["default-ple", "regression-preset-bspline"]
)
def test_preprocessor_defaults_reject_a_multi_output_target(options):
    """The default method (PLE) reported "X and y must have same length" and the
    regression preset (target-aware B-splines) an IndexError for a 2-D target."""
    rng = np.random.default_rng(0)
    frame = pd.DataFrame({"a": rng.normal(size=200), "b": rng.normal(size=200)})
    Y = np.column_stack([np.sin(frame["a"]), np.cos(frame["b"])])

    with pytest.raises(IncompatibleParamsError, match=r"single target, but y has shape \(200, 2\)"):
        Preprocessor(**options).fit(frame, Y)


# --- input containers (issue #94) -------------------------------------------------


def test_a_list_of_rows_is_read_like_an_array():
    rows = [[1.0, 2.0], [3.0, 5.0], [4.0, 9.0]]
    pre = Preprocessor(numerical_method="minmax").fit(rows)
    assert pre.numerical_features_ == ["feature_0", "feature_1"]
    assert not hasattr(pre, "feature_names_in_")
    np.testing.assert_allclose(np.asarray(pre.transform(rows)), np.asarray(pre.transform(np.asarray(rows))))


def _mixed_frame():
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(
        {
            "age": rng.uniform(18, 70, 60).round(1),
            "rooms": rng.integers(1, 40, 60),
            "city": rng.choice(["Oslo", "Lima", "Perth"], 60),
        }
    )
    return frame, frame["age"].to_numpy() / 10 + rng.normal(size=60)


def _mixed_processor():
    return Preprocessor(numerical_method="minmax", categorical_method="one-hot")


def test_object_array_fit_detects_the_column_types_of_the_frame():
    """fit read every column of an object array (df.to_numpy() of mixed data) as
    categorical, one-hot encoding each distinct number, while transform re-inferred
    the numeric columns."""
    frame, y = _mixed_frame()
    X = frame.to_numpy()
    assert X.dtype == object

    from_frame = _mixed_processor().fit(frame, y)
    from_array = _mixed_processor().fit(X, y)

    assert from_array.numerical_features_ == ["feature_0", "feature_1"]
    assert from_array.categorical_features_ == ["feature_2"]
    assert from_array.output_dims_ == dict(
        zip(["feature_0", "feature_1", "feature_2"], from_frame.output_dims_.values(), strict=True)
    )
    np.testing.assert_allclose(
        np.asarray(from_array.transform(X), dtype=float), np.asarray(from_frame.transform(frame), dtype=float)
    )


def test_imputed_mixed_frame_keeps_its_numerical_columns():
    """SimpleImputer(strategy="most_frequent") returns an object array for mixed data."""
    frame, y = _mixed_frame()
    frame.loc[3, "city"] = np.nan
    pipe = Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("pre", _mixed_processor())])

    pre = pipe.fit(frame, y).named_steps["pre"]

    assert pre.numerical_features_ == ["feature_0", "feature_1"]
    assert pre.categorical_features_ == ["feature_2"]
    assert pre.total_output_dim_ == 2 + 3


def test_a_list_of_rows_is_matched_by_position_after_a_frame_fit(named_numeric):
    frame, y = named_numeric
    pre = Preprocessor(numerical_method="minmax").fit(frame, y)
    with pytest.warns(UserWarning, match="does not have valid feature names"):
        from_rows = pre.transform(frame.to_numpy().tolist())
    np.testing.assert_array_equal(from_rows, pre.transform(frame))


def test_list_fit_accepts_named_input_and_custom_feature_names(named_numeric):
    frame, y = named_numeric
    from_rows = Preprocessor(numerical_method="minmax").fit(frame.to_numpy().tolist(), y)
    from_frame = Preprocessor(numerical_method="minmax").fit(frame, y)
    with pytest.warns(UserWarning, match="has feature names"):
        from_named = from_rows.transform(frame)
    np.testing.assert_array_equal(from_named, from_frame.transform(frame))
    np.testing.assert_array_equal(from_rows.get_feature_names_out(frame.columns), from_frame.get_feature_names_out())


_needs_polars = pytest.mark.skipif(importlib.util.find_spec("polars") is None, reason="polars is not installed")


@pytest.mark.parametrize("container", ["pandas", pytest.param("polars", marks=_needs_polars)])
def test_pipeline_set_output_hands_frames_to_the_preprocessor(container):
    """A Pipeline configured with set_output hands its frames (pandas or polars)
    from one step to the next, so the Preprocessor must accept both."""
    rng = np.random.default_rng(0)
    numeric = pd.DataFrame({"income": rng.normal(5e4, 1e4, 120), "visits": rng.integers(0, 1000, 120)})
    pipe = Pipeline([("impute", SimpleImputer()), ("pretab", Preprocessor(numerical_method="minmax"))])
    pipe.set_output(transform=container)

    out = pipe.fit_transform(numeric, rng.normal(size=120))

    assert type(out).__module__.split(".")[0] == container
    assert list(out.columns) == ["num_income", "num_visits"]
    np.testing.assert_allclose(np.asarray(out), np.asarray(pipe.transform(numeric)))


# --- positional input after a named fit (and vice versa) (issue #78) ---------------


@pytest.fixture
def mixed_named_frame():
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(
        {
            "age": rng.normal(40, 10, 100),
            "income": rng.normal(50, 10, 100),
            "city": rng.choice(["a", "b", "c"], 100),
        }
    )
    return frame, rng.normal(size=100)


def test_frame_fit_accepts_an_array_of_the_fitted_width(mixed_named_frame):
    """Regression guard for issue #78: a DataFrame-fitted preprocessor rejected the same
    data as an array ('columns are missing'), breaking NumPy-based serving and explainers."""
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline

    X, y = mixed_named_frame
    pipe = make_pipeline(Preprocessor(random_state=0), Ridge()).fit(X, y)
    with pytest.warns(UserWarning, match="does not have valid feature names"):
        from_array = pipe.predict(X.to_numpy())
    np.testing.assert_allclose(from_array, pipe.predict(X))


@pytest.mark.parametrize("as_dict", [False, True])
def test_array_fit_accepts_a_frame_of_the_fitted_width(mixed_named_frame, as_dict):
    X, y = mixed_named_frame
    numeric = X[["age", "income"]]
    pre = Preprocessor(numerical_method="minmax").fit(numeric.to_numpy(), y)
    incoming = numeric.rename(columns={"age": "u", "income": "v"})
    if as_dict:
        incoming = incoming.to_dict(orient="list")
    with pytest.warns(UserWarning, match="fitted without feature names"):
        from_frame = pre.transform(incoming)
    np.testing.assert_array_equal(from_frame, pre.transform(numeric.to_numpy()))


@pytest.mark.parametrize("n_features", [1, 4])
def test_positional_input_of_the_wrong_width_is_rejected(mixed_named_frame, n_features):
    X, y = mixed_named_frame
    pre = Preprocessor(random_state=0).fit(X, y)
    incoming = pd.DataFrame(np.zeros((len(X), n_features)))
    with pytest.raises(PretabDataError, match=f"X has {n_features} features, but Preprocessor is expecting 3"):
        pre.transform(incoming.to_numpy())
    numeric = X[["age", "income"]]
    array_fit = Preprocessor(numerical_method="minmax").fit(numeric.to_numpy(), y)
    with pytest.raises(PretabDataError, match=f"X has {n_features} features, but Preprocessor is expecting 2"):
        array_fit.transform(incoming)


@pytest.mark.parametrize("as_dict", [False, True])
def test_synthetic_named_frame_is_not_treated_as_an_array_fit(as_dict):
    frame = pd.DataFrame({"feature_0": [1.0, 2, 3, 4], "feature_1": [10.0, 20, 30, 40]})
    pre = Preprocessor(numerical_method="minmax").fit(frame.to_dict(orient="list") if as_dict else frame)
    assert pre.feature_names_in_.tolist() == ["feature_0", "feature_1"]
    expected = pre.transform(frame)
    np.testing.assert_array_equal(pre.transform(frame[["feature_1", "feature_0"]]), expected)
    with pytest.raises(ValueError, match="columns are missing"):
        pre.transform(frame.rename(columns={"feature_0": "age", "feature_1": "income"}))
    with pytest.warns(UserWarning, match="does not have valid feature names"):
        from_array = pre.transform(frame.to_numpy(dtype=object))
    np.testing.assert_array_equal(from_array, expected)


@pytest.mark.parametrize("dtype", ["bool", "boolean"])
def test_boolean_frame_fit_accepts_an_array_without_mutating_input(bool_frame, dtype):
    frame = bool_frame.astype({"flag": dtype})
    if dtype == "boolean":
        frame.loc[2, "flag"] = pd.NA
    original = frame.copy(deep=True)
    pre = Preprocessor(numerical_method="minmax", categorical_method="one-hot").fit(frame)
    with pytest.warns(UserWarning, match="does not have valid feature names"):
        from_array = pre.transform(frame.to_numpy(na_value=np.nan))
    np.testing.assert_array_equal(from_array, pre.transform(frame))
    pd.testing.assert_frame_equal(frame, original)


# --- get_feature_names_out(input_features) (issue #65) ----------------------------


@pytest.fixture
def named_numeric():
    rng = np.random.default_rng(0)
    return pd.DataFrame({"age": rng.normal(40, 10, 60), "income": rng.normal(50, 10, 60)}), rng.normal(size=60)


@pytest.mark.parametrize("input_features", [["age", "income"], ["_score", "income__log"], ["col0", "_score"]])
@pytest.mark.parametrize(
    "options",
    [
        {"numerical_method": "minmax"},
        {"numerical_method": "polynomial"},
        {"numerical_method": "bspline", "output_dim": 5, "missing_policy": "separate_state"},
        {"numerical_method": "ple", "output_dim": 3, "add_missing_indicator": True},
    ],
)
def test_array_fit_uses_the_given_input_features(named_numeric, options, input_features):
    """Regression guard for issue #65: input_features had to equal the synthetic names."""
    X, y = named_numeric
    X = X.set_axis(input_features, axis=1)
    X.iloc[:3, 0] = np.nan
    pre = Preprocessor(**options).fit(X.to_numpy(), y)
    original_names = pre.get_feature_names_out()
    original_output = pre.transform(X.to_numpy())
    from_array = pre.get_feature_names_out(input_features)
    from_frame = Preprocessor(**options).fit(X, y).get_feature_names_out()
    assert from_array.tolist() == from_frame.tolist()
    np.testing.assert_array_equal(pre.get_feature_names_out(), original_names)
    np.testing.assert_array_equal(pre.transform(X.to_numpy()), original_output)


def test_array_fit_rejects_input_features_of_the_wrong_length(named_numeric):
    X, y = named_numeric
    pre = Preprocessor(numerical_method="minmax").fit(X.to_numpy(), y)
    with pytest.raises(ValueError, match="length equal to number of features"):
        pre.get_feature_names_out(["age"])


@pytest.mark.parametrize("as_list", [False, True])
def test_named_fit_records_and_validates_feature_names_in(named_numeric, as_list):
    X, y = named_numeric
    pre = Preprocessor(numerical_method="minmax").fit(X, y)
    assert pre.feature_names_in_.tolist() == ["age", "income"]
    assert pre.get_feature_names_out(["age", "income"]).tolist() == ["num_age", "num_income"]
    with pytest.raises(ValueError, match="not equal to feature_names_in_"):
        pre.get_feature_names_out(["a", "b"])
    unnamed = X.to_numpy().tolist() if as_list else X.to_numpy()
    assert not hasattr(pre.fit(unnamed, y), "feature_names_in_")


def test_pipeline_feature_names_propagate_through_an_array_step(named_numeric):
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline

    X, y = named_numeric
    pipe = make_pipeline(SimpleImputer(), Preprocessor(numerical_method="minmax")).fit(X, y)
    names = pipe.get_feature_names_out()
    assert names is not None
    assert names.tolist() == ["num_age", "num_income"]


# --- boolean columns (issue #54) ------------------------------------------------


@pytest.fixture
def bool_frame():
    return pd.DataFrame({"x": [0.1, 0.4, 0.2, 0.9, 0.5, 0.7], "flag": [True, False, True, False, True, True]})


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        ({}, ["cat_flag"]),
        ({"categorical_method": "one-hot"}, ["cat_flag_False", "cat_flag_True"]),
        pytest.param(
            {"categorical_method": "onehot_from_ordinal"},
            ["cat_flag_bin_0", "cat_flag_bin_1"],
            marks=pytest.mark.filterwarnings("ignore:OneHotFromOrdinalTransformer is deprecated:DeprecationWarning"),
        ),
        ({"categorical_method": "none"}, ["cat_flag"]),
        ({"preset": "standard"}, ["cat_flag"]),
        ({"preset": "expanded"}, ["cat_flag_False", "cat_flag_True"]),
        ({"preset": "adaptive"}, ["cat_flag"]),
        ({"missing_policy": "impute"}, ["cat_flag"]),
        ({"missing_policy": "impute_with_indicator"}, ["cat_flag"]),
        ({"missing_policy": "separate_state"}, ["cat_flag__representation__flag", "cat_flag__missing__flag__missing"]),
        ({"treat_all_integers_as_numerical": True}, ["cat_flag"]),
    ],
)
def test_bool_column_is_encoded_as_a_binary_categorical(bool_frame, options, expected):
    """Regression guard for issue #54: SimpleImputer rejected the bool dtype."""
    pre = Preprocessor(**options).fit(bool_frame, np.arange(6.0))
    names = pre.get_feature_names_out().tolist()
    assert names[-len(expected) :] == expected
    assert pre.categorical_features_ == ["flag"]
    assert np.asarray(pre.transform(bool_frame)).shape == (6, len(names))


def test_bool_column_integer_codes_follow_the_values(bool_frame):
    pre = Preprocessor(categorical_method="int").fit(bool_frame, np.arange(6.0))
    codes = np.asarray(pre.transform(bool_frame))[:, -1]
    np.testing.assert_array_equal(codes, np.where(bool_frame["flag"], 2.0, 1.0))


def test_nullable_boolean_column_with_missing_values_is_imputed(bool_frame):
    frame = bool_frame.astype({"flag": "boolean"})
    frame.loc[2, "flag"] = pd.NA
    pre = Preprocessor(categorical_method="one-hot").fit(frame, np.arange(6.0))
    assert pre.get_feature_names_out().tolist()[-2:] == ["cat_flag_False", "cat_flag_True"]
    one_hot = np.asarray(pre.transform(frame))[:, -2:]
    np.testing.assert_array_equal(one_hot[2], [0.0, 1.0])  # imputed with the most frequent value, True


def test_nullable_boolean_missing_value_gets_the_missing_code_without_imputation(bool_frame):
    frame = bool_frame.astype({"flag": "boolean"})
    frame.loc[2, "flag"] = pd.NA
    pre = Preprocessor(categorical_method="int", missing_policy="propagate").fit(frame, np.arange(6.0))
    codes = np.asarray(pre.transform(frame))[:, -1]
    np.testing.assert_array_equal(codes, [2.0, 1.0, 0.0, 1.0, 2.0, 2.0])  # False -> 1, True -> 2, missing -> 0


def test_bool_numpy_array_is_supported():
    X = np.array([[True], [False], [True], [True]])
    pre = Preprocessor().fit(X)
    assert pre.categorical_features_ == ["feature_0"]
    assert np.asarray(pre.transform(X)).shape == (4, 1)


# --- box-cox on unseen low values (issue #59) -------------------------------------


@pytest.fixture
def boxcox_fitted():
    X = pd.DataFrame({"x": np.random.default_rng(0).normal(10, 2, 200)})
    return X, Preprocessor(numerical_method="box-cox").fit(X)


def test_boxcox_transforms_values_below_the_training_minimum(boxcox_fitted):
    """Regression guard for issue #59: the positivity scaler mapped them to <= 0."""
    X, pre = boxcox_fitted
    low = pre.transform(pd.DataFrame({"x": [X.x.min() - 5.0, X.x.min() - 0.5]}))
    at_min = pre.transform(pd.DataFrame({"x": [X.x.min()]}))
    assert np.isfinite(low).all()
    np.testing.assert_allclose(low, np.repeat(at_min, 2, axis=0))


def test_boxcox_still_extrapolates_above_the_training_maximum(boxcox_fitted):
    X, pre = boxcox_fitted
    out = pre.transform(pd.DataFrame({"x": [X.x.max(), X.x.max() + 3.0]})).ravel()
    assert np.isfinite(out).all()
    assert out[1] > out[0]


def test_boxcox_survives_cross_validation():
    from sklearn.datasets import make_regression
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import cross_val_score
    from sklearn.pipeline import make_pipeline

    data = make_regression(n_samples=500, n_features=3, noise=1.0, random_state=0)
    X, y = data[0], data[1]
    scores = cross_val_score(make_pipeline(Preprocessor(numerical_method="box-cox"), Ridge()), X, y, cv=5)
    assert np.isfinite(scores).all()


def test_grid_search_accepts_numpy_cat_cutoff_values():
    """np.arange yields np.int64 grid values, which fit rejected as neither a float nor an int."""
    rng = np.random.default_rng(0)
    frame = pd.DataFrame({"num": rng.normal(size=60), "code": rng.integers(0, 6, 60)})
    target = frame["num"].to_numpy() + rng.normal(scale=0.1, size=60)
    processor = Preprocessor(numerical_method="minmax", target_aware=False, placement_strategy="uniform")
    search = GridSearchCV(
        Pipeline([("pre", processor), ("model", Ridge())]),
        {"pre__cat_cutoff": np.arange(4, 10, 4)},
        cv=2,
    )
    search.set_params(error_score="raise")
    search.fit(frame, target)

    assert all(isinstance(value, np.integer) for value in search.cv_results_["param_pre__cat_cutoff"])
    # 6 distinct codes: categorical below a count cutoff of 8, numerical below 4.
    assert search.best_estimator_.named_steps["pre"].cat_cutoff in (4, 8)
    fitted = Preprocessor(numerical_method="minmax", target_aware=False, placement_strategy="uniform")
    assert fitted.set_params(cat_cutoff=np.int64(8)).fit(frame).categorical_features_ == ["code"]
    assert fitted.set_params(cat_cutoff=np.int64(4)).fit(frame).categorical_features_ == []
