"""Tests for representation registration, entry-point loading, and discovery.

Covers P10.2 (``register_representation`` + entry points) and P10.4
(``list_representations`` capability discovery).
"""

import importlib.metadata as importlib_metadata
from dataclasses import fields

import numpy as np
import pandas as pd
import pytest
from sklearn.utils.validation import check_is_fitted

from pretab import (
    BaseRepresentation,
    Preprocessor,
    list_representations,
    load_entry_point_representations,
    register_representation,
)
from pretab.compose import registry
from pretab.compose.config import PreprocessorConfig
from pretab.compose.factory import create_transformer
from pretab.exceptions import ConfigWarning, PretabSerializationError


class _Square(BaseRepresentation):
    representation_name = "square_reg"
    feature_kind = "numerical"

    def fit(self, X, y=None):
        self._validate(X, reset=True)
        return self

    def transform(self, X):
        check_is_fitted(self, "n_features_in_")
        return np.asarray(self._validate(X, reset=False), dtype=float) ** 2

    def _output_sizes(self):
        return [1] * self.n_features_in_


class _PositiveOnly(_Square):
    representation_name = "positive_only_reg"

    def transform(self, X):
        values = self._validate(X, reset=False)
        if np.any(values <= 0):
            raise ValueError("Positive input required")
        return np.log(values)


class _CatStringLength(BaseRepresentation):
    representation_name = "cat_reg"
    feature_kind = "categorical"

    def __init__(self, degree=1):
        self.degree = degree

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=object)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        check_is_fitted(self, "n_features_in_")
        X = np.asarray(X, dtype=object)
        return np.vectorize(lambda value: len(str(value)) * self.degree, otypes=[float])(X)

    def _output_sizes(self):
        return [1] * self.n_features_in_


class _SplitAtTarget(BaseRepresentation):
    """Optionally supervised: split at the median, or (target-aware) where ``y`` peaks."""

    representation_name = "split_reg"
    feature_kind = "numerical"
    supervision = "optional"

    def __init__(self, target_aware=True):
        self.target_aware = target_aware

    def fit(self, X, y=None):
        X = self._validate(X, reset=True)
        self.used_y_ = bool(self.target_aware and y is not None)
        self.threshold_ = X[np.argmax(np.asarray(y)), 0] if self.used_y_ else np.median(X[:, 0])
        return self

    def transform(self, X):
        check_is_fitted(self, "threshold_")
        return (self._validate(X, reset=False) > self.threshold_).astype(float)

    def _output_sizes(self):
        return [1] * self.n_features_in_


class _SplitAtTargetOffByDefault(_SplitAtTarget):
    def __init__(self, target_aware=False):
        super().__init__(target_aware=target_aware)


@pytest.mark.parametrize("cls", [_SplitAtTarget, _SplitAtTargetOffByDefault])
def test_register_optional_representation_follows_preprocessor_target_aware(cls):
    # Whatever the class default, the Preprocessor's target_aware decides whether
    # the representation uses y (no placement strategies are declared).
    register_representation("split_reg", cls)
    X = pd.DataFrame({"x": np.linspace(0.0, 1.0, 50)})
    y = np.sin(X["x"] * 6)
    for target_aware, placement in [(False, "uniform"), (True, "cart")]:
        pre = Preprocessor(numerical_method="split_reg", target_aware=target_aware, placement_strategy=placement)
        pre.fit(X, y)

        step = pre.column_transformer_.named_transformers_["num_x"].named_steps["split_reg"]
        assert step.target_aware is target_aware
        assert step.used_y_ is target_aware
        assert [record.uses_target for record in pre.get_feature_lineage()] == [target_aware]


def test_register_optional_representation_requires_target_aware_parameter():
    class _NoTargetAware(_Square):
        supervision = "optional"

    with pytest.raises(TypeError, match="target_aware"):
        register_representation("optional_reg", _NoTargetAware)
    with pytest.raises(TypeError, match="target_aware"):
        register_representation("optional_reg", _Square, supervision="optional")
    assert "optional_reg" not in registry.TRANSFORMER_REGISTRY


def test_register_makes_method_selectable_and_discoverable():
    register_representation("square_reg", _Square)
    assert "square_reg" in registry.NUMERICAL_METHODS
    assert "square_reg" in list_representations(feature_kind="numerical")


def test_register_end_to_end_through_preprocessor():
    register_representation("square_reg", _Square)
    X = pd.DataFrame({"a": np.linspace(0, 3, 12), "b": np.linspace(-2, 2, 12)})
    pre = Preprocessor(
        numerical_method="square_reg",
        categorical_method="none",
        target_aware=False,
        placement_strategy="uniform",
    )
    out = np.asarray(pre.fit_transform(X, return_array=True))
    assert out.shape == (12, 2)
    # The Preprocessor scales columns into [0, 1] before applying the method, so
    # the registered "square" method yields non-negative values bounded by 1.
    assert (out >= -1e-9).all()
    assert out.max() <= 1 + 1e-9


def test_registered_external_estimator_is_rejected_at_save_time():
    register_representation("square_reg", _Square)
    frame = pd.DataFrame({"value": np.linspace(0.0, 1.0, 12)})
    processor = Preprocessor(numerical_method="square_reg", target_aware=False, placement_strategy="uniform").fit(frame)
    expected = processor.transform(frame, return_array=True)

    with pytest.raises(PretabSerializationError, match=r"_Square.*Registration does not enable spec persistence"):
        processor.to_spec()

    np.testing.assert_array_equal(processor.transform(frame, return_array=True), expected)


def test_registered_positive_only_feature_info_matches_fitted_layout(monkeypatch):
    register_representation("positive_only_reg", _PositiveOnly)
    frame = pd.DataFrame({"value": [1.0, 2.0, 4.0, 8.0]})
    pre = Preprocessor(
        numerical_method="positive_only_reg",
        numerical_imputation=None,
        target_aware=False,
        placement_strategy="uniform",
    )
    pre.set_params(scaling=None)
    pre.fit(frame)
    expected = np.asarray(pre.transform(frame, return_array=True))
    expected_names = pre.get_feature_names_out()

    def reject_transform(*_args, **_kwargs):
        raise AssertionError("Feature inspection must not invoke transform")

    step = pre.column_transformer_.named_transformers_["num_value"].named_steps["positive_only_reg"]
    monkeypatch.setattr(step, "transform", reject_transform)

    numerical, categorical, embeddings = pre.get_feature_info(verbose=False)

    assert categorical == embeddings == {}
    assert numerical["value"]["dimension"] == pre.output_dims_["value"] == 1
    assert pre.total_output_dim_ == expected.shape[1] == len(expected_names) == 1


def test_register_categorical_updates_categorical_view():
    register_representation("cat_reg", _CatStringLength)
    assert "cat_reg" in registry.CATEGORICAL_METHODS
    assert "cat_reg" in list_representations(feature_kind="categorical")


@pytest.mark.parametrize("selection", ["categorical_method", "feature_preprocessing"])
def test_standalone_categorical_method_is_not_selectable_through_preprocessor(selection):
    """preprocessor_compatible=False was ignored for categorical methods: register_spec
    added every categorical spec to the whitelist, so categorical_method= fitted it."""
    from pretab.exceptions import InvalidParamError

    register_representation("cat_standalone", _CatStringLength, preprocessor_compatible=False)
    assert "cat_standalone" in registry.TRANSFORMER_REGISTRY
    assert "cat_standalone" not in registry.CATEGORICAL_METHODS
    assert "cat_standalone" in list_representations(feature_kind="categorical")
    X = pd.DataFrame({"city": ["Rome", "Berlin", "Oslo", "Paris"]})
    pre = Preprocessor(numerical_method="none", target_aware=False, placement_strategy="uniform")
    if selection == "categorical_method":
        pre.set_params(categorical_method="cat_standalone")
    else:
        pre.set_params(feature_preprocessing={"city": "cat_standalone"})
    with pytest.raises(InvalidParamError, match="cat_standalone"):
        pre.fit(X)


def test_overriding_a_categorical_method_as_standalone_removes_it_from_the_whitelist():
    register_representation("cat_reg", _CatStringLength)
    register_representation("cat_reg", _CatStringLength, preprocessor_compatible=False, override=True)
    assert "cat_reg" not in registry.CATEGORICAL_METHODS


def test_builtin_categorical_whitelist_holds_only_preprocessor_compatible_methods():
    expected = {
        name
        for name, spec in registry.TRANSFORMER_REGISTRY.items()
        if spec.is_categorical and spec.preprocessor_compatible
    }
    assert registry.CATEGORICAL_METHODS == expected


def test_register_categorical_end_to_end_through_preprocessor():
    register_representation("cat_reg", _CatStringLength, allowed_args=("degree",))
    X = pd.DataFrame({"city": ["Rome", "Berlin", "Oslo", "Paris"]})
    pre = Preprocessor(
        numerical_method="none",
        categorical_method="cat_reg",
        degree=2,
        target_aware=False,
        placement_strategy="uniform",
    )

    out = np.asarray(pre.fit_transform(X, return_array=True))

    np.testing.assert_array_equal(out[:, 0], [8.0, 12.0, 8.0, 10.0])
    pipeline = pre.column_transformer_.named_transformers_["cat_city"]
    assert isinstance(pipeline.named_steps["cat_reg"], _CatStringLength)
    assert pipeline.named_steps["cat_reg"].degree == 2


def test_registered_categorical_factory_accepts_resolved_family_options():
    register_representation("cat_reg", _CatStringLength, allowed_args=("degree",))
    parameters = Preprocessor(
        degree=2,
        feature_preprocessing={"city": {"method": "cat_reg", "degree": 5}},
    ).get_resolved_config()
    config = PreprocessorConfig.from_params(**{item.name: parameters[item.name] for item in fields(PreprocessorConfig)})
    resolved = config.representation_for("city", is_numerical=False)
    block = create_transformer("cat_reg", is_numerical=False, config=config, representation=resolved)
    result = block.fit_transform(np.array([["Rome"], ["Berlin"], ["Oslo"]], dtype=object))
    np.testing.assert_array_equal(result[:, 0], [20.0, 30.0, 20.0])
    assert resolved.params["degree"] == 5
    assert config.degree == 2


def test_duplicate_registration_requires_override():
    register_representation("square_reg", _Square)
    with pytest.raises(ValueError, match="already registered"):
        register_representation("square_reg", _Square)
    # override replaces without raising.
    register_representation("square_reg", _Square, override=True)


def test_register_validation_errors():
    with pytest.raises(ValueError, match="non-empty"):
        register_representation("", _Square)
    with pytest.raises(TypeError, match="cls must be a class"):
        register_representation("bad", _Square())
    with pytest.raises(ValueError, match="feature_kind"):
        register_representation("bad", _Square, feature_kind="ordinal")


def test_list_representations_capability_filters():
    assert list_representations(periodic=True) == ["fourier"]
    assert list_representations(sparse_output=True) == ["one-hot"]
    assert "ple" in list_representations(supervised=True)
    multivariate = list_representations(scope="multivariate")
    assert "tensorspline" in multivariate
    assert "fourier" not in multivariate
    categorical = list_representations(feature_kind="categorical")
    assert {"int", "one-hot"}.issubset(set(categorical))


def test_list_representations_include_optional_toggle():
    with_optional = list_representations(feature_kind="categorical")
    without_optional = list_representations(feature_kind="categorical", include_optional=False)
    assert "pretrained" in with_optional
    assert "pretrained" not in without_optional


def test_load_entry_point_representations_registers(monkeypatch):
    class _EpRep(BaseRepresentation):
        representation_name = "ep_square"
        feature_kind = "numerical"

        def fit(self, X, y=None):
            self._validate(X, reset=True)
            return self

        def transform(self, X):
            check_is_fitted(self, "n_features_in_")
            return np.asarray(self._validate(X, reset=False), dtype=float)

        def _output_sizes(self):
            return [1] * self.n_features_in_

    class _FakeEntryPoint:
        name = "ep_square_entry"

        def load(self):
            return _EpRep

    monkeypatch.setattr(importlib_metadata, "entry_points", lambda group=None: [_FakeEntryPoint()])
    loaded = load_entry_point_representations()
    assert loaded == ["ep_square"]
    assert "ep_square" in registry.TRANSFORMER_REGISTRY


def test_load_entry_point_representations_skips_broken(monkeypatch):
    class _BrokenEntryPoint:
        name = "broken_entry"

        def load(self):
            raise ImportError("boom")

    monkeypatch.setattr(importlib_metadata, "entry_points", lambda group=None: [_BrokenEntryPoint()])
    with pytest.warns(ConfigWarning, match="broken_entry"):
        loaded = load_entry_point_representations()
    assert loaded == []
