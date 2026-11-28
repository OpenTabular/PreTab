<div align="center">
  <img src="https://raw.githubusercontent.com/OpenTabular/PreTab/main/docs/logo/pretab-logo.png" width="900" />

[![PyPI](https://img.shields.io/pypi/v/pretab)](https://pypi.org/project/pretab)
![PyPI - Downloads](https://img.shields.io/pypi/dm/pretab)
[![Python](https://img.shields.io/pypi/pyversions/pretab)](https://pypi.org/project/pretab)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://github.com/OpenTabular/PreTab/blob/main/LICENSE)
[![docs build](https://readthedocs.org/projects/pretab/badge/?version=latest)](https://pretab.readthedocs.io/en/latest/?badge=latest)
[![docs](https://img.shields.io/badge/docs-latest-blue)](https://pretab.readthedocs.io/en/latest/)
[![contributions welcome](https://img.shields.io/badge/contributions-welcome-brightgreen.svg?style=flat)](https://github.com/OpenTabular/PreTab/issues)

[📘 Documentation](https://pretab.readthedocs.io) |
[🚀 Getting Started](https://pretab.readthedocs.io/en/latest/getting_started/quickstart.html) |
[📖 Representations](https://pretab.readthedocs.io/en/latest/representations/overview.html) |
[🤔 Report Issues](https://github.com/OpenTabular/PreTab/issues)

</div>

# PreTab: Tabular Preprocessing Made Simple

**PreTab** is a modular, scikit-learn compatible representation and preprocessing library
for tabular data. A single `Preprocessor` detects numerical and categorical columns and
turns them into model-ready features. Choose representations for individual columns or
build a joint spline basis for a group of numerical columns. PreTab also provides
standalone transformers that compose with scikit-learn components in `Pipeline` and
`ColumnTransformer`.

Fitted preprocessors report which inputs produced each output column. PreTab warns when
supervised transformers are fitted outside a pipeline or cross-validation context. Supported
fitted state can be exported to a versioned JSON spec for restoration in the same environment.
Load specs only from trusted sources. You can also register your own representations.

See [What's new in PreTab 1.1](https://pretab.readthedocs.io/en/latest/getting_started/overview.html#whats-new-in-pretab-1-1)
for release highlights and upgrade guidance.

## Why PreTab?

- **Familiar interface.** A scikit-learn `fit`/`transform`/`fit_transform` API that drops
  into existing pipelines and works with `pandas.DataFrame`, `polars.DataFrame` and
  `numpy.ndarray` inputs.
- **Automatic feature handling.** Feature-type detection and per-feature strategies let you
  describe intent once instead of wiring transformers by hand.
- **Beyond scaling.** Spline bases, neural basis maps, piecewise-linear encoding, and
  kernel approximations turn raw numerical columns into expressive representations.
- **Categoricals done right.** Ordinal and one-hot encoding and pretrained language
  embeddings cover both low- and high-cardinality columns.
- **Self-describing and reproducible.** Fitted preprocessors expose per-column feature
  lineage. Supported built-in state serializes to a versioned spec with a stable fingerprint
  for reproduction in the same environment.
- **Explicit target usage.** Supervised representations declare their target usage and
  warn when fit outside a controlled context, with a cross-fitting wrapper for out-of-fold
  training features.
- **Composable and extensible.** Use standalone transformers in a scikit-learn pipeline,
  or register your own representation for use with `Preprocessor`.

> **Tip:** See
> [how this compares to scikit-learn's own preprocessing transformers](https://pretab.readthedocs.io/en/latest/getting_started/overview.html#how-this-compares-to-scikit-learns-preprocessing-transformers)
> for what each one adds where scope overlaps.

## 🏃 Quickstart

```python
import numpy as np
import pandas as pd

from pretab import Preprocessor

rng = np.random.default_rng(0)
df = pd.DataFrame({
  "age": rng.integers(18, 65, size=100),
  "income": rng.normal(60_000, 15_000, size=100).astype(int),
  "city": rng.choice(["Berlin", "Munich", "Hamburg"], size=100),
  "experience": rng.integers(0, 40, size=100),
})
y = rng.standard_normal(100)

# Global strategies: PLE for numerics, integer codes for categoricals
preprocessor = Preprocessor(numerical_method="ple", categorical_method="int", task="regression")

X = preprocessor.fit_transform(df, y)   # single stacked array, one row per sample

print(X.shape)
# (100, 22)
```

> **Note:** PreTab accepts a `pandas.DataFrame`, a `polars.DataFrame` or a `numpy.ndarray` and
> infers numerical versus categorical columns either way.

> **Tip:** Swap the global methods for a `feature_preprocessing` map, for example
> `{"age": "ple", "income": "rbf", "city": "one-hot"}`, and PreTab fits each column with its
> own strategy in a single pass. See [Usage](#usage) for a full example.

## Available Transformers

PreTab groups its transformers by representation taxonomy. Each one follows the standard
`fit` / `transform` API and is importable from `pretab.transformers` (the stable, flat public
import); advanced users can also reach them through the namespace shown per table
(`pretab.expansion.spline`, `pretab.expansion.functional`, and so on).

### Spline expansions

| Transformer                        | Basis                                | Best for                                                      |
| ---------------------------------- | ------------------------------------ | ------------------------------------------------------------- |
| `BSplineTransformer`               | B-spline basis                       | General-purpose smooth nonlinearity                           |
| `MSplineTransformer`               | Non-negative B-spline basis          | Density-like, non-negative bases                              |
| `ISplineTransformer`               | Monotone integrated spline           | Monotone effects when downstream coefficients are constrained |
| `CubicRegressionSplineTransformer` | Cubic regression spline              | GAM-style additive smooth terms                               |
| `NaturalCubicSplineTransformer`    | Natural cubic spline                 | Smooth effects with linear tails                              |
| `PSplineTransformer`               | Penalized B-spline                   | Smoothness via a difference penalty                           |
| `TensorProductSplineTransformer`   | Tensor-product spline (multivariate) | Smooth interactions across 2+ features                        |
| `ThinPlateSplineTransformer`       | Thin-plate spline (multivariate)     | Smooth surfaces across 2+ features                            |

### Functional expansions

| Transformer                   | Basis                  | Best for                             |
| ----------------------------- | ---------------------- | ------------------------------------ |
| `RBFExpansionTransformer`     | Radial basis functions | Localized, kernel-like features      |
| `ReLUExpansionTransformer`    | ReLU basis             | Piecewise-linear neural features     |
| `SigmoidExpansionTransformer` | Sigmoid basis          | Smooth saturating features           |
| `TanhExpansionTransformer`    | Tanh basis             | Zero-centered saturating features    |
| `FourierFeatureTransformer`   | Sine/cosine basis      | Periodic or cyclic numerical effects |

### Kernel approximation

| Transformer                        | Basis                                  | Best for                            |
| ---------------------------------- | -------------------------------------- | ----------------------------------- |
| `RandomFourierFeaturesTransformer` | Random Fourier features (multivariate) | Scalable RBF-kernel approximation   |
| `NystroemFeaturesTransformer`      | Nystroem kernel map (multivariate)     | Landmark-based kernel approximation |

### Numerical encoding

| Transformer                   | Method                                     | Best for                               |
| ----------------------------- | ------------------------------------------ | -------------------------------------- |
| `PLETransformer`              | Piecewise-linear encoding (supervised)     | Strong numerical encoding for models   |
| `NumericBinningTransformer`   | Uniform/quantile binning or explicit edges | Discretizing numerical columns         |
| `PeriodicEncodingTransformer` | Sine/cosine cyclic encoding                | Values that wrap around a known period |

### Categorical encoding and embeddings

| Transformer                    | Method                         | Best for                           |
| ------------------------------ | ------------------------------ | ---------------------------------- |
| `ContinuousOrdinalTransformer` | Integer (ordinal) encoding     | Compact codes for categoricals     |
| `LanguageEmbeddingTransformer` | Pretrained language embeddings | High-cardinality, semantic columns |

> **Warning:** `OneHotFromOrdinalTransformer` is deprecated. Use
> `categorical_method="one-hot"` (backed by `sklearn.preprocessing.OneHotEncoder`) instead.

> **Note:** Use short names such as `"ple"`, `"rbf"`, `"one-hot"`, and `"pretrained"` for
> per-column strategies. Use [feature groups](https://pretab.readthedocs.io/en/latest/tutorials/multivariate_features.html)
> for `"tensorspline"` and `"tprs"`. Random Fourier features and Nyström are standalone
> transformers. See the [comparison table](https://pretab.readthedocs.io/en/latest/representations/comparison_table.html)
> for which methods work with `Preprocessor`.

## 📚 Documentation

**Full documentation:** [pretab.readthedocs.io](https://pretab.readthedocs.io)

### Quick Links

- **[Getting Started](https://pretab.readthedocs.io/en/latest/getting_started/installation.html)**: Installation and quickstart
- **[Core Concepts](https://pretab.readthedocs.io/en/latest/core_concepts/feature_representation.html)**: Configuration, resolution, target awareness, reproducibility
- **[Representations](https://pretab.readthedocs.io/en/latest/representations/overview.html)**: The full method catalogue and how to choose one
- **[Tutorials](https://pretab.readthedocs.io/en/latest/tutorials/nonlinear_regression.html)**: Worked, end-to-end examples
- **[API Reference](https://pretab.readthedocs.io/en/latest/api/index.html)**: The `Preprocessor` and every transformer
- **[Developer Guide](https://pretab.readthedocs.io/en/latest/developer_guide/contributing.html)**: Contributing, testing, and releases

## 🛠️ Installation

**Basic installation:**

```bash
pip install pretab
```

**With optional extras:**

```bash
pip install "pretab[embeddings]"   # adds sentence-transformers, for the `pretrained` strategy
pip install "pretab[lightgbm]"     # adds lightgbm, for placement_strategy="lightgbm"
pip install "pretab[polars]"       # adds Polars for eager DataFrame input
pip install "pretab[all]"          # all three extras
```

> **Note:** The core install has no heavy dependencies. Each extra is opt-in and only
> needed if you use the corresponding strategy. PreTab 1.1 requires Python 3.11 to 3.13.
> Python 3.10 users must stay on `pretab<1.1`; see the
> [migration guidance](docs/getting_started/installation.md#python-310-migration).

**From source:**

```bash
git clone https://github.com/OpenTabular/PreTab
cd PreTab
poetry install
```

## Usage

### The Preprocessor

The `Preprocessor` is the high-level entry point. Set a global strategy per feature type,
or override individual columns with `feature_preprocessing`.

```python
from pretab import Preprocessor

# Per-feature configuration overrides the global defaults
preprocessor = Preprocessor(
    feature_preprocessing={
        "age": "ple",
        "income": "rbf",
        "experience": {"method": "quantile", "params": {"n_quantiles": len(df)}},
        "city": "one-hot",
    },
    task="regression",
)

X_array = preprocessor.fit_transform(df, y)
X_dict = preprocessor.transform(df, return_array=False)

assert X_array.shape == (100, 18)
assert X_dict["cat_city"].shape == (100, 3)
assert len(preprocessor.get_feature_lineage()) == X_array.shape[1]
```

The three cities produce three one-hot columns. `get_feature_lineage()` maps each output
column back to its source feature and representation.

> **Note:** `transform` returns a single stacked array by default, so a `Preprocessor` drops
> straight into a plain `sklearn.pipeline.Pipeline`. Pass `output_structure="blocks"` (or
> `return_array=False` for a single call) for a dictionary of feature blocks. Keys use
> `num_` and `cat_` for individual features and `group_` for joint representations.

### Standalone transformers

Each transformer works on its own and composes with any sklearn estimator.

```python
import numpy as np

from pretab.transformers import PLETransformer

x = np.random.randn(100, 1)
y = np.random.randn(100, 1)

x_ple = PLETransformer(output_dim=15, task="regression").fit_transform(x, y)
assert x_ple.shape[1] == 15
```

> **Important:** `PLETransformer` is supervised. It uses the target `y` during `fit` to
> place its bin edges and raises if you omit it, so always pass `y` when fitting it directly.

### Inside an sklearn Pipeline

Because every transformer follows the sklearn API, you can drop them into a `Pipeline` or
`ColumnTransformer`.

```python
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline

from pretab.transformers import NaturalCubicSplineTransformer, RBFExpansionTransformer

features = ColumnTransformer([
    ("age", NaturalCubicSplineTransformer(output_dim=10), ["age"]),
    ("income", RBFExpansionTransformer(), ["income"]),
])

model = Pipeline([("features", features), ("ridge", Ridge())])
model.fit(df[["age", "income"]], y)
```

### Spline penalty matrices

Spline transformers expose their penalty matrix for penalized (smoothing) models.

```python
import numpy as np

from pretab.transformers import NaturalCubicSplineTransformer

x = np.random.randn(100, 1)

spline = NaturalCubicSplineTransformer(output_dim=10)
x_spline = spline.fit_transform(x)
penalty = spline.get_penalty_matrix()   # (output_dim, output_dim) smoothing penalty
```

## Advanced Features

### Presets

`preset` sets `numerical_method`, `categorical_method`, and the output width in one call,
so you can start from a sensible default instead of choosing every parameter by hand.

```python
Preprocessor(preset="standard")   # bspline (regression) / ple (classification), int codes, output_dim=7
Preprocessor(preset="expanded")   # same numerical method, one-hot codes, output_dim=10
Preprocessor(preset="adaptive")   # same numerical method, int codes, adaptive width in [7, 15]
```

> **Note:** Every preset resolves `numerical_method` from `task`: `"bspline"` for regression,
> `"ple"` for classification. Any parameter you also pass explicitly overrides the preset's
> value for that parameter.

### Automatic feature-type detection

By default PreTab inspects each column and classifies it as numerical or categorical.
String, object and boolean columns are treated as categorical, low-cardinality integer
columns are categorical, and integer columns with enough distinct values stay numerical.
A boolean column is encoded like any other binary categorical column, with the categories
`False` and `True`. Tune the behavior with `cat_cutoff` and `treat_all_integers_as_numerical`.

```python
preprocessor = Preprocessor(
    treat_all_integers_as_numerical=False,
    cat_cutoff=0.03,
)
```

### Language embeddings for categoricals

The `pretrained` strategy encodes categorical values with a sentence-transformer, which
helps with high-cardinality or semantically rich columns.

```python
preprocessor = Preprocessor(
    feature_preprocessing={"job_title": "pretrained"},
)
```

> **Note:** Install with `pip install "pretab[embeddings]"` before using the `pretrained`
> strategy.

### Numeric binning

`NumericBinningTransformer` (selected as `"custombin"`) discretizes a numerical column into
uniformly- or quantile-spaced bins, with `ordinal`, `onehot`, or `soft` output encodings.

```python
preprocessor = Preprocessor(
    numerical_method="custombin",
    output_dim=32,
)
```

### Feature lineage and inspection

Every fitted `Preprocessor` can explain itself. `get_feature_info` summarizes the resolved
per-column pipeline, and `get_feature_lineage` maps every output column back to its source
feature, representation family, and component.

```python
preprocessor.fit(df, y)
preprocessor.get_feature_info(verbose=True)      # resolved strategies, widths, categories
lineage = preprocessor.get_feature_lineage()     # one record per output column
```

> **Tip:** Pass `verbose=1` (or higher) to `Preprocessor` for fit-time logging through the
> shared `"pretab"` logger, including a one-line summary of the resolved method(s) per
> feature kind. See
> [Outputs and inspection](https://pretab.readthedocs.io/en/latest/core_concepts/outputs_and_inspection.html#fit-time-logging)
> for the full level reference.

### Leakage-safe supervised representations

Methods like `PLETransformer` place their bins using the target. PreTab warns when a
supervised transformer is fit outside a `Pipeline` or cross-validation context, and ships a
cross-fitting wrapper that produces out-of-fold training features.

```python
from pretab import CrossFittedTransformer
from pretab.transformers import PLETransformer

x_train = df[["age"]].to_numpy()
y_train = y.ravel()
cf = CrossFittedTransformer(PLETransformer(), n_folds=5, random_state=0)
X_train_features = cf.fit_transform(x_train, y_train)   # out-of-fold, leakage-free
```

> **Warning:** Fitting a supervised transformer on the same rows you later evaluate on
> leaks target information into the features. `CrossFittedTransformer` removes that leakage
> from the training features themselves; inside a `Pipeline`, cross-validation already
> keeps each fold's fit confined to its training data.

### Choosing a representation with cross-validation

`RepresentationSearchCV` cross-validates a downstream estimator over a set of candidate
`numerical_method` values and refits the best one on all the data, keeping every candidate's
scoring honest by fitting a fresh `Preprocessor` per fold.

```python
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from pretab import RepresentationSearchCV

rng = np.random.default_rng(0)
X = pd.DataFrame({"x": rng.uniform(-3, 3, size=300)})
y = np.sin(X["x"]) + rng.normal(0, 0.1, size=300)

search = RepresentationSearchCV(
    estimator=Ridge(),
    methods=["minmax", "ple", "bspline", "rbf"],
    cv=5,
    random_state=0,
)
search.fit(X, y)
search.best_method_
# 'bspline'
```

> **Note:** This searches only the single `numerical_method` axis with one global method for
> every numerical column, not a per-column `feature_preprocessing` search. See
> [Target awareness](https://pretab.readthedocs.io/en/latest/core_concepts/target_awareness.html#searching-over-representations)
> for the full explanation.

### Serialization and reproducibility

A supported fitted preprocessor serializes to a versioned JSON spec and reports a stable
fingerprint for tracking what was fitted. Load specs only from trusted sources and restore
them with the same library versions; see the
[serialization contract](https://pretab.readthedocs.io/en/latest/core_concepts/reproducibility.html).

```python
preprocessor.to_spec("representation.json")
restored = Preprocessor.from_spec("representation.json")

preprocessor.fingerprint_          # stable sha256 hash of the fitted representation
```

### Extending PreTab

Add your own representation by subclassing `BaseRepresentation`, then register it so it
behaves like a built-in, selectable via `Preprocessor(numerical_method=...)`.

```python
from pretab import BaseRepresentation, register_representation

class MyRepresentation(BaseRepresentation):
    representation_name = "my_representation"
    feature_kind = "numerical"
    scope = "univariate"
    supervision = "unsupervised"
    # implement fit / transform / _output_sizes

register_representation("my_representation", MyRepresentation)
```

> **Tip:** See the
> [custom representation tutorial](https://pretab.readthedocs.io/en/latest/tutorials/custom_representation.html)
> for a complete, runnable example.

## Citation

If you use PreTab’s B-spline, M-spline, or I-spline encodings in your research, please cite
[our study of spline-based numerical encodings for tabular deep learning](https://openreview.net/forum?id=str7wQt9Qc).
The study also evaluates an adaptive variant of piecewise-linear encoding (PLE). For the
original PLE method for tabular deep learning, cite
[Gorishniy et al. (2022)](https://papers.nips.cc/paper_files/paper/2022/hash/9e9f0ffc3d836836ca96cbf8fe14b105-Abstract-Conference.html).

```bibtex
@article{kumar2026from,
  title   = {From Uniform to Learned Knots: A Study of Spline-Based Numerical Encodings for Tabular Deep Learning},
  author  = {Manish Kumar and Anton Frederik Thielmann and Christoph Weisser and Benjamin S{\"a}fken},
  journal = {Transactions on Machine Learning Research},
  issn    = {2835-8856},
  year    = {2026},
  url     = {https://openreview.net/forum?id=str7wQt9Qc}
}
```

## 📄 License

PreTab is licensed under the MIT License. See [LICENSE](./LICENSE) for details.

## 🤝 Contributing

Contributions are welcome, whether you are fixing bugs, adding transformers, or improving
the docs. Clone the repository and install it in editable mode as shown in the Installation
section above, then see the
[Contributing Guide](https://pretab.readthedocs.io/en/latest/developer_guide/contributing.html)
and our
[Code of Conduct](https://github.com/OpenTabular/PreTab/blob/main/CODE_OF_CONDUCT.md).

## 📞 Support

- **Issues:** [GitHub Issues](https://github.com/OpenTabular/PreTab/issues)
- **Discussions:** [GitHub Discussions](https://github.com/OpenTabular/PreTab/discussions)
- **Security:** see [SECURITY.md](./SECURITY.md) for how to report a vulnerability privately.
