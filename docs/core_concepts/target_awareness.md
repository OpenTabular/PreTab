# Target awareness

Some representations place their bins, centers, or knots using the target `y`. Positioning
units where the target actually changes sharpens the representation, but it also reads labels
at `fit` time, which introduces a leakage risk if done carelessly. PreTab makes target usage
explicit and gives you leakage-safe tools. This page explains the contract.

## Which methods use the target

Every method declares how it uses `y` through three levels.

| Level       | Meaning                                       | Numerical methods                                                                                                                                        | Categorical methods                                   |
| ----------- | --------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------- |
| `forbidden` | Never uses the target                         | The scalers (`minmax`, `standardization`, `robust`, `quantile`, `box-cox`, `yeo-johnson`, `polynomial`), `custombin`, `fourier`, `pspline`               | `int`, `one-hot`, `onehot_from_ordinal`, `pretrained` |
| `optional`  | Uses the target only when `target_aware=True` | The feature maps (`rbf`, `relu`, `sigmoid`, `tanh`) and the freely-placed knot splines (`bspline`, `mspline`, `ispline`, `cubicspline`, `naturalspline`) | -                                                     |
| `required`  | Always places against the target              | `ple` (piecewise-linear encoding)                                                                                                                        | -                                                     |

```python
from pretab.transformers import PLETransformer

t = PLETransformer()
assert t.requires_y
assert t.is_supervised
```

```{warning}
A `required` method fitted without `y`, or with `target_aware=False`, raises a typed error
rather than silently producing an unsupervised result. Always pass `y` to a pipeline that
contains PLE.
```

Target-aware placement fits one decision tree or boosting model on a single target, so a
multi-output `y` of shape `(n_samples, k)` with `k > 1` raises `IncompatibleParamsError` for
`ple` and for an `optional` method with `target_aware=True`; a column vector of shape
`(n_samples, 1)` counts as a single target. With `target_aware=False` the `optional` methods
ignore `y`, so they also fit inside a multi-output pipeline. Explicit spline
`knot_locations` also ignore `y`, because no target-aware selector runs.

## The fitted-usage flag

After fitting, a transformer reports whether it actually consumed the target through
`uses_target_`. This is the ground truth for an individual fit, and it flows into the
[`RepresentationSpec`](outputs_and_inspection.md) so a serialized representation records
whether it was supervised. A B/M/I spline with explicit `knot_locations` reports `False` and
emits no `LeakageWarning`, even with `target_aware=True`, because no selector reads `y`.

```python
X = [[0.0], [1.0], [2.0]]
y = [0.1, 0.4, 1.2]
t = PLETransformer().fit(X, y)  # Emits LeakageWarning when run directly.
assert t.uses_target_
```

## Leakage safety

Fitting a supervised transformer on your full dataset and then evaluating on part of it leaks
target information and inflates scores. PreTab warns when it detects this pattern.

```{important}
`LeakageWarning` is a reminder, not a check of your data split. A supervised transformer
can warn when fitted directly with `y`. PreTab suppresses the warning inside a scikit-learn
`Pipeline`, `ColumnTransformer`, `Preprocessor`, or cross-fitting wrapper. That suppression
does not mean rows were held out: a pipeline fitted on the full dataset still sees the full
dataset. Split before fitting, or pass the entire pipeline to cross-validation.
```

The safe patterns are:

- Put the supervised transformer **inside a `Pipeline`**, so `cross_val_score` and
  `GridSearchCV` fit it on the training fold only.
- Use the `Preprocessor`, which fits its imputers and supervised expansions on the training
  data you pass to `fit`.
- Wrap it in a `CrossFittedTransformer` when you want out-of-fold training features.

## Cross-fitted features

Even inside a `Pipeline`, fitting a supervised transformer once on the full training set and
then using it to build the _training_ features for the same rows introduces a subtle leak:
each row's PLE bins were placed using its own target value. `CrossFittedTransformer` fixes
this for the training features specifically. It splits the training data into folds, fits a
fresh copy of the transformer on all folds _except_ one, and uses that copy to transform the
held-out fold, so every training row is transformed by a model that never saw its own target.
`transform` on genuinely new data (a validation or test set) instead uses one model fit on all
the training data, since there is no leakage risk there. Both return the same kind of output,
the one the wrapped transformer produces: a dense array of the same dtype, a sparse matrix in
the same format, or a pandas/Polars DataFrame. Fold outputs are restored to the input row
order. A pandas output keeps the input index when the wrapped transformer preserves it;
otherwise it uses a fresh row index.

`CrossFittedTransformer.fit_transform` requires matrix output. A wrapped `Preprocessor`
configured with `output_structure="blocks"` raises `IncompatibleParamsError`; use
`output_structure="matrix"` instead.
Each fold must return a 2D output with one row per held-out sample, a fixed width, and, for
DataFrames, the same column labels in the same order as the all-data fit.

`output_format="dense"` makes block values dense; it does not turn a block dictionary into
a matrix. DeepTab's preprocessing factory requests dense blocks, so a preprocessor built by
that factory cannot be wrapped unchanged to produce cross-fitted training features.

Calling `fit(X, y).transform(X)` is not an out-of-fold workaround: it uses the estimator fit
on all training rows, even when ordinary block transformation succeeds. Use `fit_transform`
for out-of-fold training features and `transform` for genuinely new rows.

A wrapped `Preprocessor` is not refit from scratch on each fold: every fold reuses its all-data
fit and refits only the target-aware representations and subsequent pipeline steps. Column
types, target-free blocks and their category vocabularies, imputers, scalers before the
representation, and missing-indicator branches are shared. Target-free values match `transform` exactly;
target-aware values can differ because they exclude the held-out targets.

Missing indicators stay as raw columns next to the representation; they are not expanded into
basis functions and do not disappear when a fold's training rows contain no missing values.
Each refitted block must still retain its all-data output width. If a representation's
data-dependent sizing changes that width, cross-fitting raises an error instead of mixing
incompatible feature layouts.

```python
import numpy as np

from pretab import CrossFittedTransformer
from pretab.transformers import PLETransformer

rng = np.random.default_rng(0)
x_train = rng.uniform(-3.0, 3.0, size=(200, 1))
y_train = rng.normal(size=200)

# Naive: one PLE fit on all the training data, then used to transform that same data.
naive = PLETransformer(output_dim=10, random_state=0).fit(x_train, y_train).transform(x_train)

# Cross-fitted: each row is transformed by a model that did not see its own target.
cf = CrossFittedTransformer(PLETransformer(output_dim=10, random_state=0), n_folds=5, random_state=0)
out_of_fold = cf.fit_transform(x_train, y_train)

changed = (~np.all(naive == out_of_fold, axis=1)).sum()
changed, len(x_train)
```

```text
(193, 200)
```

193 of the 200 training rows get different feature values once out-of-fold cross-fitting is
used, which is the leakage `CrossFittedTransformer` removes: the naive version handed a
downstream model features that were partly informed by the very target it is trying to
predict.

```{tip}
Use `CrossFittedTransformer` when you need the **training features themselves** to be
computed without each row's own target, for example to feed a second-stage model. To evaluate
that model, still use a separate validation or test set, or put the entire workflow inside
cross-validation. A supervised transformer inside a `Pipeline` passed to `cross_val_score`
or `GridSearchCV` is refit on each training fold before the held-out fold is scored.
```

The fitted spec records `cross_fitted=True` and the number of folds, so the choice is
visible and serializable.

`CrossFittedTransformer` can also wrap a `Preprocessor`, `ColumnTransformer`, or
`Pipeline`. Pandas DataFrames keep their column names, dtypes, and index labels when
passed to the wrapped estimator; each fold is selected by row position. Polars
DataFrames are converted once to pandas before selecting folds, so nullable column
dtypes remain consistent. Other array-like inputs retain the NumPy conversion, with
one-dimensional input treated as a single column.

```{note}
Cross-fitting matters most for strongly supervised encodings such as PLE, where the target
directly determines the bins. For unsupervised methods it is unnecessary.
```

## Searching over representations

Choosing a numerical method by comparing validation scores is itself a form of model
selection, and doing it carelessly (for example scoring each candidate on the same data used
to fit it) leaks information the same way an unguarded supervised transformer does.
`RepresentationSearchCV` cross-validates a downstream estimator over a set of candidate
`numerical_method` values, refits the best one on all the data, and keeps every candidate's
scoring honest by fitting a fresh `Preprocessor` per fold. With a classifier as the estimator,
every `Preprocessor` uses `task="classification"`, so target-aware methods place against the
class labels; a `task` set in `preprocessor_params` takes precedence. The candidate names are
checked when `fit` starts, so a misspelled method raises before any candidate is
cross-validated.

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
assert search.best_method_ == max(search.cv_results_, key=search.cv_results_.get)
{method: round(score, 3) for method, score in search.cv_results_.items()}
search.best_method_
```

```text
{'minmax': 0.636, 'ple': 0.949, 'bspline': 0.976, 'rbf': 0.841}
'bspline'
```

`bspline` had the highest mean validation score for this sine-shaped signal. The selected
preprocessor and estimator are refit on all the training data, so you can call
`search.predict(X_new)` on new rows.

When several rows belong to the same unit, such as repeated measurements of one patient, a
row-level split validates each candidate on units it has already seen in training. Pass a
group splitter as `cv` and the group labels to `fit`, so no group is on both sides of a
train/validation split:

```python
from sklearn.model_selection import GroupKFold

patient_id = np.repeat(np.arange(30), 10)  # 30 patients with 10 rows each

search = RepresentationSearchCV(Ridge(), methods=["minmax", "bspline"], cv=GroupKFold(5))
search.fit(X, y, groups=patient_id)
```

Any other keyword argument to `fit`, such as `sample_weight`, is passed to the estimator's
`fit` on every fold (restricted to that fold's training rows) and on the final refit. The
`Preprocessor` and the scorer do not see it, so placement and validation scores are
unweighted.

The search takes the estimator type of the estimator it wraps. Around a classifier it is a
classifier itself and delegates `classes_`, `predict_proba`, `predict_log_proba` and
`decision_function` (whichever the estimator provides) to the refit `best_estimator_`. It can
therefore be evaluated as a whole in an outer, stratified cross-validation, for example with
`cross_val_score(search, X, y_class, scoring="roc_auc")`.

```{note}
This is deliberately narrow: it only searches the single `numerical_method` axis with one
global method for every numerical column, not a per-column `feature_preprocessing` search.
Use it to answer "which single method suits this dataset" before committing to a
`Preprocessor` configuration, not as a general hyperparameter search.
```

See the [target-aware classification tutorial](../tutorials/target_aware_classification.md)
for an end-to-end, leakage-safe evaluation.

## Where to go next

- [Resolution and placement](resolution_and_placement.md) for the placement strategies.
- [Reproducibility](reproducibility.md) for how supervised state is recorded and serialized.
- [Leakage-safe classification](../tutorials/target_aware_classification.md) for a worked
  example.
