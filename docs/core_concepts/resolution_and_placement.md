# Resolution and placement

Two questions define any basis expansion: _how many_ units to use, and _where_ to put them.
PreTab keeps these separate on purpose. Resolution answers "how many" (the output width), and
placement answers "where" (the knots, centers, or bin edges). This page explains both and how
they combine.

## Resolution: the `output_dim` width

`output_dim` controls capacity for methods that support it. With fixed sizing it requests
the number of basis functions or centers per input feature, excluding any optional bias
column. For PLE it sets a maximum number of bins; the fitted width can be smaller. A wider
representation can capture finer structure but uses more columns and can increase overfitting.

```{note}
`Preprocessor` inherits its global `output_dim` (default `7`) for methods that accept it,
unless a per-feature request supplies a width. Methods without a width parameter, such as
`minmax`, ignore it. A standalone transformer uses its own default when no width is supplied.
```

```{warning}
For numeric binning (`custombin`), `output_dim` sets the number of *bins*,
but with the default `encode="ordinal"` each input feature still emits a single output
column holding the bin index. Pass `encode="onehot"` or `encode="soft"` if you want
`output_dim` to also control the output width.
```

### Spline width has a floor

For B-, M-, and I-splines, `Preprocessor` clamps a fixed `output_dim` to `[5, 50]`
and warns when it adjusts the request. For example, with `numerical_method="bspline"`,
`target_aware=False`, and `placement_strategy="uniform"`, a request for `output_dim=4`
fits five basis columns for one numerical feature. A standalone
`BSplineTransformer(output_dim=4)` fits four at the default cubic degree.
Standalone spline transformers do not apply this clamp; a width below the family's
minimum raises an error.

| Family                            | Minimum width (floor)                             |
| --------------------------------- | ------------------------------------------------- |
| B, M, I, P-spline, tensor-product | `degree + 1` (so `4` at the default cubic degree) |
| Cubic regression spline           | `3` (three polynomial terms plus interior knots)  |
| Natural cubic spline              | `2` (places `output_dim + 1` knots)               |
| Feature maps, PLE, binning        | `1`                                               |

```{warning}
For the tensor-product spline the width grows as the **product** across marginal dimensions.
A 2-D input with `output_dim=4` already produces `4 x 4 = 16` columns, so raise it in small
steps and watch the total column count.
```

## Adaptive sizing

For supported methods, `adaptive=True` lets fitting adjust the per-feature width. The
`min_output_dim` and `max_output_dim` settings specify the requested bounds. How they are used
depends on the method and placement path:

- **Supervised search.** Two explicit bounds define the search window. An unset bound can
  fall back to `output_dim`, which must still be valid for the method even when both bounds
  are set. PLE always uses the target and does not take a `target_aware` flag.
- **Target-free placement.** B-, M-, and I-splines start from `output_dim` and adjust the
  unsupervised knots toward the bounds. With bounds `[4, 6]`, a target-free B-spline can
  keep a requested width of 5 or reduce a requested width of 12 to 6. Other methods, such
  as RBF and natural cubic splines, keep their ordinary sizing on the target-free path.

```{note}
B-, M-, and I-splines can fit fewer columns than `min_output_dim` when there are too few
distinct input values for the requested knots. Use `output_dims_` or `total_output_dim_`
after fitting a `Preprocessor` to size a downstream model.
```

```python
from pretab import Preprocessor

pre = Preprocessor(
    numerical_method="rbf",
  target_aware=True,
  placement_strategy="cart",
    adaptive=True,
    min_output_dim=4,
    max_output_dim=12,
)
```

See the [adaptive resolution tutorial](../tutorials/adaptive_resolution.md) for a worked
example.

## Placement: where the units go

Placement decides the actual positions of the basis units. PreTab centralizes this in one
placement subsystem so no transformer re-implements it, and it is driven by two parameters.

`target_aware`
: Whether placement uses the target `y`.

`placement_strategy`
: How the positions are chosen. Valid values depend on `target_aware`.

| `target_aware` | Allowed `placement_strategy` | Meaning                                                                           |
| -------------- | ---------------------------- | --------------------------------------------------------------------------------- |
| `False`        | `"uniform"`                  | Evenly spaced across the observed range.                                          |
| `False`        | `"quantile"`                 | Spaced by data density, more units where data is dense.                           |
| `True`         | `"cart"`                     | Split points from a per-feature decision tree fit against `y`.                    |
| `True`         | `"lightgbm"`                 | Split points aggregated from gradient-boosted trees (needs the `lightgbm` extra). |

On tied data, such as a zero-inflated, top-coded or low-cardinality feature, several quantiles
coincide or fall on the range boundary. The spline families keep their interior knots unique
and strictly inside the observed range, topping a short set up with evenly spaced interior
points, so no basis function collapses to a point and leaves a dead column. The feature maps
(RBF, ReLU, sigmoid, tanh) likewise keep their `"quantile"` centers distinct: the range endpoints
are kept once and the rest is topped up with strictly interior points, so no output column is
duplicated.

```{warning}
The unsupervised and target-aware rows are mutually exclusive. Combining them, for example
`target_aware=True` with `placement_strategy="quantile"`, raises an error.
`Preprocessor.placement_strategy` defaults to `"cart"` (paired with `target_aware=True`), so
switching to `target_aware=False` also means passing `placement_strategy="uniform"` or
`"quantile"` explicitly, otherwise the mismatched default raises an error.
```

Target-aware placement is a supervised decision and carries leakage considerations. See
[Target awareness](target_awareness.md).

## Choose a task and validate the target

Set `task="classification"` when `y` contains class labels, such as whether a home sold.
Use `task="regression"` for numeric outcomes such as sale prices. `Preprocessor` defaults
to regression and never infers the task from `y`.

Use `task_validation` to catch a clear mismatch before fitting the target-aware representation:

- `"off"` (default) skips the consistency check. Use it to preserve existing behavior or
  silence this diagnostic for an intentional configuration.
- `"warn"` emits a `ConfigWarning` and lets fitting proceed. The estimator may still reject
  the target, and a Python warnings-as-errors filter can stop the fit at the warning.
- `"raise"` stops the fit with `InvalidParamError`. Use it when a clear mismatch should
  fail the pipeline.

The check reads a NumPy array, a list, a pandas Series or DataFrame column, or a polars
Series. It skips targets it cannot classify unambiguously, such as ones with missing values.

For example, a classifier for sale status should receive class labels, not sale prices:

```python
import numpy as np
import pandas as pd

from pretab import Preprocessor
from pretab.exceptions import InvalidParamError

homes = pd.DataFrame({"listing_views": np.arange(32)})
sale_status = np.where(homes["listing_views"] >= 16, "sold", "not sold")
sale_price = np.linspace(120_000.25, 450_000.75, len(homes))

pre = Preprocessor(
    numerical_method="rbf", output_dim=3, task="classification", task_validation="raise"
)
try:
    pre.fit(homes, sale_price)
except InvalidParamError as error:
    assert "target type 'continuous'" in str(error)
else:
    raise AssertionError("Expected the classifier's continuous target to be rejected")

pre.fit(homes, sale_status)
```

The check also catches nonnumeric class labels used for target-aware regression. It does not
apply to representations that ignore `y`. Missing, multilabel, and other multi-output targets
are left to the usual input checks. Silence does not mean a target shape is supported.

```{note}
Few distinct integer values do not tell you which task to use. Daily order counts of `0`,
`1`, and `2` can be regression outcomes, while the same values can label three classes.
The diagnostic leaves both interpretations open. Numeric-looking strings can also be
ambiguous. It does not rewrite `y` or the configured task.
```

`RepresentationSearchCV` defaults its preprocessing task to classification when the
downstream estimator is a classifier and no `task` was passed in `preprocessor_params`.
An explicitly supplied preprocessing task takes precedence. Set `task_validation` on
the search and in `preprocessor_params` independently:

```python
from sklearn.linear_model import LogisticRegression

from pretab import RepresentationSearchCV

search = RepresentationSearchCV(
    LogisticRegression(),
    methods=["rbf"],
    cv=3,
    preprocessor_params={"output_dim": 3, "task_validation": "raise"},
    task_validation="raise",
).fit(homes, sale_status)
assert search.best_preprocessor_.task == "classification"
```

`CrossFittedTransformer` also accepts `task_validation` for its own task, which determines
the splitter. Turning the check off on a wrapper does not turn off its inner estimator's
policy. It also does not disable task-string validation or leakage warnings. A consistency
check answers whether the target fits the task; it does not prevent leakage. Use a pipeline
or cross-fitting to keep target-aware preprocessing within the training data for each split.

## Resolution and placement are independent

Keeping the two axes separate is what makes the system predictable. You choose a width
(resolution) and, separately, a rule for positions (placement). The same `"quantile"`
placement works at width `5` or width `20`; the same width works with uniform or
target-aware placement. Not every method honours every strategy: the penalized P-spline
assumes a regular geometry and is `"uniform"` only, PLE always places against the target, and
the thin-plate spline uses landmark points rather than ordinary knots. These per-method rules
are enforced from the capability registry, so an invalid request fails loudly.

## Method-specific placement rules

| Method                                   | Placement behaviour                                                            |
| ---------------------------------------- | ------------------------------------------------------------------------------ |
| PLE                                      | Target-aware always (`"cart"` or `"lightgbm"`).                                |
| P-spline                                 | `"uniform"` only, unsupervised (the difference penalty assumes regular knots). |
| Feature maps, freely-placed knot splines | Any of the four strategies.                                                    |
| Thin-plate spline                        | Landmark points (k-means), not ordinary knots.                                 |
| Fourier features                         | Frequencies derived from the data, not placement knots.                        |

## Where to go next

- [Target awareness](target_awareness.md) for supervised placement and leakage safety.
- [Representations](../representations/overview.md) for how each family uses its locations.
- [Comparing representations](../tutorials/comparing_representations.md) to see width and
  strategy trade-offs measured.
