# Multivariate features

Start with one representation per column. Group columns when a downstream model
needs features that depend on several inputs at once, such as a smooth surface
over latitude and longitude. This tutorial shows how to configure a joint basis,
check what it emits, and decide whether it improves a model.

## Which methods are multivariate

Four methods operate on several inputs together rather than per column.

`tensorspline`
: Tensor-product spline. A smooth basis over a small number of inputs, capturing their
interaction on a grid.

`tprs`
: Thin-plate regression spline. A smooth surface over two or more inputs, from the generalized
additive model literature. The standalone transformer also accepts a single input, though a
univariate spline family is usually a more natural fit there.

`rff`
: Random Fourier features. A scalable approximation to a shift-invariant kernel.

`nystroem`
: Nyström kernel map. A landmark-based kernel approximation.

```{note}
In PreTab 1.0, tensor-product and thin-plate regression splines were available
as standalone transformers, not through `Preprocessor`. For example, to apply
`ThinPlateSplineTransformer` to latitude and longitude while encoding other
columns, you would combine those transforms in a scikit-learn `ColumnTransformer`.

Starting in PreTab 1.1, declare latitude and longitude together in a
`FeatureGroup` with `method="tprs"`, as in the
[thin-plate group example](#alternative-size-a-thin-plate-basis-directly).
Both `tprs` and `tensorspline` work through `Preprocessor(feature_groups=...)`,
not as per-column `numerical_method` values.
```

Random Fourier features and Nyström still use standalone transformers. Use a
scikit-learn `ColumnTransformer` to combine them with other representations.

## Grouped preprocessing with Preprocessor

### 1. Decide what to group

Suppose a regression model needs a location effect. If latitude and longitude
contribute independently, fit a curve for each using `feature_preprocessing`.
A linear model can then add the two curves. But if moving north changes the
prediction differently depending on how far east you are, a sum of two curves
is not enough. A joint basis gives the same linear model features it can use to
learn that interaction.

- `RepresentationConfig` specifies **how** to transform an input: the method,
  an optional local width, and method-specific settings. Put it in
  `feature_preprocessing` to configure a single column. See
  [the per-feature example](sklearn_pipeline.md#configure-mixed-columns-with-preprocessor).
- `FeatureGroup` specifies **which columns** go into one joint transform. It gives
  the block a name, lists its inputs in axis order, and attaches a
  `RepresentationConfig` to the group. It does not group or aggregate rows.

```{tip}
Keep columns separate if their effects are plausibly additive, if your model
already learns useful interactions from the raw inputs, or if you have too few
observations across the joint input range. Correlation between two columns is
not a reason to group them. Compare against an ungrouped baseline on held-out data.
```

### 2. Declare the group and the per-column settings

Latitude and longitude share one tensor-product spline. Size stays independent
and gets an RBF expansion, while city uses the configured one-hot encoding. The
synthetic target includes a latitude-by-longitude interaction that we will use
to compare models.

```python
import numpy as np
import pandas as pd

from pretab import FeatureGroup, Preprocessor, RepresentationConfig

group_rng = np.random.default_rng(17)
data = pd.DataFrame({
  "longitude": group_rng.uniform(-3, 3, 240),
  "latitude": group_rng.uniform(-2, 2, 240),
  "size": group_rng.uniform(20, 200, 240),
  "city": np.resize(["Lima", "Oslo", "Rome"], 240),
})
target = (
  data["latitude"] * data["longitude"]
  + 0.02 * data["size"]
  + group_rng.normal(0.0, 0.2, len(data))
)
data.loc[0, "latitude"] = np.nan

size_basis = RepresentationConfig(method="rbf", output_dim=3)
location = FeatureGroup(
  name="location",
  columns=("latitude", "longitude"),
  representation=RepresentationConfig(
    method="tensorspline", output_dim=3, params={"degree": 2},
  ),
)
pre = Preprocessor(
  numerical_method="none",
  categorical_method="one-hot",
  feature_preprocessing={"size": size_basis},
  feature_groups=[location],
  target_aware=False,
  placement_strategy="uniform",
  missing_policy="separate_state",
  output_structure="blocks",
  output_format="dense",
)
blocks = pre.fit_transform(data)
assert list(blocks) == ["num_size", "group_location", "cat_city"]
```

`output_structure="blocks"` makes the group easy to inspect: each dictionary
value is one two-dimensional block with the same rows as `data`. Use the default
matrix output when your estimator expects a single feature matrix.

```{important}
A group needs at least two columns that PreTab detects as numerical. A member
cannot also be in another group or have a `feature_preprocessing` entry. Leave
categorical and Boolean columns outside groups. If an integer column intended as
a numerical axis is detected as categorical, check the
[feature detection settings](../core_concepts/configuration.md) before changing its type.
```

Group order and source order have different meanings. Output blocks appear as
ungrouped numerical columns, groups in declaration order, then categorical columns.
The ordered `columns` tuple determines a group's input axes; it does not need to
match the DataFrame's column order. Named inference columns are matched by label.
Arrays and lists instead use fitted input positions and must have the same width.

### 3. Read the fitted width

Tensor-product `output_dim` is the width **per input axis**, not the total group
width. The transform evaluates a spline basis separately along each axis, then
multiplies every latitude basis value by every longitude basis value for each row.
Three functions per axis give $3^2 = 9$ joint columns. With
`missing_policy="separate_state"`, two additional raw missing-state columns follow
that basis, in declared source order. The group therefore has eleven output
columns, even when one source has no missing values during fitting.

```python
assert pre.output_dims_["group_location"] == 11
assert blocks["group_location"].shape == (len(data), 11)
np.testing.assert_array_equal(blocks["group_location"][0, -2:], [1.0, 0.0])
assert sum(pre.output_dims_.values()) == pre.total_output_dim_

names = pre.get_feature_names_out()
lineage = pre.get_feature_lineage()
assert len(names) == len(lineage) == pre.total_output_dim_
location_lineage = [item for item in lineage if item.group_id == "group_location"]
assert len(location_lineage) == 11
assert all(
  item.source_features == ("latitude", "longitude")
  for item in location_lineage if item.component != "indicator"
)
assert not any(item.uses_target for item in location_lineage)
```

Names encode the group and its ordered sources. Joint basis columns trace back to
both inputs; each missing indicator traces back to its own raw source. The two
sources do not receive duplicate copies of the joint width in `output_dims_` or
`get_feature_info()`.

```{warning}
Tensor-product width grows multiplicatively: eight functions on each of four
axes give $8^4 = 4096$ columns before indicators. A large basis can use more
memory and overfit sparsely observed regions. Start with few axes and a small
width. Set a budget for the group and the full output, and check the fitted
width. `max_features_per_input` counts the whole group, including raw missing
states, not an average per source.
```

```python
bounded = pre.clone_unfitted().set_params(
  max_features_per_input=16,
  max_output_features=64,
)
bounded.fit(data)
assert bounded.output_dims_["group_location"] == 11
```

### 4. Check whether grouping helps

Compare a Ridge model with separate latitude and longitude splines against the
same model with the joint spline. Both use the same size transformation, city
encoding, and validation folds. Use fresh preprocessors inside the pipelines so
each fold learns its own transformations from the training rows. Do not reuse
the blocks fitted above for cross-validation.

```python
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import Pipeline

joint_pre = pre.clone_unfitted().set_params(output_structure="matrix")
axis_basis = RepresentationConfig(method="bspline", output_dim=5, params={"degree": 2})
separate_pre = joint_pre.clone_unfitted().set_params(
  feature_groups=[],
  feature_preprocessing={
    "latitude": axis_basis,
    "longitude": axis_basis,
    "size": size_basis,
  },
)
cv = KFold(n_splits=5, shuffle=True, random_state=17)
rmse = {}
for name, configured_pre in {"separate": separate_pre, "joint": joint_pre}.items():
  model = Pipeline([("pre", configured_pre), ("ridge", Ridge(alpha=0.1))])
  scores = cross_val_score(model, data, target, cv=cv, scoring="neg_root_mean_squared_error")
  rmse[name] = -scores.mean()

print(f"Separate RMSE: {rmse['separate']:.3f}; joint RMSE: {rmse['joint']:.3f}")
assert rmse["joint"] < rmse["separate"]
```

The joint model has lower validation error here because the example deliberately
includes an interaction. That is not a reason to group every pair in real data.
Keep the simpler model if grouping does not improve the metric that matters. For
geographic prediction, use spatially separated validation splits when the goal
is to generalize to new areas, rather than copying the random split above.

### Alternative: size a thin-plate basis directly

Both built-in group methods learn their basis from the inputs, not the target.
Use a tensor-product spline when a few axes and a small grid are suitable. Try a
thin-plate spline when you want a smooth surface over jointly chosen locations
without setting a grid size per axis. Its `n_components` requests the width of
the whole joint basis, not the width per axis.

```python
thin_plate = FeatureGroup(
  name="location",
  columns=("latitude", "longitude"),
  representation=RepresentationConfig(
    method="tprs",
    params={
      "n_components": 6,
      "landmark_strategy": "subsample",
      "random_state": 17,
    },
  ),
)
thin_pre = pre.clone_unfitted().set_params(feature_groups=[thin_plate])
thin_blocks = thin_pre.fit_transform(data)
assert thin_blocks["group_location"].shape[1] == 8
```

The thin-plate group has six joint basis columns plus the same two raw indicators.
Fitted widths are authoritative; they also include categorical encodings and
missing-state columns outside the group.

### Mapping syntax

An ordered mapping is equivalent to the typed group declaration. Representation
options belong inside `representation`, not beside `columns`.

```python
mapped = pre.clone_unfitted().set_params(feature_groups={
  "location": {
    "columns": ["latitude", "longitude"],
    "representation": {"method": "tensorspline", "output_dim": 3, "degree": 2},
  },
})
mapped_blocks = mapped.fit_transform(data)
for key in blocks:
  np.testing.assert_array_equal(mapped_blocks[key], blocks[key])
```

Typed values detach their settings when constructed. Raw constructor mappings
remain live until normalization or fitting. After fitting, `set_params` changes
the requested configuration, not the existing fitted representation. Refit an
unfrozen instance, or use `clone_unfitted()` to learn a different representation.

### Block widths for DeepTab

A block-based model needs one input width per output block, not one joint width
for each raw source. Read those widths from fitted output:

```python
block_widths = {name: values.shape[1] for name, values in blocks.items()}
assert list(block_widths) == ["num_size", "group_location", "cat_city"]
assert block_widths["group_location"] == 11
assert "latitude" not in block_widths and "longitude" not in block_widths
assert sum(block_widths.values()) == pre.total_output_dim_
print(block_widths)
```

`group_location` is one model input with eleven coordinates. Do not divide eleven
by the two sources or create two identical joint inputs. This example stops at
PreTab's dense block-output boundary; `block_widths` is not a DeepTab configuration
object. DeepTab 2.1 does not accept PreTab's `feature_groups` or structured
`feature_preprocessing` values through its estimator configuration. Use those
settings directly with a PreTab `Preprocessor`.

```{note}
PreTab accepts eager `polars.DataFrame` inputs, but end-to-end DeepTab training
and prediction with Polars are not supported by this integration. Use an input
format documented by your version of DeepTab.

Dictionary output is not supported for out-of-fold assembly by
`CrossFittedTransformer`. Use matrix output for that training workflow. An
ordinary all-data `fit` followed by a dictionary `transform` is not a substitute
for out-of-fold features when another representation uses the target.
```

### Preserve a fitted group

Specs retain fitted group order, learned parameters, output metadata and frozen
state. The example uses strict JSON and reloads the preprocessor without fitting:

```python
import json

pre.freeze()
restored = Preprocessor.from_spec(json.loads(json.dumps(pre.to_spec(), allow_nan=False)))
restored_blocks = restored.transform(data[data.columns[::-1]])
assert restored.is_frozen()
assert restored.fingerprint_ == pre.fingerprint_
np.testing.assert_array_equal(restored.get_feature_names_out(), names)
for key in blocks:
  np.testing.assert_array_equal(restored_blocks[key], blocks[key])
```

Use specs only from trusted sources; loading can import supported library code.
A spec does not guarantee compatibility across dependency versions. See
[Reproducibility](../core_concepts/reproducibility.md) for the persistence contract.

## A smooth surface with thin-plate splines

Use the standalone transformer when the input already consists of just the
coordinates you want to model jointly. Here a thin-plate spline supplies Ridge
with joint features for a smooth surface over two coordinates.

```python
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.model_selection import cross_val_score

from pretab.transformers import ThinPlateSplineTransformer

rng = np.random.default_rng(0)
n = 3000
X = rng.uniform(-3, 3, size=(n, 2))
y = np.exp(-(X[:, 0] ** 2 + X[:, 1] ** 2)) * 5 + rng.normal(0, 0.2, n)

model = Pipeline([
  ("tps", ThinPlateSplineTransformer(n_components=20, random_state=0)),
  ("ridge", Ridge(alpha=1.0)),
])

scores = cross_val_score(model, X, y, cv=5, scoring="r2")
print(f"5-fold R2: {scores.mean():.3f} +/- {scores.std():.3f}")
```

The joint basis can represent a radial bump whose height depends on both
coordinates. A Ridge model with separate one-dimensional splines could only
add the two fitted curves.

```{tip}
Use `n_components` to trade accuracy for cost. More landmarks give a richer surface at higher
memory and compute. Start modest and increase only if validation improves.
```

## A scalable kernel with random Fourier features

When you want kernel-style flexibility over many inputs on a large dataset, random Fourier
features approximate an RBF kernel without forming the full kernel matrix.

```python
from pretab.transformers import RandomFourierFeaturesTransformer

model = Pipeline([
  ("rff", RandomFourierFeaturesTransformer(n_components=200, gamma=0.5, random_state=0)),
    ("ridge", Ridge(alpha=1.0)),
])

scores = cross_val_score(model, X, y, cv=5, scoring="r2")
print(f"5-fold R2: {scores.mean():.3f} +/- {scores.std():.3f}")
```

Both examples seed the transformer as well as the data generator. This makes landmark
selection and random projections repeatable in the same environment.

```{note}
Random Fourier features and Nyström both approximate a kernel machine. Random Fourier features
scale to large data with random projections; Nyström samples landmark points and is often more
accurate at a given width. Try both.
```

## Combining multivariate and per-column methods

You can mix a joint block for interacting columns with per-column expansions for the rest,
using a `ColumnTransformer`.

```python
from sklearn.compose import ColumnTransformer
from pretab.transformers import PLETransformer
import pandas as pd

df = pd.DataFrame({"lat": X[:, 0], "lon": X[:, 1], "size": rng.uniform(0, 100, n)})

features = ColumnTransformer([
    ("geo", ThinPlateSplineTransformer(n_components=20), ["lat", "lon"]),
    ("size", PLETransformer(output_dim=10, task="regression"), ["size"]),
])

model = Pipeline([("features", features), ("ridge", Ridge(alpha=1.0))])
```

The thin-plate spline handles the geographic interaction while PLE handles the standalone
`size` column, each with the representation that suits it.

## Where to go next

- [Spline expansions](../representations/spline_expansions.md) for the tensor-product and
  thin-plate details.
- [Kernel approximation](../representations/kernel_approximation.md) for random Fourier
  features and Nyström.
- [Representations overview](../representations/overview.md) for the underlying theory and supporting notes.
