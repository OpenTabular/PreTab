# Choosing a method

This page gives practical guidance for picking a representation, and it is honest about where
representations do not help. If you read only one page in this section, read this one.

## Start from the model

The right representation depends on what sits downstream.

| Downstream model           | What works best              | Why                                                                                                                                                         |
| -------------------------- | ---------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Linear and additive models | Spline or PLE expansion      | A linear model on top of a smooth basis can fit nonlinearities while staying interpretable. This is the primary use case for PreTab.                        |
| Gradient-boosted trees     | Raw or lightly scaled inputs | Trees already partition each feature, so expansion usually adds noise rather than signal. See [when it does not help](#when-basis-expansion-does-not-help). |
| Neural networks            | PLE or learned embeddings    | These are effective front-ends in tabular deep learning, and shallow networks can also benefit from spline features.                                        |

## Match the method to the signal

| If the relationship is...          | Reach for...                                      |
| ---------------------------------- | ------------------------------------------------- |
| Smooth and curved                  | B-spline, natural cubic spline, P-spline          |
| Monotone (must not reverse)        | I-spline with constrained downstream coefficients |
| Sharp, threshold-like              | PLE, numeric binning, ReLU expansion              |
| Local bumps around centers         | RBF expansion                                     |
| Periodic (known period)            | Periodic encoding with an explicit period         |
| Oscillations over the fitted range | Fourier features                                  |
| A smooth surface over two inputs   | Tensor-product or thin-plate spline               |
| A general kernel over many inputs  | Random Fourier features, Nyström                  |

An I-spline basis does not make an unconstrained model monotone. For a linear
combination of I-spline columns, use nonnegative coefficients for a nondecreasing
effect or nonpositive coefficients for a nonincreasing effect.

```{tip}
When unsure, start with the `"standard"` preset (min-max scaling, integer categoricals, and
`numerical_method` resolved from `task`: `"bspline"` for regression, `"ple"` for
classification) and compare against another method. The
[comparing representations tutorial](../tutorials/comparing_representations.md) shows how to
measure the difference instead of guessing.
```

## Match the method to the target

- If the relationship between a feature and the target is what you want to capture, a
  **target-aware** method (PLE, or a spline with `target_aware=True`) places its units where
  the target changes. Always fit these leakage-safely, see
  [Target awareness](../core_concepts/target_awareness.md).
- If you only want a flexible unsupervised basis, an **unsupervised** method (P-spline,
  Fourier, quantile-placed spline) avoids target usage entirely.

## Control the width

More columns means more flexibility and more overfitting risk. Start narrow and widen only if
validation improves. For [methods that support adaptive sizing](comparison_table.md),
`adaptive=True` lets the data choose a width between `min_output_dim` and `max_output_dim`.
Inspect the fitted width before sizing a downstream model. Use a fixed width for cross-fitting
if adaptive sizing changes the width across folds. See
[Resolution and placement](../core_concepts/resolution_and_placement.md).

## When basis expansion does not help

Expansion is a tool, not a default. There are clear cases where it adds cost without value,
and pretending otherwise would be dishonest.

- **Tree ensembles already handle nonlinearity**: gradient-boosted trees and random forests split
  each feature into regions on their own. Feeding them a spline or binning basis usually leaves
  accuracy unchanged while multiplying the column count. Prefer raw or scaled inputs for these
  models.
- **Truly linear relationships**: if a feature enters the target linearly, scaling is enough. A
  spline will fit the same line with extra parameters and a little more variance.
- **Very small samples**: a wide expansion on a few hundred rows overfits. Keep `output_dim`
  small, or skip expansion and rely on a scaled input.
- **Extrapolation beyond the fitted range**: bases are fitted on the training range, and each
  spline family has its own default transform-time behavior for values beyond it: B/M/I-spline,
  P-spline, and tensor-product clip to the fitted range, while natural-cubic and
  cubic-regression extrapolate smoothly because their basis is defined for any input. If your
  test data lies well beyond training, an extrapolated value carries no real signal. Pass
  `policy=RepresentationPolicy(out_of_range="clip")` (or `"warn"` / `"error"`) directly to any
  of these spline transformers to override their default for that instance. This is
  standalone-transformer-only: it is not yet threaded through `Preprocessor`. See the
  edge-case behaviour below.
- **Pure noise features**: expanding a feature that carries no signal only gives the model more
  ways to fit noise. Drop the feature instead.

```{warning}
Basis expansion changes the geometry of your features, not the information in them. If a
feature does not carry the signal, no representation will create it. Measure, do not assume.
```

## Edge-case behaviour

PreTab is explicit about degenerate inputs rather than failing silently.

- **Constant column**: the splines that need spread (B/M/I, cubic, natural cubic, P-spline,
  tensor-product) raise a typed error rather than fitting a meaningless basis. A column
  with a single observed value (a one-row input, or one non-missing value) has no spread
  either and raises the same error. Numeric binning falls back to a single bin instead of
  raising, and PLE and the feature maps place all their bins or centers at the same value,
  a degenerate but still valid basis.
- **Discrete or heavily tied column**: in fixed-width mode, PLE and target-aware feature maps
  fill in missing tree splits with additional points inside the observed range of a nonconstant
  feature to keep the requested width. Adaptive mode can choose a narrower width. Unsupervised
  quantile binning instead merges duplicate edges, so it can produce fewer bins than requested.
- **Out-of-range input at transform**: B/M/I-spline, P-spline, and tensor-product clip
  values beyond the fitted range by default; natural-cubic and cubic-regression extrapolate
  smoothly by default. Pass `policy=RepresentationPolicy(out_of_range=...)` directly to any
  of these transformers to override its default with `"clip"`, `"warn"`, or `"error"`
  instead, or with `"extrapolate"` for the clipping families: `"extrapolate"` and `"warn"`
  evaluate an out-of-range value on the extended boundary polynomial pieces of the basis (an
  I-spline stays at 0 below and 1 above the range). A mapping such as
  `{"constant": "warn"}` changes only the axes it names and keeps the family's other
  defaults. This is standalone-transformer-only for now, not yet available through
  `Preprocessor`.
- **Unseen category**: `ContinuousOrdinalTransformer` (`"int"`) maps an unseen category to a
  reserved code rather than raising; one-hot encoding (`"one-hot"`) instead emits an all-zero
  row for it.
- **NaN into a finite-only method**: raises a typed error unless imputation is configured. See
  [Missing values](../core_concepts/missing_values.md).
- **Column with no observed value at fit** (missing on every row, e.g. an optional field that is
  empty in a training window or a cross-validation fold): `Preprocessor` keeps the column's
  block and emits a `DataWarning` naming it. The imputers fill it with `0` (or `fill_value`
  for `strategy="constant"`), so it is fitted as a constant column; a method that cannot be
  fitted on a constant column (the splines above, or Box-Cox) raises a typed error naming the
  column. With imputation disabled the column stays missing: the scalers, `"quantile"` and
  `"none"` keep its block as missing values, and every other method raises the same typed
  error. `policy={"constant": "error"}` rejects an empty numerical column like any other
  constant one.
- **Input without rows at fit**: `Preprocessor.fit` raises `EmptyDataError` (a
  `PretabDataError`, and so a `ValueError`): a column's kind is detected from its values, so
  nothing can be fitted without a sample.
- **Input without columns at fit**: `Preprocessor.fit` raises the same `EmptyDataError`, for
  example when every column was dropped upstream: there is no feature to represent.

## Non-goals

To set expectations, PreTab deliberately does not do the following.

- It is **not** a feature-selection library. It represents the features you give it; it does
  not decide which features to keep.
- It is **not** a modelling library. It produces representations; you bring the estimator.
- It does **not** invent signal. It reshapes existing information into a more learnable form.

## Where to go next

- [Comparison table](comparison_table.md) to filter by capability.
- [Spline expansions](spline_expansions.md), [Functional expansions](functional_expansions.md),
  [Kernel approximation](kernel_approximation.md), [Numerical encoding](numerical_encoding.md),
  [Categorical encoding](categorical_encoding.md), and [Embeddings](embeddings.md) for the
  details.
- [Comparing representations](../tutorials/comparing_representations.md) to measure the choice.
