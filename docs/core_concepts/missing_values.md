# Missing values

Missing data is handled explicitly, never silently: a small set of imputation parameters
covers the common case, and a single `missing_policy` gives finer control when you need it.

Default categorical imputation treats `None`, `pd.NA` and `NaN` consistently. With imputation
disabled, ordinal encoding maps missing values to `0`, while raw categorical passthrough
preserves the original markers.

## Imputation parameters

| Parameter                | Meaning                                                           | Default           |
| ------------------------ | ----------------------------------------------------------------- | ----------------- |
| `numerical_imputation`   | Strategy for numerical columns. `None` disables it.               | `"median"`        |
| `categorical_imputation` | Strategy for categorical columns. `None` disables it.             | `"most_frequent"` |
| `add_missing_indicator`  | Adds a binary indicator column marking where a value was missing. | `False`           |

```python
from pretab import Preprocessor

pre = Preprocessor(
    numerical_imputation="median",
    categorical_imputation="most_frequent",
    add_missing_indicator=True,
)
```

With imputation enabled, the indicator (also used by `missing_policy="impute_with_indicator"`)
is a raw `0`/`1` column computed on the input before imputation and placed next to the
feature's representation. It is never scaled or expanded by the numerical or categorical
method, and it is added only for features that had missing values at `fit`.
For categorical columns, the indicator recognizes `None`, `pd.NA` and `NaN`,
consistently with imputation.

```{note}
Disabling imputation lets `NaN` reach the transformer directly. Scalers, splines, and the
feature maps (`rbf`, `relu`, `sigmoid`, `tanh`) propagate it: the affected row's output columns
for that feature are `NaN` (a spline's optional bias column stays `1`); finite-only methods (PLE, numeric binning, periodic encoding, Fourier
features, `rff`, `nystroem`) raise a typed error instead (`PretabDataError`, naming the
affected columns), since expanding an undefined value has no meaning for them. Infinite values
raise the same error for every method. `add_missing_indicator=True` still works with imputation disabled: it
routes through the same `__missing` branch `missing_policy="separate_state"` uses below.
```

```{important}
Imputers fit their fill values only on the data passed to `fit`, and reuse those values
unchanged at `transform`. PreTab never drops a row for missing values: every input row
produces an output row.
```

```{note}
A column with no observed value at `fit` (for example an optional field that is empty in a
training window or a cross-validation fold) still keeps its block, so the output layout does not
depend on which rows were seen. The imputers fill it with `0` (or `fill_value` for
`strategy="constant"`), which makes it a constant column, and `fit` emits a `DataWarning`
naming it. See [Edge-case behaviour](../representations/choosing_a_method.md) for the methods
that cannot be fitted on a constant column.
```

## The `missing_policy` control

For finer control, `missing_policy` selects one of five behaviours for the whole
preprocessor.

| Policy                    | Behaviour                                                                              |
| ------------------------- | -------------------------------------------------------------------------------------- |
| `"error"`                 | Reject any missing value at `fit` and `transform`.                                     |
| `"propagate"`             | Pass missing values through to the transformer unchanged.                              |
| `"impute"`                | Fill using the imputation parameters above.                                            |
| `"impute_with_indicator"` | Impute and add a missing indicator column.                                             |
| `"separate_state"`        | Transform the imputed value as usual and add a dedicated `__missing` indicator column. |

```python
pre = Preprocessor(missing_policy="separate_state")
```

### Separate state

`"separate_state"` is the most expressive option: it keeps the imputed value flowing into the
normal basis while emitting a parallel `__missing` indicator a model can weight on its own, so
it can learn a distinct effect for "missing" without corrupting the shape learned on observed
values.

```{tip}
Reach for `"separate_state"` (or `add_missing_indicator=True`) when missingness itself carries
signal. Reach for plain `"impute"` when a value is missing purely at random, `"error"` to catch
missingness as a data bug, and `"propagate"` (with imputation disabled) to handle it upstream
yourself.
```

## Where to go next

- [Configuration](configuration.md) for how these parameters combine with the rest.
- [Edge-case behaviour](../representations/choosing_a_method.md) for constant columns,
  out-of-range inputs, and unseen categories.
- [Outputs and inspection](outputs_and_inspection.md) to see indicator columns in the
  lineage.
