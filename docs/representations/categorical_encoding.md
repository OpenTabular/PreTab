# Categorical encoding

Categorical encoding maps a category to codes or indicators a model can consume directly.
PreTab provides compact integer encoding and explicit one-hot encoding. Both handle
unseen categories without raising by default. For high-cardinality text where the labels
themselves carry meaning, see [Embeddings](embeddings.md) instead.

## Integer (ordinal) encoding

The default categorical method maps each category to an integer. It is compact and works well
as an input to models that consume category indices, such as embedding layers.

```python
import numpy as np
from pretab.transformers import ContinuousOrdinalTransformer

X = np.array([["a"], ["b"], ["a"], ["c"]])   # (4, 1)
t = ContinuousOrdinalTransformer()
t.fit_transform(X).ravel()
# array([1, 2, 1, 3])  codes start at 1; output shape stays (4, 1)
t.transform(np.array([["unseen"]])).ravel()
# array([0])  unseen categories map to the reserved 0 code
```

Unseen categories at transform time map to a reserved slot (code `0`) rather than raising.
Codes follow the sorted order of the categories. A column that mixes types which cannot be
compared, such as integer codes and strings in one object column, is ordered by type name and
then naturally within each type.

```{note}
Integer encoding imposes an order on the codes. Feed it to models that treat the code as an
index (trees, embedding layers), not to a plain linear model that would read the codes as
magnitudes.
```

## One-hot encoding

By default, one-hot encoding produces one indicator column per category observed during fit.
Use it when the downstream model should treat categories as unordered.

```python
import pandas as pd
from pretab import Preprocessor

df = pd.DataFrame({"color": ["red", "blue", "green", "red"]})
pre = Preprocessor(categorical_method="one-hot")
pre.fit(df)
pre.get_feature_names_out()
# array(['cat_color_blue', 'cat_color_green', 'cat_color_red'], dtype=object)
```

The alias `ohe` resolves to `one-hot`.

Use a structured [`feature_preprocessing`](../core_concepts/configuration.md) entry to set
one-hot options for a column, for example
`{"color": {"method": "one-hot", "drop": "first", "handle_unknown": "error"}}`:

- `drop` removes an indicator, for example the first category with `"first"` or one
  category from binary features with `"if_binary"`. The default is `None`.
- `min_frequency` and `max_categories` can group infrequent categories into a shared
  indicator. When both grouping and dropping are enabled, grouping happens first.
- `handle_unknown="ignore"` (the PreTab default) encodes unseen labels as all zeros for
  that feature. Use `"error"` to reject them, or `"infrequent_if_exist"` to map them to
  the fitted infrequent category when one exists and to all zeros otherwise.

```{warning}
`onehot_from_ordinal` (`OneHotFromOrdinalTransformer`) one-hot encodes an already
integer-coded column, but it is deprecated and emits a `DeprecationWarning`. Use `"one-hot"`
instead.
```

```{warning}
With default settings, a column with `k` distinct fitted categories contributes `k`
one-hot indicators (3 in the example above). For high-cardinality columns, group rare
categories, use an [output budget](../core_concepts/outputs_and_inspection.md) to guard
against excessive width, or prefer integer encoding or [embeddings](embeddings.md).
```

## Choosing a categorical method

| If the column is...              | Reach for...                        |
| -------------------------------- | ----------------------------------- |
| Low cardinality, unordered       | One-hot                             |
| Fed to a tree or embedding layer | Integer                             |
| High-cardinality meaningful text | [Language embedding](embeddings.md) |

## Where to go next

- [Embeddings](embeddings.md) for high-cardinality text categories.
- [Missing values](../core_concepts/missing_values.md) for categorical imputation.
- [Configuration](../core_concepts/configuration.md) to set categorical methods per column.
