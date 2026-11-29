"""Format the fitted ColumnTransformer output into the public return shapes.

The Preprocessor returns either a single stacked NumPy array or a dictionary that
keeps each feature's transformed block separate (and any external embedding
blocks alongside them). This module owns that formatting only -- it performs no
fitting and holds no capability logic; the per-block slices it consumes are
computed in :mod:`pretab.compose.inspection`.

It also owns the dense/sparse decision (``output_format``), the dtype-independent
memory report (``output_report_``), and wrapping the stacked array into a pandas
or polars DataFrame for :meth:`~pretab.Preprocessor.set_output`.
"""

import numpy as np
import pandas as pd
from scipy import sparse as sp

from ..exceptions import IncompatibleParamsError, OptionalDependencyError, PretabDataError

__all__ = [
    "attach_embeddings",
    "build_output_dict",
    "compute_output_report",
    "format_output",
    "resolve_embedding_dimensions",
    "resolve_output_format",
    "to_dataframe_output",
    "validate_embedding_request",
]

# Density at or below which ``output_format="auto"`` switches to a sparse matrix,
# matching scikit-learn's ColumnTransformer ``sparse_threshold`` convention.
_SPARSE_AUTO_THRESHOLD = 0.3

_EMBEDDINGS_NOT_EXPECTED = (
    "Embeddings were not expected, but were provided.\n"
    "Fix: configure an embedding feature in feature_preprocessing before "
    "passing embeddings to transform, or omit the embeddings argument."
)
_EMBEDDINGS_REQUIRED = (
    "External embeddings were supplied during fit and are required during transform.\n"
    "Fix: pass embeddings with the same number of blocks and dimensions used during fit."
)
_EMBEDDINGS_DICT_ONLY = (
    "External embeddings are supported only with dictionary output.\n"
    "Fix: call transform(..., return_array=False) with set_output(transform='default')."
)


def validate_embedding_request(embeddings, *, expected: bool, output_kind: str = "dict") -> None:
    """Validate embedding presence and the requested output container.

    External embeddings are separate named feature blocks, so they are available
    only through dictionary output. Once supplied during fit, they are required on
    every transform to keep the fitted and transformed feature contracts aligned.
    """
    if embeddings is None:
        if expected:
            raise PretabDataError(_EMBEDDINGS_REQUIRED)
        return
    if not expected:
        raise IncompatibleParamsError(_EMBEDDINGS_NOT_EXPECTED)
    if output_kind != "dict":
        raise IncompatibleParamsError(_EMBEDDINGS_DICT_ONLY)


def _density(array) -> float:
    """Fraction of non-zero entries in a dense or sparse array (0.0 when empty)."""
    size = int(np.prod(array.shape, dtype=np.int64))
    if sp.issparse(array):
        nonzero = int(array.count_nonzero())
    elif array.dtype.kind == "O":
        # pd.NA has no boolean value; count it like NaN without modifying the
        # raw output or the truthiness of any other object value.
        nonzero = sum(value is pd.NA or bool(value) for value in array.flat)
    else:
        nonzero = int(np.count_nonzero(array))
    return float(nonzero) / size if size else 0.0


def resolve_output_format(array, output_format, *, threshold=_SPARSE_AUTO_THRESHOLD) -> str:
    """Resolve ``output_format`` to ``"dense"`` or ``"sparse"`` for ``array``.

    ``"auto"`` picks ``"sparse"`` when the density of ``array`` is below
    ``threshold``. The Preprocessor calls this once at ``fit`` on the training
    output, so the container is fixed per fit rather than chosen per batch (a
    sparse single row would break a dense-only downstream estimator).
    """
    if output_format == "auto":
        return "sparse" if _density(array) < threshold else "dense"
    return output_format


def compute_output_report(array, output_format, *, threshold=_SPARSE_AUTO_THRESHOLD):
    """Resolve the concrete output format and build the memory report.

    Parameters
    ----------
    array : numpy.ndarray or scipy.sparse matrix
        The stacked output. Sparse inputs are inspected through their shape,
        dtype, and stored values without converting them to a dense array.
    output_format : {"auto", "dense", "sparse"}
        Requested format. ``"auto"`` picks ``"sparse"`` when the density of this
        ``array`` is below ``threshold``; pass the format resolved at fit (see
        :func:`resolve_output_format`) to keep the container stable across calls.
    threshold : float, default=0.3
        Density cut-off for the ``"auto"`` decision.

    Returns
    -------
    tuple of (str, dict)
        The resolved format (``"dense"`` or ``"sparse"``) and a report dict with
        ``format``, ``shape``, ``density``, ``dense_bytes``, ``actual_bytes``, and
        ``memory_saved_bytes``.
    """
    size = int(np.prod(array.shape, dtype=np.int64))
    density = _density(array)
    dense_bytes = size * int(array.dtype.itemsize)
    use_sparse = resolve_output_format(array, output_format, threshold=threshold) == "sparse"

    if use_sparse:
        csr = array.tocsr(copy=False) if sp.issparse(array) else sp.csr_matrix(array)
        actual_bytes = int(csr.data.nbytes + csr.indices.nbytes + csr.indptr.nbytes)
        fmt = "sparse"
    else:
        actual_bytes = dense_bytes
        fmt = "dense"

    report = {
        "format": fmt,
        "shape": tuple(int(s) for s in array.shape),
        "density": density,
        "dense_bytes": dense_bytes,
        "actual_bytes": actual_bytes,
        "memory_saved_bytes": max(0, dense_bytes - actual_bytes),
    }
    return fmt, report


def _require_polars():
    try:
        import polars as pl  # type: ignore
    except ImportError as exc:
        raise OptionalDependencyError(
            "set_output(transform='polars') requires the optional 'polars' package. "
            "Install it with `pip install polars`."
        ) from exc
    return pl


def _infer_numeric_block(block: np.ndarray) -> np.ndarray:
    """Return an ``object`` block as a numeric array when every column holds numbers.

    The stacked output is a single ``object`` array as soon as one block passes raw
    categories through (e.g. ``categorical_method="none"``), which would make every
    numeric block ``object`` too. A block that still holds strings is returned as is.
    """
    if block.dtype != object:
        return block
    inferred = pd.DataFrame(block).infer_objects()
    if all(dtype.kind in "biuf" for dtype in inferred.dtypes):
        return inferred.to_numpy()
    return block


def to_dataframe_output(array, columns, container, *, index=None):
    """Wrap a dense stacked array in a pandas or polars DataFrame.

    Each column gets its own dtype, as in scikit-learn's ``ColumnTransformer``: when
    the stacked array is ``object`` (raw categories passed through next to numeric
    blocks), the numeric columns are re-inferred instead of staying ``object``.

    Parameters
    ----------
    array : numpy.ndarray or scipy.sparse matrix
        Stacked output. Sparse input is intentionally densified because
        ``set_output`` requests a dense pandas or polars container.
    columns : sequence of str
        One name per output column (from ``get_feature_names_out``).
    container : {"pandas", "polars"}
        Target dataframe library.
    index : pandas.Index, optional
        Row labels for the pandas container, normally the input's index so the
        output stays aligned with it (as scikit-learn's own transformers do).
        ``None`` gives a default ``RangeIndex``. Ignored for polars, which has no
        index.

    Raises
    ------
    OptionalDependencyError
        If ``container="polars"`` but polars is not installed.
    """
    columns = list(columns)
    if sp.issparse(array):
        array = array.toarray()
    if container == "pandas":
        frame = pd.DataFrame(array, index=index, columns=pd.Index(columns))
        return frame.infer_objects() if array.dtype == object else frame
    pl = _require_polars()
    if array.dtype == object:
        inferred = pd.DataFrame(array, columns=pd.Index(columns)).infer_objects()
        return pl.DataFrame({column: inferred[column].to_numpy() for column in columns})
    return pl.from_numpy(array, schema=columns)


def build_output_dict(transformed, slices, *, as_sparse=False) -> dict:
    """Split a stacked dense or sparse array into a name -> block dict.

    ``slices`` is an ordered iterable of ``(name, start, width)`` describing each
    transformer's contiguous span in the stacked output. When ``as_sparse`` is
    True each block is returned as a SciPy CSR matrix. A dense numeric block of an
    ``object`` stacked array (raw categories passed through in another block) is
    returned with its numeric dtype.
    """
    result = {}
    for name, start, width in slices:
        block = transformed[:, start : start + width]
        if as_sparse:
            result[name] = block.tocsr(copy=False) if sp.issparse(block) else sp.csr_matrix(block)
        else:
            result[name] = block.toarray() if sp.issparse(block) else _infer_numeric_block(block)
    return result


def _validate_embedding_array(arr, name: str, *, expected_width=None, n_samples=None):
    """Validate one embedding array is 2D with the expected width and row count."""
    arr = np.asarray(arr)
    if arr.ndim != 2:
        raise PretabDataError(
            f"{name} must be 2D (n_samples, n_dims); got shape {arr.shape}.\n"
            "Fix: reshape the embedding array to 2 dimensions."
        )
    if expected_width is not None and arr.shape[1] != expected_width:
        raise PretabDataError(
            f"{name} has {arr.shape[1]} column(s) but {expected_width} were fitted.\n"
            "Fix: pass an embedding array with the same width used at fit time."
        )
    if n_samples is not None and arr.shape[0] != n_samples:
        raise PretabDataError(
            f"{name} has {arr.shape[0]} row(s) but X has {n_samples}.\n"
            "Fix: pass an embedding array with one row per sample in X."
        )
    return arr


def resolve_embedding_dimensions(embeddings, n_samples: int) -> dict:
    """Validate embeddings at fit time and return their ``name -> width`` mapping.

    Each array (or each array in a list) must be 2D and have exactly ``n_samples``
    rows, i.e. one row per sample in ``X``. Catches the same shape mistakes at
    ``fit`` time that :func:`attach_embeddings` catches at ``transform`` time,
    instead of only surfacing them (or a bare ``IndexError`` for 1D input) later.

    Raises
    ------
    PretabDataError
        If an array is not 2D or its row count does not match ``n_samples``.
    """
    arrays = [embeddings] if isinstance(embeddings, np.ndarray) else list(embeddings)
    dimensions = {}
    for idx, arr in enumerate(arrays):
        name = f"embedding_{idx + 1}"
        arr = _validate_embedding_array(arr, name, n_samples=n_samples)
        dimensions[name] = arr.shape[1]
    return dimensions


def attach_embeddings(result: dict, embeddings, *, expected: bool, embedding_dimensions=None, n_samples=None) -> dict:
    """Attach external embedding blocks to a transformed-output dict.

    Validates the arrays against what ``fit`` recorded in ``embedding_dimensions``
    (a ``name -> width`` mapping): the number of arrays, that each is 2D, that
    each array's width matches its fitted dimension, and that each array's row
    count matches ``n_samples``. Both are optional and skip the corresponding
    check when omitted (``None``), so callers without fit-time metadata keep
    working.

    Raises
    ------
    IncompatibleParamsError
        If ``embeddings`` are provided but none were configured at fit time.
    PretabDataError
        If the number of arrays, an array's shape, or its row count does not
        match what ``fit`` recorded.
    """
    validate_embedding_request(embeddings, expected=expected)
    arrays = [embeddings] if isinstance(embeddings, np.ndarray) else list(embeddings)
    if embedding_dimensions is not None and len(arrays) != len(embedding_dimensions):
        raise PretabDataError(
            f"Expected {len(embedding_dimensions)} embedding array(s) (as fitted) but got {len(arrays)}.\n"
            "Fix: pass the same number of embedding arrays that were passed to fit."
        )
    for idx, arr in enumerate(arrays):
        name = f"embedding_{idx + 1}"
        expected_width = embedding_dimensions.get(name) if embedding_dimensions is not None else None
        arr = _validate_embedding_array(arr, name, expected_width=expected_width, n_samples=n_samples)
        result[name] = arr.astype(np.float32)
    return result


def format_output(
    transformed,
    *,
    return_array,
    slices=None,
    embeddings=None,
    embeddings_expected=False,
    embedding_dimensions=None,
    output_format="dense",
):
    """Return the transformed data as a stacked array or a per-block dict.

    Parameters
    ----------
    transformed : numpy.ndarray or scipy.sparse matrix
        The stacked output produced by the fitted ColumnTransformer.
    return_array : bool
        If True, return the stacked array (dense or CSR); otherwise build the dict.
    slices : iterable of (str, int, int), optional
        Ordered ``(name, start, width)`` spans; required when ``return_array`` is
        False.
    embeddings : numpy.ndarray or list of numpy.ndarray, optional
        External embedding blocks to attach to the dict output.
    embeddings_expected : bool, default=False
        Whether embedding blocks were configured at fit time.
    embedding_dimensions : dict, optional
        ``name -> width`` mapping recorded at fit time, used to validate the
        arrays passed here.
    output_format : {"dense", "sparse"}, default="dense"
        Resolved output format. ``"sparse"`` returns a CSR matrix (array path) or
        CSR blocks (dict path).
    """
    validate_embedding_request(
        embeddings,
        expected=embeddings_expected,
        output_kind="array" if return_array else "dict",
    )

    as_sparse = output_format == "sparse"
    if as_sparse:
        transformed = transformed.tocsr(copy=False) if sp.issparse(transformed) else sp.csr_matrix(transformed)
    elif sp.issparse(transformed):
        transformed = transformed.toarray()

    if return_array:
        return transformed

    result = build_output_dict(transformed, slices or [], as_sparse=as_sparse)
    if embeddings is not None:
        attach_embeddings(
            result,
            embeddings,
            expected=embeddings_expected,
            embedding_dimensions=embedding_dimensions,
            n_samples=transformed.shape[0] if transformed.shape else None,
        )
    return result
