"""
M-Spline Transformer.

M-splines are non-negative spline basis functions derived from B-splines and
normalized so that each basis function integrates to one. They are the building
block for I-splines.
"""

from typing import Literal

import numpy as np
from scipy.interpolate import BSpline

from ...core.parameters import UNSET
from ...core.policy import RepresentationPolicy
from .base import BaseSplineTransformer


class MSplineTransformer(BaseSplineTransformer):
    """
    Transform numerical features using an M-spline basis expansion.

    M-splines are non-negative basis functions obtained by scaling each B-spline
    by ``(degree + 1) / knot_span`` so that it integrates to one. Under an
    ``out_of_range`` policy of ``"extrapolate"`` or ``"warn"``, a value beyond the
    fitted range is evaluated on the extended boundary polynomial pieces, exactly
    the scaled B-spline extrapolation, which can be negative there. Knot placement
    follows the same priority as the other spline transformers: explicit
    (``knot_locations``) > target-aware (``placement_strategy``) > automatic
    (``output_dim`` with ``placement_strategy``).

    See :class:`~pretab.expansion.spline.base.BaseSplineTransformer`
    for the full parameter description. ``include_bias`` defaults to False here.

    Examples
    --------
    >>> import numpy as np
    >>> from pretab.transformers import MSplineTransformer
    >>> X = np.linspace(0, 1, 50).reshape(-1, 1)
    >>> MSplineTransformer(output_dim=8).fit_transform(X).shape
    (50, 8)
    """

    _representation_family = "mspline"

    def __init__(
        self,
        output_dim=UNSET,
        degree: int = 3,
        include_bias: bool = False,
        knot_locations: np.ndarray | None = None,
        target_aware: bool = False,
        placement_strategy: str = "quantile",
        task: Literal["regression", "classification"] | None = None,
        adaptive: bool = False,
        min_output_dim=UNSET,
        max_output_dim=UNSET,
        random_state: int | None = None,
        policy: RepresentationPolicy | dict | None = None,
    ):
        super().__init__(
            output_dim=output_dim,
            degree=degree,
            include_bias=include_bias,
            knot_locations=knot_locations,
            target_aware=target_aware,
            placement_strategy=placement_strategy,
            task=task,
            adaptive=adaptive,
            min_output_dim=min_output_dim,
            max_output_dim=max_output_dim,
            random_state=random_state,
            policy=policy,
        )

    def _feature_suffix(self) -> str:
        return "ms"

    def _mspline_basis(self, x: np.ndarray, knots: np.ndarray, basis_idx: int) -> np.ndarray:
        """Compute a single M-spline basis function.

        ``M_k = (p + 1) / (t_{k+p+1} - t_k) * B_k``, which integrates to one. The
        values scale like ``1 / span`` and are left unclipped, so the basis does
        not depend on the units of the feature. Only a basis function whose
        support is degenerate relative to the knot range (zero width, possible
        only for a knot vector with a repeated knot) is returned as zeros.
        Inside the knot range the values are non-negative; beyond it (reached only
        under an ``"extrapolate"`` / ``"warn"`` policy) the boundary polynomial
        pieces are continued without clipping, like the B-spline basis.
        """
        n_coef = len(knots) - self.degree - 1
        coef = np.zeros(n_coef)
        coef[basis_idx] = 1.0
        # In-range values are the same either way; out-of-range values only reach
        # this point under an "extrapolate" / "warn" policy (the default clips).
        spline = BSpline(knots, coef, self.degree, extrapolate=True)
        values = np.nan_to_num(spline(x), nan=0.0)

        knot_span = knots[basis_idx + self.degree + 1] - knots[basis_idx]
        if knot_span <= np.finfo(float).eps * (knots[-1] - knots[0]):
            return np.zeros(len(x))
        scaled = values * (self.degree + 1) / knot_span
        # Clipping at zero only guards in-range round-off: outside the knot range it
        # would cut the negative parts off the extended boundary polynomial pieces.
        inside = (x >= knots[0]) & (x <= knots[-1])
        return np.where(inside, np.maximum(scaled, 0.0), scaled)

    def _design_matrix(self, x: np.ndarray, knots: np.ndarray) -> np.ndarray:
        n_coef = len(knots) - self.degree - 1
        design = np.zeros((len(x), n_coef))
        for i in range(n_coef):
            design[:, i] = self._mspline_basis(x, knots, i)
        return np.nan_to_num(design, nan=0.0)
