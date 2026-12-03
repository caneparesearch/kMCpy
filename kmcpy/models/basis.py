"""Site basis of the local cluster expansion: discrete Chebyshev polynomials.

Occupations are species-state indices ``0..q-1``. A site with ``q`` allowed
species has ``q - 1`` site functions; ``ChebyshevBasis.site_basis_values``
gives their values. ``LocalClusterSpace`` builds its features from them and
stores the basis in model files (its ``basis`` entry).
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
from monty.json import MSONable

# Basis entries of model files from before 0.5 that are not read any more.
_REMOVED_BASES = {"occupation", "OccupationBasis", "IndicatorBasis"}


class ChebyshevBasis(MSONable):
    """Discrete Chebyshev site functions for sites with up to ``max_states`` species.

    ``max_states`` is recorded in model files; the values for a site depend
    only on its own number of species.
    """

    def __init__(self, max_states: int = 2):
        if int(max_states) < 2:
            raise ValueError("ChebyshevBasis requires at least two states")
        self.max_states = int(max_states)

    @staticmethod
    def num_site_basis_functions(n_states: int) -> int:
        """Non-constant site functions of a site with ``n_states`` species (``q - 1``, at least 1)."""
        return max(1, int(n_states) - 1)

    @staticmethod
    def site_basis_values(n_states: int) -> np.ndarray:
        """Site-function values, shape ``(n_states, n_states - 1)``: row = state, column = function.

        The species states are equally spaced points ``x`` in ``[-1, 1]``. For
        ``q`` species the columns are the polynomials of degree 1 to ``q - 1``
        that are orthonormal on those points with equal weights,
        ``mean_s f(s) g(s) = delta_fg``, and orthogonal to the constant
        (discrete Chebyshev, or Gram, polynomials; Gram-Schmidt on
        ``x, x^2, ...``). Each has a positive leading coefficient. For two
        species this is ``x = -1, +1``, the usual spin variable. (Before kMCpy
        0.5, ``q >= 3`` used the continuous Chebyshev polynomials at these
        points, which are not orthogonal there.)
        """
        n_states = int(n_states)
        if n_states < 2:
            return np.ones((n_states, 1), dtype=float)
        encoded = np.linspace(-1.0, 1.0, n_states)
        if n_states == 2:
            return encoded[:, None].copy()
        powers = np.vander(encoded, n_states, increasing=True)
        q, r = np.linalg.qr(powers)
        # Columns of q are orthonormal under the plain sum; scale to the mean.
        values = q * np.sign(np.diag(r)) * np.sqrt(n_states)
        values[np.abs(values) < 1e-12] = 0.0
        return values[:, 1:]

    def as_dict(self) -> dict[str, Any]:
        return {
            "@module": type(self).__module__,
            "@class": type(self).__name__,
            "name": "chebyshev",
            "max_states": self.max_states,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ChebyshevBasis":
        """Read a ``basis`` entry, also those written before 0.5 (``kmcpy.structure.basis``)."""
        if data.get("@class") in _REMOVED_BASES or data.get("name") in _REMOVED_BASES:
            raise ValueError(
                "This model uses the occupation (0/1) basis, which kMCpy no longer "
                "reads: its kMC rates were wrong before 0.5 (the simulation passed "
                "species-state indices where the fit used occupation values). Rebuild "
                "the model with LCEBarrierModel.build and fit it again."
            )
        if data.get("@class", "ChebyshevBasis") != "ChebyshevBasis" or data.get("name", "chebyshev") != "chebyshev":
            raise ValueError(f"Unknown basis {data!r}")
        return cls(max_states=data.get("max_states", 2))

    def __repr__(self) -> str:
        return f"ChebyshevBasis(max_states={self.max_states})"
