"""Rate models.

``LocalBarrierModel`` (direct barrier rules), ``CompositeLCEModel`` (KRA and
site-energy cluster expansions, built and fitted from NEB entries), its parts
``LocalClusterExpansion`` (a ``LocalClusterSpace`` plus coefficients), and ``SiteEnergyModel``/``ExternalSiteMapping`` for
site energies from external codes. Models that are fitted have a ``fit``
method; ``register_model`` (``kmcpy.register_model``) adds your own model types.
"""

from .base import BaseModel
from .local_cluster_space import LocalClusterSpace
from .local_cluster_expansion import LocalClusterExpansion
from .local_barrier_model import BarrierRule, LocalBarrierModel
from .external_site_mapping import ExternalSiteMapping
from .site_energy import (
    MappedOccupationChange,
    SiteEnergyModel,
)
from .composite_lce_model import CompositeLCEModel

__all__ = [
    "BaseModel",
    "LocalClusterSpace",
    "LocalClusterExpansion",
    "LocalBarrierModel",
    "BarrierRule",
    "MappedOccupationChange",
    "SiteEnergyModel",
    "ExternalSiteMapping",
    "CompositeLCEModel",
]


def __getattr__(name):
    if name == "LCEFitter":
        import warnings

        warnings.warn(
            "kmcpy.models.LCEFitter moved to kmcpy.models.fitting.fitter.LCEFitter; "
            "fit models with their fit methods.",
            DeprecationWarning,
            stacklevel=2,
        )
        from .fitting.fitter import LCEFitter

        return LCEFitter
    raise AttributeError(f"module 'kmcpy.models' has no attribute {name!r}")
