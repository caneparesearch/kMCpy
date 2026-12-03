"""Rate models.

``RuleBarrierModel`` (direct barrier rules), ``LCEBarrierModel`` (KRA and
site-energy cluster expansions, built and fitted from NEB entries), its parts
``LocalClusterExpansion`` (a ``LocalClusterSpace`` plus coefficients), and
``ExternalDeltaEModel``/``ExternalSiteMapping`` for energy changes from
external codes. Models that are fitted have a ``fit``
method; ``register_model`` (``kmcpy.register_model``) adds your own model types.
The basis functions of the cluster expansions (``ChebyshevBasis``, ...) are
here too.
"""

from .base import BarrierModel, Model, PropertyModel, RateModel
from .basis import (
    BasisFunction,
    EncodedOccupation,
    ChebyshevBasis,
    IndicatorBasis,
    get_basis,
    register_basis,
)
from .local_cluster_space import LocalClusterSpace
from .local_cluster_expansion import LocalClusterExpansion
from .rule_barrier_model import BarrierRule, RuleBarrierModel
from .external import ExternalSiteMapping
from .external import ExternalDeltaEModel, ExternalPropertyModel, MappedOccupationChange
from .lce_barrier_model import LCEBarrierModel
from .fitting.report import FitReport

__all__ = [
    "Model",
    "PropertyModel",
    "RateModel",
    "BarrierModel",
    "LocalClusterSpace",
    "LocalClusterExpansion",
    "RuleBarrierModel",
    "BarrierRule",
    "MappedOccupationChange",
    "ExternalPropertyModel",
    "ExternalDeltaEModel",
    "ExternalSiteMapping",
    "LCEBarrierModel",
    "FitReport",
    "BasisFunction",
    "EncodedOccupation",
    "ChebyshevBasis",
    "IndicatorBasis",
    "get_basis",
    "register_basis",
]
