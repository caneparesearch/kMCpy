"""Models whose values come from an external library (smol, CLEASE, ASE, project code).

``ExternalPropertyModel`` keeps the external runtime in sync with the kMCpy
occupation through an ``ExternalSiteMapping``; ``ExternalDeltaEModel`` gives
the energy change of each event.
"""

from kmcpy.models.external.base import ExternalPropertyModel, MappedOccupationChange
from kmcpy.models.external.delta_e import ExternalDeltaEModel, constant_delta_e
from kmcpy.models.external.site_mapping import ExternalSiteMapping

__all__ = [
    "ExternalPropertyModel",
    "ExternalDeltaEModel",
    "ExternalSiteMapping",
    "MappedOccupationChange",
    "constant_delta_e",
]
