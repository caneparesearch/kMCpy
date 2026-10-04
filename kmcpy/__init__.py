"""kMCpy: kinetic Monte Carlo for ionic transport in solids.

The top level holds what a typical script starts from::

    import kmcpy
    from kmcpy.structure import Occupation

    lattice = kmcpy.LatticeStructure.from_cif("nasicon.cif", site_mapping={...})
    model = kmcpy.CompositeLCEModel.build(lattice, center="Na1")   # or kmcpy.LocalBarrierModel
    model.fit([kmcpy.NEBEntry.from_vasp_dir(path) for path in ...])
    kmcpy.Simulation(lattice, model=model, state=Occupation.random(lattice, {"Na": 0.75}), ...).run()

Everything else lives in its subpackage: ``kmcpy.structure`` (lattice, occupation,
local environments, basis), ``kmcpy.event`` (events), ``kmcpy.models`` (rate models
and fitting), ``kmcpy.simulator`` (the kMC engine, ``Configuration``, ``State``,
``Tracker``), ``kmcpy.io`` (files and NEB data), and ``kmcpy.units``.
"""

import importlib
import logging
import warnings

from ._version import __version__
from .io.neb.entry import NEBEntry
from .models import BaseModel, CompositeLCEModel, LocalBarrierModel
from .models.registry import register_model
from .event import HopEvents
from .simulator.simulation import Simulation
from .structure.lattice_structure import LatticeStructure
from .logo import __author__ as __author__, __author_email__ as __author_email__

__all__ = [
    "__version__",
    "LatticeStructure",
    "Simulation",
    "HopEvents",
    "LocalBarrierModel",
    "CompositeLCEModel",
    "NEBEntry",
    "BaseModel",
    "register_model",
]

logging.getLogger(__name__).addHandler(logging.NullHandler())

# Names that used to be at the top level, and where they live now.
_MOVED = {
    "run": "kmcpy.simulator",
    "KMC": "kmcpy.simulator",
    "Configuration": "kmcpy.simulator",
    "SystemConfig": "kmcpy.simulator",
    "RuntimeConfig": "kmcpy.simulator",
    "State": "kmcpy.simulator",
    "Tracker": "kmcpy.simulator",
    "Event": "kmcpy.event",
    "EventLib": "kmcpy.event",
    "EventGenerator": "kmcpy.event",
    "LocalClusterExpansion": "kmcpy.models",
    "SiteEnergyModel": "kmcpy.models",
    "MappedOccupationChange": "kmcpy.models",
    "register_event_source": "kmcpy.simulator.simulation",
    "register_state_builder": "kmcpy.simulator.simulation",
    "UNIT_CONVENTIONS": "kmcpy.units",
    "TRANSPORT_PROPERTY_UNITS": "kmcpy.units",
    "unit_for": "kmcpy.units",
    "get_logo": "kmcpy.logo",
}


def __getattr__(name):
    if name in _MOVED:
        module = _MOVED[name]
        warnings.warn(
            f"kmcpy.{name} moved to {module}.{name}; import it from there.",
            DeprecationWarning,
            stacklevel=2,
        )
        return getattr(importlib.import_module(module), name)
    raise AttributeError(f"module 'kmcpy' has no attribute {name!r}")
