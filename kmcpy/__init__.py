"""kMCpy: kinetic Monte Carlo for ionic transport in solids.

The top level holds what a typical script starts from::

    import kmcpy
    from kmcpy.structure import Occupation

    lattice = kmcpy.LatticeStructure.from_cif("nasicon.cif", site_mapping={...})
    model = kmcpy.CompositeLCEModel.build(lattice, site="Na1")   # or kmcpy.LocalBarrierModel
    model.fit([kmcpy.NEBEntry.from_vasp_dir(path) for path in ...])
    results = kmcpy.Simulation(lattice, model=model, occupation=Occupation.random(lattice, {"Na": 0.75}), ...).run()

Everything else lives in its subpackage: ``kmcpy.structure`` (lattice, occupation,
local environments, basis), ``kmcpy.event`` (events), ``kmcpy.models`` (rate models
and fitting), ``kmcpy.simulator`` (``SimulationSettings``, ``Results``, ``Trajectory``,
``SimulationState``), ``kmcpy.io`` (files and NEB data), and ``kmcpy.units``.
"""

import logging

from ._version import __version__
from .io.neb.entry import NEBEntry
from .models import CompositeLCEModel, LocalBarrierModel, RateModel
from .models.registry import register_model
from .event import HopEvents
from .simulator.results import Results
from .simulator.simulation import Simulation
from .structure.lattice_structure import LatticeStructure
from .logo import __author__ as __author__, __author_email__ as __author_email__

__all__ = [
    "__version__",
    "LatticeStructure",
    "Simulation",
    "Results",
    "HopEvents",
    "LocalBarrierModel",
    "CompositeLCEModel",
    "NEBEntry",
    "RateModel",
    "register_model",
]

logging.getLogger(__name__).addHandler(logging.NullHandler())
