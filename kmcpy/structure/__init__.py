"""Lattices, occupations, and local environments.

``LatticeStructure`` is the lattice of a study (every site and the species it
may hold) and ``Occupation`` one configuration of it. ``LocalLatticeStructure``
and ``LocalStructureEnumerator`` describe and enumerate the environment of a
hop; ``AllowedSpecies`` and ``LocalOrderingConvention`` fix the species and the
order of local sites; ``Cluster``/``Orbit``/``ClusterMatcher`` are the cluster-expansion
building blocks (the basis functions are in ``kmcpy.models``).
``SimulationState`` (``kmcpy.structure.state``, exported by
``kmcpy.simulator``) is the occupation of a run with its time and step. Lower-level helpers stay in their modules
(``kmcpy.structure.sites``, ``.neighbors``, ...).
"""

import importlib

from .cluster import Cluster, ClusterMatcher, Orbit
from .lattice_structure import LatticeStructure
from .local_structure_enumerator import (
    EnumeratedLocalStructure,
    LocalStructureEnumerator,
    NEBEndpointPair,
)
from .local_lattice_structure import LocalLatticeStructure
from .local_ordering_convention import LocalOrderingConvention
from .occupation import Occupation
from .species import AllowedSpecies

__all__ = [
    "LatticeStructure",
    "Occupation",
    "LocalLatticeStructure",
    "LocalStructureEnumerator",
    "EnumeratedLocalStructure",
    "NEBEndpointPair",
    "AllowedSpecies",
    "LocalOrderingConvention",
    "Cluster",
    "Orbit",
    "ClusterMatcher",
]
