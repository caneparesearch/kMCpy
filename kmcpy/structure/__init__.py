"""Lattices, occupations, and local environments.

``LatticeStructure`` is the lattice of a study (every site and the species it
may hold) and ``Occupation`` one configuration of it. ``LocalLatticeStructure``
and ``LocalEnvironmentEnumerator`` describe and enumerate the environment of a
hop; ``ActiveSiteOrder``, ``SiteMapping``, and ``LocalSiteOrder`` fix the site
order; ``Cluster``/``Orbit``/``ClusterMatcher`` and the basis classes are the
cluster-expansion building blocks. Lower-level helpers stay in their modules
(``kmcpy.structure.sites``, ``.neighbors``, ...).
"""

import importlib

from .active_site_order import ActiveSiteOrder
from .basis import (
    BasisFunction,
    BasisOccupation,
    ChebyshevBasis,
    OccupationBasis,
    get_basis,
    register_basis,
)
from .cluster import Cluster, ClusterMatcher, Orbit
from .lattice_structure import LatticeStructure
from .local_environment_enumerator import (
    LocalEnvironmentEnumeration,
    LocalEnvironmentEnumerator,
    NEBEndpointPair,
)
from .local_lattice_structure import LocalLatticeStructure
from .local_site_order import LocalSiteOrder
from .occupation import Occupation
from .species import SiteMapping

__all__ = [
    "LatticeStructure",
    "Occupation",
    "LocalLatticeStructure",
    "LocalEnvironmentEnumerator",
    "LocalEnvironmentEnumeration",
    "NEBEndpointPair",
    "ActiveSiteOrder",
    "SiteMapping",
    "LocalSiteOrder",
    "Cluster",
    "Orbit",
    "ClusterMatcher",
    "BasisFunction",
    "BasisOccupation",
    "OccupationBasis",
    "ChebyshevBasis",
    "register_basis",
    "get_basis",
]

# Names that used to be exported here, and the module that has them.
_MOVED = {
    "ClusterMatch": "cluster",
    "match_clusters": "cluster",
    "ordered_site_hash": "local_site_order",
    "ordered_site_signature": "local_site_order",
    "enumerate_local_environments": "local_environment_enumerator",
    "enumerate_neb_endpoint_pairs": "local_environment_enumerator",
    "generate_neb_endpoint_pair": "local_environment_enumerator",
    "prepare_cutoff_neighbor_lookup": "neighbors",
    "get_cutoff_neighbor_info": "neighbors",
    "prepare_range_cutoff_neighbor_lookup": "neighbors",
    "get_range_cutoff_neighbor_info": "neighbors",
    "prepare_range_cutoff_neighbor_lookup_from_preset": "neighbors",
    "structure_from_sites": "sites",
    "site_index_key": "sites",
    "make_kmc_supercell": "sites",
    "kmc_info_key": "sites",
    "find_site_by_wyckoff_sequence_label_and_supercell": "sites",
    "find_site_by_wyckoff_sequence_and_label": "sites",
    "build_site_index": "sites",
    "BASIS_REGISTRY": "basis",
}


def __getattr__(name):
    if name in _MOVED:
        import warnings

        module = f"kmcpy.structure.{_MOVED[name]}"
        warnings.warn(
            f"kmcpy.structure.{name} is no longer exported here; import it from {module}.",
            DeprecationWarning,
            stacklevel=2,
        )
        return getattr(importlib.import_module(module), name)
    raise AttributeError(f"module 'kmcpy.structure' has no attribute {name!r}")
