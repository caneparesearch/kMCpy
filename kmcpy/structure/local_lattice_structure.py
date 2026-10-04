from pymatgen.core import Structure, PeriodicSite, DummySpecies, Molecule
import numpy as np
import logging
from typing import List, Dict, Any

from kmcpy.structure.lattice_structure import LatticeStructure
from kmcpy.structure.active_site_order import ActiveSiteOrder
from kmcpy.structure.cluster import Cluster, ClusterMatcher
from kmcpy.structure.species import species_label
from kmcpy.structure.local_site_order import (
    EVENT_SITE_ORDER,
    LocalSiteOrder,
    ordered_site_hash,
    ordered_site_signature,
)

logger = logging.getLogger(__name__) 
logging.getLogger('pymatgen').setLevel(logging.WARNING)

# Roles of the two hop ends when hop environments are matched (ClusterMatcher
# only lines up sites with the same species and role).
HOP_START_ROLE = "hop start"
HOP_END_ROLE = "hop end"


def symmetry_rotations(structure: Structure) -> list[list[list[float]]]:
    """Distinct Cartesian rotations of ``structure``'s space group, identity first.

    Pass the full crystal (with its fixed sites): the variable sites alone can
    have more symmetry than the crystal.
    """
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

    rotations = [np.eye(3)]
    for operation in SpacegroupAnalyzer(structure).get_symmetry_operations(cartesian=True):
        rotation = np.round(operation.rotation_matrix, 8)
        if not any(np.allclose(rotation, known, atol=1e-6) for known in rotations):
            rotations.append(rotation)
    return [rotation.tolist() for rotation in rotations]

def resolve_center_site(structure: Structure, center) -> tuple[PeriodicSite, int | None]:
    """Return ``(center_site, center_index)`` for a local-environment center.

    ``center`` is a site index of ``structure`` or fractional coordinates. For
    coordinates, the center is a dummy ``X`` site and ``center_index`` is
    ``None``.
    """
    if isinstance(center, int):
        return structure[center], center
    if isinstance(center, (list, tuple, np.ndarray)):
        return (
            PeriodicSite(
                species=DummySpecies("X"),
                coords=center,
                coords_are_cartesian=False,
                lattice=structure.lattice.copy(),
            ),
            None,
        )
    raise ValueError("Center must be an index or a list of fractional coordinates.")


class LocalLatticeStructure(LatticeStructure):
    """
    Class to handle local environment around a site in a structure.

    ``center`` defines the local-environment origin. It can be either an active
    site from the template structure or an abstract fractional coordinate:

    - ``center=int`` is interpreted as a primitive-template site index before
      active-site filtering. The site must be mutable under ``site_mapping`` and
      is converted to the compact active-site index.
    - ``center=(x, y, z)`` is treated as a fractional-coordinate point. No atom
      is created in the occupation vector; the coordinate is only the geometric
      origin for the cutoff sphere.

    ``local_site_order`` only controls ordering of the sites found around this
    center. Its ``exclude_center_site`` flag removes the real center atom when
    the center is an atom. For an abstract center, it removes a site only if an
    existing atom lies at the center coordinate within tolerance.
    """
    def __init__(self, template_structure:Structure, 
                 center, cutoff, 
                 site_mapping=None,
                 basis_type = 'chebyshev',
                 is_write_basis=False, 
                 local_site_order=None,
                 exclude_center_site=None):
        # Work on a copy so local environment construction never mutates the caller's structure.
        working_structure = template_structure.copy()
        active_site_order = ActiveSiteOrder.from_structure_and_mapping(
            working_structure, site_mapping
        )
        if isinstance(center, int):
            primitive_to_active = active_site_order.primitive_to_active
            if center not in primitive_to_active:
                raise ValueError(
                    f"center site {center} is fixed by site_mapping and is "
                    "not part of the active-site index space"
                )
            center = primitive_to_active[center]
        working_structure = active_site_order.active_structure()
        working_structure.remove_oxidation_states()
        order = LocalSiteOrder.resolve(local_site_order)
        if exclude_center_site is not None:
            order = order.with_exclude_center_site(exclude_center_site)

        super().__init__(template_structure=working_structure, site_mapping=site_mapping,
                         basis_type=basis_type)
        self.active_site_order = active_site_order
        self.cutoff = cutoff
        self.is_write_basis = is_write_basis
        self.local_site_order = order

        self.center_site, self.center_index = resolve_center_site(
            self.template_structure, center
        )
        local_env_sites = self.local_site_order.order_local_env_sites(
            self.template_structure.get_sites_in_sphere(
                self.center_site.coords, cutoff, include_index=True
            ),
            self.center_site,
            self.center_index,
        )

        self.site_indices = [site[2] for site in local_env_sites]
        
        local_env_structure_sites = [site[0] for site in local_env_sites]

        local_env_structure = Molecule.from_sites(local_env_structure_sites)
        local_env_structure.translate_sites(np.arange(0, len(local_env_structure), 1).tolist(), -1 * self.center_site.coords)
        if is_write_basis:
            from pymatgen.symmetry.analyzer import PointGroupAnalyzer
            logger.info("Local environment: ")
            logger.info(local_env_structure)
            local_env_structure.to(fmt="xyz", filename="local_env.xyz")
            logger.info(
            "The point group of local environment is: %s",
            PointGroupAnalyzer(local_env_structure).sch_symbol,
            )
        self.structure = local_env_structure
        self.local_environment_signature = ordered_site_signature(self.structure)
        self.local_environment_hash = ordered_site_hash(self.local_environment_signature)


    @staticmethod
    def sort_neighbor_info(neighbor_info: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Deterministically sort neighbor dictionaries while preserving all metadata.

        The order matches the historical event-generator behavior:
        species first, then x coordinate.
        """
        order = LocalSiteOrder.from_name(EVENT_SITE_ORDER)
        return sorted(neighbor_info, key=lambda x: order._sort_key(x["site"]))

    @classmethod
    def ordered_neighbor_info_from_finder(
        cls,
        structure: Structure,
        center_index: int,
        local_env_finder,
    ) -> List[Dict[str, Any]]:
        """
        Fetch near-neighbor dictionaries from a finder and return deterministic order.

        This keeps keys such as image/local_index/label intact for downstream
        primitive-to-supercell mapping.
        """
        return cls.sort_neighbor_info(local_env_finder.get_nn_info(structure, center_index))
    
    def to_cluster(self):
        """Return this local environment as a finite structural cluster."""
        return Cluster.from_sites(
            self.structure,
            site_indices=self.site_indices,
        )
    
    def match_with_reference(
        self,
        reference_local_env: 'LocalLatticeStructure',
        rtol: float = 1e-3,
        atol: float = 1e-3,
        find_nearest_if_fail: bool = False
    ) -> 'LocalLatticeStructure':
        """
        Create a new LocalLatticeStructure with neighbors reordered to match reference.
        
        Args:
            reference_local_env: Reference local environment to match
            rtol: Relative tolerance for matching
            atol: Absolute tolerance for matching
            find_nearest_if_fail: Find approximate match if exact match fails
            
        Returns:
            New LocalLatticeStructure with reordered neighbors
        """
        match = ClusterMatcher(
            reference_local_env.to_cluster(),
            rtol=rtol,
            atol=atol,
        ).match(
            self.to_cluster(),
            find_nearest_if_fail=find_nearest_if_fail,
        )

        matched_local_env = self.__class__.__new__(self.__class__)
        matched_local_env.__dict__.update(self.__dict__.copy())
        matched_local_env.structure = Molecule.from_sites(
            [self.structure[index] for index in match.reference_to_candidate]
        )
        matched_local_env.site_indices = [
            self.site_indices[index] for index in match.reference_to_candidate
        ]
        matched_local_env.local_environment_signature = ordered_site_signature(
            matched_local_env.structure
        )
        matched_local_env.local_environment_hash = ordered_site_hash(
            matched_local_env.local_environment_signature
        )
        return matched_local_env
    
    def get_environment_signature(self) -> tuple:
        """Get a signature that uniquely identifies the environment type."""
        return self.to_cluster().signature

    def get_ordered_site_signature(self) -> list[dict[str, Any]]:
        """Get an order-sensitive signature for this local environment."""
        return ordered_site_signature(self.structure)

    def get_ordered_site_hash(self) -> str:
        """Get an order-sensitive hash for this local environment."""
        return ordered_site_hash(self.get_ordered_site_signature())
    
    def is_equivalent_to(
        self,
        other_local_env: 'LocalLatticeStructure',
        rtol: float = 1e-3,
        atol: float = 1e-3
    ) -> bool:
        """
        Check if this local environment is equivalent to another.
        
        Args:
            other_local_env: Other local environment to compare
            rtol: Relative tolerance for comparison
            atol: Absolute tolerance for comparison
            
        Returns:
            True if environments are equivalent
        """
        try:
            ClusterMatcher(
                self.to_cluster(),
                rtol=rtol,
                atol=atol,
            ).match(other_local_env.to_cluster())
        except ValueError:
            return False
        return True

    @classmethod
    def from_lattice_structure(cls, lattice_structure: LatticeStructure, center, cutoff,
                               site_mapping=None, basis_type='chebyshev',
                               is_write_basis=False,
                               local_site_order=None, exclude_center_site=None):
        """
        Create a LocalLatticeStructure from an existing LatticeStructure.
        
        Args:
            lattice_structure (LatticeStructure): The base lattice structure.
            center: Center of the local environment: a site index of
                ``lattice_structure.template_structure``, fractional
                coordinates, or an event of this lattice (centered on its
                first mobile-ion site).
            cutoff (float): Cutoff distance for the local environment.
            site_mapping (dict): Mapping of species to sites.
            basis_type (str): Type of basis to use.
            is_write_basis (bool): Whether to write the basis to a file.
        
        Returns:
            LocalLatticeStructure: The created local lattice structure.
        """
        if hasattr(center, "mobile_ion_indices"):
            active_site = int(center.mobile_ion_indices[0])
            center = int(lattice_structure.active_site_order.active_to_primitive[active_site])
        local = cls(
            template_structure=lattice_structure.template_structure,
            center=center,
            cutoff=cutoff,
            site_mapping=(
                site_mapping
                if site_mapping is not None
                else lattice_structure.site_mapping
            ),
            basis_type=basis_type,
            is_write_basis=is_write_basis,
            local_site_order=local_site_order,
            exclude_center_site=exclude_center_site,
        )
        local.symmetry_rotations = symmetry_rotations(lattice_structure.template_structure)
        return local

    @classmethod
    def from_hop(
        cls,
        lattice_structure: LatticeStructure,
        hop: tuple[str, str],
        cutoff: float,
        local_site_order=None,
        basis_type: str = "chebyshev",
    ) -> "LocalLatticeStructure":
        """The local environment of a hop: sites within ``cutoff`` of either end.

        ``hop`` is ``(start, end)`` CIF labels, e.g. ``("Na1", "Na2")``. The
        reference hop runs from the first ``start`` site to its nearest
        ``end`` site; the environment holds the variable sites within
        ``cutoff`` of either end, without the two hop sites (one is always
        occupied and the other empty). Positions are relative to the hop
        midpoint; ``hop_vector`` points from start to end. Use
        :meth:`sites_of` to list another hop's sites in this order.
        """
        start_label, end_label = hop
        template = lattice_structure.template_structure
        starts = [index for index, site in enumerate(template) if site.properties.get("label") == start_label]
        if not starts:
            labels = sorted({str(site.properties.get("label")) for site in template})
            raise ValueError(f"No site labelled {start_label!r}; labels: {labels}")
        start_site = template[starts[0]]
        ends = [
            neighbor
            for neighbor in template.get_neighbors(start_site, 2 * cutoff)
            if neighbor.properties.get("label") == end_label
        ]
        if not ends:
            raise ValueError(f"No {end_label!r} site within {2 * cutoff} Angstrom of {start_label!r}")
        end_coords = min(ends, key=lambda neighbor: neighbor.nn_distance).coords
        start_coords = start_site.coords
        hop_vector = end_coords - start_coords
        midpoint = (start_coords + end_coords) / 2
        local = cls(
            template_structure=template,
            center=list(template.lattice.get_fractional_coords(midpoint)),
            cutoff=cutoff + np.linalg.norm(hop_vector) / 2,
            site_mapping=lattice_structure.site_mapping,
            basis_type=basis_type,
            local_site_order=EVENT_SITE_ORDER if local_site_order is None else local_site_order,
        )
        # Keep the sites within cutoff of either end, without the ends themselves.
        kept = []
        for position, (offset, index) in enumerate(zip(local.structure.cart_coords, local.site_indices)):
            coords = offset + midpoint
            to_start = np.linalg.norm(coords - start_coords)
            to_end = np.linalg.norm(coords - end_coords)
            if min(to_start, to_end) < 1e-3 or min(to_start, to_end) > cutoff:
                continue
            kept.append(position)
        local.structure = Molecule.from_sites([local.structure[position] for position in kept])
        local.site_indices = [local.site_indices[position] for position in kept]
        local.cutoff = cutoff
        local.hop = (start_label, end_label)
        local.hop_vector = hop_vector.tolist()
        local.symmetry_rotations = symmetry_rotations(template)
        local.local_environment_signature = ordered_site_signature(local.structure)
        local.local_environment_hash = ordered_site_hash(local.local_environment_signature)
        return local

    def hop_cluster(self) -> Cluster:
        """This hop environment as a cluster, with the two hop ends as role-tagged sites."""
        if getattr(self, "hop", None) is None:
            raise ValueError("Not a hop environment; build it with LocalLatticeStructure.from_hop")
        cached = getattr(self, "_hop_cluster", None)
        if cached is not None:
            return cached
        half = np.asarray(self.hop_vector) / 2
        self._hop_cluster = Cluster(
            species=[species_label(site.specie) for site in self.structure] + ["X", "X"],
            coords=list(self.structure.cart_coords) + [-half, half],
            roles=[""] * len(self.structure) + [HOP_START_ROLE, HOP_END_ROLE],
        )
        return self._hop_cluster

    def sites_of(self, structure: Structure, start: int, end: int) -> list[int]:
        """Sites of ``structure`` around the hop ``start`` -> ``end``, in this environment's order.

        ``structure`` is a cell of the same lattice (e.g. the simulated
        supercell's variable sites) and ``start``/``end`` are its site
        indices. The hop's environment is matched to this one with the hop
        ends fixed, so every site sits where it does in the reference hop.
        """
        start_coords = structure[start].coords
        _, image = structure[start].distance_and_image(structure[end])
        end_coords = structure.lattice.get_cartesian_coords(structure[end].frac_coords + image)
        midpoint = (start_coords + end_coords) / 2
        found: dict[int, np.ndarray] = {}
        for center in (start_coords, end_coords):
            for neighbor in structure.get_sites_in_sphere(center, self.cutoff):
                if neighbor.index in (start, end):
                    at_end = min(
                        np.linalg.norm(neighbor.coords - start_coords),
                        np.linalg.norm(neighbor.coords - end_coords),
                    ) < 1e-3
                    if at_end:
                        continue
                    raise ValueError(
                        f"The cell is too small for a {self.cutoff} Angstrom hop environment: "
                        f"a copy of hop site {neighbor.index} is in it; use a larger supercell."
                    )
                previous = found.get(neighbor.index)
                if previous is not None and np.linalg.norm(previous - neighbor.coords) > 1e-3:
                    raise ValueError(
                        f"The cell is too small for a {self.cutoff} Angstrom hop environment: "
                        f"site {neighbor.index} appears twice; use a larger supercell."
                    )
                found[neighbor.index] = neighbor.coords
        indices = list(found)
        reference = self.hop_cluster()
        candidate = Cluster(
            site_indices=indices + [start, end],
            species=[species_label(structure[index].specie) for index in indices] + ["X", "X"],
            coords=[found[index] - midpoint for index in indices] + [start_coords - midpoint, end_coords - midpoint],
            roles=[""] * len(indices) + [HOP_START_ROLE, HOP_END_ROLE],
        )
        if candidate.signature != reference.signature:
            raise ValueError(
                f"The hop {start} -> {end} has {len(indices)} environment sites "
                f"({candidate.signature}); the reference hop has {reference.signature}."
            )
        match = ClusterMatcher(reference).match(candidate)
        return list(match.ordered_candidate_indices[: len(self.structure)])
