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
        # Fixed atoms near the hop: a rotation is only a symmetry of the hop if
        # it also maps these onto themselves (the variable sites alone can be
        # more symmetric than the crystal).
        fixed = {}
        for center in (start_coords, end_coords):
            for neighbor in template.get_sites_in_sphere(center, cutoff):
                allowed = lattice_structure.allowed_species[neighbor.index]
                if allowed and len(allowed) > 1:
                    continue
                offset = neighbor.coords - midpoint
                fixed[tuple(np.round(offset, 4))] = (species_label(neighbor.specie), offset)
        local.fixed_species = [label for label, _ in fixed.values()]
        local.fixed_offsets = [offset.tolist() for _, offset in fixed.values()]
        local.hop_operations, local.hop_swaps = local._hop_symmetry(same_ends=start_label == end_label)
        return local

    def _site_classes(self) -> list[str]:
        return [species_label(site.specie) for site in self.structure]

    def _hop_symmetry(self, same_ends: bool) -> tuple[list, list]:
        """Rotations about the hop midpoint that map the hop's neighborhood onto itself.

        Returns the rotations that keep the hop direction and those that
        reverse it (the latter only when both ends are the same kind of site).
        """
        vector = np.asarray(self.hop_vector)
        points = np.vstack([self.structure.cart_coords, np.asarray(self.fixed_offsets).reshape(-1, 3)])
        labels = self._site_classes() + [f"fixed:{label}" for label in self.fixed_species]
        keep, swap = [], []
        for rotation in self.symmetry_rotations:
            rotation = np.asarray(rotation)
            rotated_vector = rotation @ vector
            if np.allclose(rotated_vector, vector, atol=1e-3):
                target = keep
            elif same_ends and np.allclose(rotated_vector, -vector, atol=1e-3):
                target = swap
            else:
                continue
            if _maps_onto_itself(points @ rotation.T, points, labels):
                target.append(rotation.tolist())
        return keep, swap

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

    def sites_of(self, lattice_structure: LatticeStructure, start: int, end: int) -> list[int]:
        """Active sites of ``lattice_structure`` around the hop ``start`` -> ``end``, in this order.

        ``lattice_structure`` is a cell of the same lattice (e.g. the simulated
        supercell) and ``start``/``end`` are its active-site indices. The
        environment is placed with a crystal rotation that maps the reference
        hop onto this hop and its whole neighborhood (fixed atoms included)
        onto this hop's neighborhood; the sites are then looked up by position.
        """
        order = lattice_structure.active_site_order
        structure, lookup, active_of = self._position_lookup(lattice_structure)
        first = int(order.active_to_original[start])
        second = int(order.active_to_original[end])
        start_coords = structure[first].coords
        _, image = structure[first].distance_and_image(structure[second])
        end_coords = structure.lattice.get_cartesian_coords(structure[second].frac_coords + image)
        vector = end_coords - start_coords
        midpoint = (start_coords + end_coords) / 2
        offsets = np.asarray(self.structure.cart_coords)
        fixed_offsets = np.asarray(self.fixed_offsets).reshape(-1, 3)
        classes = self._site_classes()
        for rotation in self.symmetry_rotations:
            rotation = np.asarray(rotation)
            if not np.allclose(rotation @ np.asarray(self.hop_vector), vector, atol=1e-3):
                continue
            sites = [lookup(structure, midpoint + rotation @ offset) for offset in offsets]
            if any(site is None or active_of[site] is None for site in sites):
                continue
            if any(species_label(structure[site].specie) != label for site, label in zip(sites, classes)):
                continue
            fixed = [lookup(structure, midpoint + rotation @ offset) for offset in fixed_offsets]
            if any(site is None or species_label(structure[site].specie) != label
                   for site, label in zip(fixed, self.fixed_species)):
                continue
            if len(set(sites)) != len(sites):
                raise ValueError(
                    f"The cell is too small for a {self.cutoff} Angstrom hop environment: "
                    "a site appears twice; use a larger supercell."
                )
            if start in (active_of[site] for site in sites) or end in (active_of[site] for site in sites):
                raise ValueError(
                    f"The cell is too small for a {self.cutoff} Angstrom hop environment: "
                    "a copy of a hop site is in it; use a larger supercell."
                )
            return [active_of[site] for site in sites]
        raise ValueError(
            f"No symmetry operation of the crystal maps the reference hop onto the hop {start} -> {end}"
        )

    def _position_lookup(self, lattice_structure: LatticeStructure):
        """The cell's full structure, a site lookup by position, and active index per site."""
        cached = getattr(self, "_lookup_cache", None)
        if cached is not None and cached[0] is lattice_structure:
            return cached[1]
        order = lattice_structure.active_site_order
        structure = order.full_structure()
        keys = {_position_key(site.frac_coords): index for index, site in enumerate(structure)}
        active_of = [None] * len(structure)
        for active_index, original in enumerate(order.active_to_original):
            active_of[int(original)] = active_index

        def lookup(cell, cart):
            return keys.get(_position_key(cell.lattice.get_fractional_coords(cart)))

        result = (structure, lookup, active_of)
        self._lookup_cache = (lattice_structure, result)
        return result


def _position_key(frac_coords) -> tuple:
    """Hashable key of a fractional position in the cell (wrapped, 1e-4 resolution)."""
    wrapped = np.round(np.mod(np.asarray(frac_coords, dtype=float), 1.0), 4) % 1.0
    return tuple(np.round(wrapped, 4))


def _maps_onto_itself(rotated, points, labels, tol: float = 1e-3) -> bool:
    """Whether ``rotated`` points land on ``points`` with the same labels."""
    for point, label in zip(rotated, labels):
        distances = np.linalg.norm(points - point, axis=1)
        match = np.flatnonzero(distances < tol)
        if not any(labels[index] == label for index in match):
            return False
    return True
