"""The cluster space of a local cluster expansion: a hop's local environment and its clusters.

A ``LocalClusterSpace`` is the "basis set" of a local cluster expansion: the
local sites around a hop (center, cutoff, site order, allowed species) and the
clusters and cluster functions on them. It describes; it predicts nothing. A
``LocalClusterExpansion`` is a cluster space plus fitted coefficients.
"""

from itertools import product
from typing import Mapping, Optional, Sequence
import hashlib
import json
import logging
import warnings

import numpy as np
from pymatgen.core import Structure

from kmcpy.models.basis import BasisFunction, ChebyshevBasis
from kmcpy.models.lce_kernels import (
    correlation,
    decorated_correlation,
    flatten_cluster_indices,
    typed_nested_indices,
)
from kmcpy.structure.cluster import (
    Cluster,
    Orbit,
    cluster_orientations,
    enumerate_clusters,
    local_site_lookup,
    orbits_by_shape,
    orbits_by_symmetry,
)
from kmcpy.structure.local_lattice_structure import LocalLatticeStructure, symmetry_rotations
from kmcpy.structure.local_ordering_convention import (
    EVENT_SITE_ORDER,
    LocalOrderingConvention,
    ordered_site_hash,
    ordered_site_signature,
)
from kmcpy.structure.lattice_structure import LatticeStructure
from kmcpy.structure.species import species_label

logger = logging.getLogger(__name__)

# Version of the correlation features in model files. 2 (kMCpy 0.5): for sites
# with three or more species, the site functions are orthonormal and the
# decorations are summed over every ordering of each cluster. Binary sites
# give the same features in every version.
FEATURE_VERSION = 2
DEFAULT_CLUSTER_CUTOFFS = {2: 6.0, 3: 6.0}


class LocalClusterSpace:
    """The local environment of a hop and the clusters on it (no coefficients).

    Build one with ``build`` (lattice, center site or hop, cutoff, cluster
    sizes). It gives correlation
    vectors (``correlations``, ``features`` for NEB entries) and reads
    NEB endpoints are read onto its sites by ``kmcpy.io.neb.match_neb_entry``. Attach
    coefficients with ``LocalClusterExpansion(space)``.
    """

    def __init__(self):
        # Local environment.
        self.local_lattice_structure: LocalLatticeStructure | None = None  # build only
        self.center_site = None
        self.local_env_structure = None
        self.basis = None
        self.local_site_order: LocalOrderingConvention = LocalOrderingConvention.resolve(None)
        self.local_environment_signature: list[dict] | None = None
        self.local_environment_hash: str | None = None
        # Allowed species labels of each local site, in local-site order.
        self.local_allowed_species: list[list[str]] | None = None
        # Fixed atoms near the environment (species, Cartesian offsets from its
        # center): reading an NEB endpoint with a rotation requires them to be
        # there too. ``None`` for model files written without them.
        self.fixed_species: list[str] | None = None
        self.fixed_offsets: list[list[float]] | None = None
        # Cartesian rotations of the crystal's symmetry (identity first), used
        # to read environments of symmetry-equivalent sites from NEB cells.
        self.symmetry_rotations: list[list[list[float]]] | None = None
        # Lattice vectors (rows, Angstrom) of the cell the space was built on.
        # The lattice's unit cell (every site and its allowed species): NEB
        # endpoints are placed on it before their environments are read.
        self.unit_cell: LatticeStructure | None = None

        # Clusters and correlation-vector terms.
        self.clusters: list[Cluster] | None = None  # build only
        self.orbits: list[Orbit] | None = None
        self.orbit_fingerprints: list[str] | None = None
        self.basis_site_state_counts: list[int] | None = None
        self.cluster_site_indices = None  # numba typed List: [feature][cluster][site]
        self.correlation_basis_indices = None  # same shape, decorated features only
        self.site_basis_values: np.ndarray | None = None
        self.correlation_feature_metadata: list[dict] | None = None
        self.correlation_fingerprints: list[str] | None = None
        # Hop-centered spaces: the hop's labels, start->end vector, and the
        # rotations about its midpoint that keep the hop (orbits use these).
        self.hop: tuple[str, str] | None = None
        self.hop_vector: list[float] | None = None
        self.hop_operations: list | None = None
        # Rotations that reverse a hop between identical sites (empty otherwise).
        self.hop_swaps: list | None = None
        self._flat_cluster_indices_cache = None

    @classmethod
    def build(
        cls,
        structure,
        site=None,
        hop=None,
        cutoff: float = 4.0,
        cluster_cutoffs: Mapping[int, float] | None = None,
        local_site_order=None,
    ) -> "LocalClusterSpace":
        """Cluster space of a lattice's hops (a new object).

        Args:
            structure: The ``LatticeStructure`` (unit cell), or a
                ``LocalLatticeStructure`` that already defines the local
                sites (then ``site``, ``hop``, ``cutoff`` and
                ``local_site_order`` are not used).
            site: Center the local environment on the hops' start site: a CIF
                site label such as ``"Na1"`` (or a template site index).
                Default: the first site that can hold a vacancy.
            hop: ``(start, end)`` CIF labels, e.g. ``("Na1", "Na2")``, to
                center the environment on each hop instead: the sites within
                ``cutoff`` of either end, with clusters grouped by the
                symmetry of the hop.
            cutoff: Radius of the local environment (Angstrom).
            cluster_cutoffs: Largest cluster size per cluster type
                (Angstrom), e.g. ``{2: 6.0, 3: 6.0}`` (the default): pairs and
                triplets up to 6 Angstrom, no quadruplets.
            local_site_order: Order of the local sites; the default is the
                order of the event generator, so the space lines up with
                events from ``kmcpy.HopEvents``.
        """
        if isinstance(structure, LocalLatticeStructure):
            if site is not None or hop is not None:
                raise ValueError("site= and hop= need a LatticeStructure, not a LocalLatticeStructure")
            local = structure
        elif hop is not None:
            if site is not None:
                raise ValueError("Give one of site= or hop=")
            local = LocalLatticeStructure.from_hop(
                structure, tuple(hop), cutoff, local_site_order=local_site_order
            )
        else:
            local = LocalLatticeStructure.from_lattice_structure(
                structure,
                center=center_site_index(structure, site),
                cutoff=cutoff,
                local_site_order=EVENT_SITE_ORDER if local_site_order is None else local_site_order,
            )
        space = cls()
        space._build(local, cluster_cutoff_list(cluster_cutoffs))
        return space

    @property
    def n_sites(self) -> int:
        """Number of local sites."""
        return len(self.local_env_structure) if self.local_env_structure is not None else 0

    @property
    def n_functions(self) -> int:
        """Number of cluster functions (length of a correlation vector)."""
        return len(self.get_orbit_fingerprints())

    def _restore_correlation_fingerprints(self, stored_orbit_fingerprints) -> None:
        """Rebuild correlation fingerprints and check them against the stored ones."""
        if self.correlation_fingerprints is None:
            if self.correlation_feature_metadata is not None:
                self.correlation_fingerprints = [
                    self._decorated_feature_fingerprint(
                        self.orbits[int(metadata["orbit_index"])],
                        metadata,
                    )
                    for metadata in self.correlation_feature_metadata
                ]
            elif (
                stored_orbit_fingerprints is not None
                and len(stored_orbit_fingerprints) != len(self.orbits)
            ):
                self.correlation_fingerprints = [
                    str(value) for value in stored_orbit_fingerprints
                ]
        expected_orbit_fingerprints = self.get_orbit_fingerprints()
        if (
            stored_orbit_fingerprints is not None
            and list(stored_orbit_fingerprints) != expected_orbit_fingerprints
        ):
            raise ValueError(
                "Serialized LocalClusterExpansion orbit_fingerprints do not "
                "match reconstructed correlation features."
            )
        self.orbit_fingerprints = expected_orbit_fingerprints

    @staticmethod
    def _iter_cluster_site_indices(cluster_site_indices):
        for orbit in cluster_site_indices:
            for cluster in orbit:
                for site_idx in cluster:
                    yield int(site_idx)

    def get_orbit_fingerprints(self) -> list[str]:
        """Return orbit fingerprints in the same order as the correlation vector."""
        if self.correlation_fingerprints is not None:
            return [str(value) for value in self.correlation_fingerprints]
        if self.orbits is None:
            return []
        return [orbit.fingerprint for orbit in self.orbits]

    def validate_reference_lattice_structure(
        self,
        reference_local_lattice_structure: LocalLatticeStructure,
    ) -> None:
        """
        Validate that a reference local lattice has the same site order as the model.

        Args:
            reference_local_lattice_structure: Reference used to map structures
                into occupation vectors.

        Raises:
            ValueError: If the reference order is incompatible with this model.
        """
        if self.cluster_site_indices is None:
            raise ValueError("LocalClusterExpansion model must define cluster_site_indices.")

        model_hash = self.local_environment_hash
        if model_hash and hasattr(reference_local_lattice_structure, "get_ordered_site_hash"):
            reference_hash = reference_local_lattice_structure.get_ordered_site_hash()
            if reference_hash != model_hash:
                raise ValueError(
                    "Reference LocalLatticeStructure order does not match "
                    "the LocalClusterExpansion model."
                )

        cluster_site_indices = list(
            self._iter_cluster_site_indices(self.cluster_site_indices)
        )
        if cluster_site_indices and (
            min(cluster_site_indices) < 0
            or max(cluster_site_indices) >= len(reference_local_lattice_structure.site_indices)
        ):
            raise ValueError(
                "LocalClusterExpansion cluster_site_indices are incompatible "
                "with the reference LocalLatticeStructure site order."
            )

    def correlations(self, occupation) -> np.ndarray:
        """Correlation vector of a local occupation (one state per local site)."""
        corr = np.empty(len(self.cluster_site_indices))
        self.fill_correlations(corr, np.asarray(occupation))
        return corr

    def get_occ_corr_from_structure(
        self,
        structure: Structure,
        reference_local_lattice_structure: Optional[LocalLatticeStructure] = None,
        tol=None,
    ):
        """
        Compute occupation and correlation vectors from a structure.

        Args:
            structure: Structure to featurize.
            reference_local_lattice_structure: Reference local lattice used to
                map structure sites into the model's local site order. If omitted,
                the model must carry ``local_lattice_structure`` from ``build``.
            tol: Largest atom-site distance in Angstrom (default 1).

        Returns:
            tuple: ``(occupation, correlation)``.
        """
        reference = reference_local_lattice_structure or self.local_lattice_structure
        if reference is None:
            raise ValueError(
                "Cannot compute correlation from structure without a reference "
                "LocalLatticeStructure. Pass reference_local_lattice_structure "
                "or build the model in memory first."
            )

        self.validate_reference_lattice_structure(reference)


        structure_for_occ = structure.copy()
        active_site_order = getattr(reference, "active_site_order", None)
        if active_site_order is not None:
            structure_for_occ = active_site_order.filter_active_structure(
                structure_for_occ, tol=tol
            )
        structure_for_occ.remove_oxidation_states()

        occ = reference.get_occ_from_structure(
            structure_for_occ,
            tol=tol,
        )
        local_occ = occ[reference.site_indices]
        corr = np.empty(shape=len(self.cluster_site_indices))
        self.fill_correlations(corr, local_occ)
        return occ, corr

    def get_corr_from_structure(
        self,
        structure: Structure,
        reference_local_lattice_structure: Optional[LocalLatticeStructure] = None,
        tol=None,
    ):
        '''get_corr_from_structure() returns a correlation numpy array.
        '''
        _, corr = self.get_occ_corr_from_structure(
            structure,
            reference_local_lattice_structure=reference_local_lattice_structure,
            tol=tol,
        )
        return corr

    def _cluster_orientations(self, orbit: Orbit) -> list[list[tuple[int, ...]]]:
        """``cluster_orientations`` of ``orbit`` under this space's symmetry (the hop's operations, if hop-centered)."""
        operations = self.hop_operations if self.hop_vector is not None else None
        return cluster_orientations(orbit, self.local_env_structure, operations)

    def feature_partners(self) -> list[int] | None:
        """For each cluster function, the function it becomes when the hop is reversed.

        Only for hops between identical sites (``hop_swaps``); ``None``
        otherwise. A function can be its own partner.
        """
        if not self.hop_swaps:
            return None
        offsets = np.asarray(self.local_env_structure.cart_coords)
        site_at = local_site_lookup(offsets)
        swap = np.asarray(self.hop_swaps[0])
        member_of = {}
        for orbit_index, orbit in enumerate(self.orbits):
            for cluster in orbit.clusters:
                member_of[tuple(sorted(cluster.site_indices))] = (orbit_index, tuple(cluster.site_indices))
        orbit_partner = []
        position_maps = []
        for orbit in self.orbits:
            sites = orbit.clusters[0].site_indices
            image = [site_at(swap @ offsets[index]) for index in sites]
            partner, member = member_of[tuple(sorted(image))]
            orbit_partner.append(partner)
            # Position k of the partner's clusters holds the image of position image.index(member[k]).
            position_maps.append([image.index(site) for site in member])
        if not self.is_decorated():
            return orbit_partner
        feature_of = {
            (int(meta["orbit_index"]), tuple(meta["basis_indices"])): index
            for index, meta in enumerate(self.correlation_feature_metadata)
        }
        automorphisms = {}
        partners = []
        for meta in self.correlation_feature_metadata:
            orbit_index = int(meta["orbit_index"])
            decoration = meta["basis_indices"]
            moved = tuple(decoration[position] for position in position_maps[orbit_index])
            partner = orbit_partner[orbit_index]
            if len(set(moved)) > 1:
                if partner not in automorphisms:
                    orbit = self.orbits[partner]
                    automorphisms[partner] = _automorphisms(
                        orbit.clusters[0].site_indices, self._cluster_orientations(orbit)[0]
                    )
                moved = _canonical_decoration(moved, automorphisms[partner])
            partners.append(feature_of[(partner, moved)])
        return partners

    def tie_matrix(self, symmetry: str) -> np.ndarray:
        """Matrix tying coefficients of reversed-hop partners (see ``fit_lce_coefficients``).

        ``"symmetric"``: partners share a coefficient (E_KRA, unchanged when
        the hop is reversed). ``"antisymmetric"``: partners get opposite
        coefficients and self-partners drop out (an energy change, which
        flips sign when the hop is reversed).
        """
        partners = self.feature_partners()
        count = self.n_functions
        if partners is None:
            return np.eye(count)
        columns = []
        done = set()
        for feature, partner in enumerate(partners):
            if feature in done:
                continue
            done.update((feature, partner))
            column = np.zeros(count)
            if symmetry == "symmetric":
                column[feature] = column[partner] = 1.0
            elif symmetry == "antisymmetric":
                if partner == feature:
                    continue
                column[feature], column[partner] = 1.0, -1.0
            else:
                raise ValueError(f"symmetry must be 'symmetric' or 'antisymmetric', got {symmetry!r}")
            columns.append(column)
        return np.array(columns).T.reshape(count, len(columns))

    def _configure_correlation_terms(
        self,
        local_lattice_structure: LocalLatticeStructure,
    ) -> None:
        """Configure correlation-vector terms for the selected site basis."""
        local_site_indices = [int(index) for index in local_lattice_structure.site_indices]
        self.basis_site_state_counts = [
            len(local_lattice_structure.allowed_species[site_index])
            for site_index in local_site_indices
        ]

        if not getattr(self.basis, "uses_state_indices", False):
            self.cluster_site_indices = typed_nested_indices(
                [
                    [cluster.site_indices for cluster in orbit.clusters]
                    for orbit in self.orbits
                ]
            )
            self.correlation_basis_indices = None
            self.site_basis_values = None
            self.correlation_feature_metadata = None
            self.correlation_fingerprints = [orbit.fingerprint for orbit in self.orbits]
            return

        self.site_basis_values = self._build_site_basis_values(
            self.basis_site_state_counts
        )
        cluster_site_indices = []
        cluster_basis_indices = []
        feature_metadata = []
        feature_fingerprints = []

        for orbit_index, orbit in enumerate(self.orbits):
            representative = orbit.clusters[0]
            site_count = len(representative.site_indices)
            basis_counts = [
                self.basis.num_site_basis_functions(self.basis_site_state_counts[int(site)])
                for site in representative.site_indices
            ]
            # A decoration that puts different functions on the sites depends on
            # which site is which: sum it over every ordering of each cluster
            # that the representative's ordering maps onto, and keep one
            # decoration of those the representative's own symmetry relates.
            orderings = automorphisms = None
            if site_count > 1 and max(basis_counts) > 1:
                orderings = self._cluster_orientations(orbit)
                automorphisms = _automorphisms(representative.site_indices, orderings[0])

            for decoration in product(*(range(count) for count in basis_counts)):
                decoration = tuple(int(index) for index in decoration)
                mixed = len(set(decoration)) > 1
                if mixed:
                    if _canonical_decoration(decoration, automorphisms) != decoration:
                        continue
                    sites = [ordering for cluster_orderings in orderings for ordering in cluster_orderings]
                else:
                    # The same function on every site: the order does not matter.
                    sites = [cluster.site_indices for cluster in orbit.clusters]
                cluster_site_indices.append(sites)
                cluster_basis_indices.append([decoration] * len(sites))
                site_state_counts = [
                    self.basis_site_state_counts[int(site_index)]
                    for site_index in representative.site_indices
                ]
                metadata = {
                    "orbit_index": int(orbit_index),
                    "basis_indices": list(decoration),
                    "site_state_counts": site_state_counts,
                }
                if mixed:
                    metadata["symmetrized"] = True
                feature_metadata.append(metadata)
                feature_fingerprints.append(
                    self._decorated_feature_fingerprint(orbit, metadata)
                )

        self.cluster_site_indices = typed_nested_indices(cluster_site_indices)
        self.correlation_basis_indices = typed_nested_indices(
            cluster_basis_indices
        )
        self.correlation_feature_metadata = feature_metadata
        self.correlation_fingerprints = feature_fingerprints

    def _build_site_basis_values(self, site_state_counts: Sequence[int]) -> np.ndarray:
        """Return padded per-local-site basis lookup values."""
        max_states = max(int(count) for count in site_state_counts)
        max_basis_count = max(
            self.basis.num_site_basis_functions(int(count))
            for count in site_state_counts
        )
        values = np.zeros(
            (len(site_state_counts), max_states, max_basis_count),
            dtype=float,
        )
        for site_index, n_states in enumerate(site_state_counts):
            site_values = self.basis.site_basis_values(int(n_states))
            values[
                site_index,
                : site_values.shape[0],
                : site_values.shape[1],
            ] = site_values
        return values

    @staticmethod
    def _decorated_feature_fingerprint(orbit: Orbit, metadata: dict) -> str:
        """Return a stable fingerprint for a decorated orbit feature."""
        payload = {
            "orbit_fingerprint": orbit.fingerprint,
            "basis_indices": metadata["basis_indices"],
            "site_state_counts": metadata["site_state_counts"],
        }
        if metadata.get("symmetrized"):
            payload["symmetrized"] = True
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()

    def fill_correlations(self, corr: np.ndarray, occupation: np.ndarray) -> None:
        """Fill a correlation vector for an occupation array."""
        decorated = self.is_decorated()
        orbit_offsets, cluster_offsets, sites, basis = self.flat_cluster_indices(
            self.correlation_basis_indices if decorated else None
        )
        if decorated:
            decorated_correlation(
                corr,
                occupation.astype(np.int64),
                orbit_offsets,
                cluster_offsets,
                sites,
                basis,
                self.site_basis_values,
            )
        else:
            correlation(corr, occupation, orbit_offsets, cluster_offsets, sites)

    def is_decorated(self) -> bool:
        """Return whether correlations use per-site basis decorations (Chebyshev)."""
        return (
            self.correlation_basis_indices is not None
            and self.site_basis_values is not None
        )

    def flat_cluster_indices(self, correlation_basis_indices=None):
        """Return cached flat (CSR-style) arrays for the nested cluster indices.

        Passing nested ``numba.typed.List`` objects into an ``njit`` function
        costs more than the correlation calculation itself, so the nested
        indices are flattened once per assignment of ``cluster_site_indices``
        or ``correlation_basis_indices``.
        """
        cluster_site_indices = self.cluster_site_indices
        cache = self._flat_cluster_indices_cache
        if (
            cache is not None
            and cache[0] is cluster_site_indices
            and cache[1] is correlation_basis_indices
        ):
            return cache[2]

        flat = flatten_cluster_indices(cluster_site_indices, correlation_basis_indices)
        self._flat_cluster_indices_cache = (
            cluster_site_indices,
            correlation_basis_indices,
            flat,
        )
        return flat

    def write_representative_clusters(self, filename='representative_clusters.txt'):
        """
        Write representative clusters to a text file.
        
        Args:
            filename: Name of the output file
        """
        with open(filename, 'w') as f:
            f.write("Representative Clusters for LocalClusterExpansion\n")
            f.write("=" * 50 + "\n\n")
            f.write("Type\tIndex\tmax_length\tmin_length\tPoint Group\tMultiplicity\n")
            for i, orbit in enumerate(self.orbits):
                cluster = orbit.clusters[0]  # representative cluster
                f.write(f"{cluster.type}\t{i}\t{cluster.max_length:.3f}\t{cluster.min_length:.3f}\t{cluster.sym}\t{orbit.multiplicity}\n")
        logger.info(f"Representative clusters written to {filename}")

    def _orbit_count(self) -> int:
        return len(self.orbits) if self.orbits is not None else 0

    def _local_site_count(self) -> int:
        return len(self.local_env_structure) if self.local_env_structure is not None else 0

    def _build(self, local_lattice_structure: LocalLatticeStructure, cutoff_cluster=(6, 6, 6)) -> None:
        """
        Set up the local environment and its clusters.

        The local-environment center is already defined by
        ``local_lattice_structure``. If that center was a structure site, it may
        be included or excluded according to the local site order. If the center
        was a fractional-coordinate point, it is only a geometric origin and is
        not itself an occupation-vector site.

        Args:
            local_lattice_structure (LocalLatticeStructure): Local environment object containing the structure and center site.
            cutoff_cluster: Largest cluster size [pair, triplet, quadruplet] in Angstrom.

        Notes:
            If the next-step KMC is not based on the same LCE object generated in this step, be careful with two things:
            1) The Ekra generated in this step can be transferred to the KMC, provided the orbits are arranged in the same way as here.
            2) The cluster_site_indices must correspond exactly to the input structure used in the KMC step, which may require reconstruction of an LCE object using the same KMC-input structure.
        """
        self.local_lattice_structure = local_lattice_structure
        self.center_site = local_lattice_structure.center_site
        self.local_env_structure = local_lattice_structure.structure
        self.local_allowed_species = [
            [species_label(specie) for specie in local_lattice_structure.allowed_species[int(index)]]
            for index in local_lattice_structure.site_indices
        ]
        self.fixed_species = getattr(local_lattice_structure, "fixed_species", None)
        self.fixed_offsets = getattr(local_lattice_structure, "fixed_offsets", None)
        self.symmetry_rotations = getattr(local_lattice_structure, "symmetry_rotations", None) or symmetry_rotations(
            local_lattice_structure.template_structure
        )
        self.unit_cell = LatticeStructure(
            local_lattice_structure.active_site_order.template_structure,
            local_lattice_structure.site_mapping,
        )
        self.basis = ChebyshevBasis(
            max_states=max(2, max(len(allowed) for allowed in local_lattice_structure.allowed_species if allowed))
        )
        self.local_site_order = local_lattice_structure.local_site_order
        self.local_environment_signature = (
            local_lattice_structure.get_ordered_site_signature()
        )
        self.local_environment_hash = local_lattice_structure.get_ordered_site_hash()

        self.clusters = enumerate_clusters(local_lattice_structure.structure, cutoff_cluster)

        if getattr(local_lattice_structure, "hop", None) is not None:
            self.hop = tuple(local_lattice_structure.hop)
            self.hop_vector = list(local_lattice_structure.hop_vector)
            self.hop_operations = list(local_lattice_structure.hop_operations)
            self.hop_swaps = list(local_lattice_structure.hop_swaps)
            self.orbits = orbits_by_symmetry(self.clusters, self.local_env_structure, self.hop_operations)
        else:
            self.orbits = orbits_by_shape(self.clusters)
        self._configure_correlation_terms(local_lattice_structure)
        self.orbit_fingerprints = self.get_orbit_fingerprints()
        
                
        logger.info(
            "Type\tIndex\tmax_length\tmin_length\tPoint Group\tMultiplicity"
        )
        for orbit in self.orbits:
            orbit.show_representative_cluster()

    def check_events(self, event_lib, active_site_order=None, name: str = "") -> None:
        """Check that every event's local sites are this model's local sites.

        The model reads an event's sites in its own local-site order, so the
        count must match. For models built by this kMCpy version (which
        record ``local_allowed_species``), the sites must also have the
        model's geometry when the active-site geometry is known; older model
        files do not store their local sites in evaluation order.
        """
        if event_lib is None or self.local_env_structure is None:
            return
        offsets = np.asarray(self.local_env_structure.cart_coords, dtype=float)
        hop_vector = getattr(self, "hop_vector", None)
        if hop_vector is not None:
            # Hop environments are placed relative to the hop, so its two ends
            # must line up too (a reversed hop would not).
            half = np.asarray(hop_vector, dtype=float) / 2
            model_distances = _distance_matrix(np.vstack([offsets, -half, half]))
        else:
            model_distances = _distance_matrix(offsets)
        geometry = (
            self.local_allowed_species is not None
            and getattr(active_site_order, "has_geometry", False)
        )
        if geometry:
            lattice = np.asarray(active_site_order.supercell_lattice, dtype=float)
            frac = np.asarray(active_site_order.active_site_frac_coords, dtype=float)
        library = _as_event_library(event_lib)
        lengths = np.diff(library.local_offsets)
        wrong = np.flatnonzero(lengths != len(offsets))
        if len(wrong):
            index = int(wrong[0])
            raise ValueError(
                f"Event {index} has {int(lengths[index])} local sites but the model "
                f"'{name}' expects {len(offsets)}: the events and the model "
                "use different local environments (cutoff, center, or "
                "whether the center site is included)."
            )
        if not geometry or not len(library):
            return
        sites = library.local_sites.reshape(len(library), len(offsets))
        mobile = library.mobile_site_indices
        if hop_vector is not None:
            sites = np.concatenate([sites, mobile], axis=1)
        # In chunks, to bound the (events, sites, sites) distance arrays.
        chunk = max(1, 2_000_000 // max(sites.shape[1] ** 2, 1))
        for begin in range(0, len(sites), chunk):
            block = sites[begin:begin + chunk]
            # Events of symmetry-equivalent sites see a rotated copy of the
            # environment, so compare distances, not positions.
            delta = frac[block] - frac[mobile[begin:begin + chunk, 0]][:, None, :]
            delta -= np.round(delta)
            points = delta @ lattice
            if hop_vector is not None:
                points = points - points[:, -1:, :] / 2  # from the hop midpoint, like the model
            points = np.concatenate([np.zeros((len(points), 1, 3)), points], axis=1)
            distances = np.linalg.norm(points[:, :, None, :] - points[:, None, :, :], axis=-1)
            mismatch = np.abs(distances - model_distances[None]).max(axis=(1, 2))
            bad = np.flatnonzero(mismatch > 0.1)
            if len(bad):
                index = begin + int(bad[0])
                raise ValueError(
                    f"Event {index}'s local sites are not in the order of the "
                    f"model '{name}' (distances off by up to {mismatch[bad[0]]:.2f} "
                    "Angstrom): build the model with the local-site order the "
                    "events use."
                )

    @classmethod
    def from_dict(cls, data: dict):
        """
        Load a cluster space from its dictionary (or a LocalClusterExpansion payload).
        """
        from pymatgen.core.sites import PeriodicSite
        from pymatgen.core.structure import Molecule

        data = {
            {"MigrationUnit_structure": "migration_unit_structure"}.get(key, key): value
            for key, value in data.items()
        }
        obj = cls()

        if data.get("basis") is not None:
            obj.basis = BasisFunction.from_dict(data["basis"])
        else:
            state_counts = data.get("basis_site_state_counts") or [2]
            obj.basis = ChebyshevBasis(max_states=max(2, max(state_counts)))
        obj.basis_site_state_counts = data.get("basis_site_state_counts")
        obj.local_site_order = LocalOrderingConvention.resolve(data.get("local_site_order"))

        if "orbits" in data:
            obj.orbits = [Orbit.from_dict(orbit_data) for orbit_data in data["orbits"]]
        if "center_site" in data:
            obj.center_site = PeriodicSite.from_dict(data["center_site"])
        structure_data = data.get("migration_unit_structure")
        if structure_data is not None:
            structure_class = (
                Molecule if structure_data.get("@class") == "Molecule" else Structure
            )
            obj.local_env_structure = structure_class.from_dict(structure_data)

        if "cluster_site_indices" in data:
            obj.cluster_site_indices = typed_nested_indices(
                data["cluster_site_indices"]
            )
        if data.get("correlation_basis_indices") is not None:
            obj.correlation_basis_indices = typed_nested_indices(
                data["correlation_basis_indices"]
            )
        if data.get("site_basis_values") is not None:
            obj.site_basis_values = np.asarray(data["site_basis_values"], dtype=float)
        obj.correlation_feature_metadata = data.get("correlation_feature_metadata")
        if (
            obj.site_basis_values is not None
            and obj.site_basis_values.shape[-1] > 1
            and int(data.get("feature_version", 1)) < FEATURE_VERSION
        ):
            warnings.warn(
                "This model has sites with three or more species and was built before "
                "kMCpy 0.5, whose multicomponent correlation features change when the "
                "local environment is turned by one of its own symmetry operations, so "
                "simulations and NEB fitting can see different features. Rebuild the "
                "model (LCEBarrierModel.build) and fit it again.",
                UserWarning,
                stacklevel=2,
            )
        if (
            getattr(obj.basis, "uses_state_indices", False)
            and obj.cluster_site_indices is not None
            and not obj.is_decorated()
        ):
            raise ValueError(
                "Chebyshev LocalClusterExpansion model files must include "
                "correlation_basis_indices and site_basis_values. Regenerate "
                "or resave the model with the current kMCpy schema."
            )

        obj.local_environment_signature = data.get("local_environment_signature")
        if obj.local_environment_signature is None and obj.local_env_structure is not None:
            obj.local_environment_signature = ordered_site_signature(obj.local_env_structure)
        obj.local_environment_hash = data.get("local_environment_hash")
        if obj.local_environment_hash is None and obj.local_environment_signature is not None:
            obj.local_environment_hash = ordered_site_hash(obj.local_environment_signature)

        if data.get("local_allowed_species") is not None:
            obj.local_allowed_species = [list(allowed) for allowed in data["local_allowed_species"]]
        obj.fixed_species = data.get("fixed_species")
        obj.fixed_offsets = data.get("fixed_offsets")
        obj.symmetry_rotations = data.get("symmetry_rotations")
        if data.get("hop") is not None:
            obj.hop = tuple(data["hop"])
            obj.hop_vector = list(data["hop_vector"])
            obj.hop_operations = data.get("hop_operations")
            obj.hop_swaps = data.get("hop_swaps") or []
        if data.get("unit_cell") is not None:
            obj.unit_cell = LatticeStructure.from_dict(data["unit_cell"])

        obj.correlation_fingerprints = data.get("correlation_fingerprints")
        if obj.orbits is not None:
            obj._restore_correlation_fingerprints(data.get("orbit_fingerprints"))
        return obj

    def as_dict(self):
        """
        Return a dictionary representation of the cluster space.
        """
        cluster_site_indices = []
        if self.cluster_site_indices is not None:
            # Normalize possible numba TypedList payloads to plain nested Python lists.
            cluster_site_indices = [
                [[int(site_idx) for site_idx in cluster] for cluster in orbit]
                for orbit in self.cluster_site_indices
            ]
        correlation_basis_indices = None
        if self.correlation_basis_indices is not None:
            correlation_basis_indices = [
                [[int(index) for index in cluster] for cluster in feature]
                for feature in self.correlation_basis_indices
            ]

        payload = {
            "@module": self.__class__.__module__,
            "@class": self.__class__.__name__,
            "basis": self.basis.as_dict() if hasattr(self.basis, "as_dict") else None,
            "orbits": [orbit.as_dict() for orbit in self.orbits],
            "orbit_fingerprints": self.get_orbit_fingerprints(),
            "cluster_site_indices": cluster_site_indices,
            "center_site": self.center_site.as_dict(),
            "migration_unit_structure": self.local_env_structure.as_dict()
        }
        if self.basis_site_state_counts is not None:
            payload["basis_site_state_counts"] = [
                int(count) for count in self.basis_site_state_counts
            ]
        if correlation_basis_indices is not None:
            payload["correlation_basis_indices"] = correlation_basis_indices
        if self.site_basis_values is not None:
            payload["site_basis_values"] = self.site_basis_values.tolist()
        payload["feature_version"] = FEATURE_VERSION
        if self.correlation_feature_metadata is not None:
            payload["correlation_feature_metadata"] = self.correlation_feature_metadata
        payload["local_site_order"] = self.local_site_order.as_dict()
        if self.local_environment_signature is not None:
            payload["local_environment_signature"] = self.local_environment_signature
        if self.local_environment_hash is not None:
            payload["local_environment_hash"] = self.local_environment_hash
        if self.local_allowed_species is not None:
            payload["local_allowed_species"] = self.local_allowed_species
        if self.fixed_species is not None:
            payload["fixed_species"] = list(self.fixed_species)
            payload["fixed_offsets"] = [list(offset) for offset in self.fixed_offsets]
        if self.symmetry_rotations is not None:
            payload["symmetry_rotations"] = self.symmetry_rotations
        if self.hop is not None:
            payload["hop"] = list(self.hop)
            payload["hop_vector"] = self.hop_vector
            payload["hop_operations"] = self.hop_operations
            payload["hop_swaps"] = self.hop_swaps
        if self.unit_cell is not None:
            payload["unit_cell"] = self.unit_cell.as_dict()
        return payload

    def __str__(self) -> str:
        center = ""
        if self.center_site is not None:
            label = self.center_site.properties.get("label") or self.center_site.species
            center = f", centered on {label}"
        return f"LocalClusterSpace: {self.n_sites} local sites, {self.n_functions} cluster functions{center}"

    def __repr__(self) -> str:
        return f"LocalClusterSpace(sites={self.n_sites}, functions={self.n_functions})"


def center_site_index(lattice_structure, center) -> int:
    """Template site index of ``center`` (a CIF label, an index, or None for the first vacancy site)."""
    if center is None:
        for index, allowed in enumerate(lattice_structure.allowed_species):
            if allowed and any(species_label(specie) == "X" for specie in allowed):
                return index
        raise ValueError("No site can hold a vacancy; pass center=...")
    if isinstance(center, str):
        return lattice_structure.template_site_index(center)
    return int(center)


def cluster_cutoff_list(cluster_cutoffs) -> list[float]:
    """``{2: pair, 3: triplet, 4: quadruplet}`` as the ``[pair, triplet, quadruplet]`` list."""
    cutoffs = DEFAULT_CLUSTER_CUTOFFS if cluster_cutoffs is None else cluster_cutoffs
    unknown = set(cutoffs) - {2, 3, 4}
    if unknown:
        raise ValueError(f"cluster_cutoffs keys are cluster sizes 2, 3, 4; got {sorted(unknown)}")
    return [float(cutoffs.get(size, 0.0)) for size in (2, 3, 4)]


def _distance_matrix(points) -> np.ndarray:
    """Pairwise distances of the center (origin) and ``points``."""
    points = np.vstack([np.zeros(3), np.asarray(points, dtype=float)])
    return np.linalg.norm(points[:, None, :] - points[None, :, :], axis=-1)


def _automorphisms(sites, orderings) -> list[tuple[int, ...]]:
    """The orderings of a cluster onto itself, as permutations of its positions."""
    position = {int(site): index for index, site in enumerate(sites)}
    return [tuple(position[int(site)] for site in ordering) for ordering in orderings]


def _canonical_decoration(decoration, automorphisms) -> tuple[int, ...]:
    """The smallest of the decorations that the cluster's own symmetry relates to ``decoration``."""
    return min(tuple(decoration[position] for position in permutation) for permutation in automorphisms)


def _as_event_library(events):
    """``events`` as an ``EventLibrary`` (a plain sequence of hop events is converted)."""
    from kmcpy.event.base import EventLibrary

    if isinstance(events, EventLibrary):
        return events
    library = EventLibrary()
    for event in getattr(events, "events", events):
        library.add_event(event)
    return library
