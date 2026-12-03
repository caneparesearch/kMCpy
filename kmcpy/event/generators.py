#!/usr/bin/env python
"""
This module provides tools for generating and matching local atomic environments and events for kinetic Monte Carlo (kMC) simulations, particularly for ionic diffusion in crystalline solids. It includes utilities for neighbor environment matching, event generation, and supercell normalization, with support for structures parsed by pymatgen.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterable
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from pymatgen.util.coord import lattice_points_in_supercell
from pymatgen.core import Lattice, Structure

from kmcpy.event.base import EventLibrary, HopEvent
from kmcpy.io.cif import load_labeled_structure_from_cif
from kmcpy.structure.active_site_order import ActiveSiteOrder
from kmcpy.structure.species import AllowedSpecies, species_label
from kmcpy.structure.local_lattice_structure import LocalLatticeStructure
from kmcpy.structure.cluster import Cluster, ClusterMatcher

if TYPE_CHECKING:
    from kmcpy.structure.lattice_structure import LatticeStructure
from kmcpy.structure.neighbors import (
    get_cutoff_neighbor_info,
    prepare_cutoff_neighbor_lookup,
)
from kmcpy.structure.sites import (
    PeriodicSiteLocator,
)

logger = logging.getLogger(__name__) 

class EventGenerator:
    """
    Generate migration events by combining point+cutoff environment detection with
    primitive-template expansion into a supercell.

    This keeps neighbor searches in the primitive cell only, then maps pre-ordered
    templates to each supercell image via dictionary lookups for performance.
    """

    def __init__(self):
        self.reference_local_env_dict: Dict = {}
        self.local_env_info_dict: Dict[int, List[Dict]] = {}

    @staticmethod
    def _neighbor_species_signature(
        neighbor_sequence: List[Dict],
    ) -> tuple[tuple[str, int], ...]:
        species_counts: dict[str, int] = {}
        for neighbor in neighbor_sequence:
            species = neighbor["site"].species_string
            species_counts[species] = species_counts.get(species, 0) + 1
        return tuple(sorted(species_counts.items(), key=lambda item: item[0]))

    @staticmethod
    def _to_identifier_list(identifier: Any) -> List[str]:
        if isinstance(identifier, str):
            return [identifier]
        if isinstance(identifier, Iterable):
            return [str(value) for value in identifier]
        return [str(identifier)]

    @classmethod
    def _flatten_identifier_tokens(cls, identifier: Any) -> List[str]:
        if isinstance(identifier, str):
            return [identifier]
        if isinstance(identifier, Iterable):
            tokens: List[str] = []
            for value in identifier:
                tokens.extend(cls._flatten_identifier_tokens(value))
            return tokens
        return [str(identifier)]

    @staticmethod
    def _mobile_species_from_site_mapping(site_mapping: Dict) -> List[str]:
        mobile_species = AllowedSpecies(site_mapping).mobile_species()
        if not mobile_species:
            raise ValueError(
                "Could not infer mobile species from site_mapping. Include a "
                "vacancy state such as 'X' in the mobile species entry, or pass "
                "mobile_species explicitly."
            )
        return mobile_species

    @staticmethod
    def _species_token_variants(token: str) -> set[str]:
        variants = {token}
        match = re.fullmatch(r"([A-Z][a-z]?)(?:\d+[+-]|[+-])", token)
        if match:
            variants.add(match.group(1))
        return variants

    @classmethod
    def _infer_site_selection_kind(
        cls,
        mobile_ion_identifiers: Any,
        mobile_species: List[str],
    ) -> str:
        identifier_tokens = cls._flatten_identifier_tokens(mobile_ion_identifiers)
        mobile_species_tokens = {
            variant
            for token in cls._flatten_identifier_tokens(mobile_species)
            for variant in cls._species_token_variants(token)
        }
        if identifier_tokens and all(
            cls._species_token_variants(token) & mobile_species_tokens
            for token in identifier_tokens
        ):
            return "species"
        return "label"

    @classmethod
    def _site_matches_species_identifier(cls, site, identifier: Any) -> bool:
        candidate_tokens = set()

        species_string = getattr(site, "species_string", None)
        if species_string is not None:
            candidate_tokens.add(str(species_string))

        specie = getattr(site, "specie", None)
        if specie is not None:
            candidate_tokens.add(str(specie))
            symbol = getattr(specie, "symbol", None)
            if symbol is not None:
                candidate_tokens.add(str(symbol))
            element = getattr(specie, "element", None)
            if element is not None:
                candidate_tokens.add(str(element))

        for specie_obj in getattr(site, "species", {}).keys():
            candidate_tokens.add(str(specie_obj))
            symbol = getattr(specie_obj, "symbol", None)
            if symbol is not None:
                candidate_tokens.add(str(symbol))
            element = getattr(specie_obj, "element", None)
            if element is not None:
                candidate_tokens.add(str(element))

        identifier_tokens = set(cls._to_identifier_list(identifier))
        return not candidate_tokens.isdisjoint(identifier_tokens)

    @classmethod
    def _site_matches_label_identifier(cls, site, identifier: Any) -> bool:
        site_label = site.properties.get("label")
        return str(site_label) in set(cls._to_identifier_list(identifier))

    @classmethod
    def _build_uniform_cutoff_dict(
        cls,
        structure,
        mobile_species: List[str],
        local_env_cutoff: float,
    ) -> Dict[Tuple[str, str], float]:
        all_species = sorted({site.species_string for site in structure})
        mobile_species_in_structure = sorted(
            {
                site.species_string
                for site in structure
                if cls._site_matches_species_identifier(site, mobile_species)
            }
        )
        if not mobile_species_in_structure:
            raise ValueError(
                f"No mobile species found in structure for requested mobile_species={mobile_species}"
            )

        cutoff_dict: Dict[Tuple[str, str], float] = {}
        for mobile_sp in mobile_species_in_structure:
            for neighbor_sp in all_species:
                cutoff_dict[(mobile_sp, neighbor_sp)] = float(local_env_cutoff)
        return cutoff_dict

    def _normalize_generate_events_inputs(
        self,
        mobile_ion_identifiers,
        distance_matrix_rtol: float,
        distance_matrix_atol: float,
        supercell_shape: Optional[List[int]],
        local_env_cutoff_dict: Optional[Dict[Tuple[str, str], float]],
        mobile_species: Optional[List[str]],
        site_mapping: Optional[Dict],
        local_env_cutoff: Optional[float],
        rtol: Optional[float],
        atol: Optional[float],
    ):
        if rtol is not None:
            distance_matrix_rtol = rtol
        if atol is not None:
            distance_matrix_atol = atol

        if supercell_shape is None:
            supercell_shape = [2, 1, 1]

        if site_mapping is None:
            raise ValueError(
                "site_mapping is required to generate events in the "
                "active-site index space."
            )

        if mobile_species is None:
            mobile_species = self._mobile_species_from_site_mapping(site_mapping)

        site_selection_kind = (
            "species"
            if mobile_ion_identifiers is None
            else self._infer_site_selection_kind(
                mobile_ion_identifiers,
                mobile_species,
            )
        )

        if mobile_ion_identifiers is None:
            mobile_ion_identifiers = (mobile_species, mobile_species)

        if local_env_cutoff is None and local_env_cutoff_dict is None:
            local_env_cutoff = 4.0

        return (
            site_selection_kind,
            mobile_ion_identifiers,
            distance_matrix_rtol,
            distance_matrix_atol,
            supercell_shape,
            local_env_cutoff_dict,
            mobile_species,
            local_env_cutoff,
        )

    def _match_or_register_local_environment(
        self,
        primitive_cell,
        migrating_ion_index: int,
        unsorted_neighbor_sequence: List[Dict],
        reference_local_env_dict: Dict,
        local_env_info_dict: Dict[int, List[Dict]],
        distance_matrix_rtol: float,
        distance_matrix_atol: float,
        find_nearest_if_fail: bool,
    ):
        """Register a primitive-cell environment or map it to a reference order."""
        neighbor_species = self._neighbor_species_signature(unsorted_neighbor_sequence)
        candidate_cluster = Cluster.from_neighbor_info(
            unsorted_neighbor_sequence
        )
        local_index = primitive_cell[migrating_ion_index].properties["local_index"]

        if neighbor_species not in reference_local_env_dict:
            reference_local_env_dict[neighbor_species] = {
                "cluster": candidate_cluster,
                "neighbor_sequence": list(unsorted_neighbor_sequence),
            }
            local_env_info_dict[local_index] = list(unsorted_neighbor_sequence)
            return True, neighbor_species, candidate_cluster

        reference_cluster = reference_local_env_dict[neighbor_species]["cluster"]
        match = ClusterMatcher(
            reference_cluster,
            rtol=distance_matrix_rtol,
            atol=distance_matrix_atol,
        ).match(
            candidate_cluster,
            find_nearest_if_fail=find_nearest_if_fail,
        )
        local_env_info_dict[local_index] = [
            unsorted_neighbor_sequence[index]
            for index in match.reference_to_candidate
        ]
        return False, neighbor_species, candidate_cluster

    def _export_reference_local_environment(
        self,
        primitive_cell,
        migrating_ion_index: int,
        unsorted_neighbor_sequence: List[Dict],
        reference_local_env_type: int,
    ) -> int:
        """Export one reference local environment to CIF for inspection."""
        reference_local_env_sites = [primitive_cell[migrating_ion_index]]
        reference_local_env_sites.extend(
            [neighbor["site"] for neighbor in unsorted_neighbor_sequence]
        )

        reference_local_env_structure = Structure.from_sites(reference_local_env_sites)
        reference_local_env_structure.to(
            fmt="cif",
            filename=f"{reference_local_env_type}th_reference_local_env.cif",
        )
        logger.info(
            "%sth type of reference local_env structure cif file is created. please check",
            reference_local_env_type + 1,
        )
        return reference_local_env_type + 1

    def _is_valid_target_site(
        self,
        site,
        site_selection_kind: str,
        target_identifier: Any,
    ) -> bool:
        if site_selection_kind == "species":
            return self._site_matches_species_identifier(site, target_identifier)
        if site_selection_kind == "label":
            return self._site_matches_label_identifier(site, target_identifier)
        raise ValueError(
            'unrecognized site selection kind. Please select from: ["species","label"] '
        )

    def generate_events(
        self,
        structure_file: str = "210.cif",
        convert_to_primitive_cell: bool = False,
        local_env_cutoff_dict: Optional[Dict[Tuple[str, str], float]] = None,
        mobile_ion_identifiers: Optional[Tuple[Any, Any]] = None,
        distance_matrix_rtol: float = 0.01,
        distance_matrix_atol: float = 0.01,
        find_nearest_if_fail: bool = True,
        export_local_env_structure: bool = False,
        supercell_shape: Optional[List[int]] = None,
        event_file: Optional[str] = "events.json",
        mobile_species: Optional[List[str]] = None,
        site_mapping: Optional[Dict] = None,
        local_env_cutoff: Optional[float] = None,
        rtol: Optional[float] = None,
        atol: Optional[float] = None,
        structure: Optional[Structure] = None,
    ) -> Dict:
        """
        Generate migration events and save as bundled event library.

        Events are saved with embedded dependencies in a single JSON file.
        The dependency matrix is computed and stored as an attribute of EventLibrary.

        Event generation always follows the performant primitive-template -> supercell
        expansion workflow.

        ``site_mapping`` is the canonical active-site convention. When
        ``mobile_species`` is omitted, kMCpy infers it from mapping entries that
        include a vacancy state such as ``"X"``. Label identifiers are only needed
        when the hop endpoints must be restricted to specific crystallographic
        labels, for example ``("Na1", "Na2")``.

        ``structure`` can replace ``structure_file`` with an already loaded
        structure (its CIF ``label`` site properties are needed for label
        identifiers; ``convert_to_primitive_cell`` is then ignored). With
        ``event_file=None`` nothing is written. The generated library is
        available as ``self.event_lib`` afterwards.
        """
        from kmcpy.logo import get_logo

        (
            site_selection_kind,
            mobile_ion_identifiers,
            distance_matrix_rtol,
            distance_matrix_atol,
            supercell_shape,
            local_env_cutoff_dict,
            mobile_species,
            local_env_cutoff,
        ) = self._normalize_generate_events_inputs(
            mobile_ion_identifiers=mobile_ion_identifiers,
            distance_matrix_rtol=distance_matrix_rtol,
            distance_matrix_atol=distance_matrix_atol,
            supercell_shape=supercell_shape,
            local_env_cutoff_dict=local_env_cutoff_dict,
            mobile_species=mobile_species,
            site_mapping=site_mapping,
            local_env_cutoff=local_env_cutoff,
            rtol=rtol,
            atol=atol,
        )

        if len(mobile_ion_identifiers) != 2:
            raise ValueError(
                "mobile_ion_identifiers must contain two identifiers: (initial, target)."
            )

        logger.info(get_logo())
        if structure is not None:
            full_primitive_cell = structure.copy()
        else:
            full_primitive_cell = load_labeled_structure_from_cif(
                structure_file, primitive=convert_to_primitive_cell
            )
        full_primitive_cell.add_oxidation_state_by_guess()
        primitive_active_site_order = ActiveSiteOrder.from_structure_and_mapping(
            full_primitive_cell, site_mapping
        )
        event_active_site_order = ActiveSiteOrder.from_structure_and_mapping(
            full_primitive_cell,
            site_mapping,
            supercell_shape=supercell_shape,
        )
        primitive_cell = Structure.from_sites(
            primitive_active_site_order.active_structure().sites
        )

        if local_env_cutoff_dict is None:
            local_env_cutoff_dict = self._build_uniform_cutoff_dict(
                structure=primitive_cell,
                mobile_species=mobile_species,
                local_env_cutoff=local_env_cutoff or 4.0,
            )

        logger.info(
            "primitive cell composition after adding oxidation state and removing uninvolved species: %s",
            primitive_cell.composition,
        )
        logger.info("building migrating_ion index list")

        migrating_ion_indices = find_atom_indices(
            primitive_cell,
            site_selection_kind=site_selection_kind,
            atom_identifier=mobile_ion_identifiers[0],
        )

        local_env_cutoff_lookup = prepare_cutoff_neighbor_lookup(local_env_cutoff_dict)
        reference_local_env_dict: Dict = {}
        local_env_info_dict: Dict[int, List[Dict]] = {}

        logger.info("start finding the neighboring sequence of migrating_ions")
        logger.info("total number of migrating_ions:%s", len(migrating_ion_indices))

        reference_local_env_type = 0
        for index, migrating_ion_index in enumerate(migrating_ion_indices, start=1):
            unsorted_neighbor_sequences = LocalLatticeStructure.sort_neighbor_info(
                get_cutoff_neighbor_info(
                    primitive_cell,
                    migrating_ion_index,
                    local_env_cutoff_lookup,
                )
            )

            is_new_type, neighbor_species, cluster = self._match_or_register_local_environment(
                primitive_cell=primitive_cell,
                migrating_ion_index=migrating_ion_index,
                unsorted_neighbor_sequence=unsorted_neighbor_sequences,
                reference_local_env_dict=reference_local_env_dict,
                local_env_info_dict=local_env_info_dict,
                distance_matrix_rtol=distance_matrix_rtol,
                distance_matrix_atol=distance_matrix_atol,
                find_nearest_if_fail=find_nearest_if_fail,
            )

            if is_new_type and export_local_env_structure:
                reference_local_env_type = self._export_reference_local_environment(
                    primitive_cell,
                    migrating_ion_index,
                    unsorted_neighbor_sequences,
                    reference_local_env_type,
                )

            logger.info(
                "local environment %s with species %s has distance matrix:\n%s",
                "registered" if is_new_type else "matched",
                neighbor_species,
                cluster.distance_matrix,
            )
            logger.info(
                "%s out of %s neighboring sequence has been found",
                index,
                len(migrating_ion_indices),
            )

        # Broadcast to the supercell by index arithmetic: environments related
        # by a lattice translation are identical, and a supercell site's
        # index is (unit-cell site) * (number of cells) + (cell index), the
        # order of make_kmc_supercell.
        shape = np.asarray(supercell_shape, dtype=int)
        scale_matrix = np.diag(shape)
        cells = [
            tuple(int(value) for value in np.rint(translation @ scale_matrix).astype(int))
            for translation in lattice_points_in_supercell(scale_matrix)
        ]
        cell_count = len(cells)
        cell_index = {cell: index for index, cell in enumerate(cells)}
        cell_array = np.asarray(cells, dtype=int)

        # Cell of each (cell number, neighbor offset) as a cell number, by array lookup.
        cell_number_of = np.zeros(tuple(shape), dtype=np.int64)
        cell_number_of[cell_array[:, 0], cell_array[:, 1], cell_array[:, 2]] = np.arange(cell_count)
        mobile_blocks: list[np.ndarray] = []
        local_blocks: list[np.ndarray] = []
        for migrating_ion_index in migrating_ion_indices:
            neighbors = local_env_info_dict[primitive_cell[migrating_ion_index].properties["local_index"]]
            neighbor_sites = np.asarray([int(info["site_index"]) for info in neighbors], dtype=np.int64)
            neighbor_images = np.asarray([info["image"] for info in neighbors], dtype=int).reshape(-1, 3)
            targets = np.flatnonzero([
                self._is_valid_target_site(primitive_cell[int(site)], site_selection_kind, mobile_ion_identifiers[1])
                for site in neighbor_sites
            ])
            starts = int(migrating_ion_index) * cell_count + np.arange(cell_count, dtype=np.int64)
            shifted = np.mod(cell_array[:, None, :] + neighbor_images[None, :, :], shape)
            local = neighbor_sites[None, :] * cell_count + cell_number_of[shifted[..., 0], shifted[..., 1], shifted[..., 2]]
            ordered = np.sort(local, axis=1)
            repeated = (ordered[:, 1:] == ordered[:, :-1]).any(axis=1) | (local == starts[:, None]).any(axis=1)
            if repeated.any():
                start = int(starts[np.flatnonzero(repeated)[0]])
                raise ValueError(
                    f"supercell_shape {tuple(supercell_shape)} is too small for the "
                    f"local-environment cutoff: the environment of site {start} "
                    "contains the same supercell site more than once (periodic "
                    "images of one site, or the site itself). Use a larger "
                    "supercell_shape or a smaller cutoff."
                )
            # Per migrating ion: cell, then target (sorted by cell below).
            mobile_blocks.append(np.stack([np.repeat(starts, len(targets)), local[:, targets].ravel()], axis=1))
            local_blocks.append(np.repeat(local, len(targets), axis=0))

        if not sum(len(block) for block in mobile_blocks):
            raise ValueError(
                "There is no event generated. This is probably caused by wrong input parameters."
            )

        lengths = np.concatenate([np.full(len(block), block.shape[1], dtype=np.int64) for block in local_blocks])
        event_lib = EventLibrary.from_arrays(
            np.concatenate(mobile_blocks),
            np.concatenate([[0], np.cumsum(lengths)]),
            np.concatenate([block.ravel() for block in local_blocks]),
        )
        # Spatial order: by the cell of the start site, then migrating ion and
        # target, so events close in space are close in index (as for hop=).
        start_cells = event_lib.mobile_site_indices[:, 0] % cell_count
        event_lib = event_lib.take(np.argsort(start_cells, kind="stable"))
        event_lib.set_index_metadata(event_active_site_order)

        if event_file is not None:
            # Save in bundled format (events + dependencies in single file)
            logger.info("Saving bundled event library to: %s", event_file)
            event_lib.to(event_file)

        logger.info("Generated %s events", len(event_lib))

        self.event_lib = event_lib
        self.reference_local_env_dict = reference_local_env_dict
        self.local_env_info_dict = local_env_info_dict
        return reference_local_env_dict


    
def find_atom_indices(
    structure, site_selection_kind="species", atom_identifier="Li+"
):
    """Return site indices matching a species or crystallographic label identifier.

    Args:
        structure (Structure): structure object to work on
        site_selection_kind (str, optional): Select from ["species", "label"].
            Defaults to "species".
        atom_identifier (str, optional): identifier of atom, e.g. ``"Li+"`` for
            ``site_selection_kind="species"`` or ``"Li1"`` for ``"label"``.
            Defaults to "Li+".

    Raises:
        ValueError: site_selection_kind is not recognized.

    Returns:
        list: list of atom indices that satisfy the identifier
    """
    matching_indices = []
    if site_selection_kind == "species":
        for i in range(0, len(structure)):
            if EventGenerator._site_matches_species_identifier(
                structure[i], atom_identifier
            ):
                matching_indices.append(i)

    elif site_selection_kind == "label":

        for i in range(0, len(structure)):
            if EventGenerator._site_matches_label_identifier(
                structure[i], atom_identifier
            ):
                matching_indices.append(i)

    else:
        raise ValueError(
            'unrecognized site_selection_kind. Please select from: ["species","label"] '
        )

    logger.info("please check if these are selected mobile-ion sites:")
    for i in matching_indices:

        logger.info(str(structure[i]))

    return matching_indices



def normalize_supercell_tuple(
    site_belongs_to_supercell=[5, 1, 7],
    image_of_site=(0, -1, 1),
    supercell_shape=[5, 6, 7],
    additional_input=False,
):
    """finding the equivalent position in periodic supercell considering the periodic boundary condition. i.e., normalize the supercell tuple to make sure that each component of supercell is greater than zero


    for example,

        # 5 1 7 with image 0 -1 1 -> 5 0 8 -> in periodic 567 supercell should change to 561, suppose supercell start with index1

    input:
    site_belongs_to_supercell: site belongs to which supercell

    Returns:
        tuple: supercell tuple
    """
    logger.debug(f"equivalent position: {site_belongs_to_supercell}, {image_of_site}")

    supercell = np.array(site_belongs_to_supercell) + np.array(image_of_site)

    supercell = np.mod(supercell, supercell_shape)

    supercell = supercell.tolist()
    if additional_input is not False:
        supercell.append(additional_input)

    return tuple(supercell)


# ``type`` names usable in input files for the events slot.
EVENT_GENERATORS: dict[str, type] = {}


def register_event_generator(name: str, *, replace: bool = False):
    """Class decorator making an event generator available as ``events: {type: name}``.

    The class needs ``generate(lattice_structure) -> EventLibrary`` and a
    constructor (or ``from_dict``) that accepts the remaining input-file keys.
    Registering a different class under an existing name raises
    ``ValueError`` unless ``replace=True``.
    """

    def decorator(component: type) -> type:
        existing = EVENT_GENERATORS.get(name)
        if existing is not None and existing is not component and not replace:
            raise ValueError(
                f"Event generator type '{name}' is already registered to {existing!r}; "
                "pass replace=True to override it."
            )
        EVENT_GENERATORS[name] = component
        return component

    return decorator


@register_event_generator("hop")
class HopEvents:
    """Event slot: hops of the mobile species to neighboring sites.

    Parameters:
        cutoff: Local-environment radius in Angstrom, used for every pair of
            species around the mobile ion.
        cutoffs: Per-species-pair radii instead of ``cutoff``, e.g.
            ``{("Na+", "Na+"): 4.0, ("Na+", "Si4+"): 4.0}`` (oxidation states
            are guessed from the structure).
        site: CIF label of the site the hops start from, e.g. ``"Na1"``: hops
            to every neighboring site (within ``cutoff``) that can hold the
            mobile ion, with the local environment centered on the start site.
        hop: ``(start, end)`` CIF labels, e.g. ``("Na1", "Na2")``: one event
            per hop of that kind, with the sites within ``cutoff`` of either
            end listed in the same order for every hop (see
            ``LocalLatticeStructure.sites_of``). Without ``site`` or ``hop``,
            every site of the mobile species can hop.
        mobile_species: Mobile species; inferred from the site mapping by default.
        rtol: Relative tolerance for matching local environments.
        atol: Absolute tolerance for matching local environments.
    """

    def __init__(
        self,
        cutoff: float = 4.0,
        *,
        cutoffs: Mapping[tuple[str, str], float] | None = None,
        site: str | None = None,
        hop: Sequence[str] | None = None,
        mobile_species: Sequence[str] | None = None,
        rtol: float = 0.01,
        atol: float = 0.01,
    ) -> None:
        if site is not None and hop is not None:
            raise ValueError("Give one of site= or hop=")
        if hop is not None and len(hop) != 2:
            raise ValueError(f"hop must be two site labels (start, end); got {hop!r}")
        self.cutoff = cutoff
        self.cutoffs = dict(cutoffs) if cutoffs is not None else None
        self.site = site
        self.hop = tuple(hop) if hop is not None else None
        self.mobile_species = list(mobile_species) if mobile_species is not None else None
        self.rtol = rtol
        self.atol = atol

    def as_dict(self) -> dict[str, Any]:
        """Input-file keys (``cutoffs`` as a list of ``[a, b, radius]``)."""
        return {
            "cutoff": self.cutoff,
            "cutoffs": (
                [[a, b, radius] for (a, b), radius in self.cutoffs.items()]
                if self.cutoffs is not None
                else None
            ),
            "site": self.site,
            "hop": list(self.hop) if self.hop is not None else None,
            "mobile_species": self.mobile_species,
            "rtol": self.rtol,
            "atol": self.atol,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "HopEvents":
        """Build from input-file keys; ``cutoffs`` is a list of ``[a, b, radius]``."""
        data = dict(data)
        cutoffs = data.pop("cutoffs", None)
        if cutoffs is not None and not isinstance(cutoffs, Mapping):
            cutoffs = {(str(a), str(b)): float(radius) for a, b, radius in cutoffs}
        return cls(cutoffs=cutoffs, **data)

    def _hop_centered_events(self, lattice_structure: LatticeStructure) -> EventLibrary:
        """One event per hop, with the sites around the hop in the reference-hop order.

        The hops are the ``start``-``end`` pairs as long as the reference hop
        (the first ``start`` site to its nearest ``end`` site). A hop between
        two sites of the same label is listed once. Only the hops starting in
        one unit cell are placed with ``LocalLatticeStructure.sites_of``;
        the others are lattice translations of them.
        """
        if self.cutoffs:
            raise ValueError("hop= takes a single cutoff, not cutoffs=")
        local = LocalLatticeStructure.from_hop(lattice_structure, self.hop, self.cutoff)
        order = lattice_structure.active_site_order
        template = lattice_structure.template_structure
        length = float(np.linalg.norm(local.hop_vector))
        start_label, end_label = self.hop

        # Each active site as (unit-cell site, cell), and the reverse table.
        shape = np.asarray(lattice_structure.supercell_shape, dtype=int)
        original = np.asarray(order.active_to_original, dtype=np.int64)
        _, _, unit_site = order.supercell_sites()
        unit_of = unit_site[original]
        cells = order.supercell_cells()[original]
        index_of = np.full((len(template), *shape), -1, dtype=np.int64)
        index_of[unit_of, cells[:, 0], cells[:, 1], cells[:, 2]] = np.arange(len(original))
        labels = [site.properties.get("label") for site in template]

        # Place the hops that start in cell (0, 0, 0) ...
        templates = []
        for unit in range(len(template)):
            start = int(index_of[unit, 0, 0, 0])
            if start < 0 or labels[unit] != start_label:
                continue
            ends = sorted(
                {
                    int(index_of[(neighbor.index, *np.mod(np.asarray(neighbor.image, dtype=int), shape))])
                    for neighbor in template.get_neighbors(template[unit], length + self.atol + 1e-6)
                    if labels[neighbor.index] == end_label and abs(neighbor.nn_distance - length) <= self.atol
                }
                - {-1}
            )
            for end in ends:
                if end == start:
                    raise ValueError(
                        f"The cell is too small for hop {self.hop}: a site hops to its own "
                        "periodic image; use a larger supercell."
                    )
                sites = local.sites_of(lattice_structure, start, end)
                hop_sites = np.asarray([start, end, *sites])
                templates.append((unit_of[hop_sites], cells[hop_sites]))

        # ... and translate them to every other cell.
        if not templates:
            raise ValueError(f"No {start_label}-{end_label} hop found in the cell")
        shifts = np.array(list(np.ndindex(*shape)), dtype=np.int64).reshape(-1, 3)
        units = np.stack([units for units, _ in templates])  # (template, site)
        offsets = np.stack([offsets for _, offsets in templates])  # (template, site, 3)
        moved = np.mod(offsets[None] + shifts[:, None, None, :], shape)  # (shift, template, site, 3)
        indices = index_of[units[None], moved[..., 0], moved[..., 1], moved[..., 2]].reshape(-1, units.shape[1])
        if start_label == end_label:
            indices = indices[indices[:, 1] >= indices[:, 0]]  # a hop is listed from its lower end only
        width = indices.shape[1] - 2
        event_lib = EventLibrary.from_arrays(
            indices[:, :2], np.arange(len(indices) + 1, dtype=np.int64) * width, indices[:, 2:].ravel()
        )
        event_lib.set_index_metadata(order)
        logger.info("Generated %d hop-centered events for hop %s", len(event_lib), self.hop)
        return event_lib

    def generate(self, lattice_structure: LatticeStructure) -> EventLibrary:
        if self.hop is not None:
            return self._hop_centered_events(lattice_structure)
        identifiers = None
        if self.site is not None:
            radius = max(self.cutoffs.values()) if self.cutoffs else self.cutoff
            targets = hop_target_labels(lattice_structure, self.site, radius)
            identifiers = (self.site, targets[0] if len(targets) == 1 else targets)
        generator = EventGenerator()
        generator.generate_events(
            structure=lattice_structure.template_structure,
            site_mapping=lattice_structure.site_mapping,
            supercell_shape=list(lattice_structure.supercell_shape),
            local_env_cutoff=None if self.cutoffs else self.cutoff,
            local_env_cutoff_dict=self.cutoffs,
            mobile_ion_identifiers=identifiers,
            mobile_species=self.mobile_species,
            distance_matrix_rtol=self.rtol,
            distance_matrix_atol=self.atol,
            find_nearest_if_fail=False,
            export_local_env_structure=False,
            event_file=None,
        )
        return generator.event_lib


def hop_target_labels(lattice_structure: LatticeStructure, site: str, cutoff: float) -> list[str]:
    """CIF labels of the sites a ``site``-labelled site can hop to.

    These are the sites within ``cutoff`` of the first ``site`` site that can
    hold a vacancy (so a mobile ion can move there).
    """
    structure = lattice_structure.template_structure
    start = lattice_structure.template_site_index(site)
    targets = {
        structure[neighbor.index].properties.get("label")
        for neighbor in structure.get_neighbors(structure[start], cutoff)
        if any(
            species_label(specie) == "X"
            for specie in lattice_structure.allowed_species[neighbor.index] or []
        )
    }
    if not targets:
        raise ValueError(f"No site within {cutoff} Angstrom of {site!r} can hold a vacancy")
    return sorted(targets)
