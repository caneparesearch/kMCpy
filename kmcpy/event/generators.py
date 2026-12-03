"""Event generators: the ``events`` slot of a ``Simulation``.

``HopEvents`` makes the hops of the mobile species, site-centered
(``site=``, or every mobile site) or hop-centered (``hop=``). Events are
found in the unit cell and translated to the supercell. Other generators
register with ``register_event_generator``.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Mapping, Sequence

import numpy as np
from pymatgen.util.coord import lattice_points_in_supercell
from pymatgen.core import Structure

from kmcpy.event.base import EventLibrary, index_dtype
from kmcpy.event.periodic import PeriodicEventLayout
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

logger = logging.getLogger(__name__) 

# Translated (hop, site) entries made at once by HopEvents(hop=...); bounds
# the temporary memory (about 30 bytes each).
HOP_TRANSLATIONS_PER_BLOCK = 2_000_000


def _species_tokens(site) -> set[str]:
    """Species strings of ``site``: with and without oxidation state, and the element."""
    tokens = {str(site.species_string)}
    for specie in site.species.keys():
        tokens.add(str(specie))
        for name in ("symbol", "element"):
            value = getattr(specie, name, None)
            if value is not None:
                tokens.add(str(value))
    return tokens


def _environment_signature(neighbors: list[dict]) -> tuple[tuple[str, int], ...]:
    """Species counts of a local environment (environments are matched within one signature)."""
    counts: dict[str, int] = {}
    for neighbor in neighbors:
        species = neighbor["site"].species_string
        counts[species] = counts.get(species, 0) + 1
    return tuple(sorted(counts.items()))


def _active_site_cells(lattice_structure: LatticeStructure) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Each active site's unit-cell site and cell, and the active index of each (site, cell) (-1: fixed).

    Supercell site ``i * n + k`` is unit-cell site ``i`` in cell ``k`` of the
    ``n`` cells (``kmc_supercell_sites``), so no coordinates are needed.
    """
    order = lattice_structure.active_site_order
    shape = np.asarray(lattice_structure.supercell_shape, dtype=int)
    scale = np.diag(shape)
    cell_table = np.rint(lattice_points_in_supercell(scale) @ scale).astype(int).reshape(-1, 3)
    original = np.asarray(order.active_to_original, dtype=np.int64)
    unit_of, cell_number = np.divmod(original, len(cell_table))
    cells = cell_table[cell_number]
    index_of = np.full((len(lattice_structure.template_structure), *shape), -1, dtype=np.int64)
    index_of[unit_of, cells[:, 0], cells[:, 1], cells[:, 2]] = np.arange(len(original))
    return unit_of, cells, index_of


def _active_unit_ranks(lattice_structure: LatticeStructure, n_units: int) -> np.ndarray | None:
    """Each unit-cell site's rank among the active ones (-1: fixed), if active site ``rank * n_cells + cell`` holds.

    That is the layout ``PeriodicEventLayout`` needs; ``None`` when the
    active sites are ordered otherwise.
    """
    order = lattice_structure.active_site_order
    n_cells = int(np.prod(lattice_structure.supercell_shape))
    original = np.asarray(order.active_to_original, dtype=np.int64)
    active_units = original[::n_cells] // n_cells if len(original) else original
    expected = (active_units[:, None] * n_cells + np.arange(n_cells, dtype=np.int64)[None, :]).ravel()
    if len(expected) != len(original) or not np.array_equal(expected, original):
        return None
    ranks = np.full(n_units, -1, dtype=np.int64)
    ranks[active_units] = np.arange(len(active_units))
    return ranks


def _periodic_library(lattice_structure, units, offsets, order=None) -> EventLibrary | None:
    """A periodic library of these templates (compact unit sites), or ``None`` if the supercell is too small.

    ``order`` is the active-site order the indices refer to (by default the
    lattice structure's).
    """
    shape = np.asarray(lattice_structure.supercell_shape, dtype=np.int64)
    if not len(units) or not PeriodicEventLayout.fits(shape, offsets):
        return None
    library = EventLibrary.from_periodic(PeriodicEventLayout(shape, units, offsets))
    library.set_index_metadata(order if order is not None else lattice_structure.active_site_order)
    return library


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
        template = lattice_structure.template_structure
        length = float(np.linalg.norm(local.hop_vector))
        start_label, end_label = self.hop

        shape = np.asarray(lattice_structure.supercell_shape, dtype=int)
        full_cells = None  # the supercell's (unit_of, cells, index_of), made only if needed
        labels = [site.properties.get("label") for site in template]

        # The hops starting in cell (0, 0, 0) are placed in a supercell just
        # large enough for their environments (the simulated one when that
        # is smaller), so the lookups do not need every atom of a large cell.
        inverse = np.linalg.inv(template.lattice.matrix)
        spacing = 1.0 / np.linalg.norm(inverse, axis=0)  # distance between lattice planes
        reach = np.ceil((length + self.cutoff + 1.0) / spacing).astype(int) + 1
        place_shape = np.minimum(shape, 2 * reach + 1)
        if np.array_equal(place_shape, shape):
            place = lattice_structure
            full_cells = _active_site_cells(lattice_structure)
            place_unit_of, place_cells, place_index_of = full_cells
        else:
            place = type(lattice_structure)(
                template, lattice_structure.site_mapping, supercell_shape=tuple(int(n) for n in place_shape)
            )
            place_unit_of, place_cells, place_index_of = _active_site_cells(place)
            # Cells as offsets from cell (0, 0, 0): place_shape >= 2 * reach + 1 on the shrunk axes.
            place_cells = np.where(place_cells > place_shape // 2, place_cells - place_shape, place_cells)

        templates = []
        for unit in range(len(template)):
            start = int(place_index_of[unit, 0, 0, 0])
            if start < 0 or labels[unit] != start_label:
                continue
            ends = sorted(
                {
                    int(place_index_of[(neighbor.index, *np.mod(np.asarray(neighbor.image, dtype=int), place_shape))])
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
                sites = local.sites_of(place, start, end)
                hop_sites = np.asarray([start, end, *sites])
                templates.append((place_unit_of[hop_sites], place_cells[hop_sites]))

        if not templates:
            raise ValueError(f"No {start_label}-{end_label} hop found in the cell")
        # ... and translate them to every other cell: as templates when the
        # supercell is large enough, ...
        ranks = _active_unit_ranks(lattice_structure, len(template))
        if ranks is not None:
            template_units = np.stack([units for units, _ in templates])
            template_offsets = np.stack([offsets for _, offsets in templates]).astype(np.int64)
            half = shape // 2
            template_offsets = np.where(template_offsets > half, template_offsets - shape, template_offsets)
            if start_label == end_label:
                # A hop is listed from one end only: the end whose (unit, cell) sorts higher.
                ends = np.concatenate([template_units[:, 1:2], template_offsets[:, 1]], axis=1)
                starts = np.concatenate([template_units[:, 0:1], template_offsets[:, 0]], axis=1)
                keep = [tuple(end) > tuple(start) for end, start in zip(ends.tolist(), starts.tolist())]
                template_units, template_offsets = template_units[keep], template_offsets[keep]
            event_lib = _periodic_library(lattice_structure, ranks[template_units], template_offsets)
            if event_lib is not None:
                logger.info(
                    "Generated %d hop-centered events for hop %s (%d templates)",
                    len(event_lib), self.hop, event_lib.periodic.n_templates,
                )
                return event_lib
        # ... or as arrays, a block of cells at a time so the translated cell
        # coordinates never all exist at once.
        unit_of, _, index_of = full_cells if full_cells is not None else _active_site_cells(lattice_structure)
        index_of = index_of.astype(index_dtype(len(unit_of)))
        shifts = np.array(list(np.ndindex(*shape)), dtype=np.int32).reshape(-1, 3)
        units = np.stack([units for units, _ in templates])  # (template, site)
        offsets = np.stack([offsets for _, offsets in templates]).astype(np.int32)  # (template, site, 3)
        shape = shape.astype(np.int32)
        block = max(1, HOP_TRANSLATIONS_PER_BLOCK // units.size)
        mobile_blocks, local_blocks = [], []
        for first in range(0, len(shifts), block):
            moved = offsets[None] + shifts[first:first + block, None, None, :]  # (shift, template, site, 3)
            np.mod(moved, shape, out=moved)
            indices = index_of[units[None], moved[..., 0], moved[..., 1], moved[..., 2]].reshape(-1, units.shape[1])
            del moved
            if start_label == end_label:
                indices = indices[indices[:, 1] >= indices[:, 0]]  # a hop is listed from its lower end only
            mobile_blocks.append(indices[:, :2].copy())  # not a view: frees the block
            local_blocks.append(indices[:, 2:].ravel())
        mobile = np.concatenate(mobile_blocks)
        del mobile_blocks
        width = units.shape[1] - 2
        event_lib = EventLibrary.from_arrays(
            mobile, np.arange(len(mobile) + 1, dtype=np.int64) * width, np.concatenate(local_blocks)
        )
        event_lib.set_index_metadata(lattice_structure.active_site_order)
        logger.info("Generated %d hop-centered events for hop %s", len(event_lib), self.hop)
        return event_lib

    def _site_centered_events(self, lattice_structure: LatticeStructure) -> EventLibrary:
        """Hops from each start site to its neighbors, with the environment around the start site.

        Environments are found in the unit cell: the first one of each species
        signature is the reference and the others list their sites in its
        order (matched within ``rtol``/``atol``). The supercell events are
        lattice translations of them.
        """
        template = lattice_structure.template_structure.copy()
        template.add_oxidation_state_by_guess()
        site_mapping = lattice_structure.site_mapping
        unit_order = ActiveSiteOrder.from_structure_and_mapping(template, site_mapping)
        shape = np.asarray(lattice_structure.supercell_shape, dtype=int)
        event_order = ActiveSiteOrder.from_structure_and_mapping(template, site_mapping, supercell_shape=list(shape))
        cell = Structure.from_sites(unit_order.active_structure().sites)

        mobile_species = self.mobile_species or AllowedSpecies(site_mapping).mobile_species()
        if not mobile_species:
            raise ValueError(
                "Could not infer mobile species from site_mapping. Include a vacancy state "
                "such as 'X' in the mobile species entry, or pass mobile_species explicitly."
            )
        if self.site is not None:
            radius = max(self.cutoffs.values()) if self.cutoffs else self.cutoff
            target_labels = set(hop_target_labels(lattice_structure, self.site, radius))
            is_start = [site.properties.get("label") == self.site for site in cell]
            is_target = [site.properties.get("label") in target_labels for site in cell]
        else:
            is_start = is_target = [bool(_species_tokens(site) & set(mobile_species)) for site in cell]
        starts = [index for index, flag in enumerate(is_start) if flag]

        cutoffs = self.cutoffs
        if cutoffs is None:
            mobile_in_cell = sorted({site.species_string for site in cell if _species_tokens(site) & set(mobile_species)})
            if not mobile_in_cell:
                raise ValueError(f"No mobile species found in structure for requested mobile_species={mobile_species}")
            cutoffs = {
                (mobile, neighbor): float(self.cutoff)
                for mobile in mobile_in_cell
                for neighbor in sorted({site.species_string for site in cell})
            }
        lookup = prepare_cutoff_neighbor_lookup(cutoffs)

        # Each start site's environment, in the order of its signature's reference.
        references: dict[tuple, Cluster] = {}
        environments: dict[int, list[dict]] = {}
        for start in starts:
            neighbors = LocalLatticeStructure.sort_neighbor_info(get_cutoff_neighbor_info(cell, start, lookup))
            signature = _environment_signature(neighbors)
            cluster = Cluster.from_neighbor_info(neighbors)
            if signature not in references:
                references[signature] = cluster
                environments[start] = list(neighbors)
                continue
            match = ClusterMatcher(references[signature], rtol=self.rtol, atol=self.atol).match(cluster)
            environments[start] = [neighbors[index] for index in match.reference_to_candidate]
        logger.info("%d start sites, %d kinds of local environment", len(starts), len(references))

        # Environments related by a lattice translation are identical, and a
        # supercell site's index is (unit-cell site) * (number of cells) +
        # (cell index): as templates when the supercell is large enough, ...
        template_units, template_offsets = [], []
        for start in starts:
            neighbors = environments[start]
            neighbor_sites = [int(info["site_index"]) for info in neighbors]
            neighbor_images = np.asarray([info["image"] for info in neighbors], dtype=np.int64).reshape(-1, 3)
            for target in (index for index, site in enumerate(neighbor_sites) if is_target[site]):
                template_units.append([int(start), neighbor_sites[target], *neighbor_sites])
                template_offsets.append(np.vstack([np.zeros((1, 3), dtype=np.int64), neighbor_images[target:target + 1], neighbor_images]))
        regular = template_units and len({len(row) for row in template_units}) == 1
        if regular and _active_unit_ranks(lattice_structure, len(lattice_structure.template_structure)) is not None:
            event_lib = _periodic_library(
                lattice_structure, np.asarray(template_units), np.stack(template_offsets), event_order
            )
            if event_lib is not None:
                logger.info("Generated %d site-centered events (%d templates)", len(event_lib), len(template_units))
                return event_lib
        # ... or as arrays, by index arithmetic.
        scale_matrix = np.diag(shape)
        cell_array = np.rint(lattice_points_in_supercell(scale_matrix) @ scale_matrix).astype(int).reshape(-1, 3)
        cell_count = len(cell_array)
        cell_number_of = np.zeros(tuple(shape), dtype=np.int64)
        cell_number_of[cell_array[:, 0], cell_array[:, 1], cell_array[:, 2]] = np.arange(cell_count)
        mobile_blocks: list[np.ndarray] = []
        local_blocks: list[np.ndarray] = []
        for start in starts:
            neighbors = environments[start]
            neighbor_sites = np.asarray([int(info["site_index"]) for info in neighbors], dtype=np.int64)
            neighbor_images = np.asarray([info["image"] for info in neighbors], dtype=int).reshape(-1, 3)
            targets = np.flatnonzero([is_target[int(site)] for site in neighbor_sites])
            first = int(start) * cell_count + np.arange(cell_count, dtype=np.int64)
            shifted = np.mod(cell_array[:, None, :] + neighbor_images[None, :, :], shape)
            local = neighbor_sites[None, :] * cell_count + cell_number_of[shifted[..., 0], shifted[..., 1], shifted[..., 2]]
            ordered = np.sort(local, axis=1)
            repeated = (ordered[:, 1:] == ordered[:, :-1]).any(axis=1) | (local == first[:, None]).any(axis=1)
            if repeated.any():
                site = int(first[np.flatnonzero(repeated)[0]])
                raise ValueError(
                    f"supercell_shape {tuple(int(n) for n in shape)} is too small for the "
                    f"local-environment cutoff: the environment of site {site} contains the "
                    "same supercell site more than once (periodic images of one site, or the "
                    "site itself). Use a larger supercell_shape or a smaller cutoff."
                )
            # Per start site: cell, then target (sorted by cell below).
            mobile_blocks.append(np.stack([np.repeat(first, len(targets)), local[:, targets].ravel()], axis=1))
            local_blocks.append(np.repeat(local, len(targets), axis=0))
        if not sum(len(block) for block in mobile_blocks):
            raise ValueError("No events: no start site has a neighbor it can hop to within the cutoff.")

        lengths = np.concatenate([np.full(len(block), block.shape[1], dtype=np.int64) for block in local_blocks])
        event_lib = EventLibrary.from_arrays(
            np.concatenate(mobile_blocks),
            np.concatenate([[0], np.cumsum(lengths)]),
            np.concatenate([block.ravel() for block in local_blocks]),
        )
        # Spatial order: by the cell of the start site, then start site and
        # target, so events close in space are close in index (as for hop=).
        start_cells = event_lib.mobile_site_indices[:, 0] % cell_count
        event_lib = event_lib.take(np.argsort(start_cells, kind="stable"))
        event_lib.set_index_metadata(event_order)
        logger.info("Generated %d site-centered events", len(event_lib))
        return event_lib

    def generate(self, lattice_structure: LatticeStructure) -> EventLibrary:
        if self.hop is not None:
            return self._hop_centered_events(lattice_structure)
        return self._site_centered_events(lattice_structure)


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
