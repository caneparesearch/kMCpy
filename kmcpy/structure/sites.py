"""Structure helpers for kMC site metadata and supercell indexing."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import warnings

import numpy as np
from pymatgen.core import Structure
from pymatgen.core.lattice import Lattice
from pymatgen.core.sites import PeriodicSite
from pymatgen.optimization.neighbors import find_points_in_spheres
from pymatgen.util.coord import lattice_points_in_supercell
from scipy.spatial import cKDTree

from kmcpy.structure.species import species_label

#: Distance (Angstrom) within which two positions are the same site. It matches
#: the default ``symprec`` of the symmetry analysis whose rotations place sites.
SITE_MATCH_TOL = 1e-2
#: Largest distance (Angstrom) between an atom and the lattice site it is read
#: onto. Relaxed structures move atoms by a few tenths of an Angstrom; sites
#: that allow the same species are normally more than 2 Angstrom apart.
ATOM_SITE_TOLERANCE = 1.0
#: Largest relative difference between the lattice vectors of a structure and
#: those of the cell it is read into (DFT cells differ from the CIF by a few
#: percent).
CELL_TOLERANCE = 0.05


def assign_atoms_to_sites(
    structure: Structure,
    site_frac_coords,
    site_species: Sequence[Sequence[str]],
    cell_matrix,
    tol: float = ATOM_SITE_TOLERANCE,
    cell_tol: float = CELL_TOLERANCE,
) -> np.ndarray:
    """Index of the site that each atom of ``structure`` sits on.

    The sites are fractional positions in a cell with lattice ``cell_matrix``
    (rows, Angstrom); ``site_species[i]`` are the species labels (``"Na"``,
    ``"X"``, ...) allowed on site ``i``. ``structure`` must have the same cell
    within ``cell_tol``; positions are compared in the structure's own lattice,
    so a strained cell reads the same. Each atom goes to the nearest site
    (minimum image) that allows its species, which must be within ``tol``
    Angstrom; oxidation states are ignored. The next such site must be at
    least twice as far, otherwise the atom has moved too far towards it to
    tell which site it is on. Takes time proportional to the number of atoms.

    Raises:
        ValueError: If the cells differ, an atom has no such site within
            ``tol`` (the structure is shifted, rotated or not a configuration
            of this cell), an atom is between two sites, or two atoms are on
            one site.
    """
    lattice = np.ascontiguousarray(structure.lattice.matrix, dtype=float)
    cell = np.asarray(cell_matrix, dtype=float)
    if np.any(np.linalg.norm(lattice - cell, axis=1) > cell_tol * np.linalg.norm(cell, axis=1)):
        raise ValueError(
            f"The structure's lattice (a, b, c = {np.round(structure.lattice.abc, 3).tolist()} Angstrom) "
            f"is not this cell (a, b, c = {np.round(np.linalg.norm(cell, axis=1), 3).tolist()} Angstrom) "
            f"within {cell_tol:.0%}."
        )
    if not structure.is_ordered:
        raise ValueError("The structure has partial occupancies; give an ordered structure.")
    return assign_points_to_sites(
        structure.cart_coords,
        [species_label(site.specie) for site in structure],
        site_frac_coords,
        site_species,
        lattice,
        tol=tol,
    )


def assign_points_to_sites(
    cart_coords,
    labels: Sequence[str],
    site_frac_coords,
    site_species: Sequence[Sequence[str]],
    lattice_matrix,
    tol: float = ATOM_SITE_TOLERANCE,
) -> np.ndarray:
    """``assign_atoms_to_sites`` on arrays: atoms at ``cart_coords`` with species ``labels``.

    The atoms and the sites (fractional ``site_frac_coords``) are in the same
    periodic cell ``lattice_matrix`` (rows, Angstrom); no cell is compared.
    """
    lattice = np.ascontiguousarray(lattice_matrix, dtype=float)
    cart_coords = np.ascontiguousarray(np.asarray(cart_coords, dtype=float).reshape(-1, 3))
    labels = list(labels)
    if len(labels) == 0:
        return np.empty(0, dtype=np.int64)
    label_ids = {label: index for index, label in enumerate(dict.fromkeys(labels))}
    allowed = np.zeros((len(site_species), len(label_ids)), dtype=bool)
    for site_index, species in enumerate(site_species):
        for label in species:
            if label in label_ids:
                allowed[site_index, label_ids[label]] = True
    unknown = [label for label, index in label_ids.items() if not allowed[:, index].any()]
    if unknown:
        raise ValueError(f"{unknown[0]} is not allowed on any site of this cell.")
    atom_label_ids = np.array([label_ids[label] for label in labels], dtype=np.int64)

    site_cart = np.ascontiguousarray(np.asarray(site_frac_coords, dtype=float).reshape(-1, 3) @ lattice)
    # Sites within 2 tol: the nearest must be within tol, the next at least twice as far.
    atoms, sites, _, distances = find_points_in_spheres(
        site_cart,
        cart_coords,
        r=2.0 * float(tol),
        pbc=np.ones(3, dtype=np.int64),
        lattice=lattice,
        tol=1e-8,
    )
    atoms = np.asarray(atoms, dtype=np.int64)
    sites = np.asarray(sites, dtype=np.int64)
    distances = np.asarray(distances, dtype=float)
    keep = allowed[sites, atom_label_ids[atoms]]
    atoms, sites, distances = atoms[keep], sites[keep], distances[keep]
    # Nearest image of each (atom, site), then the sites of each atom by distance.
    order = np.lexsort((distances, sites, atoms))
    atoms, sites, distances = atoms[order], sites[order], distances[order]
    first = np.ones(len(atoms), dtype=bool)
    first[1:] = (atoms[1:] != atoms[:-1]) | (sites[1:] != sites[:-1])
    atoms, sites, distances = atoms[first], sites[first], distances[first]
    order = np.lexsort((distances, atoms))
    atoms, sites, distances = atoms[order], sites[order], distances[order]

    def _atom(index: int) -> str:
        return f"atom {index} ({labels[index]} at fractional {np.round(np.linalg.solve(lattice.T, cart_coords[index]), 3).tolist()})"

    nearest = np.full(len(labels), -1, dtype=np.int64)
    found_atoms, starts = np.unique(atoms, return_index=True)
    nearest[found_atoms] = starts
    lost = [index for index in range(len(labels)) if nearest[index] < 0 or distances[nearest[index]] > tol]
    if lost:
        raise ValueError(
            f"{len(lost)} atom(s) are more than {tol} Angstrom from every site that allows them, "
            f"e.g. {_atom(lost[0])}. The structure may be shifted or rotated against "
            "the cell, or not a configuration of it."
        )
    second = nearest + 1
    has_second = second < len(atoms)
    has_second[has_second] = atoms[second[has_second]] == np.flatnonzero(has_second)
    between = np.flatnonzero(has_second & (distances[np.minimum(second, len(atoms) - 1)] < 2.0 * distances[nearest]))
    if len(between):
        index = int(between[0])
        i, j = nearest[index], second[index]
        raise ValueError(
            f"{_atom(index)} is {distances[i]:.2f} Angstrom from site {sites[i]} and "
            f"{distances[j]:.2f} Angstrom from site {sites[j]}; it is between sites."
        )
    site_of_atom = sites[nearest]
    shared = np.flatnonzero(np.bincount(site_of_atom, minlength=len(site_species)) > 1)
    if len(shared):
        site = int(shared[0])
        on_site = np.flatnonzero(site_of_atom == site).tolist()
        raise ValueError(f"Atoms {on_site} are all on site {site}.")
    return site_of_atom


def structure_from_sites(
    sites: Sequence[PeriodicSite],
    charge: float | None = None,
    validate_proximity: bool = False,
    to_unit_cell: bool = False,
    properties: Mapping[str, Sequence] | None = None,
) -> Structure:
    """Create a pymatgen Structure from sites while preserving site properties."""
    if len(sites) < 1:
        raise ValueError("At least one site is required to construct a Structure")

    prop_keys: list[str] = []
    props = {key: list(value) for key, value in (properties or {}).items()}
    lattice = sites[0].lattice
    for index, site in enumerate(sites):
        if site.lattice != lattice:
            raise ValueError("Sites must belong to the same lattice")
        for key, value in site.properties.items():
            if key not in prop_keys:
                prop_keys.append(key)
                props[key] = [None] * len(sites)
            props[key][index] = value

    for key, values in props.items():
        if any(value is None for value in values):
            warnings.warn(
                f"Not all sites have property {key}. Missing values are set to None.",
                UserWarning,
                stacklevel=2,
            )

    return Structure(
        lattice,
        [site.species for site in sites],
        [site.frac_coords for site in sites],
        charge=charge,
        site_properties=props,
        validate_proximity=validate_proximity,
        to_unit_cell=to_unit_cell,
    )


def find_site_by_wyckoff_sequence_and_label(
    structure: Structure,
    wyckoff_sequence: int = 0,
    label: str = "Na2",
):
    """Return the first site matching a Wyckoff sequence and CIF label."""
    if "wyckoff_sequence" not in structure.site_properties:
        raise ValueError(
            "wyckoff_sequence not found in site properties; load the structure "
            "with kmcpy.io.cif.load_labeled_structure_from_cif()."
        )
    for site in structure:
        if (
            site.properties["wyckoff_sequence"] == wyckoff_sequence
            and site.properties["label"] == label
        ):
            return site
    raise ValueError(
        "No site found for wyckoff_sequence="
        f"{wyckoff_sequence!r}, label={label!r}."
    )


def find_site_by_wyckoff_sequence_label_and_supercell(
    structure: Structure,
    wyckoff_sequence: int = 0,
    label: str = "Na2",
    supercell: tuple[int, int, int] = (0, 1, 1),
    return_index: bool = True,
):
    """Find a site or site index by Wyckoff sequence, label, and supercell image."""
    if "wyckoff_sequence" not in structure.site_properties:
        raise ValueError(
            "wyckoff_sequence not found in site properties; load the structure "
            "with kmcpy.io.cif.load_labeled_structure_from_cif()."
        )
    for index, site in enumerate(structure):
        if (
            site.properties["wyckoff_sequence"] == wyckoff_sequence
            and site.properties["label"] == label
            and site.properties["supercell"] == supercell
        ):
            return index if return_index else site
    raise ValueError(
        "No site found for wyckoff_sequence="
        f"{wyckoff_sequence!r}, label={label!r}, supercell={supercell!r}."
    )


def make_kmc_supercell(
    structure: Structure,
    scaling_matrix=(1, 2, 3),
    to_unit_cell: bool = True,
) -> Structure:
    """Build a supercell and annotate each site with its supercell image."""
    scale_matrix = np.array(scaling_matrix, int)
    if scale_matrix.shape != (3, 3):
        scale_matrix = np.array(scale_matrix * np.eye(3), int)
    new_lattice = Lattice(np.dot(scale_matrix, structure.lattice.matrix))
    translations = lattice_points_in_supercell(scale_matrix)

    new_sites = []
    for site in structure:
        for translation in translations:
            properties = site.properties.copy()
            properties["supercell"] = tuple(
                int(value)
                for value in np.rint(np.dot(translation, scale_matrix)).astype(int)
            )
            new_sites.append(
                PeriodicSite(
                    site.species,
                    site.coords + new_lattice.get_cartesian_coords(translation),
                    new_lattice,
                    properties=properties,
                    coords_are_cartesian=True,
                    to_unit_cell=True,
                    skip_checks=True,
                )
            )

    charge = getattr(structure, "charge", None)
    new_charge = charge * np.linalg.det(scale_matrix) if charge else None
    supercell = structure_from_sites(
        new_sites,
        charge=new_charge,
        to_unit_cell=to_unit_cell,
    )

    if to_unit_cell:
        for site in supercell:
            site.to_unit_cell(in_place=True)

    return supercell


def kmc_info_key(
    supercell: tuple[int, int, int] = (1, 2, 3),
    label: str = "Na2",
    wyckoff_sequence: int = 2,
) -> tuple[int, int, int, str, int]:
    """Build the historical key from supercell, label, and Wyckoff sequence."""
    return (
        int(supercell[0]),
        int(supercell[1]),
        int(supercell[2]),
        label,
        int(wyckoff_sequence),
    )


def site_index_key(
    supercell: tuple[int, int, int] = (1, 2, 3),
    label: str = "Na2",
    local_index: int = 2,
) -> tuple[int, int, int, str, int]:
    """Build a unique active-site key from supercell, label, and local index."""
    return (
        int(supercell[0]),
        int(supercell[1]),
        int(supercell[2]),
        label,
        int(local_index),
    )


def build_site_index(
    structure: Structure,
    skip_check: bool = True,
) -> dict[tuple[int, int, int, str, int], int]:
    """Map ``site_index_key`` values to structure site indices."""
    for prerequisite in ["supercell", "label", "local_index"]:
        if prerequisite not in structure.site_properties:
            raise KeyError(
                "Expected site properties 'supercell', 'label', and 'local_index'. "
                "Use load_labeled_structure_from_cif() followed by make_kmc_supercell()."
            )

    index_by_key: dict[tuple[int, int, int, str, int], int] = {}
    for site_index, site in enumerate(structure):
        key = site_index_key(
            supercell=site.properties["supercell"],
            label=site.properties["label"],
            local_index=site.properties["local_index"],
        )
        if not skip_check and key in index_by_key:
            raise KeyError(
                "Duplicate site identifier in kMC site index: "
                f"{key!r}."
            )
        index_by_key[key] = site_index
    return index_by_key


class PeriodicSiteLocator:
    """Find the sites of a periodic cell at a position, within ``tol`` Angstrom.

    Positions are compared by their minimum-image Cartesian distance, so a
    lookup does not depend on how coordinates round or wrap at the cell
    boundary.
    """

    def __init__(self, lattice: Lattice, frac_coords, tol: float = SITE_MATCH_TOL) -> None:
        self.lattice = lattice
        self.tol = float(tol)
        self.frac_coords = _wrap_frac(frac_coords)
        self._tree = cKDTree(self.frac_coords, boxsize=1.0)
        # A fractional-space ball of this radius holds every point within tol.
        self._frac_radius = self.tol / np.linalg.svd(lattice.matrix, compute_uv=False).min()

    def matches(self, frac_coords) -> list[int]:
        """Indices of the sites within ``tol`` of ``frac_coords``, nearest first."""
        point = _wrap_frac(frac_coords)
        candidates = self._tree.query_ball_point(point, self._frac_radius)
        if not candidates:
            return []
        delta = self.frac_coords[candidates] - point
        delta -= np.round(delta)
        distances = np.linalg.norm(delta @ self.lattice.matrix, axis=1)
        order = np.argsort(distances, kind="stable")
        return [int(candidates[i]) for i in order if distances[i] <= self.tol]

    def find(self, frac_coords) -> int | None:
        """Index of the nearest site within ``tol`` of ``frac_coords``, or ``None``."""
        found = self.matches(frac_coords)
        return found[0] if found else None

    def representatives(self) -> np.ndarray:
        """For each site, the lowest index of the sites within ``tol`` of it."""
        representative = np.arange(len(self.frac_coords))
        pairs = self._tree.query_pairs(self._frac_radius, output_type="ndarray")
        if len(pairs):
            delta = self.frac_coords[pairs[:, 0]] - self.frac_coords[pairs[:, 1]]
            delta -= np.round(delta)
            close = pairs[np.linalg.norm(delta @ self.lattice.matrix, axis=1) <= self.tol]
            np.minimum.at(representative, close.max(axis=1), close.min(axis=1))
        return representative


def _wrap_frac(frac_coords) -> np.ndarray:
    """Fractional coordinates wrapped into ``[0, 1)``."""
    wrapped = np.mod(np.asarray(frac_coords, dtype=float), 1.0)
    wrapped[wrapped >= 1.0] = 0.0  # np.mod(-1e-17, 1.0) == 1.0
    return wrapped


__all__ = [
    "PeriodicSiteLocator",
    "SITE_MATCH_TOL",
    "build_site_index",
    "find_site_by_wyckoff_sequence_and_label",
    "find_site_by_wyckoff_sequence_label_and_supercell",
    "kmc_info_key",
    "make_kmc_supercell",
    "site_index_key",
    "structure_from_sites",
]
