"""Structure helpers for kMC site metadata and supercell indexing."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from pymatgen.core import Structure
from pymatgen.core.lattice import Lattice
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


def kmc_supercell_sites(
    structure: Structure, scaling_matrix
) -> tuple[Lattice, np.ndarray, np.ndarray, np.ndarray]:
    """The sites of a supercell of ``structure`` in kMCpy's order, as arrays.

    Site ``i * n + k`` is unit-cell site ``i`` in cell ``k`` of the ``n``
    cells (in the order of ``lattice_points_in_supercell``). Returns the
    supercell lattice, the fractional coordinates of the sites (in ``[0,
    1)``), the unit-cell site of each and its cell (a whole lattice vector of
    the unit cell). The coordinates are computed as pymatgen places a site
    into a cell, so they are the same to the last bit.
    """
    lattice, translations, cells = _supercell_frame(structure, scaling_matrix)
    cart = structure.cart_coords[:, None, :] + dot_rows(translations, lattice.matrix)[None, :, :]
    frac = _wrapped_frac(cart.reshape(-1, 3), lattice)
    unit_site = np.repeat(np.arange(len(structure)), len(translations))
    return lattice, frac, unit_site, np.tile(cells, (len(structure), 1))


def kmc_supercell_frac_coords(structure: Structure, scaling_matrix, sites) -> np.ndarray:
    """Fractional coordinates of some supercell sites (indices ``i * n + k``).

    The same numbers as ``kmc_supercell_sites`` gives for those sites,
    without making the coordinates of the whole supercell.
    """
    lattice, translations, _ = _supercell_frame(structure, scaling_matrix)
    unit, cell = np.divmod(np.asarray(sites, dtype=np.int64), len(translations))
    cart = structure.cart_coords[unit] + dot_rows(translations, lattice.matrix)[cell]
    return _wrapped_frac(cart, lattice)


def _supercell_frame(structure: Structure, scaling_matrix) -> tuple[Lattice, np.ndarray, np.ndarray]:
    """Supercell lattice, cell translations (supercell fractions) and cells (unit lattice vectors)."""
    scale = np.array(scaling_matrix, int)
    if scale.shape != (3, 3):
        scale = np.array(scale * np.eye(3), int)
    lattice = Lattice(np.dot(scale, structure.lattice.matrix))
    translations = lattice_points_in_supercell(scale)
    cells = np.rint(np.dot(translations, scale)).astype(int)
    return lattice, translations, cells


def _wrapped_frac(cart: np.ndarray, lattice: Lattice) -> np.ndarray:
    frac = dot_rows(cart, lattice.inv_matrix)
    # Twice, as pymatgen does: np.mod(-1e-17, 1) is 1.0, and only a second mod makes it 0.
    return np.mod(np.mod(frac, 1), 1)


def dot_rows(rows: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """``rows @ matrix`` summed term by term, which is what ``np.dot`` gives for one row.

    A matrix product of many rows sums in another order and can differ in the
    last bit, which moves a coordinate on a cell face from 0 to 0.999...
    """
    return rows[:, 0:1] * matrix[0] + rows[:, 1:2] * matrix[1] + rows[:, 2:3] * matrix[2]


#: Whole-cell shifts tried for the nearest image, no shift first (it wins ties).
_IMAGE_CHUNK = 8192
_IMAGE_SHIFTS = np.array(
    sorted(
        ((i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)),
        key=lambda shift: sum(map(abs, shift)),
    ),
    dtype=float,
)


def nearest_image_vectors(frac_delta, lattice_matrix, return_margin: bool = False):
    """Cartesian vectors (rows) of the nearest periodic images of fractional differences.

    ``frac_delta`` is ``(n, 3)``. Rounding each fractional component gives
    the nearest image only in a cell that is not skewed or for vectors much
    shorter than the cell, so the 27 images around the rounded one are
    compared; usually the rounded one wins and the result is its vector.
    With ``return_margin``, also returns how much longer (Angstrom) the
    second-nearest image is: near 0, the nearest image is ambiguous.
    """
    delta = np.array(frac_delta, dtype=float).reshape(-1, 3)
    delta -= np.round(delta)
    matrix = np.asarray(lattice_matrix, dtype=float)
    vectors = np.empty_like(delta)
    margin = np.empty(len(delta)) if return_margin else None
    for first in range(0, len(delta), _IMAGE_CHUNK):  # bounds the 27 images held at once
        part = delta[first:first + _IMAGE_CHUNK]
        candidates = part[:, None, :] + _IMAGE_SHIFTS[None, :, :]
        cart = dot_rows(candidates.reshape(-1, 3), matrix).reshape(len(part), len(_IMAGE_SHIFTS), 3)
        squared = np.einsum("nij,nij->ni", cart, cart)
        best = np.argmin(squared, axis=1)
        vectors[first:first + _IMAGE_CHUNK] = cart[np.arange(len(part)), best]
        if return_margin:
            two = np.sqrt(np.partition(squared, 1, axis=1)[:, :2])
            margin[first:first + _IMAGE_CHUNK] = two[:, 1] - two[:, 0]
    return (vectors, margin) if return_margin else vectors


def make_kmc_supercell(structure: Structure, scaling_matrix=(1, 2, 3)) -> Structure:
    """A supercell of ``structure`` in kMCpy's site order (see ``kmc_supercell_sites``).

    Sites keep their properties and get their cell as the ``supercell``
    property (a tuple of three integers).
    """
    lattice, frac, unit_site, cells = kmc_supercell_sites(structure, scaling_matrix)
    properties = {key: [values[i] for i in unit_site] for key, values in structure.site_properties.items()}
    properties["supercell"] = [tuple(row) for row in cells.tolist()]
    species = [site.species for site in structure]
    charge = getattr(structure, "charge", None)
    scale = len(frac) // max(len(structure), 1)
    return Structure(
        lattice,
        [species[i] for i in unit_site],
        frac,
        charge=charge * scale if charge else None,
        site_properties=properties,
    )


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
    "ATOM_SITE_TOLERANCE",
    "CELL_TOLERANCE",
    "PeriodicSiteLocator",
    "SITE_MATCH_TOL",
    "assign_atoms_to_sites",
    "assign_points_to_sites",
    "dot_rows",
    "kmc_supercell_sites",
    "make_kmc_supercell",
    "nearest_image_vectors",
]
