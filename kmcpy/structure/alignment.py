"""Place a structure of any cell of a lattice onto the lattice's sites.

``CellAlignment`` finds how a structure's cell lies on a ``LatticeStructure``
(a supercell matrix, possibly not diagonal, and an origin shift; the cell may
also be turned or strained) and gives the structure with every atom moved to
its lattice site, in the lattice's orientation. Reading an NEB endpoint this
way removes relaxation, strain and rotation before its local environment is
read, so no displacement can make an atom look like a vacancy.

A cell built from the lattice keeps its orientation. Any other cell is
matched to the lattice with ``atommatch``, which returns one of the
lattice's symmetry operations when several fit equally well: the structure
is then read as one of its symmetry-equivalent configurations. That is fine
wherever the result is read through crystal-symmetric features (as local
cluster expansions are), but it does not recover a particular orientation.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING

import atommatch
import numpy as np
from pymatgen.core import Composition, Lattice, Structure
from pymatgen.util.coord import lattice_points_in_supercell

from kmcpy.structure.sites import ATOM_SITE_TOLERANCE, CELL_TOLERANCE, assign_points_to_sites
from kmcpy.structure.species import species_label

if TYPE_CHECKING:
    from kmcpy.structure.lattice_structure import LatticeStructure

#: atommatch tolerances for matching a structure to the lattice: lattice
#: lengths within 20%, angles within 5 degrees (atoms within
#: ``ATOM_SITE_TOLERANCE`` of their sites).
LATTICE_MATCH = dict(ltol=0.2, angle_tol=5.0)


@dataclass(frozen=True)
class CellAlignment:
    """How a structure's cell lies on a lattice.

    A structure fractional coordinate ``f`` is the lattice point
    ``(f - translation) @ supercell_matrix`` in fractional coordinates of the
    lattice's unit cell (``lattice_structure.template_structure``), up to a
    whole lattice vector.

    One alignment reads any number of structures of the same cell (e.g. the
    frames of a Monte Carlo run): the supercell's sites are built once.
    """

    lattice_structure: "LatticeStructure"
    supercell_matrix: np.ndarray
    translation: np.ndarray

    @classmethod
    def find(cls, lattice_structure: "LatticeStructure", structure: Structure) -> "CellAlignment":
        """Align ``structure`` (a configuration of some supercell of the lattice) to the lattice.

        A cell built from the lattice (whole-number cell vectors, same origin,
        within the strain of ``assign_atoms_to_sites``) is used as it is, so
        such a structure keeps its orientation. Otherwise every atom is
        matched to the lattice's unit cell, with its allowed species and
        vacancies, by ``atommatch.Matcher.get_occupation``: the cell may then
        be any supercell, turned, strained, and shifted.
        """
        template = lattice_structure.template_structure
        supercell = np.round(structure.lattice.matrix @ np.linalg.inv(template.lattice.matrix)).astype(int)
        if round(abs(np.linalg.det(supercell))) >= 1:
            direct = cls(lattice_structure, supercell, np.zeros(3))
            try:
                direct.site_indices(structure)
                return direct
            except ValueError:
                pass

        reference = disordered_unit_cell(lattice_structure)
        spacing = (reference.volume / len(reference)) ** (1 / 3)
        matcher = atommatch.Matcher(stol=ATOM_SITE_TOLERANCE / spacing, **LATTICE_MATCH)
        found = matcher.get_occupation(structure, reference)
        if found is not None and found.supercell_matrix is not None:
            matrix = np.asarray(found.supercell_matrix, dtype=int)
            # Ideal site j is at (y[site_index[j]] + n_j) @ inv(S) + t in the structure's cell.
            offsets = found.site_coords @ matrix - reference.frac_coords[found.site_index]
            shift = offsets[0]
            alignment = cls(lattice_structure, matrix, shift @ np.linalg.inv(matrix))
            if (
                np.allclose(offsets - shift, np.round(offsets - shift), atol=1e-6)
                and alignment.cell_strain(structure) <= CELL_TOLERANCE
            ):
                return alignment
        raise ValueError(
            f"The structure (a, b, c = {np.round(structure.lattice.abc, 2).tolist()} Angstrom) "
            "does not match any supercell of the lattice: it is not a configuration of this "
            "lattice, or relaxed too far from it."
        )

    def ideal_cell(self) -> Lattice:
        """The supercell of the lattice that the structure's cell is, in the lattice's orientation."""
        return Lattice(self.supercell_matrix @ self.lattice_structure.template_structure.lattice.matrix)

    def cell_strain(self, structure: Structure) -> float:
        """Largest principal strain from ``ideal_cell()`` to ``structure``'s cell (a turn is no strain)."""
        deformation = np.linalg.solve(self.ideal_cell().matrix, structure.lattice.matrix)
        return float(np.abs(np.linalg.svd(deformation, compute_uv=False) - 1).max())

    @cached_property
    def supercell_sites(self) -> tuple[np.ndarray, np.ndarray]:
        """The sites of ``ideal_cell()``: fractional coordinates and the unit-cell site of each."""
        template = self.lattice_structure.template_structure
        matrix = np.asarray(self.supercell_matrix)
        points = lattice_points_in_supercell(matrix)
        unit_frac = template.frac_coords @ np.linalg.inv(matrix)
        frac = (points[:, None, :] + unit_frac[None, :, :]).reshape(-1, 3)
        frac -= np.floor(frac + 1e-8)
        unit_site = np.tile(np.arange(len(template)), len(points))
        return frac, unit_site

    def site_indices(self, structure: Structure, tol: float | None = None) -> np.ndarray:
        """Index in ``supercell_sites`` of the site each atom of ``structure`` is on.

        Each atom goes to the nearest site that allows its species within
        ``tol`` Angstrom (default 1), with the checks of
        ``kmcpy.structure.sites.assign_atoms_to_sites``: an atom between two
        sites, two atoms on one site, or an atom on no site raises, and so
        does a cell strained by more than 5% from ``ideal_cell()``.
        """
        cell = self.ideal_cell()
        # The cell may be turned, but not strained by more than CELL_TOLERANCE.
        if self.cell_strain(structure) > CELL_TOLERANCE:
            raise ValueError(
                f"The structure's cell (a, b, c = {np.round(structure.lattice.abc, 2).tolist()} Angstrom) "
                f"is not this supercell of the lattice (a, b, c = {np.round(cell.abc, 2).tolist()}) "
                f"within {CELL_TOLERANCE:.0%}, in any orientation."
            )
        if not structure.is_ordered:
            raise ValueError("The structure has partial occupancies; give an ordered structure.")
        site_frac, unit_site = self.supercell_sites
        labels = _allowed_labels(self.lattice_structure)
        # The structure's fractional coordinates in the ideal cell: strain and rotation are gone.
        return assign_points_to_sites(
            (structure.frac_coords - self.translation) @ cell.matrix,
            [species_label(site.specie) for site in structure],
            site_frac,
            [labels[index] for index in unit_site],
            cell.matrix,
            tol=ATOM_SITE_TOLERANCE if tol is None else tol,
        )

    def ideal_structure(self, structure: Structure, tol: float | None = None) -> Structure:
        """``structure`` with every atom on its lattice site, in the lattice's orientation.

        Atoms keep their order; see ``site_indices`` for how they are placed.
        """
        site_frac, _ = self.supercell_sites
        return Structure(self.ideal_cell(), structure.species, site_frac[self.site_indices(structure, tol)])


def _allowed_labels(lattice_structure: "LatticeStructure") -> list[tuple[str, ...]]:
    """Species labels allowed on each unit-cell site (a site without a mapping keeps its species)."""
    return [
        tuple(species_label(specie) for specie in allowed) if allowed else (species_label(site.specie),)
        for site, allowed in zip(lattice_structure.template_structure, lattice_structure.allowed_species)
    ]


def disordered_unit_cell(lattice_structure: "LatticeStructure") -> Structure:
    """The unit cell with each site's allowed species as a partial occupancy.

    A site that allows a vacancy has a total occupancy of 1/2; the
    occupancies say only which species a site takes, not how often.
    """
    template = lattice_structure.template_structure
    species = []
    for labels in _allowed_labels(lattice_structure):
        real = [label for label in labels if label != "X"]
        weight = (0.5 if len(real) < len(labels) else 1.0) / len(real)
        species.append(Composition({label: weight for label in real}))
    return Structure(template.lattice, species, template.frac_coords)
