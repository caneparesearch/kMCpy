"""Place a structure of any cell of a lattice onto the lattice's sites.

``CellAlignment`` finds how a structure's cell lies on a ``LatticeStructure``
(a supercell matrix, possibly not diagonal, and an origin shift; the cell may
also be turned or strained) and gives the structure with every atom moved to
its lattice site, in the lattice's orientation. Reading an NEB endpoint this
way removes relaxation, strain and rotation before its local environment is
read, so no displacement can make an atom look like a vacancy.

The alignment comes from matching the atoms on fixed sites (the framework)
with ``atommatch``. When the framework is symmetric, any of its symmetry
operations may be returned; that is fine wherever the result is read through
crystal-symmetric features (as local cluster expansions are), but it does not
recover a particular orientation of the cell.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import atommatch
import numpy as np
from pymatgen.core import Lattice, Structure

from kmcpy.structure.sites import ATOM_SITE_TOLERANCE, assign_atoms_to_sites
from kmcpy.structure.species import species_label

if TYPE_CHECKING:
    from kmcpy.structure.lattice_structure import LatticeStructure

#: atommatch tolerances for the framework: lattice lengths within 20%, angles
#: within 5 degrees, framework atoms within 0.3 of the mean atomic spacing.
FRAMEWORK_MATCH = dict(ltol=0.2, stol=0.3, angle_tol=5.0, primitive_cell=False, scale=False)


@dataclass(frozen=True)
class CellAlignment:
    """How a structure's cell lies on a lattice.

    A structure fractional coordinate ``f`` is the lattice point
    ``(f - translation) @ supercell_matrix`` in fractional coordinates of the
    lattice's unit cell (``lattice_structure.template_structure``), up to a
    whole lattice vector.
    """

    lattice_structure: "LatticeStructure"
    supercell_matrix: np.ndarray
    translation: np.ndarray

    @classmethod
    def find(cls, lattice_structure: "LatticeStructure", structure: Structure) -> "CellAlignment":
        """Align ``structure`` (a configuration of some supercell of the lattice) to the lattice.

        A cell built from the lattice (whole-number cell vectors, same origin,
        within the strain of ``assign_atoms_to_sites``) is used as it is.
        Otherwise the atoms on fixed sites are matched with ``atommatch``, so
        the cell may be any supercell, turned, strained, and shifted. A
        lattice without fixed sites has nothing to match: its structures must
        then be in the lattice's orientation and origin.
        """
        template = lattice_structure.template_structure
        framework = _framework_species(lattice_structure)
        supercell = np.round(structure.lattice.matrix @ np.linalg.inv(template.lattice.matrix)).astype(int)
        if round(abs(np.linalg.det(supercell))) >= 1:
            direct = cls(lattice_structure, supercell, np.zeros(3))
            if not framework:
                return direct
            try:
                direct.ideal_structure(structure)
                return direct
            except ValueError:
                pass
        elif not framework:
            raise ValueError("The structure's cell is not a supercell of the lattice's cell.")

        unit = Structure.from_sites([site for site in template if species_label(site.specie) in framework])
        atoms = [site for site in structure if species_label(site.specie) in framework]
        if atoms and len(atoms) % len(unit) == 0:
            transformation = atommatch.Matcher(**FRAMEWORK_MATCH).get_transformation(
                Structure.from_sites(atoms), unit
            )
            if transformation is not None:
                return cls(
                    lattice_structure,
                    np.asarray(transformation.supercell_matrix, dtype=int),
                    np.asarray(transformation.translation, dtype=float),
                )
        raise ValueError(
            f"The atoms on fixed sites ({', '.join(sorted(framework))}) of the structure "
            f"(a, b, c = {np.round(structure.lattice.abc, 2).tolist()} Angstrom) do not match "
            "those of any supercell of the lattice: it is not a configuration of this "
            "lattice, or relaxed too far from it."
        )

    def ideal_structure(self, structure: Structure, tol: float | None = None) -> Structure:
        """``structure`` with every atom on its lattice site, in the lattice's orientation.

        Atoms keep their order. Each goes to the nearest site that allows its
        species within ``tol`` Angstrom (default 1), with the checks of
        ``kmcpy.structure.sites.assign_atoms_to_sites``: an atom between two
        sites, two atoms on one site, or an atom on no site raises.
        """
        template = self.lattice_structure.template_structure.copy()
        template.add_site_property("_kmcpy_template_index", list(range(len(template))))
        supercell = template.copy()
        supercell.make_supercell(self.supercell_matrix)
        labels = _allowed_labels(self.lattice_structure)
        site_species = [labels[int(index)] for index in supercell.site_properties["_kmcpy_template_index"]]
        # The structure's fractional coordinates in the ideal cell: strain and rotation are gone.
        cell = Lattice(supercell.lattice.matrix)
        placed = Structure(cell, structure.species, structure.frac_coords - self.translation)
        site_of_atom = assign_atoms_to_sites(
            placed,
            supercell.frac_coords,
            site_species,
            cell.matrix,
            tol=ATOM_SITE_TOLERANCE if tol is None else tol,
        )
        return Structure(cell, structure.species, supercell.frac_coords[site_of_atom])


def _allowed_labels(lattice_structure: "LatticeStructure") -> list[tuple[str, ...]]:
    """Species labels allowed on each unit-cell site (a site without a mapping keeps its species)."""
    return [
        tuple(species_label(specie) for specie in allowed) if allowed else (species_label(site.specie),)
        for site, allowed in zip(lattice_structure.template_structure, lattice_structure.allowed_species)
    ]


def _framework_species(lattice_structure: "LatticeStructure") -> set[str]:
    """Labels of the species found only on fixed sites (one allowed species)."""
    fixed, variable = set(), set()
    for labels in _allowed_labels(lattice_structure):
        (fixed if len(set(labels)) == 1 else variable).update(labels)
    return fixed - variable
