"""Placing structures of any cell of a lattice on its sites (CellAlignment)."""

import numpy as np
import pytest
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Lattice, Structure

from kmcpy.structure import LatticeStructure, Occupation
from kmcpy.structure.alignment import CellAlignment, disordered_unit_cell


@pytest.fixture(scope="module")
def lattice():
    """Two Li/Na/vacancy sites in an orthorhombic cell; no fixed species."""
    cell = Structure(Lattice.orthorhombic(3.0, 3.6, 4.2), ["Li", "Li"], [[0, 0, 0], [0.5, 0.3, 0.5]])
    return LatticeStructure(cell, {"Li": ["Li", "Na", "X"]})


def _configuration(lattice, seed=0):
    cell = lattice.make_supercell((3, 2, 2), in_place=False)
    return Occupation.random(cell, {"Li": 0.4, "Na": 0.3}, seed=seed).as_structure()


def _turn(structure, angle=37.0, shift=(0.21, 0.6, 0.33), strain=1.02, noise=0.2, seed=0):
    a = np.radians(angle)
    rotation = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    turned = Structure(
        Lattice(structure.lattice.matrix @ rotation.T * strain), structure.species, structure.frac_coords + shift
    )
    turned.make_supercell([[1, 1, 0], [0, 1, 0], [0, 0, 1]])
    rng = np.random.default_rng(seed)
    for site in turned:
        site.coords = site.coords + rng.normal(0, noise / np.sqrt(3), 3)
    return turned


def test_a_cell_built_from_the_lattice_keeps_its_orientation(lattice):
    structure = _configuration(lattice)
    relaxed = structure.copy()
    relaxed.perturb(0.3)
    alignment = CellAlignment.find(lattice, relaxed)
    assert alignment.supercell_matrix.tolist() == np.diag([3, 2, 2]).tolist()
    assert np.allclose(alignment.translation, 0)
    ideal = alignment.ideal_structure(relaxed)
    assert [site.species_string for site in ideal] == [site.species_string for site in structure]
    np.testing.assert_allclose(ideal.frac_coords % 1, structure.frac_coords % 1, atol=1e-8)


def test_turned_shifted_relaxed_cells_are_placed_on_the_lattice(lattice):
    structure = _configuration(lattice, seed=1)
    turned = _turn(structure)
    alignment = CellAlignment.find(lattice, turned)
    ideal = alignment.ideal_structure(turned)
    # In the lattice's orientation, every atom exactly on a site ...
    np.testing.assert_allclose(
        ideal.lattice.matrix, alignment.supercell_matrix @ lattice.template_structure.lattice.matrix
    )
    sites = lattice.template_structure.frac_coords
    y = ideal.frac_coords @ alignment.supercell_matrix
    d = y[:, None] - sites[None]
    assert np.abs(d - np.round(d)).min(axis=1).max() < 1e-8
    # ... and the configuration is the original one (up to a symmetry of the lattice).
    matcher = StructureMatcher(ltol=1e-3, stol=1e-3, angle_tol=0.1, primitive_cell=False, scale=False)
    assert matcher.fit(ideal, structure)


def test_structures_of_another_lattice_are_rejected(lattice):
    other = Structure(Lattice.cubic(3.0), ["Li"], [[0, 0, 0]])
    other.make_supercell(2)
    with pytest.raises(ValueError, match="does not match any supercell of the lattice"):
        CellAlignment.find(lattice, _turn(other, noise=0))


def test_disordered_unit_cell_marks_allowed_species_and_vacancies():
    cell = Structure(Lattice.cubic(5.0), ["Na", "Si", "O"], [[0, 0, 0], [0.5, 0.5, 0.5], [0.5, 0, 0]])
    lattice = LatticeStructure(cell, {"Na": ["Na", "X"], "Si": ["Si", "P"]})
    reference = disordered_unit_cell(lattice)
    assert [site.species.as_dict() for site in reference] == [
        {"Na": 0.5}, {"Si": 0.5, "P": 0.5}, {"O": 1.0}
    ]


def test_cells_strained_beyond_five_percent_are_rejected(lattice):
    structure = _configuration(lattice)
    alignment = CellAlignment.find(lattice, structure)
    stretched = Structure(
        Lattice(structure.lattice.matrix * [1.08, 1.0, 1.0]), structure.species, structure.frac_coords
    )
    with pytest.raises(ValueError, match="is not this supercell of the lattice .* within 5%, in any orientation"):
        alignment.ideal_structure(stretched)
    # Turned, within the strain: accepted.
    turned = _turn(structure, noise=0, strain=1.03)
    CellAlignment.find(lattice, turned).ideal_structure(turned)


def test_one_alignment_reads_every_frame_of_a_cell(lattice):
    """Monte Carlo frames share a cell: align the first, read them all with it."""
    matcher = StructureMatcher(ltol=1e-3, stol=1e-3, angle_tol=0.1, primitive_cell=False, scale=False)
    originals = [_configuration(lattice, seed=seed) for seed in range(3)]
    frames = [_turn(structure, seed=seed) for seed, structure in enumerate(originals)]
    alignment = CellAlignment.find(lattice, frames[0])
    site_frac, unit_site = alignment.supercell_sites
    assert len(site_frac) == len(unit_site) == round(abs(np.linalg.det(alignment.supercell_matrix))) * 2
    for original, frame in zip(originals, frames):
        indices = alignment.site_indices(frame)
        assert len(set(indices.tolist())) == len(frame)
        assert matcher.fit(alignment.ideal_structure(frame), original)


def test_from_structure_with_align_reads_a_structure_of_the_simulated_cell_unchanged(lattice):
    cell = lattice.make_supercell((3, 2, 2), in_place=False)
    occupation = Occupation.random(cell, {"Li": 0.4, "Na": 0.3}, seed=2)
    relaxed = occupation.as_structure()
    relaxed.perturb(0.3)
    assert Occupation.from_structure(cell, relaxed, align=True).values == occupation.values


def test_from_structure_with_align_reads_turned_shifted_cells_as_an_equivalent_configuration(lattice):
    cell = lattice.make_supercell((3, 2, 2), in_place=False)
    occupation = Occupation.random(cell, {"Li": 0.4, "Na": 0.3}, seed=3)
    turned = _turn(occupation.as_structure(), seed=3)  # same periodicity, other cell vectors
    with pytest.raises(ValueError):
        Occupation.from_structure(cell, turned)
    read = Occupation.from_structure(cell, turned, align=True)
    assert read.counts() == occupation.counts()
    assert StructureMatcher(ltol=0.05, stol=0.05, angle_tol=1, primitive_cell=False, scale=False).fit(
        read.as_structure(), occupation.as_structure()
    )


def test_from_structure_with_align_rejects_another_periodicity(lattice):
    cell = lattice.make_supercell((3, 2, 2), in_place=False)
    larger = Occupation.random(lattice.make_supercell((3, 2, 4), in_place=False), {"Li": 0.4}, seed=0)
    with pytest.raises(ValueError, match="does not have the periodicity of the simulated cell"):
        Occupation.from_structure(cell, larger.as_structure(), align=True)
