"""Every form of initial occupation is read by Occupation."""

import numpy as np
import pytest
from monty.serialization import dumpfn
from pymatgen.core import Lattice, Structure

from kmcpy.structure import LatticeStructure, Occupation
from kmcpy.structure.species import species_label


@pytest.fixture(scope="module")
def lattice():
    structure = Structure(
        Lattice.cubic(5.0),
        ["Na", "Zr", "Si", "O"],
        [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5], [0.25, 0.25, 0.25], [0.75, 0.75, 0.75]],
    )
    # Active sites: Na (Na/X) and Si (Si/P); Zr and O are fixed.
    return LatticeStructure(structure, {"Na": ["Na", "X"], "Si": ["Si", "P"]})


@pytest.mark.unit
def test_values_of_the_full_structure_are_reduced_to_active_sites(lattice):
    assert Occupation(lattice, [1, 0, 1, 0]).values.tolist() == [1, 1]
    assert Occupation(lattice, [0, 1]).species == ["Na", "P"]
    with pytest.raises(ValueError, match="one per active site"):
        Occupation(lattice, [0, 1, 0])


@pytest.mark.unit
def test_from_dict_reads_every_input_entry(lattice):
    expected = Occupation(lattice, [1, 0])
    assert Occupation.from_dict(expected.as_dict(), lattice) == expected
    assert Occupation.from_dict({"values": [1, 0]}, lattice) == expected
    assert Occupation.from_dict({"occupations": [1, 0]}, lattice) == expected
    assert Occupation.from_dict({"occupation": [1, 0, 0, 0]}, lattice) == expected
    assert Occupation.from_dict({"structure": expected.as_structure().as_dict()}, lattice) == expected
    assert Occupation.from_dict({"type": "random", "fractions": {"Na": 0.0}, "seed": 1}, lattice) == expected

    with pytest.raises(ValueError, match="Unknown occupation type 'ordered'"):
        Occupation.from_dict({"type": "ordered"}, lattice)
    with pytest.raises(ValueError, match="takes fractions and seed"):
        Occupation.from_dict({"type": "random", "fraction": {"Na": 1.0}}, lattice)
    with pytest.raises(ValueError, match="different active sites"):
        Occupation.from_dict({"values": [1, 0], "active_site_fingerprint": "other"}, lattice)
    with pytest.raises(ValueError, match="Cannot read an occupation"):
        Occupation.from_dict({"something": 1}, lattice)


@pytest.mark.unit
def test_from_file_reads_initial_state_files(tmp_path, lattice):
    dumpfn({"occupation": [0, 1, 1, 0]}, tmp_path / "initial_state.json")
    assert Occupation.from_file(tmp_path / "initial_state.json", lattice).values.tolist() == [0, 1]

    dumpfn({"type": "random", "fractions": {"Na": 1.0, "P": 1.0}, "seed": 1}, tmp_path / "random.yaml")
    assert Occupation.from_file(tmp_path / "random.yaml", lattice).species == ["Na", "P"]


@pytest.mark.unit
def test_copy_is_independent(lattice):
    occupation = Occupation(lattice, [0, 1])
    copy = occupation.copy()
    copy.values[0] = 1
    assert occupation.values.tolist() == [0, 1] and copy.lattice_structure is lattice


def _relaxed(structure, seed, sigma=0.3, strain=0.03):
    """``structure`` with every atom moved by ~``sigma`` Angstrom, a strained cell and shuffled atoms."""
    rng = np.random.default_rng(seed)
    moved = structure.copy()
    moved.apply_strain([strain, -strain / 2, strain / 3])
    for index in range(len(moved)):
        moved.translate_sites([index], rng.normal(0.0, sigma / np.sqrt(3), 3), frac_coords=False)
    order = rng.permutation(len(moved))
    return Structure.from_sites([moved[int(index)] for index in order])


@pytest.fixture(scope="module")
def supercell(lattice):
    return lattice.make_supercell((2, 2, 2), in_place=False)


@pytest.mark.unit
def test_relaxed_strained_and_reordered_structures_are_read(supercell):
    truth = Occupation.random(supercell, {"Na": 0.5, "P": 0.5}, seed=3)
    relaxed = _relaxed(truth.as_structure(), seed=4)

    assert Occupation.from_structure(supercell, relaxed) == truth
    order = supercell.active_site_order
    active = order.filter_active_structure(relaxed)
    assert active.site_properties["_kmcpy_active_site_index"] == [
        index for index, label in enumerate(truth.species) if label != "X"
    ]
    assert [species_label(site.specie) for site in active] == [label for label in truth.species if label != "X"]


@pytest.mark.unit
def test_structures_that_do_not_fit_the_cell_raise(supercell):
    structure = Occupation.random(supercell, {"Na": 0.5, "P": 0.5}, seed=3).as_structure()

    shifted = structure.copy()
    shifted.translate_sites(list(range(len(shifted))), [1.2, 0.0, 0.0], frac_coords=False)
    with pytest.raises(ValueError, match="shifted or rotated"):
        Occupation.from_structure(supercell, shifted)

    between = structure.copy()
    na = next(index for index, site in enumerate(between) if site.specie.symbol == "Na")
    between.translate_sites([na], [0.21, 0.0, 0.0])  # 2.1 of the 5 Angstrom to the next Na/X site
    with pytest.raises(ValueError, match="between sites"):
        Occupation.from_structure(supercell, between, tol=2.5)

    no_framework = Structure.from_sites([site for site in structure if site.specie.symbol in {"Na", "Si", "P"}])
    with pytest.raises(ValueError, match="fixed site"):
        Occupation.from_structure(supercell, no_framework)

    doubled = Structure.from_sites([*structure, structure[na]])
    doubled.translate_sites([len(doubled) - 1], [0.1, 0.0, 0.0], frac_coords=False)
    with pytest.raises(ValueError, match="are all on site"):
        Occupation.from_structure(supercell, doubled)

    strained = structure.copy()
    strained.apply_strain(0.08)
    with pytest.raises(ValueError, match="is not this cell"):
        Occupation.from_structure(supercell, strained)
