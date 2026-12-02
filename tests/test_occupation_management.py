"""Every form of initial occupation is read by Occupation."""

import pytest
from monty.serialization import dumpfn
from pymatgen.core import Lattice, Structure

from kmcpy.structure import LatticeStructure, Occupation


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
    assert Occupation(lattice, [1, 0, 1, 0]).values == [1, 1]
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
    assert Occupation.from_file(tmp_path / "initial_state.json", lattice).values == [0, 1]

    dumpfn({"type": "random", "fractions": {"Na": 1.0, "P": 1.0}, "seed": 1}, tmp_path / "random.yaml")
    assert Occupation.from_file(tmp_path / "random.yaml", lattice).species == ["Na", "P"]


@pytest.mark.unit
def test_copy_is_independent(lattice):
    occupation = Occupation(lattice, [0, 1])
    copy = occupation.copy()
    copy.values[0] = 1
    assert occupation.values == [0, 1] and copy.lattice_structure is lattice
