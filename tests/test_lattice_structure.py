"""LatticeStructure as the disordered structure a simulation runs on."""

import warnings

import pytest
from pymatgen.core import Lattice, Structure

import kmcpy
from kmcpy.simulator.engine import KMCEngine
from kmcpy.structure import LatticeStructure, Occupation


@pytest.fixture
def disordered():
    """Li half-occupied, Si/P mixed, O fixed."""
    return Structure(
        Lattice.cubic(4.0),
        [{"Li": 0.5}, {"Si": 0.5, "P": 0.5}, "O"],
        [[0, 0, 0], [0.5, 0.5, 0.5], [0.5, 0, 0]],
    )


@pytest.mark.unit
def test_partial_occupancies_define_allowed_species(disordered):
    lattice = LatticeStructure(disordered)

    assert lattice.site_mapping == {"Li": ["Li", "X"], "Si": ["Si", "P"], "O": ["O"]}
    assert lattice.template_structure.is_ordered
    assert lattice.n_active_sites == 2
    assert lattice.mobile_species == ["Li"]


@pytest.mark.unit
def test_partial_occupancy_makes_every_site_of_the_species_vary():
    mixed = Structure(
        Lattice.cubic(5.0),
        [{"Na": 1.0}, {"Na": 0.5}, "Cl"],
        [[0, 0, 0], [0.5, 0.5, 0.5], [0.5, 0, 0]],
    )

    # site_mapping is per species, so the fully occupied Na site varies too; say so.
    with pytest.warns(UserWarning, match=r"fully occupied template sites 0 \(Na\)"):
        lattice = LatticeStructure(mixed)
    assert lattice.site_mapping == {"Na": ["Na", "X"], "Cl": ["Cl"]}
    assert lattice.n_active_sites == 2

    # An explicit entry confirms it, and a rebuilt lattice does not warn again.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        confirmed = LatticeStructure(mixed, {"Na": ["Na", "X"]})
        LatticeStructure.from_dict(confirmed.as_dict()).make_supercell(2)
    assert confirmed.n_active_sites == 2


@pytest.mark.unit
def test_lattice_without_variable_sites_makes_supercells_in_place(disordered, monkeypatch):
    ordered = LatticeStructure(Structure(disordered.lattice, ["Li", "Si", "O"], disordered.frac_coords))
    assert ordered.active_site_order is None and ordered.n_active_sites == 0

    assert ordered.make_supercell(2) is ordered
    assert ordered.supercell_shape == (2, 2, 2)
    assert len(ordered.as_structure()) == 3 * 8

    # A failure while building the new order leaves the lattice as it was.
    lattice = LatticeStructure(disordered)
    order = lattice.active_site_order

    def fail(*args, **kwargs):
        raise ValueError("boom")

    monkeypatch.setattr(lattice, "get_active_site_order", fail)
    with pytest.raises(ValueError, match="boom"):
        lattice.make_supercell(2)
    assert lattice.supercell_shape == (1, 1, 1) and lattice.active_site_order is order


@pytest.mark.unit
def test_site_mapping_lists_only_varying_species(disordered):
    ordered = Structure(disordered.lattice, ["Li", "Si", "O"], disordered.frac_coords)
    lattice = LatticeStructure(ordered, {"Li": ["Li", "X"]})

    assert lattice.site_mapping == {"Li": ["Li", "X"], "Si": ["Si"], "O": ["O"]}
    assert lattice.n_active_sites == 1


@pytest.mark.unit
def test_make_supercell_works_like_pymatgen(disordered):
    lattice = LatticeStructure(disordered)
    supercell = lattice.make_supercell((2, 1, 1), in_place=False)

    assert lattice.supercell_shape == (1, 1, 1)
    assert supercell.supercell_shape == (2, 1, 1)
    assert supercell.n_active_sites == 2 * lattice.n_active_sites
    assert len(supercell.template_structure) == len(lattice.template_structure)

    # In place by default; shapes multiply; ints and diagonal matrices work.
    assert lattice.make_supercell([[1, 0, 0], [0, 2, 0], [0, 0, 1]]) is lattice
    assert lattice.supercell_shape == (1, 2, 1)
    assert lattice.active_site_order.supercell_shape == (1, 2, 1)
    assert lattice.make_supercell(2).supercell_shape == (2, 4, 2)

    with pytest.raises(ValueError, match="diagonal"):
        lattice.make_supercell([[1, 1, 0], [0, 1, 0], [0, 0, 1]])
    with pytest.raises(ValueError, match="three positive integers"):
        lattice.make_supercell((0, 1, 1))


@pytest.mark.unit
def test_hop_cutoff_longer_than_supercell_is_rejected(disordered):
    # The 8 Angstrom supercell axis folds the +4 and -4 Angstrom Li neighbors
    # onto one site, and a 4 Angstrom axis folds a site onto itself.
    lattice = LatticeStructure(disordered).make_supercell((2, 1, 1))
    with pytest.raises(ValueError, match="supercell_shape .* too small"):
        kmcpy.HopEvents(cutoff=4.1).generate(lattice)


@pytest.mark.unit
def test_occupation_and_ordered_structure_round_trip(disordered):
    supercell = LatticeStructure(disordered).make_supercell((2, 1, 1))
    occupation = Occupation(supercell, [0, 1, 1, 0])  # Li, vacancy, P, Si

    assert occupation.species == ["Li", "X", "P", "Si"]
    assert occupation.counts() == {"Li": 1, "X": 1, "P": 1, "Si": 1}
    structure = occupation.as_structure()
    assert structure.is_ordered
    assert structure.composition.as_dict() == {"Li": 1, "P": 1, "Si": 1, "O": 2}
    assert Occupation.from_structure(supercell, structure) == occupation
    assert Occupation.from_dict(occupation.as_dict(), supercell) == occupation

    with pytest.raises(ValueError, match="Expected 4 occupation values"):
        Occupation(supercell, [0, 1])
    with pytest.raises(ValueError, match="allows states 0..1, got 2"):
        Occupation(supercell, [2, 0, 0, 0])
    with pytest.raises(ValueError, match="different active sites"):
        Occupation.from_dict(occupation.as_dict(), LatticeStructure(disordered))


@pytest.mark.unit
def test_as_structure_shows_what_each_site_may_hold(disordered):
    lattice = LatticeStructure(disordered)
    structure = lattice.as_structure()

    assert not structure.is_ordered
    assert [dict((str(k), v) for k, v in site.species.items()) for site in structure] == [
        {"Li": 0.5}, {"Si": 0.5, "P": 0.5}, {"O": 1.0}
    ]
    # The same lattice again, and the supercell repeated.
    back = LatticeStructure(structure)
    assert back.site_mapping == lattice.site_mapping
    assert back.n_active_sites == lattice.n_active_sites
    assert len(lattice.make_supercell((2, 1, 1), in_place=False).as_structure()) == 2 * len(structure)

    # A lattice without variable sites gives an ordered structure.
    ordered = Structure(disordered.lattice, ["Li", "Si", "O"], disordered.frac_coords)
    assert LatticeStructure(ordered).as_structure().is_ordered


@pytest.mark.unit
def test_serialization_keeps_supercell_shape(disordered, tmp_path):
    supercell = LatticeStructure(disordered).make_supercell((2, 1, 1))

    restored = LatticeStructure.from_dict(supercell.as_dict())
    assert restored.supercell_shape == (2, 1, 1)
    assert restored.site_mapping == supercell.site_mapping

    supercell.to(tmp_path / "lattice.json")
    from_file = LatticeStructure.from_file(tmp_path / "lattice.json")
    assert from_file.active_site_order.fingerprint == supercell.active_site_order.fingerprint


@pytest.mark.integration
def test_ordered_structure_is_an_initial_state(disordered, tmp_path):
    # 3x3x3 keeps every neighbor within the hop cutoff a distinct site.
    supercell = LatticeStructure(disordered).make_supercell(3)
    occupations = [index % 2 for index in range(supercell.n_active_sites)]
    settings = dict(
        events=kmcpy.HopEvents(cutoff=4.1),
        mobile_charge=1.0,
        model=kmcpy.LocalBarrierModel.constant_barrier(300.0),
        temperature=300.0,
        kmc_passes=1,
        equilibration_passes=0,
        random_seed=1,
    )

    from_structure = KMCEngine(
        kmcpy.Simulation(supercell, occupation=Occupation(supercell, occupations).as_structure(), **settings)
    )
    from_list = KMCEngine(kmcpy.Simulation(supercell, occupation=occupations, **settings))
    from_occupation = KMCEngine(kmcpy.Simulation(supercell, occupation=Occupation(supercell, occupations), **settings))

    assert list(from_structure.simulation_state.occupations) == occupations
    assert list(from_list.simulation_state.occupations) == occupations
    assert list(from_occupation.simulation_state.occupations) == occupations

    unit_cell = LatticeStructure(disordered)
    wrong_cell = Occupation.random(unit_cell, {"Li": 0.5}, seed=1)
    with pytest.raises(ValueError, match="different cell than the simulation"):
        KMCEngine(kmcpy.Simulation(supercell, occupation=wrong_cell, **settings))
