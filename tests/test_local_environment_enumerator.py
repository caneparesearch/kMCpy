import numpy as np
import pytest
from pymatgen.core import Lattice, Structure
from pymatgen.transformations.standard_transformations import (
    OrderDisorderedStructureTransformation,
)

from kmcpy.event import Event
from kmcpy.structure import (
    LatticeStructure,
    LocalEnvironmentEnumeration,
    NEBEndpointPair,
    LocalEnvironmentEnumerator,
)
from kmcpy.structure.basis import BasisOccupation


def _chemical_lattice_model():
    lattice = Lattice.cubic(10.0)
    structure = Structure(
        lattice,
        ["Na", "Si", "Si", "Cl"],
        [[0, 0, 0], [1, 0, 0], [2, 0, 0], [5, 0, 0]],
        coords_are_cartesian=True,
    )
    return LatticeStructure(
        template_structure=structure,
        site_mapping={
            "Na": ["Na", "X"],
            "Si": ["Si", "P"],
            "Cl": "Cl",
        },
    )


def _mobile_lattice_model():
    lattice = Lattice.cubic(10.0)
    structure = Structure(
        lattice,
        ["Na", "Na", "Na", "Cl"],
        [[0, 0, 0], [1, 0, 0], [2, 0, 0], [5, 0, 0]],
        coords_are_cartesian=True,
    )
    return LatticeStructure(
        template_structure=structure,
        site_mapping={"Na": ["Na", "X"], "Cl": "Cl"},
    )


def test_enumerates_local_environments_in_deterministic_order():
    model = _chemical_lattice_model()

    results = LocalEnvironmentEnumerator(model).enumerate(
        center=0,
        cutoff=2.5,
        variable_species=["Si", "P"],
        variable_site_indices=[1, 2],
    )

    assert [result.label for result in results] == [
        "1:Si|2:Si",
        "1:Si|2:P",
        "1:P|2:Si",
        "1:P|2:P",
    ]
    assert all(isinstance(result, LocalEnvironmentEnumeration) for result in results)
    assert results[0].full_occupation.array_equal([0, 0, 0])
    assert results[-1].full_occupation.array_equal([0, 1, 1])
    assert results[1].local_site_indices == tuple(results[1].local_site_indices)
    assert results[1].variable_site_indices == (1, 2)


def test_enumeration_filters_by_exact_species_counts():
    model = _chemical_lattice_model()

    results = LocalEnvironmentEnumerator(model).enumerate(
        center=0,
        cutoff=2.5,
        variable_species=["Si", "P"],
        variable_site_indices=[1, 2],
        species_counts={"Si": 1, "P": 1},
    )

    assert [result.label for result in results] == ["1:Si|2:P", "1:P|2:Si"]


def test_enumeration_handles_vacancy_sites():
    model = _mobile_lattice_model()

    results = LocalEnvironmentEnumerator(model).enumerate(
        center=0,
        cutoff=2.5,
        variable_species=["Na", "X"],
        variable_site_indices=[0, 1],
        species_counts={"Na": 1, "X": 1},
    )

    assert [result.label for result in results] == ["0:Na|1:X", "0:X|1:Na"]
    assert [len(result.structure) for result in results] == [3, 3]
    assert results[0].full_occupation.array_equal([0, 1, 0])
    assert results[1].full_occupation.array_equal([1, 0, 0])


def test_enumeration_infers_fixed_sites_from_mapping():
    lattice = Lattice.cubic(10.0)
    structure = Structure(
        lattice,
        ["Na", "O", "Si"],
        [[0, 0, 0], [1, 0, 0], [2, 0, 0]],
        coords_are_cartesian=True,
    )
    model = LatticeStructure(
        template_structure=structure,
        site_mapping={"Na": ["Na", "X"], "O": "O", "Si": ["Si", "P"]},
    )

    results = LocalEnvironmentEnumerator(model).enumerate(
        center=0,
        cutoff=3.0,
        variable_species=["Si", "P"],
    )

    assert [result.label for result in results] == ["1:Si", "1:P"]
    assert all(result.local_site_indices == (0, 1) for result in results)
    assert all(result.variable_site_indices == (1,) for result in results)


def test_enumeration_uses_provided_pymatgen_transformation():
    model = _chemical_lattice_model()
    transformation = OrderDisorderedStructureTransformation(no_oxi_states=True)

    results = LocalEnvironmentEnumerator(model).enumerate(
        center=0,
        cutoff=2.5,
        variable_species=["Si", "P"],
        variable_site_indices=[1, 2],
        species_counts={"Si": 1, "P": 1},
        transformation=transformation,
        max_results=10,
    )

    labels = {result.label for result in results}
    assert labels == {"1:Si|2:P", "1:P|2:Si"}
    assert all(result.metadata["source"] == "transformation" for result in results)


def test_neb_endpoint_pair_uses_mobile_ion_indices_and_preserves_atom_order():
    model = _mobile_lattice_model()
    occupation = BasisOccupation([0, 0, 1, 0], basis=model.basis)
    generated_event = Event(mobile_ion_indices=(0, 2), local_env_indices=(0, 1, 2))

    pair = LocalEnvironmentEnumerator(model).endpoint_pair(occupation, generated_event)

    assert isinstance(pair, NEBEndpointPair)
    assert pair.mobile_ion_indices == (0, 2)
    assert pair.initial_occupation.array_equal([0, 0, 1])
    assert pair.final_occupation.array_equal([1, 0, 0])
    assert [site.species_string for site in pair.initial] == ["Na", "Na", "Cl"]
    assert [site.species_string for site in pair.final] == ["Na", "Na", "Cl"]
    np.testing.assert_allclose(pair.initial.cart_coords[0], [0, 0, 0])
    np.testing.assert_allclose(pair.final.cart_coords[0], [2, 0, 0])
    np.testing.assert_allclose(pair.initial.cart_coords[1], [1, 0, 0])
    np.testing.assert_allclose(pair.final.cart_coords[1], [1, 0, 0])


def test_neb_endpoint_pair_accepts_enumeration_and_index_tuple():
    model = _mobile_lattice_model()
    enumeration = LocalEnvironmentEnumerator(model).enumerate(
        center=0,
        cutoff=2.5,
        variable_species=["Na", "X"],
        variable_site_indices=[1, 2],
        species_counts={"Na": 1, "X": 1},
    )[0]

    pair = LocalEnvironmentEnumerator(model).endpoint_pair(enumeration, (1, 2))

    assert pair.mobile_ion_indices == (1, 2)
    assert pair.initial_occupation[1] == model.basis.match_value
    assert pair.initial_occupation[2] == model.basis.mismatch_value
    assert pair.final_occupation[1] == model.basis.mismatch_value
    assert pair.final_occupation[2] == model.basis.match_value


def test_enumerate_neb_endpoint_pairs_merges_enumeration_and_endpoint_building():
    model = _mobile_lattice_model()
    generated_event = Event(mobile_ion_indices=(1, 2), local_env_indices=(0, 1, 2))

    pairs = LocalEnvironmentEnumerator(model).endpoint_pairs(
        mobile_ion_indices=generated_event,
        cutoff=2.5,
        variable_species=["Na", "X"],
        variable_site_indices=[1, 2],
        species_counts={"Na": 1, "X": 1},
    )

    assert len(pairs) == 2
    assert [pair.metadata["local_environment_label"] for pair in pairs] == [
        "1:Na|2:X",
        "1:X|2:Na",
    ]
    assert all(pair.mobile_ion_indices == (1, 2) for pair in pairs)
    assert all(pair.initial_occupation[1] == model.basis.match_value for pair in pairs)
    assert all(pair.initial_occupation[2] == model.basis.mismatch_value for pair in pairs)
    assert all(pair.final_occupation[1] == model.basis.mismatch_value for pair in pairs)
    assert all(pair.final_occupation[2] == model.basis.match_value for pair in pairs)


def test_neb_endpoint_pair_rejects_invalid_hops():
    model = _mobile_lattice_model()
    occupation = BasisOccupation([0, 0, 1, 0], basis=model.basis)

    with pytest.raises(ValueError, match="two distinct"):
        LocalEnvironmentEnumerator(model).endpoint_pair(occupation, (0, 0))

    with pytest.raises(IndexError, match="outside the active-site range"):
        LocalEnvironmentEnumerator(model).endpoint_pair(occupation, (0, 3))

    chemical_model = _chemical_lattice_model()
    chemical_occupation = BasisOccupation([0, 0, 0], basis=chemical_model.basis)
    with pytest.raises(ValueError, match="same first allowed mobile species"):
        LocalEnvironmentEnumerator(chemical_model).endpoint_pair(chemical_occupation, (0, 1))


def test_enumerations_record_their_local_sites():
    enumerator = LocalEnvironmentEnumerator(_chemical_lattice_model())
    results = enumerator.enumerate(
        center=0, cutoff=2.5, variable_species=["Si", "P"], variable_site_indices=[1, 2]
    )
    assert enumerator.local_site_indices(0, 2.5) == results[0].local_site_indices



def _cubic_li_pairs(**options):
    import kmcpy

    cubic = Structure(Lattice.cubic(3.0), ["Li"], [[0, 0, 0]])
    cubic.make_supercell(3)
    cell = kmcpy.LatticeStructure(cubic, {"Li": ["Li", "X"]})
    model = kmcpy.CompositeLCEModel.build(cell, site=None, cutoff=3.1, cluster_cutoffs={2: 3.1})
    return model.endpoint_pairs(cell, max_results=200, **options)


def test_midpoint_structure_puts_the_hopping_ion_halfway():
    pair = _cubic_li_pairs()[0]
    midpoint = pair.midpoint_structure()
    moved = [i for i in range(len(midpoint)) if not np.allclose(midpoint[i].frac_coords, pair.initial[i].frac_coords)]
    assert len(moved) == 1
    ion = moved[0]
    # Halfway between start and end, across the periodic boundary if needed.
    start, end = pair.initial[ion], pair.final[ion]
    assert midpoint[ion].distance(start) == pytest.approx(start.distance(end) / 2)
    assert midpoint[ion].distance(end) == pytest.approx(start.distance(end) / 2)


def test_unique_endpoint_pairs_merge_symmetry_equivalent_hops():
    pytest.importorskip("atommatch")
    from pymatgen.analysis.structure_matcher import StructureMatcher

    from kmcpy.structure.local_environment_enumerator import EQUIVALENT_PAIR_TOLERANCES

    pairs = _cubic_li_pairs()
    unique = _cubic_li_pairs(unique=True)
    # Five varied neighbors (2**5 pairs); the four around the hop axis are
    # related by its 4-fold rotation and mirrors.
    assert len(pairs) == 32 and len(unique) == 12
    assert sum(pair.metadata["equivalent_pairs"] for pair in unique) == 32

    matcher = StructureMatcher(**EQUIVALENT_PAIR_TOLERANCES, primitive_cell=False, scale=False)
    expected = matcher.group_structures([pair.hop_structure() for pair in pairs])
    assert sorted(len(group) for group in expected) == sorted(
        pair.metadata["equivalent_pairs"] for pair in unique
    )
    # The first pair of each group is kept, in order.
    kept = [pair.metadata["local_environment_index"] for pair in unique]
    assert kept == sorted(kept) and kept[0] == 0


def test_unique_endpoint_pairs_need_atommatch(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "atommatch", None)
    with pytest.raises(ImportError, match=r"kmcpy\[atommatch\]"):
        _cubic_li_pairs(unique=True)


def _square_grid_pair(spectators):
    """A Li hop along a square plaquette's diagonal, with Na spectators."""
    from kmcpy.structure.local_environment_enumerator import NEBEndpointPair

    # 4x4 grid of sites, 2 A apart, in an 8 A square cell; one layer.
    lattice = Lattice.tetragonal(8.0, 10.0)
    start, end = [0.0, 0.0, 0.0], [0.25, 0.25, 0.0]
    species = ["Li"] + ["Na"] * len(spectators)
    initial = Structure(lattice, species, [start, *spectators])
    final = Structure(lattice, species, [end, *spectators])
    return NEBEndpointPair(initial, final, None, None, (0, 0))


def test_unique_endpoint_pairs_keep_crossing_hops_apart():
    pytest.importorskip("atommatch")
    from kmcpy.structure.local_environment_enumerator import merge_equivalent_endpoint_pairs

    # Na at (4, 0) and (6, 4) A; the second pair is the first rotated by 90
    # degrees about the hop midpoint. That rotation maps the hop onto the
    # crossing diagonal, so the two NEB calculations differ, although their
    # midpoint structures match.
    first = _square_grid_pair([[0.5, 0.0, 0.0], [0.75, 0.5, 0.0]])
    rotated = _square_grid_pair([[0.25, 0.5, 0.0], [-0.25, 0.75, 0.0]])
    import atommatch
    from kmcpy.structure.local_environment_enumerator import EQUIVALENT_PAIR_TOLERANCES

    midpoints = [
        (s.lattice.matrix, s.frac_coords, [site.specie.Z for site in s])
        for s in (first.midpoint_structure(), rotated.midpoint_structure())
    ]
    assert len(set(atommatch.Matcher(**EQUIVALENT_PAIR_TOLERANCES).group_labels(midpoints))) == 1
    assert len(merge_equivalent_endpoint_pairs([first, rotated])) == 2
    # A pair and its reverse are one calculation.
    reverse = _square_grid_pair([[0.5, 0.0, 0.0], [0.75, 0.5, 0.0]])
    reverse = type(reverse)(reverse.final, reverse.initial, None, None, (0, 0))
    assert len(merge_equivalent_endpoint_pairs([first, reverse])) == 1
