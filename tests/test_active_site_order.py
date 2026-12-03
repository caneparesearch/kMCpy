import pytest
from pymatgen.core import Lattice, Structure

from kmcpy.structure import LatticeStructure
from kmcpy.structure.active_site_order import ActiveSiteOrder


def _structure():
    return Structure(
        Lattice.cubic(10.0),
        ["Na", "O", "Si", "Na"],
        [[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]],
        coords_are_cartesian=True,
    )


def test_active_site_order_infers_mutable_and_fixed_sites():
    mapping = {"Na": ["Na", "X"], "O": "O", "Si": ["Si", "P"]}
    active_site_order = ActiveSiteOrder.from_structure_and_mapping(_structure(), mapping)

    assert active_site_order.primitive_active_indices == (0, 2, 3)
    assert active_site_order.active_to_original.tolist() == [0, 2, 3]
    assert active_site_order.original_to_active == {0: 0, 2: 1, 3: 2}
    assert active_site_order.active_site_count == 3
    assert [site.species_string for site in active_site_order.active_structure()] == [
        "Na",
        "Si",
        "Na",
    ]


def test_active_site_order_builds_its_supercell_once_and_returns_copies(monkeypatch):
    from kmcpy.structure import active_site_order as module

    builds = []
    make = module._make_supercell_with_properties
    monkeypatch.setattr(module, "_make_supercell_with_properties", lambda **kw: builds.append(1) or make(**kw))
    mapping = {"Na": ["Na", "X"], "O": "O", "Si": ["Si", "P"]}
    order = ActiveSiteOrder.from_structure_and_mapping(_structure(), mapping, supercell_shape=(2, 1, 1))

    first = order.active_structure()
    first.replace(0, "K")
    full = order.full_structure_with_properties()
    full.remove_site_property("_kmcpy_active_site_index")

    assert order.active_structure()[0].species_string == "Na"
    assert "_kmcpy_active_site_index" in order.full_structure_with_properties().site_properties
    assert len(builds) == 1
    assert order == ActiveSiteOrder.from_dict(order.as_dict())


def test_active_site_order_supercell_properties_and_fingerprint_are_stable():
    mapping = {"Na": ["Na", "X"], "O": "O", "Si": ["Si", "P"]}
    first = ActiveSiteOrder.from_structure_and_mapping(
        _structure(), mapping, supercell_shape=(2, 1, 1)
    )
    second = ActiveSiteOrder.from_structure_and_mapping(
        _structure(), mapping, supercell_shape=(2, 1, 1)
    )

    assert first.fingerprint == second.fingerprint
    assert first.active_site_count == 6
    active_structure = first.active_structure()
    assert active_structure.site_properties["_kmcpy_active_site_index"] == list(range(6))
    assert set(active_structure.site_properties["_kmcpy_primitive_site_index"]) == {0, 2, 3}


def test_active_site_order_selects_active_values_and_rejects_wrong_lengths():
    active_site_order = ActiveSiteOrder.from_structure_and_mapping(
        _structure(), {"Na": ["Na", "X"], "O": "O", "Si": ["Si", "P"]}
    )

    assert active_site_order.select_active_values([0, 1, 0]) == [0, 1, 0]
    assert active_site_order.select_active_values([0, 9, 1, 0]) == [0, 1, 0]
    with pytest.raises(ValueError, match="Occupation length"):
        active_site_order.select_active_values([1, 2])


def test_active_site_order_accepts_neutral_mapping_for_oxidized_structure():
    structure = _structure()
    structure.add_oxidation_state_by_element({"Na": 1, "O": -2, "Si": 4})

    active_site_order = ActiveSiteOrder.from_structure_and_mapping(
        structure, {"Na": ["Na", "X"], "O": "O", "Si": ["Si", "P"]}
    )

    assert active_site_order.primitive_active_indices == (0, 2, 3)


def test_lattice_structure_exposes_active_site_order():
    model = LatticeStructure(
        _structure(), {"Na": ["Na", "X"], "O": "O", "Si": ["Si", "P"]}
    )

    active_model = model.get_active_lattice_structure()

    assert model.active_site_order.active_site_count == 3
    assert len(active_model.template_structure) == 3
    assert hasattr(active_model, "source_active_site_order")


def test_supercell_sites_are_unit_site_major_and_wrapped_into_the_cell():
    import numpy as np

    from kmcpy.structure.sites import kmc_supercell_sites, make_kmc_supercell

    unit = Structure(
        Lattice.hexagonal(3.1, 5.0),
        ["Na", "Cl"],
        [[1 / 3, 2 / 3, 0.5], [-1e-17, 0.9999999999999999, 1e-16]],
    )
    lattice, frac, unit_site, cells = kmc_supercell_sites(unit, (3, 2, 1))
    assert unit_site.tolist() == [0] * 6 + [1] * 6
    assert len({tuple(cell) for cell in cells[:6].tolist()}) == 6
    expected = (unit.frac_coords[unit_site] + cells) / [3, 2, 1]
    delta = frac - expected
    np.testing.assert_allclose(delta - np.round(delta), 0, atol=1e-12)
    assert ((frac >= 0) & (frac < 1)).all()
    # On a cell face (a and c of the Cl site): 0, not 0.999...
    assert frac[6, 0] == 0.0 and frac[6, 2] < 0.5
    supercell = make_kmc_supercell(unit, (3, 2, 1))
    assert np.array_equal(supercell.frac_coords, frac)
    assert supercell.site_properties["supercell"] == [tuple(cell) for cell in cells.tolist()]

    order = ActiveSiteOrder.from_structure_and_mapping(unit, {"Na": ["Na", "X"], "Cl": "Cl"}, supercell_shape=(3, 2, 1))
    assert list(order.active_to_original) == list(range(6))
    assert np.array_equal(order.supercell_sites()[1], frac)


def test_active_site_vectors_are_nearest_image_hops():
    import numpy as np

    lattice = LatticeStructure(
        Structure(Lattice.hexagonal(3.0, 5.0), ["Na", "Na"], [[0, 0, 0], [1 / 3, 2 / 3, 0.5]]),
        {"Na": ["Na", "X"]},
    ).make_supercell((3, 3, 2), in_place=False)
    order = lattice.active_site_order
    active = order.active_structure()
    pairs = np.array([[i, j] for i in range(0, len(active), 5) for j in range(1, len(active), 7)])
    vectors = order.active_site_vectors(pairs)
    distances = [active.get_distance(int(i), int(j)) for i, j in pairs]
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), distances, atol=1e-10)
    np.testing.assert_array_equal(order.active_site_vectors(pairs[:, ::-1]), -vectors)
    end = active.frac_coords[pairs[:, 0]] + np.linalg.solve(active.lattice.matrix.T, vectors.T).T
    delta = end - active.frac_coords[pairs[:, 1]]
    np.testing.assert_allclose(delta - np.round(delta), 0, atol=1e-10)
