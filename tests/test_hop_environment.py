"""Hop-centered local environments (LocalLatticeStructure.from_hop / sites_of)."""

from pathlib import Path

import numpy as np
import pytest
from pymatgen.core import Lattice, Structure

import kmcpy
from kmcpy.models import LocalClusterSpace
from kmcpy.structure import LocalLatticeStructure, Occupation
from kmcpy.structure.local_lattice_structure import symmetry_rotations

CIF = Path(__file__).parent / "files" / "EntryWithCollCode15546_Na4Zr2Si3O12_573K.cif"


@pytest.fixture(scope="module")
def lattice():
    return kmcpy.LatticeStructure.from_cif(CIF, {"Na": ["Na", "X"], "Si": ["Si", "P"]}, primitive=True)


@pytest.fixture(scope="module")
def local(lattice):
    return LocalLatticeStructure.from_hop(lattice, ("Na1", "Na2"), cutoff=4.0)


def _hop_geometry(structure, sites, start, end):
    """Distances among the hop's environment sites and its two ends (nearest images)."""
    origin = structure[start]
    points = []
    for index in [*sites, end]:
        _, image = origin.distance_and_image(structure[index])
        points.append(structure.lattice.get_cartesian_coords(structure[index].frac_coords + image))
    points = np.array(points + [origin.coords])
    points = np.vstack([points[:-2], points[-1:], points[-2:-1]])  # sites, start, end
    return np.linalg.norm(points[:, None] - points[None], axis=-1)


@pytest.mark.unit
def test_hop_environment_holds_the_sites_near_either_end(local):
    assert local.hop == ("Na1", "Na2") and local.cutoff == 4.0
    half = np.asarray(local.hop_vector) / 2
    assert np.linalg.norm(local.hop_vector) == pytest.approx(3.478, abs=1e-3)
    assert len(local.structure) == 14
    assert sorted({site.species_string for site in local.structure}) == ["Na", "Si"]
    for offset in local.structure.cart_coords:
        to_ends = (np.linalg.norm(offset + half), np.linalg.norm(offset - half))
        assert min(to_ends) <= 4.0 and min(to_ends) > 1e-3
    assert len(local.symmetry_rotations) == 12
    assert local.local_environment_hash


@pytest.mark.unit
def test_every_hop_is_listed_in_the_reference_order(lattice, local):
    supercell = lattice.make_supercell((2, 2, 2), in_place=False)
    active = supercell.active_site_order.active_structure()
    events = kmcpy.HopEvents(cutoff=4.0, site="Na1").generate(supercell)
    half = np.asarray(local.hop_vector) / 2
    points = np.vstack([local.structure.cart_coords, -half, half])  # sites, start, end
    reference = np.linalg.norm(points[:, None] - points[None], axis=-1)
    by_start = {}
    for event in events.events:
        start, end = event.mobile_ion_indices
        sites = local.sites_of(supercell, start, end)
        np.testing.assert_allclose(_hop_geometry(active, sites, start, end), reference, atol=1e-8)
        by_start.setdefault(start, set()).add(tuple(sites))
    # Each hop from a site has its own environment (a site-centered one is shared).
    assert all(len(lists) == 6 for lists in by_start.values())


@pytest.mark.unit
def test_translated_reference_hop_gives_the_reference_positions(lattice, local):
    supercell = lattice.make_supercell((2, 2, 2), in_place=False)
    active = supercell.active_site_order.active_structure()
    events = kmcpy.HopEvents(cutoff=4.0, site="Na1").generate(supercell)
    reference = np.asarray(local.structure.cart_coords)
    hop_vector = np.asarray(local.hop_vector)
    matches = 0
    for event in events.events:
        start, end = event.mobile_ion_indices
        _, image = active[start].distance_and_image(active[end])
        end_coords = active.lattice.get_cartesian_coords(active[end].frac_coords + image)
        if not np.allclose(end_coords - active[start].coords, hop_vector, atol=1e-6):
            continue  # not a translation of the reference hop
        midpoint = (active[start].coords + end_coords) / 2
        offsets = []
        for index in local.sites_of(supercell, start, end):
            _, image = active[start].distance_and_image(active[index])
            offsets.append(active.lattice.get_cartesian_coords(active[index].frac_coords + image) - midpoint)
        np.testing.assert_allclose(offsets, reference, atol=1e-6)
        matches += 1
    assert matches > 0


@pytest.mark.unit
def test_too_small_cell_is_rejected(lattice):
    wide = LocalLatticeStructure.from_hop(lattice, ("Na1", "Na2"), cutoff=6.0)
    active = lattice.active_site_order.active_structure()
    start = next(i for i, site in enumerate(active) if site.properties.get("label") == "Na1")
    end = min(
        (i for i, site in enumerate(active) if site.properties.get("label") == "Na2"),
        key=lambda i: active.get_distance(start, i),
    )
    with pytest.raises(ValueError, match="too small"):
        wide.sites_of(lattice, start, end)


@pytest.mark.unit
def test_symmetry_comes_from_the_full_crystal():
    # The Li sites alone are simple cubic; the fixed O breaks the cubic symmetry.
    lattice = Lattice.cubic(4.0)
    li_only = Structure(lattice, ["Li"], [[0, 0, 0]])
    with_o = Structure(lattice, ["Li", "O"], [[0, 0, 0], [0.5, 0.2, 0.0]])
    assert len(symmetry_rotations(with_o)) < len(symmetry_rotations(li_only))


@pytest.fixture(scope="module")
def licoo2():
    """O3 LiCoO2 (R-3m): Li on a triangular lattice, Li-Li hops between identical sites."""
    structure = Structure.from_spacegroup(
        "R-3m", Lattice.hexagonal(2.816, 14.05), ["Li", "Co", "O"], [[0, 0, 0.5], [0, 0, 0], [0, 0, 0.2396]]
    )
    return kmcpy.LatticeStructure(structure, {"Li": ["Li", "X"]})


def _invariance_error(space, local, samples=50):
    """Largest change of the correlations when a hop symmetry moves the occupation."""
    offsets = np.asarray(local.structure.cart_coords)
    keys = {tuple(np.round(offset, 3)): index for index, offset in enumerate(offsets)}
    permutations = [
        [keys[tuple(np.round(np.asarray(rotation) @ offset, 3))] for offset in offsets]
        for rotation in local.hop_operations
    ]
    rng = np.random.default_rng(0)
    worst = 0.0
    for _ in range(samples):
        occupation = np.array([rng.integers(len(allowed)) for allowed in space.local_allowed_species])
        reference = space.correlations(occupation)
        for permutation in permutations:
            moved = np.empty_like(occupation)
            moved[permutation] = occupation
            worst = max(worst, np.abs(space.correlations(moved) - reference).max())
    return worst


@pytest.mark.unit
def test_hop_symmetry_of_nasicon_and_licoo2(local, licoo2):
    # Na1 -> Na2 connects different sites: nothing but the identity keeps the hop.
    assert len(local.hop_operations) == 1 and local.hop_swaps == []
    # Li -> Li in LiCoO2: a 2-fold axis keeps it; inversion and a mirror reverse it.
    label = licoo2.template_structure[0].properties["label"]
    li = LocalLatticeStructure.from_hop(licoo2, (label, label), 4.0)
    assert len(li.hop_operations) == 2 and len(li.hop_swaps) == 2


@pytest.mark.unit
def test_clusters_grouped_by_hop_symmetry(lattice, local, licoo2):
    nasicon = LocalClusterSpace.from_local_lattice_structure(local, [6.0, 6.0, 0.0])
    # No local symmetry: every cluster is its own orbit.
    assert len(nasicon.orbits) == len(nasicon.clusters)
    assert _invariance_error(nasicon, local) == 0.0

    label = licoo2.template_structure[0].properties["label"]
    li = LocalLatticeStructure.from_hop(licoo2, (label, label), 4.0)
    space = LocalClusterSpace.from_local_lattice_structure(li, [6.0, 6.0, 0.0])
    assert len(space.orbits) < len(space.clusters)
    assert _invariance_error(space, li) == 0.0

    restored = LocalClusterSpace.from_dict(space.as_dict())
    assert restored.hop == (label, label) and restored.hop_operations == space.hop_operations
    assert restored.get_orbit_fingerprints() == space.get_orbit_fingerprints()


@pytest.mark.unit
def test_fixed_atoms_limit_the_hop_symmetry():
    lattice = Lattice.cubic(3.0)
    li_only = kmcpy.LatticeStructure(Structure(lattice, ["Li"], [[0, 0, 0]]), {"Li": ["Li", "X"]})
    with_o = kmcpy.LatticeStructure(
        Structure(lattice, ["Li", "O"], [[0, 0, 0], [0.5, 0.2, 0.5]]), {"Li": ["Li", "X"]}
    )
    plain = LocalLatticeStructure.from_hop(li_only, ("Li", "Li"), 3.1)
    broken = LocalLatticeStructure.from_hop(with_o, ("Li", "Li"), 3.1)
    assert len(broken.hop_operations) < len(plain.hop_operations)


@pytest.mark.unit
def test_reversed_hop_ties_kra_and_site_energy(licoo2):
    from kmcpy.models import LocalClusterExpansion

    label = licoo2.template_structure[0].properties["label"]
    li = LocalLatticeStructure.from_hop(licoo2, (label, label), 4.0)
    space = LocalClusterSpace.from_local_lattice_structure(li, [6.0, 6.0, 0.0])
    partners = space.feature_partners()
    assert sorted(partners[partner] for partner in partners) == list(range(space.n_functions))
    assert space.tie_matrix("symmetric").shape[1] > space.tie_matrix("antisymmetric").shape[1]

    offsets = np.asarray(li.structure.cart_coords)
    keys = {tuple(np.round(offset, 3)): index for index, offset in enumerate(offsets)}
    reverse = [keys[tuple(np.round(np.asarray(li.hop_swaps[0]) @ offset, 3))] for offset in offsets]
    rng = np.random.default_rng(1)
    occupations = rng.integers(2, size=(40, space.n_sites))
    features = np.array([space.correlations(occupation) for occupation in occupations])
    targets = features @ rng.normal(0, 20, space.n_functions) + rng.normal(0, 2, len(occupations))

    for symmetry, sign in (("symmetric", 1.0), ("antisymmetric", -1.0)):
        model = LocalClusterExpansion(space)
        model.fit_data(features, 300.0 * (sign > 0) + targets, alpha=0.01, symmetry=symmetry)
        if sign < 0:
            assert model.empty_cluster == 0.0
        for occupation in occupations:
            reversed_occupation = np.empty_like(occupation)
            reversed_occupation[reverse] = occupation
            forward = np.dot(model.keci, space.correlations(occupation)) + model.empty_cluster
            backward = np.dot(model.keci, space.correlations(reversed_occupation)) + model.empty_cluster
            assert backward == pytest.approx(sign * forward, abs=1e-9)


@pytest.mark.unit
def test_hop_events_list_each_hop_with_its_environment(lattice, local):
    supercell = lattice.make_supercell((3, 2, 2), in_place=False)
    active = supercell.active_site_order.active_structure()
    events = kmcpy.HopEvents(cutoff=4.0, hop=("Na1", "Na2")).generate(supercell)
    by_site = kmcpy.HopEvents(cutoff=4.0, site="Na1").generate(supercell)
    pairs = sorted(tuple(event.mobile_ion_indices) for event in events.events)
    assert pairs == sorted(tuple(event.mobile_ion_indices) for event in by_site.events)

    half = np.asarray(local.hop_vector) / 2
    points = np.vstack([local.structure.cart_coords, -half, half])
    reference = np.linalg.norm(points[:, None] - points[None], axis=-1)
    for event in events.events:
        start, end = event.mobile_ion_indices
        assert active[start].properties["label"] == "Na1" and active[end].properties["label"] == "Na2"
        assert list(event.local_env_indices) == local.sites_of(supercell, start, end)
        geometry = _hop_geometry(active, event.local_env_indices, start, end)
        np.testing.assert_allclose(geometry, reference, atol=1e-8)
    assert events.event_dependencies is not None


@pytest.mark.unit
def test_hop_between_identical_sites_is_listed_once(licoo2):
    label = licoo2.template_structure[0].properties["label"]
    supercell = licoo2.make_supercell((4, 4, 2), in_place=False)
    events = kmcpy.HopEvents(cutoff=4.0, hop=(label, label)).generate(supercell)
    pairs = [frozenset(event.mobile_ion_indices) for event in events.events]
    # Each Li has 6 in-plane Li neighbors; each hop joins two of them.
    assert len(pairs) == len(set(pairs)) == supercell.n_active_sites * 6 // 2


@pytest.mark.unit
def test_hop_events_reject_a_too_small_cell(lattice):
    with pytest.raises(ValueError, match="too small"):
        kmcpy.HopEvents(cutoff=4.0, hop=("Na1", "Na2")).generate(lattice)


@pytest.mark.integration
def test_simulation_runs_on_hop_events(lattice, tmp_path):
    supercell = lattice.make_supercell((2, 2, 2), in_place=False)
    tracker = kmcpy.Simulation(
        supercell,
        events=kmcpy.HopEvents(cutoff=4.0, hop=("Na1", "Na2")),
        model=kmcpy.LocalBarrierModel.constant_barrier(300.0),
        state=Occupation.random(supercell, {"Na": 0.75, "P": 0.5}, seed=1),
        mobile_ion_charge=1.0, temperature=600.0, kmc_passes=2, equilibration_passes=0,
        random_seed=1, output_dir=tmp_path,
    ).run()
    assert tracker.return_current_info()[3] > 0
