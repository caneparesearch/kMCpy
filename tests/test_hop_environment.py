"""Hop-centered local environments (LocalLatticeStructure.from_hop / sites_of)."""

from pathlib import Path

import numpy as np
import pytest
from pymatgen.core import Lattice, Structure

import kmcpy
from kmcpy.models import LocalClusterSpace
from kmcpy.structure import LocalLatticeStructure, Occupation
from kmcpy.structure.local_lattice_structure import symmetry_rotations
from kmcpy.io.neb import match_neb_entry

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
        start, end = event.mobile_site_indices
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
        start, end = event.mobile_site_indices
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
    nasicon = LocalClusterSpace.build(local, cluster_cutoffs={2: 6.0, 3: 6.0})
    # No local symmetry: every cluster is its own orbit.
    assert len(nasicon.orbits) == len(nasicon.clusters)
    assert _invariance_error(nasicon, local) == 0.0

    label = licoo2.template_structure[0].properties["label"]
    li = LocalLatticeStructure.from_hop(licoo2, (label, label), 4.0)
    space = LocalClusterSpace.build(li, cluster_cutoffs={2: 6.0, 3: 6.0})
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
    space = LocalClusterSpace.build(li, cluster_cutoffs={2: 6.0, 3: 6.0})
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
        model.fit_correlations(features, 300.0 * (sign > 0) + targets, alpha=0.01, symmetry=symmetry)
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
    pairs = sorted(tuple(event.mobile_site_indices) for event in events.events)
    assert pairs == sorted(tuple(event.mobile_site_indices) for event in by_site.events)

    half = np.asarray(local.hop_vector) / 2
    points = np.vstack([local.structure.cart_coords, -half, half])
    reference = np.linalg.norm(points[:, None] - points[None], axis=-1)
    for event in events.events:
        start, end = event.mobile_site_indices
        assert active[start].properties["label"] == "Na1" and active[end].properties["label"] == "Na2"
        assert list(event.local_site_indices) == local.sites_of(supercell, start, end)
        geometry = _hop_geometry(active, event.local_site_indices, start, end)
        np.testing.assert_allclose(geometry, reference, atol=1e-8)
    offsets, _ = events.dependency_arrays()
    assert len(offsets) == len(events) + 1


@pytest.mark.unit
def test_hop_between_identical_sites_is_listed_once(licoo2):
    label = licoo2.template_structure[0].properties["label"]
    supercell = licoo2.make_supercell((4, 4, 2), in_place=False)
    events = kmcpy.HopEvents(cutoff=4.0, hop=(label, label)).generate(supercell)
    pairs = [frozenset(event.mobile_site_indices) for event in events.events]
    # Each Li has 6 in-plane Li neighbors; each hop joins two of them.
    assert len(pairs) == len(set(pairs)) == supercell.n_active_sites * 6 // 2


@pytest.mark.unit
@pytest.mark.parametrize("x", [0.0, 0.0001, 0.00005, 0.49995])
def test_hop_events_do_not_depend_on_how_positions_round(x):
    # Li at 0.0001 in a 6x6x6 cell sits on a 1e-4 rounding boundary of the
    # supercell coordinates; sites must still be found by distance.
    cubic = Structure(Lattice.cubic(3.0), ["Li"], [[x, x, x]])
    cubic.add_site_property("label", ["Li1"])
    supercell = kmcpy.LatticeStructure(cubic, {"Li": ["Li", "X"]}).make_supercell(6, in_place=False)
    events = kmcpy.HopEvents(cutoff=3.1, hop=("Li1", "Li1")).generate(supercell)
    # Each Li has 6 nearest neighbors; each hop joins two of them.
    assert len(events.events) == supercell.n_active_sites * 6 // 2


@pytest.mark.unit
def test_site_environment_keeps_center_images_and_sites_at_the_cutoff(licoo2):
    # Simple cubic Li (a = 3 Angstrom): the six neighbours are periodic images
    # of the one Li site, exactly at the 3 Angstrom cutoff. The model (built on
    # the unit cell) and the events (in a supercell) must both list them.
    cubic = Structure(Lattice.cubic(3.0), ["Li"], [[0, 0, 0]])
    lattice = kmcpy.LatticeStructure(cubic, {"Li": ["Li", "X"]})
    model = kmcpy.LCEBarrierModel.build(lattice, site=None, cutoff=3.0, cluster_cutoffs={2: 3.0})
    assert len(model.kra_model.cluster_space.local_env_structure) == 6
    supercell = lattice.make_supercell(4, in_place=False)
    events = model.hop_events().generate(supercell)
    assert {len(event.local_site_indices) for event in events.events} == {6}
    model.kra_model.cluster_space.check_events(events, supercell.active_site_order)

    # LiCoO2 has one Li per cell, so its six in-plane Li neighbours are images too.
    li = kmcpy.LCEBarrierModel.build(licoo2, site=None, cutoff=3.0, cluster_cutoffs={2: 3.0})
    assert len(li.kra_model.cluster_space.local_env_structure) == 6
    with pytest.raises(ValueError, match="No active site within 2.0 Angstrom"):
        kmcpy.LCEBarrierModel.build(licoo2, site=None, cutoff=2.0)


@pytest.mark.unit
def test_periodic_site_locator_matches_by_distance_across_the_boundary():
    from kmcpy.structure.sites import PeriodicSiteLocator

    lattice = Lattice.orthorhombic(18.0, 18.0, 18.0)
    locator = PeriodicSiteLocator(lattice, [[0.99999, 0.5, 0.5], [0.25, 0.25, 0.25], [0.0, 0.5, 0.5]])
    # 0.99999 and 0.0 are 1.8e-4 Angstrom apart through the boundary.
    assert locator.matches([0.000005, 0.5, 0.5]) == [2, 0]
    assert locator.find([-0.00004, 0.5, 0.5]) == 0
    assert locator.find([0.25, 0.25, 0.26]) is None  # 0.18 Angstrom away
    assert locator.representatives().tolist() == [0, 1, 0]


@pytest.mark.unit
def test_hop_events_reject_a_too_small_cell(lattice):
    with pytest.raises(ValueError, match="too small"):
        kmcpy.HopEvents(cutoff=4.0, hop=("Na1", "Na2")).generate(lattice)


@pytest.mark.integration
def test_simulation_runs_on_hop_events(lattice, tmp_path):
    supercell = lattice.make_supercell((2, 2, 2), in_place=False)
    results = kmcpy.Simulation(
        supercell,
        events=kmcpy.HopEvents(cutoff=4.0, hop=("Na1", "Na2")),
        model=kmcpy.RuleBarrierModel.constant_barrier(300.0),
        occupation=Occupation.random(supercell, {"Na": 0.75, "P": 0.5}, seed=1),
        mobile_charge=1.0, temperature=600.0, kmc_passes=2, equilibration_passes=0,
        random_seed=1,
    ).run()
    assert results.tracer_diffusivity > 0


def _synthetic_entries(pairs, seed):
    """NEB entries with made-up energies; every third one run backwards."""
    rng = np.random.default_rng(seed)
    entries = []
    for index, pair in enumerate(pairs):
        n_p = sum(site.specie.symbol == "P" for site in pair.initial)
        energies = [-100.0, -99.7 + 0.01 * n_p + 0.005 * rng.random(), -100.0 + 0.02 * rng.normal()]
        entry = kmcpy.NEBEntry(pair.initial, pair.final, energies, name=f"neb/{index:03d}")
        entries.append(entry.reversed() if index % 3 == 0 else entry)
    return entries


def _check_neb_reading_matches_kmc(model, supercell, mobile, seed=3):
    """The occupation read from an NEB entry gives what kMC computes for that hop.

    Both directions are checked; the KRA must agree, and the site part up
    to the direction of each reading.
    """
    from kmcpy.structure.state import SimulationState

    events = model.hop_events().generate(supercell)
    order = supercell.active_site_order
    for part in (model.kra_model, model.delta_e_model):
        part.initialize_state(state=SimulationState(Occupation(supercell, [0] * order.active_site_count)), event_library=events)
    allowed = order.allowed_species_by_active_site
    positions = order.active_structure()
    rng = np.random.default_rng(seed)
    for event in events.events[::5]:
        start, end = event.mobile_site_indices
        occupations = [int(rng.integers(len(states))) for states in allowed]
        occupations[start], occupations[end] = allowed[start].index(mobile), allowed[end].index("X")
        initial = Occupation(supercell, occupations).as_structure()
        moving = next(i for i, site in enumerate(initial) if site.distance(positions[start]) < 1e-6)
        final = initial.copy()
        final.replace(moving, initial[moving].species, coords=positions[end].frac_coords)
        state = SimulationState(Occupation(supercell, occupations))
        for entry, sign in ((kmcpy.NEBEntry(initial, final, [0, 0.3, 0]), 1),
                            (kmcpy.NEBEntry(final, initial, [0, 0.3, 0]), -1)):
            for part, symmetric in ((model.kra_model, True), (model.delta_e_model, False)):
                states, direction = match_neb_entry(part.cluster_space, entry)
                read = float(np.dot(part.keci, part.cluster_space.correlations(states)) + part.empty_cluster)
                computed = part.predict(events=[event], event_indices=[0], state=state)[0]
                if symmetric:
                    assert read == pytest.approx(computed, abs=1e-9)
                else:
                    assert direction * read == pytest.approx(sign * computed, abs=1e-9)


@pytest.mark.slow
@pytest.mark.integration
def test_hop_model_fit_matches_kmc(lattice, tmp_path):
    model = kmcpy.LCEBarrierModel.build(lattice, hop=("Na1", "Na2"), cutoff=4.0, cluster_cutoffs={2: 4.0})
    assert model.environment == {"hop": ["Na1", "Na2"], "cutoff": 4.0}
    assert "Na1-Na2 hops" in str(model)
    pairs = model.endpoint_pairs(lattice.make_supercell((2, 2, 2), in_place=False),
                                 variable_species=["Si", "P"], max_results=40)
    entries = _synthetic_entries(pairs, seed=1)
    assert [match_neb_entry(model.kra_model.cluster_space, entry)[1] for entry in entries[:3]] == [-1, 1, 1]
    model.fit(entries, alpha=0.01)
    _check_neb_reading_matches_kmc(model, lattice.make_supercell((3, 2, 2), in_place=False), "Na")

    model.to(tmp_path / "model.json")
    restored = kmcpy.RateModel.from_file(tmp_path / "model.json")
    assert restored.hop_events().hop == ("Na1", "Na2")
    np.testing.assert_allclose(restored.kra_model.keci, model.kra_model.keci)

    supercell = lattice.make_supercell((2, 2, 2), in_place=False)
    results = kmcpy.Simulation(
        supercell, model=restored,
        occupation=Occupation.random(supercell, {"Na": 0.75, "P": 0.5}, seed=1),
        temperature=600.0, kmc_passes=2, equilibration_passes=0, random_seed=1,
    ).run()
    assert results.tracer_diffusivity > 0


@pytest.mark.slow
@pytest.mark.integration
def test_hop_model_between_identical_sites_matches_kmc(licoo2):
    label = licoo2.template_structure[0].properties["label"]
    model = kmcpy.LCEBarrierModel.build(licoo2, hop=(label, label), cutoff=4.0, cluster_cutoffs={2: 6.0, 3: 4.0})
    pairs = model.endpoint_pairs(licoo2.make_supercell((4, 4, 1), in_place=False), max_results=60)
    model.fit(_synthetic_entries(pairs, seed=2), alpha=0.01)
    assert model.delta_e_model.empty_cluster == 0.0
    _check_neb_reading_matches_kmc(model, licoo2.make_supercell((5, 5, 1), in_place=False), "Li")


@pytest.mark.unit
def test_neb_entry_of_another_hop_is_rejected(lattice):
    model = kmcpy.LCEBarrierModel.build(lattice, hop=("Na1", "Na2"), cutoff=4.0, cluster_cutoffs={2: 4.0})
    cell = lattice.make_supercell((2, 2, 2), in_place=False)
    structure = Occupation(cell, [0] * cell.n_active_sites).as_structure()
    final = structure.copy()
    final.translate_sites([0], [0.05, 0, 0])  # a short move that is no Na1-Na2 hop
    with pytest.raises(ValueError, match="not a Na1-Na2 hop"):
        match_neb_entry(model.kra_model.cluster_space, kmcpy.NEBEntry(structure, final, [0, 0.3, 0]))


@pytest.mark.integration
def test_unique_endpoint_pairs_for_identical_site_hops(licoo2):
    label = licoo2.template_structure[0].properties["label"]
    model = kmcpy.LCEBarrierModel.build(licoo2, hop=(label, label), cutoff=4.0, cluster_cutoffs={2: 6.0, 3: 4.0})
    cell = licoo2.make_supercell((4, 4, 1), in_place=False)
    unique = model.endpoint_pairs(cell, unique=True, max_results=1000)
    # 256 environments, 84 distinct by symmetry (pymatgen finds the same groups).
    assert len(unique) == 84
    assert sum(pair.metadata["equivalent_pairs"] for pair in unique) == 256
