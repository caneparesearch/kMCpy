"""Fitting a LCEBarrierModel to NEB entries (NEBEntry -> build -> fit)."""

from pathlib import Path

import numpy as np
import pytest
from pymatgen.core import Lattice, Structure

import kmcpy
from kmcpy.simulator.engine import KMCEngine
from kmcpy import LCEBarrierModel, NEBEntry
from kmcpy.models.local_cluster_expansion import LocalClusterExpansion
from kmcpy.structure.state import SimulationState
from kmcpy.structure import LocalStructureEnumerator, LocalLatticeStructure, Occupation
from kmcpy.io.neb import match_neb_entry, neb_correlations

CIF = Path(__file__).parent / "files" / "EntryWithCollCode15546_Na4Zr2Si3O12_573K.cif"
NASICON_EVENTS = dict(cutoffs={("Na+", "Na+"): 4.0, ("Na+", "Si4+"): 4.0}, site="Na1")


@pytest.fixture(scope="module")
def lattice():
    return kmcpy.LatticeStructure.from_cif(CIF, {"Na": ["Na", "X"], "Si": ["Si", "P"]}, primitive=True)


@pytest.fixture(scope="module")
def pairs(lattice):
    return LocalStructureEnumerator(lattice).endpoint_pairs(
        mobile_site_indices=(0, 4), center=0, cutoff=4.0, variable_species=["Si", "P"], max_results=12
    )


@pytest.fixture(scope="module")
def entries(pairs):
    """Synthetic NEB data: barriers that depend on the number of P neighbors."""
    rng = np.random.default_rng(1)
    entries = []
    for index, pair in enumerate(pairs):
        n_p = sum(site.specie.symbol == "P" for site in pair.initial)
        e_ts = 0.3 + 0.01 * n_p + 0.005 * rng.random()
        entry = NEBEntry(pair.initial, pair.final, [-100.0, -100.0 + e_ts, -100.0 + 0.02 * n_p * rng.random()],
                         name=f"neb/{index:03d}")
        # Every third NEB was run in the opposite direction.
        entries.append(entry.reversed() if index % 3 == 0 else entry)
    return entries


@pytest.fixture(scope="module")
def model(lattice):
    return LCEBarrierModel.build(lattice, site="Na1", cutoff=4.0)


def two_atom_entry(**kwargs):
    lattice = Lattice.cubic(10.0)
    initial = Structure(lattice, ["Na", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    final = Structure(lattice, ["Na", "Cl"], [[0.3, 0, 0], [0.5, 0.5, 0.5]])
    return NEBEntry(initial, final, kwargs.pop("energies", [-10.0, -9.6, -9.7, -9.8]), **kwargs)


@pytest.mark.unit
def test_entry_values_and_round_trip():
    entry = two_atom_entry(name="a", data={"functional": "PBE"})

    assert entry.e_kra == pytest.approx((-9.6 - (-10.0 - 9.8) / 2) * 1000)
    assert entry.intermediate_minima() == []
    assert entry.delta_e == pytest.approx(200.0)
    assert entry.barrier == pytest.approx(400.0)
    assert entry.moving_site == 0
    back = entry.reversed()
    assert back.e_kra == pytest.approx(entry.e_kra) and back.delta_e == pytest.approx(-entry.delta_e)

    restored = NEBEntry.from_dict(entry.as_dict())
    assert restored.energies == entry.energies and restored.data == {"functional": "PBE"}
    assert restored.initial == entry.initial and restored.name == "a"


@pytest.mark.unit
def test_entry_rejects_mismatched_endpoints():
    entry = two_atom_entry()
    with pytest.raises(ValueError, match="same atoms"):
        NEBEntry(entry.initial, Structure(entry.initial.lattice, ["Na"], [[0, 0, 0]]), [0, 1])
    stretched = Structure(Lattice.cubic(11.0), ["Na", "Cl"], entry.final.frac_coords)
    with pytest.raises(ValueError, match="cells differ by more than 5%"):
        NEBEntry(entry.initial, stretched, [0, 1])
    NEBEntry(entry.initial, Structure(Lattice.cubic(10.2), ["Na", "Cl"], entry.final.frac_coords), [0, 1])
    with pytest.raises(ValueError, match="at least the two endpoints"):
        NEBEntry(entry.initial, entry.final, [0.0])


@pytest.mark.unit
def test_entry_from_neb_analysis_and_vasp_dir(monkeypatch):
    from pymatgen.analysis.transition_state import NEBAnalysis

    entry = two_atom_entry()
    images = [entry.initial, entry.initial, entry.final]
    neb = NEBAnalysis(r=[0, 1, 2], energies=[-10.0, -9.7, -9.9], forces=[0, 0, 0], structures=images)
    from_neb = NEBEntry.from_neb_analysis(neb, name="run")
    assert from_neb.energies == [-10.0, -9.7, -9.9] and from_neb.final == entry.final

    calls = {}

    def fake_from_dir(path, relaxation_dirs=None):
        calls.update(path=path, relaxation_dirs=relaxation_dirs)
        return neb

    monkeypatch.setattr(NEBAnalysis, "from_dir", staticmethod(fake_from_dir))
    from_dir = NEBEntry.from_vasp_dir("neb/007", relaxation_dirs=("i", "f"))
    assert calls == {"path": "neb/007", "relaxation_dirs": ("i", "f")}
    assert from_dir.name == "neb/007" and from_dir.data["source"] == "neb/007"
    half = NEBEntry.from_vasp_dir("neb/007", images=(1, 2))
    assert half.name == "neb/007[1-2]" and half.energies == [-9.7, -9.9] and half.data["images"] == [1, 2]


@pytest.mark.unit
def test_path_through_an_intermediate_site_is_split():
    """Na at x = 0 -> 0.25 (intermediate site) -> 0.5, five images."""
    from pymatgen.analysis.transition_state import NEBAnalysis

    lattice = Lattice.cubic(10.0)
    images = [Structure(lattice, ["Na", "Cl"], [[x, 0, 0], [0.5, 0.5, 0.5]]) for x in (0, 0.125, 0.25, 0.375, 0.5)]
    energies = [0.0, 0.30, 0.05, 0.35, -0.02]  # eV: two barriers with a minimum at image 2
    neb = NEBAnalysis(r=range(5), energies=energies, forces=[0] * 5, structures=images)

    with pytest.warns(UserWarning, match=r"minimum part-way along the path \(image 2\)"):
        whole = NEBEntry.from_neb_analysis(neb, name="whole")
    assert whole.intermediate_minima() == [2]

    first = NEBEntry.from_neb_analysis(neb, name="first", images=(0, 2))
    second = NEBEntry.from_neb_analysis(neb, name="second", images=(2, 4))
    assert first.final == images[2] and second.initial == images[2] and second.final == images[4]
    assert first.e_kra == pytest.approx((0.30 - 0.025) * 1000)
    assert second.e_kra == pytest.approx((0.35 - 0.015) * 1000)
    assert second.delta_e == pytest.approx(-70.0)
    assert first.intermediate_minima() == [] and second.intermediate_minima() == []
    with pytest.raises(ValueError, match="images must be"):
        NEBEntry.from_neb_analysis(neb, images=(3, 2))


@pytest.mark.unit
def test_entries_read_like_the_structure_route(lattice, pairs):
    """Unit cell, reversed hops, and relaxed supercells give the same correlations."""
    local = LocalLatticeStructure.from_lattice_structure(lattice, center=0, cutoff=4.0)
    lce = LocalClusterExpansion.build(local, cluster_cutoffs={2: 6.0, 3: 6.0})
    rng = np.random.default_rng(0)
    for pair in pairs[:6]:
        expected = lce.cluster_space.get_occ_corr_from_structure(pair.initial)[1]
        entry = NEBEntry(pair.initial, pair.final, [0.0, 0.3, 0.05])
        states, direction = match_neb_entry(lce.cluster_space, entry)
        assert direction == 1
        np.testing.assert_allclose(lce.cluster_space.correlations(states), expected)

        states, direction = match_neb_entry(lce.cluster_space, entry.reversed())
        assert direction == -1
        np.testing.assert_allclose(lce.cluster_space.correlations(states), expected)

        initial, final = pair.initial.copy(), pair.final.copy()
        initial.make_supercell([2, 2, 1])
        final.make_supercell([2, 2, 1])
        for site in initial:  # relaxation-sized displacements
            site.coords = site.coords + rng.uniform(-0.25, 0.25, 3)
        states, _ = match_neb_entry(lce.cluster_space, NEBEntry(initial, final, [0.0, 0.3, 0.05]))
        np.testing.assert_allclose(lce.cluster_space.correlations(states), expected)


@pytest.mark.unit
def test_neb_cells_are_placed_on_the_lattice(model, pairs):
    """Any supercell, strained, turned, shifted, or with atoms in another order, reads the same."""
    lce = model.kra_model
    pair = pairs[1]
    expected = lce.cluster_space.correlations(match_neb_entry(lce.cluster_space, NEBEntry(pair.initial, pair.final, [0, 0.3, 0]))[0])

    def remake(structure, matrix, shift=(0, 0, 0)):
        return Structure(Lattice(matrix), structure.species, structure.frac_coords + shift)

    angle = np.radians(30)
    rotation = np.array([[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
    order = np.random.default_rng(3).permutation(len(pair.initial))
    variants = {
        "non-diagonal supercell": lambda s: s.make_supercell([[1, 1, 0], [-1, 1, 0], [0, 0, 1]], in_place=False),
        "strained by 2%": lambda s: remake(s, s.lattice.matrix * 1.02),
        "turned by 30 degrees": lambda s: remake(s, s.lattice.matrix @ rotation.T),
        "shifted origin": lambda s: remake(s, s.lattice.matrix, (0.13, 0.4, 0.71)),
        "atoms reordered": lambda s: Structure.from_sites([s[int(i)] for i in order]),
    }
    for name, change in variants.items():
        states, direction = match_neb_entry(lce.cluster_space, NEBEntry(change(pair.initial), change(pair.final), [0, 0.3, 0], name=name))
        assert direction == 1, name
        np.testing.assert_allclose(lce.cluster_space.correlations(states), expected, err_msg=name)


@pytest.mark.unit
def test_neb_atom_far_from_its_site_raises_instead_of_reading_a_vacancy(model, pairs):
    """Before 0.5, a neighbor relaxed more than 1 Angstrom away was silently read as a vacancy."""
    lce = model.kra_model
    pair = pairs[1]
    moving = NEBEntry(pair.initial, pair.final, [0, 0.3, 0]).moving_site
    center = pair.initial[moving].coords
    neighbor = min(
        (i for i, site in enumerate(pair.initial) if site.specie.symbol == "Na" and i != moving),
        key=lambda i: np.linalg.norm(pair.initial[i].coords - center),
    )
    initial, final = pair.initial.copy(), pair.final.copy()
    for structure in (initial, final):
        structure.translate_sites([neighbor], [0, 0, 1.3], frac_coords=False)
    with pytest.raises(ValueError, match="'displaced': .*more than 1.0 Angstrom from every site"):
        match_neb_entry(lce.cluster_space, NEBEntry(initial, final, [0, 0.3, 0], name="displaced"))


@pytest.mark.unit
def test_neb_entry_of_another_lattice_is_rejected(model):
    other = Structure(Lattice.cubic(5.0), ["Na", "Zr", "O"], [[0, 0, 0], [0.5, 0.5, 0.5], [0.5, 0, 0]])
    final = other.copy()
    final.translate_sites([0], [0.3, 0, 0])
    with pytest.raises(ValueError, match="'cubic': The structure .* does not match any supercell"):
        match_neb_entry(model.kra_model.cluster_space, NEBEntry(other, final, [0, 0.3, 0], name="cubic"))


@pytest.mark.unit
def test_models_without_a_unit_cell_cannot_read_neb_entries(model, pairs):
    payload = model.kra_model.as_dict()
    del payload["unit_cell"]
    old = LocalClusterExpansion.from_dict(payload)
    with pytest.raises(ValueError, match="does not store the unit cell"):
        match_neb_entry(old.cluster_space, NEBEntry(pairs[0].initial, pairs[0].final, [0, 0.3, 0]))


@pytest.mark.unit
def test_entry_of_another_hop_type_is_rejected(model, pairs):
    # A hop between two neighboring Na2 sites, in the right cell.
    lce = model.kra_model
    pair = pairs[0]
    na = [i for i, site in enumerate(pair.final) if site.specie.symbol == "Na"]
    moving = max(na, key=lambda i: pair.initial[i].distance(pair.final[i]))
    # The moving Na ends on a Na2 site; it hops on to the nearest other Na2 site, emptied for it.
    na2 = [i for i in na if i != moving and pair.final[i].properties["label"] == "Na2"]
    target = min(na2, key=lambda i: pair.final[moving].distance(pair.final[i]))
    initial = pair.final.copy()
    initial.remove_sites([target])
    moving -= int(target < moving)
    final = initial.copy()
    final.replace(moving, initial[moving].species, coords=pair.final[target].frac_coords)
    with pytest.raises(ValueError, match="'other' does not fit the local environment"):
        match_neb_entry(lce.cluster_space, NEBEntry(initial, final, [0, 0.3, 0], name="other"))
    with pytest.raises(ValueError, match="'nacl': The structure .* does not match any supercell"):
        match_neb_entry(lce.cluster_space, two_atom_entry(name="nacl"))


@pytest.mark.integration
def test_auto_and_manual_fit(model, entries, tmp_path):
    report = model.fit(entries)
    assert set(report.parts) == {"kra", "delta_e"}
    assert report.parts["kra"].alpha_from_cv and len(report.parts["kra"].names) == len(entries)
    assert "RMSE" in str(report)
    assert list(report.table().index) == [entry.name for entry in entries]

    report = model.fit(
        entries,
        alpha={"kra": 0.01, "delta_e": 0.1},
        weights={"kra": {"neb/002": 0.2}, "delta_e": lambda entry: 2.0},
        exclude=["neb/005"],
    )
    kra, site = report.parts["kra"], report.parts["delta_e"]
    assert (kra.alpha, site.alpha) == (0.01, 0.1) and not kra.alpha_from_cv
    assert "neb/005" not in kra.names and report.excluded == ["neb/005"]
    assert kra.weights[kra.names.index("neb/002")] == 0.2 and set(site.weights) == {2.0}

    # Same coefficients as fitting the arrays directly.
    used = [entry for entry in entries if entry.name != "neb/005"]
    reference = LocalClusterExpansion.from_dict(model.kra_model.as_dict())
    weights = [0.2 if entry.name == "neb/002" else 1.0 for entry in used]
    reference.fit_correlations(neb_correlations(reference.cluster_space, used), [entry.e_kra for entry in used], weights=weights, alpha=0.01)
    np.testing.assert_allclose(model.kra_model.keci, reference.keci)

    # Site targets follow the model's hop direction.
    directions = [match_neb_entry(model.delta_e_model.cluster_space, entry)[1] for entry in used]
    np.testing.assert_allclose(site.targets, [d * entry.delta_e for d, entry in zip(directions, used)])

    # model.json keeps the entries and the report; a loaded model can be refitted.
    model.to(tmp_path / "model.json")
    loaded = kmcpy.RateModel.load(tmp_path / "model.json")
    assert [entry.name for entry in loaded.entries] == [entry.name for entry in entries]
    assert loaded.fit_report.parts["kra"].alpha == 0.01
    np.testing.assert_allclose(loaded.kra_model.keci, model.kra_model.keci)
    loaded.fit(loaded.entries, alpha=0.01)


@pytest.mark.unit
def test_fit_rejects_unknown_names_and_too_few_entries(model, entries):
    with pytest.raises(ValueError, match="exclude names unknown"):
        model.fit(entries, exclude=["nope"])
    with pytest.raises(ValueError, match="weights name unknown"):
        model.fit(entries, alpha=0.01, weights={"nope": 2.0})
    with pytest.raises(ValueError, match="at least 3"):
        model.fit(entries[:2], alpha=0.01)


@pytest.mark.integration
def test_fitted_model_matches_kmc_evaluation(lattice, model, entries):
    """A configuration gets the same E_KRA and dE from an NEB entry and from kMC."""
    model.fit(entries, alpha=0.01)
    supercell = lattice.make_supercell((2, 2, 1), in_place=False)
    events = kmcpy.HopEvents(**NASICON_EVENTS).generate(supercell)
    order = supercell.active_site_order
    for part in (model.kra_model, model.delta_e_model):
        part.initialize_state(state=SimulationState(Occupation(supercell, [0] * order.active_site_count)), event_library=events)
    allowed = order.allowed_species_by_active_site
    positions = order.active_structure()
    rng = np.random.default_rng(3)
    for event in events.events[::5]:
        start, end = event.mobile_site_indices
        occupations = [int(rng.integers(len(states))) for states in allowed]
        occupations[start], occupations[end] = allowed[start].index("Na"), allowed[end].index("X")
        initial = Occupation(supercell, occupations).as_structure()
        moving = next(i for i, site in enumerate(initial) if site.distance(positions[start]) < 1e-6)
        final = initial.copy()
        final.replace(moving, initial[moving].species, coords=positions[end].frac_coords)
        state = SimulationState(Occupation(supercell, occupations))
        for entry, expected_direction in ((NEBEntry(initial, final, [0, 0.3, 0]), 1),
                                          (NEBEntry(final, initial, [0, 0.3, 0]), -1)):
            for part in (model.kra_model, model.delta_e_model):
                states, direction = match_neb_entry(part.cluster_space, entry)
                assert direction == expected_direction
                value = float(np.dot(part.keci, part.cluster_space.correlations(states)) + part.empty_cluster)
                assert value == pytest.approx(part.predict(events=[event], event_indices=[0], state=state)[0], abs=1e-9)


@pytest.mark.integration
def test_built_model_runs_kmc_and_rejects_other_environments(lattice, model, entries, tmp_path):
    model.fit(entries, alpha=0.01)
    supercell = lattice.make_supercell((2, 1, 1), in_place=False)
    run = dict(
        occupation=Occupation.random(supercell, {"Na": 0.75, "P": 0.5}, seed=1),
        temperature=600.0, kmc_passes=2, equilibration_passes=0, random_seed=1,
    )
    results = kmcpy.Simulation(supercell, events=kmcpy.HopEvents(**NASICON_EVENTS), model=model, **run).run()
    assert results.tracer_diffusivity > 0

    # The center site counted in the environment: 13 local sites vs 12 per event.
    with_center = LCEBarrierModel.build(lattice, site="Na1", cutoff=4.0, delta_e=False,
                                          local_site_order="kmcpy_default")
    with_center.fit(entries, alpha=0.01)
    with pytest.raises(ValueError, match="has 12 local sites but the model"):
        KMCEngine(kmcpy.Simulation(supercell, events=kmcpy.HopEvents(**NASICON_EVENTS), model=with_center, **run))


@pytest.mark.integration
def test_neb_reading_checks_fixed_atoms_to_place_the_environment():
    from kmcpy.models.local_cluster_space import LocalClusterSpace

    # P2_1/c: the four Li per cell see their environments turned by a screw
    # axis or glide plane, and only the fixed O atoms tell which way. The
    # local sites are all Li/vacancy, so a wrong rotation would read empty
    # positions as vacancies without an error.
    crystal = Structure.from_spacegroup(
        "P2_1/c", Lattice.monoclinic(4.0, 4.5, 5.0, 100), ["Li", "O"], [[0.1, 0.2, 0.3], [0.35, 0.6, 0.1]]
    )
    lattice = kmcpy.LatticeStructure(crystal, {"Li": ["Li", "X"]})
    model = LCEBarrierModel.build(lattice, site="Li", cutoff=3.5, cluster_cutoffs={2: 3.5, 3: 3.5})
    kra = model.kra_model
    assert set(map(tuple, kra.cluster_space.local_allowed_species)) == {("Li", "X")} and set(kra.cluster_space.fixed_species) == {"O"}
    restored = LocalClusterSpace.from_dict(kra.cluster_space.as_dict())
    assert restored.fixed_species == kra.cluster_space.fixed_species and restored.fixed_offsets == kra.cluster_space.fixed_offsets
    kra.keci = np.random.default_rng(0).normal(size=kra.cluster_space.n_functions)
    kra.empty_cluster = 0.0

    supercell = lattice.make_supercell((3, 3, 3), in_place=False)
    events = model.hop_events().generate(supercell)
    kra.initialize_state(state=SimulationState(Occupation(supercell, [0] * supercell.n_active_sites)), event_library=events)
    positions = supercell.active_site_order.active_structure()
    rng = np.random.default_rng(1)
    for event in events.events[::9]:
        start, end = event.mobile_site_indices
        occupations = rng.integers(2, size=supercell.n_active_sites).tolist()
        occupations[start], occupations[end] = 0, 1  # Li hops into a vacancy
        initial = Occupation(supercell, occupations).as_structure()
        moving = next(i for i, site in enumerate(initial) if site.distance(positions[start]) < 1e-6)
        final = initial.copy()
        final.replace(moving, initial[moving].species, coords=positions[end].frac_coords)
        states, direction = match_neb_entry(kra.cluster_space, NEBEntry(initial, final, [0, 0.3, 0]))
        assert direction == 1
        read = float(np.dot(kra.keci, kra.cluster_space.correlations(states)))
        assert read == pytest.approx(kra.predict(events=[event], event_indices=[0], state=SimulationState(Occupation(supercell, occupations)))[0], abs=1e-9)

    # Without the O atoms nothing fixes the orientation: the entry is rejected.
    initial.remove_species(["O"])
    final.remove_species(["O"])
    with pytest.raises(ValueError, match="no O atom"):
        match_neb_entry(kra.cluster_space, NEBEntry(initial, final, [0, 0.3, 0]))


@pytest.mark.unit
def test_site_centered_endpoint_pairs_do_not_vary_the_hop_sites():
    cubic = Structure(Lattice.cubic(3.0), ["Li"], [[0, 0, 0]])
    cubic.make_supercell(3)
    cell = kmcpy.LatticeStructure(cubic, {"Li": ["Li", "X"]})
    model = LCEBarrierModel.build(cell, site=None, cutoff=3.1, cluster_cutoffs={2: 3.1})

    pairs = model.endpoint_pairs(cell, max_results=200)

    hop = set(pairs[0].mobile_site_indices)
    variable = set(pairs[0].metadata["variable_site_indices"])
    assert not hop & variable and len(variable) == 5  # 6 nearest neighbours minus the hop end
    distinct = {tuple(int(value) for value in pair.initial_occupation) for pair in pairs}
    assert len(pairs) == len(distinct) == 2 ** 5
    # species_counts counts the environment only.
    assert len(model.endpoint_pairs(cell, species_counts={"Li": 2, "X": 3})) == 10


@pytest.mark.integration
def test_model_records_its_hop_and_generates_matching_events(lattice, model, entries, tmp_path):
    assert model.environment == {"site": "Na1", "cutoff": 4.0}
    supercell = lattice.make_supercell((2, 1, 1), in_place=False)
    from_model = model.hop_events().generate(supercell)
    by_hand = kmcpy.HopEvents(cutoff=4.0, site="Na1").generate(supercell)
    assert [e.mobile_site_indices for e in from_model.events] == [e.mobile_site_indices for e in by_hand.events]

    # NEB endpoints for the model's hop, in the unit cell and in a supercell.
    for cell in (lattice, lattice.make_supercell((2, 2, 1), in_place=False)):
        pair = model.endpoint_pairs(cell, variable_species=["Si", "P"], max_results=2)[1]
        assert match_neb_entry(model.kra_model.cluster_space, NEBEntry(pair.initial, pair.final, [0, 0.3, 0]))[1] == 1

    # The simulation takes the events from the model; the hop survives model.json.
    model.fit(entries, alpha=0.01)
    model.to(tmp_path / "model.json")
    assert kmcpy.RateModel.load(tmp_path / "model.json").environment == model.environment
    run = dict(occupation=Occupation.random(supercell, {"Na": 0.75, "P": 0.5}, seed=1),
               temperature=600.0, kmc_passes=1, equilibration_passes=0, random_seed=1)
    simulation = kmcpy.Simulation(supercell, model=tmp_path / "model.json", **run)
    assert len(KMCEngine(simulation).event_lib) == len(by_hand)

    # Same from an input file without an events section.
    (tmp_path / "nasicon.cif").write_text(CIF.read_text())
    (tmp_path / "input.yaml").write_text(
        "lattice_structure:\n"
        "  structure: nasicon.cif\n"
        "  site_mapping: {Na: [Na, X], Si: [Si, P]}\n"
        "  supercell_shape: [2, 1, 1]\n"
        "  primitive: true\n"
        "model: model.json\n"
        "occupation: {type: random, fractions: {Na: 0.75, P: 0.5}, seed: 1}\n"
        "run: {temperature: 600.0, kmc_passes: 1, equilibration_passes: 0, random_seed: 1}\n"
    )
    assert len(KMCEngine(kmcpy.Simulation.from_file(tmp_path / "input.yaml")).event_lib) == len(by_hand)

    # A model that does not record its hop needs events.
    legacy = kmcpy.Simulation(supercell, model=CIF.parent / "input" / "model.json", **run)
    with pytest.raises(ValueError, match="events= is needed"):
        KMCEngine(legacy)


@pytest.mark.unit
def test_cluster_space_is_shared_and_separate_from_coefficients(lattice, model):
    from kmcpy.models import LocalClusterSpace

    # build() makes one space for both parts when they use the same clusters.
    assert model.kra_model.cluster_space is model.delta_e_model.cluster_space
    space = model.kra_model.cluster_space
    assert str(space) == "LocalClusterSpace: 12 local sites, 19 cluster functions, centered on Na1"

    # A space on its own; a model is a space plus coefficients.
    standalone = LocalClusterSpace.build(lattice, site="Na1", cutoff=4.0)
    assert standalone.get_orbit_fingerprints() == space.get_orbit_fingerprints()
    lce = LocalClusterExpansion(standalone)
    assert lce.cluster_space.orbits is standalone.orbits and not lce.has_parameters()
    assert LocalClusterSpace.from_dict(standalone.as_dict()).get_orbit_fingerprints() == space.get_orbit_fingerprints()

    # Different cluster sizes per part give two spaces.
    split = LCEBarrierModel.build(lattice, site="Na1", cluster_cutoffs={"kra": {2: 6.0, 3: 6.0}, "delta_e": {2: 6.0}})
    assert split.kra_model.cluster_space is not split.delta_e_model.cluster_space
    assert split.delta_e_model.cluster_space.n_functions < split.kra_model.cluster_space.n_functions


@pytest.mark.unit
def test_hop_events_take_a_site(lattice):
    from kmcpy.event.generators import hop_target_labels

    supercell = lattice.make_supercell((2, 1, 1), in_place=False)
    assert hop_target_labels(lattice, "Na1", 4.0) == ["Na2"]
    assert lattice.template_structure[lattice.template_site_index("Na2")].properties["label"] == "Na2"
    # Every way of naming a site by label reports an unknown label the same way.
    for lookup in (
        lambda: lattice.template_site_index("Na9"),
        lambda: hop_target_labels(lattice, "Na9", 4.0),
        lambda: LocalLatticeStructure.from_hop(lattice, ("Na9", "Na2"), 4.0),
        lambda: LCEBarrierModel.build(lattice, site="Na9", cutoff=4.0),
    ):
        with pytest.raises(ValueError, match=r"No site labelled 'Na9'; labels: \[.*'Na1'"):
            lookup()
    with pytest.raises(ValueError, match="one of site= or hop="):
        kmcpy.HopEvents(site="Na1", hop=("Na1", "Na2"))
    with pytest.raises(ValueError, match="No site labelled 'Na9'"):
        kmcpy.HopEvents(site="Na9").generate(supercell)
