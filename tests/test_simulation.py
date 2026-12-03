"""Tests for Simulation, its slot plugins, and input files."""

import runpy
import shutil
from pathlib import Path

import numpy as np
import pytest
from monty.serialization import dumpfn

import kmcpy
from kmcpy.event import EventLibrary, HopEvent
from kmcpy.structure import Occupation
from kmcpy.cli.main import main as kmcpy_main
from kmcpy.models.base import MODEL_FILETYPE, RateModel
from kmcpy.models.registry import MODEL_CLASS_REGISTRY
from kmcpy.simulator.engine import KMCEngine
from kmcpy.simulator.simulation import validate_simulation_input

FILES = Path(__file__).parent / "files"
CIF = FILES / "EntryWithCollCode15546_Na4Zr2Si3O12_573K.cif"
SITE_MAPPING = {"Na": ["Na", "X"], "Zr": "Zr", "Si": ["Si", "P"], "O": "O"}
NASICON_EVENTS = dict(cutoffs={("Na+", "Na+"): 4.0, ("Na+", "Si4+"): 4.0}, site="Na1")
RUN_SETTINGS = dict(
    temperature=298,
    attempt_frequency=5e12,
    equilibration_passes=1,
    kmc_passes=100,
    random_seed=12345,
    name="NASICON",
)
# A kMCpy 0.4 input file had to give these; Simulation derives them.
DERIVED_SETTINGS = dict(mobile_ion_specie="Na", mobile_ion_charge=1.0, elementary_hop_distance=3.47782)
EXAMPLES = Path(__file__).parent.parent / "example"


@pytest.fixture(scope="module")
def supercell():
    return kmcpy.LatticeStructure.from_cif(CIF, SITE_MAPPING, primitive=True).make_supercell((2, 1, 1))


def _same_results(result, expected):
    assert result.series.equals(expected.series)
    assert np.array_equal(result.final_displacement, expected.final_displacement)
    assert np.array_equal(result.final_hop_counter, expected.final_hop_counter)


@pytest.mark.integration
def test_simulation_matches_a_kmcpy_0_4_input(supercell, tmp_path):
    # The generated events are those of the 0.4 event file, in another order
    # (0.5 lists them by cell).
    fixture_events = EventLibrary.from_file(str(FILES / "input" / "events.json")).events
    generated = kmcpy.HopEvents(**NASICON_EVENTS).generate(supercell).events
    assert sorted((e.mobile_site_indices, e.local_site_indices) for e in generated) == sorted(
        (e.mobile_site_indices, e.local_site_indices) for e in fixture_events
    )
    simulation = kmcpy.Simulation(
        supercell,
        events=FILES / "input" / "events.json",
        model=FILES / "input" / "model.json",
        occupation=FILES / "input" / "initial_state.json",
        **RUN_SETTINGS,
    )
    engine = KMCEngine(simulation)
    assert (engine.mobile_species, engine.mobile_charge) == ("Na", 1.0)
    results = simulation.run(output=tmp_path / "simulation.h5")
    assert (tmp_path / "simulation.h5").exists()

    # The same run as a flat kMCpy 0.4 Configuration file, converted on reading.
    legacy = dict(
        structure_file=str(CIF),
        model_file=str(FILES / "input" / "model.json"),
        event_file=str(FILES / "input" / "events.json"),
        initial_state_file=str(FILES / "input" / "initial_state.json"),
        supercell_shape=[2, 1, 1],
        site_mapping=SITE_MAPPING,
        convert_to_primitive_cell=True,
        **RUN_SETTINGS,
        **DERIVED_SETTINGS,
    )
    with pytest.warns(UserWarning, match="Converted a kMCpy 0.3/0.4 input"):
        converted = kmcpy.Simulation.from_dict(legacy)
    assert converted.settings.mobile_species == "Na" and converted.settings.mobile_charge == 1.0
    # The 0.4 hop length is dropped: both runs take each hop's length from the structure.
    reference = converted.run()
    assert reference.series.equals(results.series)


@pytest.mark.unit
def test_models_and_occupations_are_interchangeable(supercell, tmp_path):
    simulation = kmcpy.Simulation(
        supercell,
        events=kmcpy.HopEvents(**NASICON_EVENTS),
        model=kmcpy.RuleBarrierModel.constant_barrier(300.0),
        occupation=Occupation.random(supercell, {"Na": 0.5}, seed=3),
        temperature=600,
        kmc_passes=5,
        equilibration_passes=0,
        random_seed=1,
    )
    # Each run starts from the initial occupation, so repeated runs reproduce.
    first = simulation.run(output=tmp_path / "a.h5")
    second = simulation.run()
    _same_results(first, second)
    assert first.time > 0


@pytest.mark.unit
def test_random_occupation_places_exact_fractions(supercell):
    occupation = Occupation.random(supercell, {"Na": 0.75, "P": 0.5}, seed=7)

    assert occupation.counts() == {"Na": 12, "X": 4, "P": 6, "Si": 6}
    assert Occupation.random(supercell, {"Na": 0.75, "P": 0.5}, seed=7) == occupation
    assert Occupation.random(supercell, {"Va": 0.25}, seed=7).counts()["X"] == 4
    with pytest.raises(ValueError, match="between 0 and 1"):
        Occupation.random(supercell, {"Na": 1.5})


@pytest.mark.unit
def test_random_occupation_shares_multicomponent_sites_between_species():
    from pymatgen.core import Lattice, Structure

    cubic = Structure(Lattice.cubic(3.0), ["Na"], [[0, 0, 0]])
    lattice = kmcpy.LatticeStructure(cubic, {"Na": ["Na", "K", "X"]}).make_supercell(4, in_place=False)

    # Each species takes its own sites; the rest are vacancies, whatever the order.
    for fractions in ({"Na": 0.5, "K": 0.25}, {"K": 0.25, "Na": 0.5}, {"Na": 0.5, "K": 0.25, "X": 0.25}):
        assert Occupation.random(lattice, fractions, seed=1).counts() == {"Na": 32, "K": 16, "X": 16}
    # Sites left over from rounding go to the listed species furthest below its target.
    thirds = Occupation.random(lattice, {"Na": 1 / 3, "K": 1 / 3, "X": 1 / 3}, seed=1).counts()
    assert sorted(thirds.values()) == [21, 21, 22]
    with pytest.raises(ValueError, match="add up to more than 1"):
        Occupation.random(lattice, {"Na": 0.75, "K": 0.5})


@pytest.mark.unit
def test_simulation_rejects_settings_owned_by_parts(supercell):
    parts = dict(events=kmcpy.HopEvents(), model=kmcpy.RuleBarrierModel.constant_barrier(1.0), occupation=[0] * 28)
    with pytest.raises(ValueError, match="event_file -> use events="):
        kmcpy.Simulation(supercell, event_file="events.json", temperature=300, kmc_passes=1, **parts)
    with pytest.raises(ValueError, match="output_dir -> use output="):
        kmcpy.Simulation(supercell, output_dir="results", temperature=300, kmc_passes=1, **parts)
    with pytest.raises(ValueError, match=r"Unknown settings \['temprature'\]"):
        kmcpy.Simulation(supercell, temprature=300, kmc_passes=1, **parts)
    simulation = kmcpy.Simulation(supercell, temperature=300, kmc_passes=1, **parts)
    assert simulation.settings.mobile_species is None
    assert KMCEngine(simulation).mobile_species == "Na"


@pytest.mark.unit
def test_registered_models_load_by_type(tmp_path):
    @kmcpy.register_model("test_constant_rate")
    class ConstantRate(RateModel):
        def __init__(self, rate=1.0):
            super().__init__(name="ConstantRate")
            self.rate = rate

        def compute_rates(self, *, events, event_indices, settings, state):
            return np.full(len(event_indices), self.rate)

        def as_dict(self):
            return {"rate": self.rate}

        @classmethod
        def from_dict(cls, data):
            return cls(data["rate"])

    try:
        path = tmp_path / "model.json"
        dumpfn({"filetype": MODEL_FILETYPE, "model_type": "test_constant_rate", "rate": 2.5}, path)
        model = RateModel.load(path)
        assert isinstance(model, ConstantRate) and model.rate == 2.5

        with pytest.raises(ValueError, match="already registered"):
            kmcpy.register_model("local_barrier")(ConstantRate)
    finally:
        MODEL_CLASS_REGISTRY.pop("test_constant_rate", None)


@pytest.mark.integration
def test_examples_run(tmp_path):
    minimal = runpy.run_path(str(EXAMPLES / "minimal_example.py"))
    results = minimal["main"](output=tmp_path / "minimal.h5", kmc_passes=100)
    assert np.isclose(results.conductivity, 1.149209274556606)  # blocks estimate
    assert np.isclose(results.transport("start").conductivity, 2.4876575321861742)
    assert kmcpy.Results.from_file(tmp_path / "minimal.h5").series.equals(results.series)

    tutorial = runpy.run_path(str(EXAMPLES / "tutorial_nasicon.py"))
    for argv in (["--kmc-passes", "5"], ["--model", "constant", "--na-fraction", "0.5", "--kmc-passes", "5"]):
        results = tutorial["main"](argv + ["--output", str(tmp_path / "tutorial.h5")])
        assert 0 < results.properties["na_fraction"][-1]["value"] <= 1
    assert (tmp_path / "tutorial.h5").exists()


# --- Input files -------------------------------------------------------------

NASICON_INPUT = """\
lattice_structure:
  structure: nasicon.cif
  site_mapping: {Na: [Na, X], Si: [Si, P]}
  supercell_shape: [2, 1, 1]
  primitive: true
events: {type: hop, cutoffs: [[Na+, Na+, 4.0], [Na+, Si4+, 4.0]], site: Na1}
model: model.json
occupation: initial_state.json
run:
  temperature: 298
  attempt_frequency: 5.0e+12
  equilibration_passes: 1
  kmc_passes: 100
  random_seed: 12345
  name: NASICON
  output: results/NASICON.h5
"""


@pytest.fixture
def nasicon_input(tmp_path, monkeypatch):
    project = tmp_path / "project"
    project.mkdir()
    shutil.copy(CIF, project / "nasicon.cif")
    shutil.copy(FILES / "input" / "model.json", project / "model.json")
    shutil.copy(FILES / "input" / "initial_state.json", project / "initial_state.json")
    (project / "input.yaml").write_text(NASICON_INPUT)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)  # relative paths must resolve from the file
    return project


@pytest.mark.integration
def test_input_file_matches_python_setup(nasicon_input, supercell):
    expected = kmcpy.Simulation(
        supercell,
        events=kmcpy.HopEvents(**NASICON_EVENTS),
        model=FILES / "input" / "model.json",
        occupation=FILES / "input" / "initial_state.json",
        **RUN_SETTINGS,
    ).run()

    from_file = kmcpy.Simulation.from_file(nasicon_input / "input.yaml")
    assert from_file.output == nasicon_input / "results" / "NASICON.h5"
    _same_results(from_file.run(), expected)
    assert (nasicon_input / "results" / "NASICON.h5").exists()

    # --output is relative to the working directory, like any command-line path.
    assert kmcpy_main(["run", "--input", str(nasicon_input / "input.yaml"), "--output", "cli.h5"]) == 0
    _same_results(kmcpy.Results.from_file(nasicon_input.parent / "elsewhere" / "cli.h5"), expected)


@pytest.mark.unit
def test_a_registered_event_generator_is_usable_by_type(tmp_path):
    from kmcpy.event import register_event_generator
    from kmcpy.event.generators import EVENT_GENERATORS

    @register_event_generator("nearest_hops")
    class NearestHops:
        def __init__(self, radius):
            self.radius = radius

        def generate(self, lattice_structure):
            return kmcpy.HopEvents(cutoff=self.radius).generate(lattice_structure)

        def as_dict(self):
            return {"radius": self.radius}

    try:
        with pytest.raises(ValueError, match="already registered"):
            register_event_generator("nearest_hops")(type("Other", (), {}))
        shutil.copy(CIF, tmp_path / "nasicon.cif")
        (tmp_path / "input.yaml").write_text(
            """\
lattice_structure: {structure: nasicon.cif, site_mapping: {Na: [Na, X], Si: [Si, P]},
                    supercell_shape: [2, 1, 1], primitive: true}
events: {type: nearest_hops, radius: 4.0}
model: {type: rule_barrier, default_barrier: 300.0}
occupation: {type: random, fractions: {Na: 0.5}, seed: 2}
run: {temperature: 600, kmc_passes: 2, equilibration_passes: 0, random_seed: 1}
"""
        )
        simulation = kmcpy.Simulation.from_file(tmp_path / "input.yaml")
        assert isinstance(simulation.events, NearestHops)
        assert simulation.run().time > 0
    finally:
        EVENT_GENERATORS.pop("nearest_hops", None)


@pytest.mark.unit
def test_inline_components_from_input(tmp_path):
    shutil.copy(CIF, tmp_path / "nasicon.cif")
    (tmp_path / "input.yaml").write_text(
        """\
lattice_structure: {structure: nasicon.cif, site_mapping: {Na: [Na, X], Si: [Si, P]},
                    supercell_shape: [2, 1, 1], primitive: true}
events: {type: hop, cutoff: 4.0}
model: {type: rule_barrier, default_barrier: 300.0}
occupation: {type: random, fractions: {Na: 0.5}, seed: 2}
run: {temperature: 600, kmc_passes: 3, equilibration_passes: 0, random_seed: 1}
"""
    )
    simulation = kmcpy.Simulation.from_file(tmp_path / "input.yaml")

    assert isinstance(simulation.model, kmcpy.RuleBarrierModel)
    assert simulation.occupation == {"type": "random", "fractions": {"Na": 0.5}, "seed": 2}
    assert simulation.output is None
    assert simulation.run().time > 0


@pytest.mark.unit
@pytest.mark.parametrize(
    "change,error",
    [
        (lambda d: d.update(extra={}), "Unknown simulation input sections"),
        (lambda d: d.pop("model"), r"missing sections: \['model'\]"),
        (lambda d: d.update(events={"type": "teleport"}), "Unknown events type 'teleport'"),
        (lambda d: d.update(occupation={"type": "ordered"}), "Unknown occupation type 'ordered'"),
        (lambda d: d.update(model={"type": "magic"}), "Unknown model type 'magic'"),
        (lambda d: d["run"].update(temprature=300), r"Unknown run settings: \['temprature'\]"),
        (lambda d: d["run"].update(event_file="x.json"), r"Unknown run settings: \['event_file'\]"),
        (lambda d: d["lattice_structure"].update(supercell=[1, 1, 1]), "Unknown lattice_structure keys"),
        (lambda d: d["lattice_structure"].pop("structure"), "lattice_structure needs 'structure'"),
    ],
)
def test_input_validation_errors(change, error):
    data = {
        "lattice_structure": {"structure": "x.cif", "site_mapping": {"Li": ["Li", "X"]}},
        "events": "events.json",
        "model": "model.json",
        "occupation": "state.json",
        "run": {"temperature": 300, "kmc_passes": 1},
    }
    validate_simulation_input(data)
    change(data)
    with pytest.raises(ValueError, match=error):
        validate_simulation_input(data)


@pytest.mark.integration
def test_example_notebook_runs(tmp_path, monkeypatch):
    import json
    import re

    import matplotlib

    matplotlib.use("Agg")
    (tmp_path / "files").symlink_to(EXAMPLES / "files")
    monkeypatch.chdir(tmp_path)

    notebook = json.loads((EXAMPLES / "NASICON.ipynb").read_text())
    code = "\n".join(
        "".join(cell["source"])
        for cell in notebook["cells"]
        if cell["cell_type"] == "code" and not "".join(cell["source"]).lstrip().startswith("#")
    )
    namespace = {}
    exec(compile(code.replace("plt.show()", "plt.close('all')"), "NASICON.ipynb", "exec"), namespace)
    assert np.isclose(namespace["results"].conductivity, 1.149209274556606)
    assert np.isclose(namespace["results"].transport("start").conductivity, 2.4876575321861742)

    # The YAML cell describes the constant-barrier run from the notebook.
    yaml = re.search(r"```yaml\n(.*?)```", "".join(notebook["cells"][-1]["source"]), re.S).group(1)
    (tmp_path / "input.yaml").write_text(yaml)
    from_yaml = kmcpy.Simulation.from_file(tmp_path / "input.yaml").run()
    _same_results(from_yaml, namespace["results_constant"])


@pytest.mark.unit
def test_charge_is_derived_and_ambiguous_hops_are_rejected():
    from pymatgen.core import Lattice, Structure

    rock_salt = Structure.from_spacegroup("Fm-3m", Lattice.cubic(4.2), ["Mg", "O"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    # 2x2x2: each of the 12 Mg neighbors within the cutoff is a distinct site.
    supercell = kmcpy.LatticeStructure(rock_salt, {"Mg": ["Mg", "X"]}).make_supercell(2)
    parts = dict(model=kmcpy.RuleBarrierModel.constant_barrier(500.0), occupation=[0] * 31 + [1])

    mg = KMCEngine(
        kmcpy.Simulation(supercell, events=kmcpy.HopEvents(cutoff=3.0), **parts, temperature=1000, kmc_passes=1)
    )
    assert mg.mobile_species == "Mg" and mg.mobile_charge == 2.0
    np.testing.assert_allclose(np.linalg.norm(mg.hop_vectors, axis=1), 4.2 / np.sqrt(2))

    # A hop of half the cell: +a/2 and -a/2 are equally near, so its direction is ambiguous.
    cell = Structure(Lattice.orthorhombic(3.0, 4.0, 10.0), ["Na"] * 3, [[0, 0, 0], [0.5, 0, 0], [0, 0.25, 0]])
    na_lattice = kmcpy.LatticeStructure(cell, {"Na": ["Na", "X"]})
    events = EventLibrary.from_arrays([[0, 1], [0, 2]], [0, 0, 0], [])
    events.set_index_metadata(na_lattice.active_site_order)
    ambiguous = kmcpy.Simulation(
        na_lattice, events=events, model=parts["model"], occupation=[0, 1, 1],
        mobile_charge=1.0, temperature=1000, kmc_passes=1,
    )
    with pytest.raises(ValueError, match="active sites 0 and 1 .* two equally near periodic images"):
        KMCEngine(ambiguous)


@pytest.mark.integration
def test_correlation_factor_weights_each_hop_by_its_own_length():
    from pymatgen.core import Lattice, Structure

    # Hops of 3 A (along a) and 4 A (along b) in a 4x4x1 cell.
    cell = Structure(Lattice.orthorhombic(3.0, 4.0, 10.0), ["Na"], [[0, 0, 0]])
    lattice = kmcpy.LatticeStructure(cell, {"Na": ["Na", "X"]}).make_supercell((4, 4, 1))
    simulation = kmcpy.Simulation(
        lattice, events=kmcpy.HopEvents(cutoff=4.5), model=kmcpy.RuleBarrierModel.constant_barrier(300.0),
        occupation=Occupation.random(lattice, {"Na": 0.5}, seed=3), temperature=600, kmc_passes=20,
        random_seed=5,
    )
    engine = KMCEngine(simulation)
    assert sorted(set(np.round(np.linalg.norm(engine.hop_vectors, axis=1), 6))) == [3.0, 4.0]
    results = engine.run()
    tracker = engine._active_tracker
    lengths_sq = tracker.squared_hop_sum[tracker.hop_counter > 0] / tracker.hop_counter[tracker.hop_counter > 0]
    assert np.all((lengths_sq >= 9.0 - 1e-9) & (lengths_sq <= 16.0 + 1e-9))
    assert results.transport("start").correlation_factor == pytest.approx(
        np.sum(results.final_displacement**2) / np.sum(tracker.squared_hop_sum)
    )
