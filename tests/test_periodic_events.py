"""Events stored as unit-cell templates (``kmcpy.event.periodic``) against the same events stored as arrays."""

from pathlib import Path

import numpy as np
import pytest

import kmcpy
from kmcpy.cli.sample import SAMPLE_STRUCTURE_CIF
from kmcpy.event import generators
from kmcpy.event.base import EventLibrary, HopEvent
from kmcpy.structure import Occupation
from kmcpy.simulator.engine import KMCEngine

FILES = str(Path(__file__).parent / "files") + "/"
NASICON_EVENTS = {
    "hop": lambda: kmcpy.HopEvents(cutoff=4.0, hop=("Na1", "Na2")),
    "site": lambda: kmcpy.HopEvents(cutoffs={("Na+", "Na+"): 4.0, ("Na+", "Si4+"): 4.0}, site="Na1"),
}


def nasicon(shape):
    lattice = kmcpy.LatticeStructure.from_cif(
        FILES + "EntryWithCollCode15546_Na4Zr2Si3O12_573K.cif", {"Na": ["Na", "X"], "Si": ["Si", "P"]}, primitive=True
    )
    return lattice.make_supercell(shape)


def as_arrays(events, lattice, monkeypatch):
    """The events of ``events`` generated as arrays (no templates)."""
    with monkeypatch.context() as patch:
        patch.setattr(generators, "_periodic_library", lambda *args, **kwargs: None)
        return events.generate(lattice)


@pytest.mark.unit
@pytest.mark.parametrize("shape", [(3, 3, 3), (5, 7, 6)])
@pytest.mark.parametrize("kind", list(NASICON_EVENTS))
def test_templates_give_the_events_and_dependencies_of_the_arrays(kind, shape, monkeypatch):
    lattice = nasicon(shape)
    periodic = NASICON_EVENTS[kind]().generate(lattice)
    arrays = as_arrays(NASICON_EVENTS[kind](), lattice, monkeypatch)
    assert periodic.periodic is not None and arrays.periodic is None
    assert periodic.periodic.n_templates * int(np.prod(shape)) == len(arrays)
    np.testing.assert_array_equal(periodic.mobile_site_indices, arrays.mobile_site_indices)
    assert periodic.local_site_indices(len(arrays) - 1) == arrays.local_site_indices(len(arrays) - 1)
    for local_sites in (True, False):
        periodic.generate_event_dependencies(local_sites=local_sites)
        arrays.generate_event_dependencies(local_sites=local_sites)
        assert periodic.get_dependent_events(5) == arrays.get_dependent_events(5)
        for mine, theirs in zip(periodic.dependency_arrays(), arrays.dependency_arrays()):
            np.testing.assert_array_equal(mine, theirs)
    # Written out on request, the local sites are the arrays' too.
    np.testing.assert_array_equal(periodic.local_offsets, arrays.local_offsets)
    np.testing.assert_array_equal(periodic.local_sites, arrays.local_sites)


@pytest.mark.unit
def test_a_supercell_too_small_for_the_templates_stores_arrays():
    lattice = nasicon((1, 1, 1))
    events = kmcpy.HopEvents(cutoffs={("Na+", "Na+"): 4.0, ("Na+", "Si4+"): 4.0}, site="Na1").generate(lattice)
    assert events.periodic is None


@pytest.mark.unit
def test_a_hop_between_sites_of_one_label_is_listed_once(tmp_path, monkeypatch):
    cif = tmp_path / "sample.cif"
    cif.write_text(SAMPLE_STRUCTURE_CIF)
    lattice = kmcpy.LatticeStructure.from_cif(cif, {"Li": ["Li", "X"]}).make_supercell((5, 6, 7))
    events = kmcpy.HopEvents(cutoff=4.1, hop=("Li1", "Li1"))
    periodic = events.generate(lattice)
    arrays = as_arrays(events, lattice, monkeypatch)
    assert periodic.periodic is not None
    # Three hops per Li site (one per axis), each listed from one end.
    pairs = {frozenset(pair) for pair in periodic.mobile_site_indices.tolist()}
    assert len(pairs) == len(periodic) == 3 * lattice.n_active_sites
    assert pairs == {frozenset(pair) for pair in arrays.mobile_site_indices.tolist()}


@pytest.mark.unit
def test_adding_an_event_stores_the_library_as_arrays():
    lattice = nasicon((3, 3, 3))
    library = NASICON_EVENTS["hop"]().generate(lattice)
    n_events = len(library)
    first = library.local_site_indices(0)
    library.add_event(HopEvent((0, 1), (2,)))
    assert library.periodic is None and len(library) == n_events + 1
    assert library.local_site_indices(0) == first and library.local_site_indices(n_events) == (2,)
    assert isinstance(library.take([n_events, 0]), EventLibrary)


@pytest.mark.unit
@pytest.mark.parametrize("model", ["lce", "rules"])
def test_runs_on_templates_match_runs_on_arrays(model, monkeypatch):
    lattice = nasicon((4, 4, 3))
    events = NASICON_EVENTS["site"]()
    rules = {"rules": [{"species": "Na", "min_count": 5, "barrier": 420.0}], "default_barrier": 330.0}

    def run(library):
        simulation = kmcpy.Simulation(
            lattice, events=library,
            model=FILES + "input/model.json" if model == "lce" else kmcpy.RuleBarrierModel(**rules),
            occupation=Occupation.random(lattice, {"Na": 0.75, "P": 0.5}, seed=2),
            temperature=573.0, attempt_frequency=5e12, equilibration_passes=1, kmc_passes=5, random_seed=3,
        )
        engine = KMCEngine(simulation)
        return engine, engine.run()

    periodic_engine, periodic = run(events.generate(lattice))
    array_engine, arrays = run(as_arrays(events, lattice, monkeypatch))
    assert periodic_engine.event_lib.periodic is not None and array_engine.event_lib.periodic is None
    assert len(periodic_engine.hop_vectors) == periodic_engine.event_lib.periodic.n_templates
    assert periodic.final_step == arrays.final_step and periodic.final_time == arrays.final_time
    assert periodic.final_occupation == arrays.final_occupation
    np.testing.assert_array_equal(periodic_engine.prob_list, array_engine.prob_list)
    # The array library computes each event's hop vector itself (equal up to rounding).
    np.testing.assert_allclose(periodic.final_displacement, arrays.final_displacement, rtol=0, atol=1e-12)


@pytest.mark.unit
def test_python_steps_on_templates_add_the_compiled_displacements(monkeypatch):
    from kmcpy.models.base import BarrierModel
    from kmcpy.simulator.compiled_steps import CompiledSteps

    lattice = nasicon((4, 4, 3))
    results = []
    for compiled in (True, False):
        model = kmcpy.RuleBarrierModel(rules=[{"species": "Na", "min_count": 5, "barrier": 420.0}], default_barrier=330.0)
        with monkeypatch.context() as patch:
            if not compiled:
                patch.setattr(CompiledSteps, "for_kmc", classmethod(lambda cls, kmc: None))
                patch.setattr(type(model), "compute_rates", BarrierModel.compute_rates)
            simulation = kmcpy.Simulation(
                lattice, events=NASICON_EVENTS["hop"](), model=model,
                occupation=Occupation.random(lattice, {"Na": 0.75, "P": 0.5}, seed=2),
                temperature=573.0, attempt_frequency=5e12, equilibration_passes=1, kmc_passes=3, random_seed=3,
            )
            results.append(simulation.run())
    compiled_results, python_results = results
    assert compiled_results.final_time == python_results.final_time
    np.testing.assert_array_equal(compiled_results.final_displacement, python_results.final_displacement)


@pytest.mark.unit
def test_event_and_result_files_store_the_templates(tmp_path):
    lattice = nasicon((4, 4, 3))
    library = NASICON_EVENTS["site"]().generate(lattice)
    library.to(tmp_path / "events.json")
    loaded = EventLibrary.from_file(tmp_path / "events.json")
    assert loaded.periodic is not None and loaded.periodic.as_dict() == library.periodic.as_dict()
    np.testing.assert_array_equal(loaded.mobile_site_indices, library.mobile_site_indices)
    assert "local_sites" not in library.as_dict()

    simulation = kmcpy.Simulation(
        lattice, events=library, model=FILES + "input/model.json",
        occupation=Occupation.random(lattice, {"Na": 0.75, "P": 0.5}, seed=2),
        temperature=573.0, attempt_frequency=5e12, equilibration_passes=0, kmc_passes=2, random_seed=3,
    )
    results = simulation.run(tmp_path / "results.h5")
    reread = kmcpy.Simulation.from_dict(kmcpy.Results.from_file(tmp_path / "results.h5").simulation)
    assert reread.events.periodic is not None
    np.testing.assert_array_equal(reread.events.mobile_site_indices, library.mobile_site_indices)
    assert reread.run().final_occupation == results.final_occupation
