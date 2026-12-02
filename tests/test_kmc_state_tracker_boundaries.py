import types
import gzip
import json
import os
from pathlib import Path

import numpy as np
import pytest

from kmcpy.simulator.kmc import KMC, CallbackExecutionError
from kmcpy.event.hop import HopStateLookup
from kmcpy.simulator.property import PropertyPlan
from kmcpy.simulator.state import State
from kmcpy.simulator.tracker import Tracker


def yaml_config_test_callback(state, step, sim_time):
    return {"step": step, "time": sim_time}


class _DummyLattice:
    def __init__(self):
        self.matrix = np.eye(3)

    def get_cartesian_coords(self, frac_coords):
        return np.array(frac_coords, dtype=float)


class _DummyStructure:
    def __init__(self, species_symbols):
        self.species = [types.SimpleNamespace(symbol=s) for s in species_symbols]
        self.frac_coords = np.array(
            [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.75, 0.0, 0.0]],
            dtype=float,
        )
        self.lattice = _DummyLattice()
        self.volume = 1.0


def _make_tracker():
    config = types.SimpleNamespace(
        mobile_ion_specie="Na",
        dimension=3,
        mobile_ion_charge=1.0,
        elementary_hop_distance=1.0,
        temperature=300.0,
        attempt_frequency=1e13,
    )
    structure = _DummyStructure(["Na", "Na", "O"])
    state = State(occupations=[0, 1, 1], time=0.0, step=0)
    return Tracker(config=config, structure=structure, initial_state=state), state


@pytest.mark.unit
def test_tracker_update_does_not_advance_state_time():
    config = types.SimpleNamespace(
        mobile_ion_specie="Na",
        dimension=3,
        mobile_ion_charge=1.0,
        elementary_hop_distance=1.0,
        temperature=300.0,
        attempt_frequency=1e13,
    )
    structure = _DummyStructure(["Na", "Na", "O"])
    state = State(occupations=[0, 1, 1], time=0.0, step=0)
    tracker = Tracker(config=config, structure=structure, initial_state=state)
    event = types.SimpleNamespace(mobile_ion_indices=(0, 1), probability=1.0)

    tracker.update(event=event, dt=0.25)

    assert state.time == 0.0
    assert int(np.sum(tracker.hop_counter)) == 1


@pytest.mark.unit
def test_mobile_species_without_lookup_matches_symbols_exactly():
    # "N" is a substring of "Na"; only the "N" site holds the mobile species.
    config = types.SimpleNamespace(
        mobile_ion_specie="N",
        dimension=3,
        mobile_ion_charge=1.0,
        elementary_hop_distance=1.0,
        temperature=300.0,
        attempt_frequency=1e13,
    )
    structure = _DummyStructure(["N", "Na", "O"])
    state = State(occupations=[0, 0, 1], time=0.0, step=0)

    tracker = Tracker(config=config, structure=structure, initial_state=state)
    assert tracker.n_mobile_ion_specie_site == 1
    assert tracker.mobile_ion_specie_locations.tolist() == [0]

    kmc = KMC.__new__(KMC)
    kmc.hop_state_lookup = None
    kmc.structure = structure
    kmc.config = config
    assert kmc._mobile_site_count_for_pass() == 1


@pytest.mark.unit
def test_tracker_uses_precomputed_nonzero_mobile_state():
    config = types.SimpleNamespace(
        mobile_ion_specie="Na",
        dimension=3,
        mobile_ion_charge=1.0,
        elementary_hop_distance=1.0,
        temperature=300.0,
        attempt_frequency=1e13,
    )
    structure = _DummyStructure(["Na", "Na", "O"])
    state = State(occupations=[2, 1, 0], time=0.0, step=0)
    lookup = HopStateLookup(
        mobile_state_by_site=np.array([2, 2, -1], dtype=np.int64),
        vacancy_state_by_site=np.array([1, 1, -1], dtype=np.int64),
    )
    event = types.SimpleNamespace(mobile_ion_indices=(0, 1), probability=1.0)
    lookup.annotate_event(event)
    tracker = Tracker(
        config=config,
        structure=structure,
        initial_state=state,
        hop_state_lookup=lookup,
    )

    tracker.update(event=event, dt=0.25)

    assert tracker.mobile_ion_specie_locations.tolist() == [1]
    assert int(np.sum(tracker.hop_counter)) == 1


@pytest.mark.unit
def test_kmc_run_routes_dt_to_kmc_update(monkeypatch):
    import kmcpy.simulator.kmc as kmc_module

    class FakeTracker:
        last_instance = None

        def __init__(
            self,
            config,
            structure,
            initial_state,
            property_plan=None,
            default_property_interval=None,
            hop_state_lookup=None,
        ):
            self.config = config
            self.structure = structure
            self.state = initial_state
            self.property_plan = property_plan
            self.default_property_interval = default_property_interval
            self.hop_state_lookup = hop_state_lookup
            self.observed_times = []
            self.received_dts = []
            self.attachments = {}
            self.property_enabled = {}
            FakeTracker.last_instance = self

        def update(self, event, dt):
            self.observed_times.append(self.state.time)
            self.received_dts.append(dt)

        def update_current_pass(self, current_pass):
            self.current_pass = current_pass

        def set_global_property_frequency(self, interval=None, time_interval=None):
            self.interval = interval
            self.time_interval = time_interval

        def set_property_enabled(self, name, enabled):
            self.property_enabled[name] = enabled

        def attach(self, func, interval=None, time_interval=None, name=None, store=True, max_records=None, on_error=None, enabled=True):
            callback_name = name or getattr(func, "__name__", "attached_property")
            self.attachments[callback_name] = {
                "func": func,
                "interval": interval,
                "time_interval": time_interval,
                "store": store,
                "max_records": max_records,
                "on_error": on_error,
                "enabled": enabled,
            }
            return callback_name

        def sample_properties(self, step, sim_time):
            return None

        def show_current_info(self):
            return None

        def write_results(self, label=None, output_dir=None):
            self.final_occupations = list(self.state.occupations)
            self.label = label

    monkeypatch.setattr(kmc_module, "Tracker", FakeTracker)

    kmc = KMC.__new__(KMC)
    kmc.property_plan = PropertyPlan()
    kmc._active_tracker = None
    kmc.hop_state_lookup = None
    kmc.structure = _DummyStructure(["Li", "Li", "O"])
    kmc.event_lib = types.SimpleNamespace(events=[types.SimpleNamespace(mobile_ion_indices=(0, 1))])
    kmc.simulation_state = State(occupations=[0, 1, 1], time=0.0, step=0)

    config = types.SimpleNamespace(
        name="unit-test",
        random_seed=1,
        attempt_frequency=1e13,
        temperature=300.0,
        mobile_ion_specie="Li",
        equilibration_passes=1,
        kmc_passes=2,
    )

    proposed_dts = iter([0.01, 0.02, 0.11, 0.12, 0.21, 0.22])

    def fake_propose(events):
        return events[0], next(proposed_dts), 0

    update_dt_calls = []

    def fake_update(event, dt=0.0, event_index=None):
        update_dt_calls.append(dt)
        kmc.simulation_state.time += dt
        kmc.simulation_state.step += 1

    kmc.propose = fake_propose
    kmc.update = fake_update

    kmc.config = config

    tracker = kmc.run(label="unit")

    assert tracker is FakeTracker.last_instance
    assert update_dt_calls == [0.0, 0.0, 0.11, 0.12, 0.21, 0.22]
    assert tracker.received_dts == [0.11, 0.12, 0.21, 0.22]
    assert np.allclose(tracker.observed_times, [0.0, 0.11, 0.23, 0.44])
    assert np.isclose(kmc.simulation_state.time, 0.66)


@pytest.mark.unit
def test_tracker_custom_property_step_interval():
    tracker, state = _make_tracker()
    tracker.set_global_property_frequency(interval=100, time_interval=None)

    def custom_prop(sim_state, step, sim_time):
        return {"step": step, "time": sim_time, "sites": len(sim_state.occupations)}

    tracker.attach(custom_prop, name="custom", interval=2)
    for step in range(1, 6):
        state.step = step
        state.time = step * 0.1
        tracker.sample_properties(step=step, sim_time=state.time)

    records = tracker.get_property_records("custom")
    assert [record["step"] for record in records] == [2, 4]
    assert records[-1]["value"]["sites"] == 3


@pytest.mark.unit
def test_tracker_applies_property_plan_with_fresh_specs():
    plan = PropertyPlan()
    plan.set_frequency(interval=3, time_interval=None)
    plan.set_property_enabled("msd", False)
    plan.attach(lambda sim_state, step, sim_time: step, name="custom")

    tracker, _ = _make_tracker()
    tracker.apply_property_plan(plan, default_interval=100)
    assert tracker._global_interval == 3
    assert tracker._enabled_builtin_properties["msd"] is False
    assert tracker.list_attachments() == ["custom"]

    tracker._properties["custom"].last_trigger_step = 99
    tracker2, _ = _make_tracker()
    tracker2.apply_property_plan(plan, default_interval=100)
    assert tracker2._properties["custom"].last_trigger_step == 0


@pytest.mark.unit
def test_tracker_custom_property_time_interval():
    tracker, state = _make_tracker()
    tracker.set_global_property_frequency(interval=100, time_interval=None)

    tracker.attach(
        lambda sim_state, step, sim_time: (step, sim_time, sim_state.step),
        name="time_prop",
        time_interval=1.0,
    )
    for step in range(1, 7):
        state.step = step
        state.time = step * 0.4
        tracker.sample_properties(step=step, sim_time=state.time)

    records = tracker.get_property_records("time_prop")
    assert [record["step"] for record in records] == [3, 6]


@pytest.mark.unit
def test_tracker_builtin_disable_emits_nan():
    tracker, state = _make_tracker()
    tracker.set_property_enabled("msd", False)
    tracker.set_global_property_frequency(interval=1, time_interval=None)

    state.step = 1
    state.time = 1.0
    tracker.sample_properties(step=1, sim_time=1.0)

    assert np.isnan(tracker.results["msd"][-1])
    assert "msd" in tracker.results


@pytest.mark.unit
def test_tracker_callback_error_handling():
    tracker, state = _make_tracker()
    tracker.set_global_property_frequency(interval=1, time_interval=None)

    def bad_callback(sim_state, step, sim_time):
        raise RuntimeError("boom")

    called = {"count": 0}

    def on_error(exc, sim_state, step, sim_time):
        called["count"] += 1
        return True

    tracker.attach(
        bad_callback,
        name="recoverable",
        interval=1,
        on_error=on_error,
    )
    state.step = 1
    state.time = 1.0
    tracker.sample_properties(step=1, sim_time=1.0)
    assert called["count"] == 1

    tracker.attach(bad_callback, name="fatal", interval=1)
    state.step = 2
    state.time = 2.0
    with pytest.raises(CallbackExecutionError):
        tracker.sample_properties(step=2, sim_time=2.0)


@pytest.mark.unit
def test_tracker_write_results_includes_custom_records(tmp_path):
    tracker, state = _make_tracker()
    tracker.set_global_property_frequency(interval=1, time_interval=None)

    tracker.attach(lambda *_: {"a": 1, "b": [1, 2]}, name="custom", interval=1)
    state.step = 1
    state.time = 1.0
    tracker.sample_properties(step=1, sim_time=1.0)

    old_cwd = Path.cwd()
    try:
        os.chdir(tmp_path)
        tracker.write_results(label="unit")
    finally:
        os.chdir(old_cwd)

    output_file = tmp_path / "properties_unit.json.gz"
    assert output_file.exists()
    with gzip.open(output_file, "rt", encoding="utf-8") as fhandle:
        payload = json.load(fhandle)
    assert payload[0]["name"] == "custom"
    assert payload[0]["step"] == 1

    units_file = tmp_path / "results_units_unit.json.gz"
    assert units_file.exists()
    with gzip.open(units_file, "rt", encoding="utf-8") as fhandle:
        units = json.load(fhandle)
    assert units == tracker.result_units
    assert units["time"] == "s"
    assert units["conductivity"] == "mS/cm"


@pytest.mark.unit
def test_kmc_attachment_management():
    kmc = KMC.__new__(KMC)
    kmc.property_plan = PropertyPlan()
    kmc._active_tracker = None

    def custom_prop(state, step, sim_time):
        return step + sim_time

    name = kmc.attach(custom_prop, interval=3, name="p1")
    assert name == "p1"
    assert kmc.list_attachments() == ["p1"]
    assert kmc.list_property_calculations()["attached_enabled"] == ["p1"]

    kmc.set_property_frequency(interval=5, time_interval=None)
    assert kmc.property_plan.global_interval == 5

    kmc.set_property_enabled("msd", False)
    assert kmc.property_plan.builtin_enabled["msd"] is False

    kmc.detach("p1")
    assert kmc.list_attachments() == []

    kmc.set_property_enabled("conductivity", False)
    assert kmc.property_plan.builtin_enabled["conductivity"] is False

    name = kmc.attach(custom_prop, interval=3, name="p1")
    assert name == "p1"
    kmc.detach("p1")
    assert kmc.list_attachments() == []

    kmc.attach(custom_prop, interval=2, name="p2")
    kmc.clear_attachments()
    assert kmc.list_attachments() == []


@pytest.mark.unit
def test_kmc_runtime_property_config_application():
    kmc = KMC.__new__(KMC)
    kmc.property_plan = PropertyPlan()
    kmc._active_tracker = None

    runtime_config = types.SimpleNamespace(
        property_sampling_interval=7,
        property_sampling_time_interval=None,
        builtin_property_enabled={"msd": False, "conductivity": False},
        property_callbacks=[
            {
                "callable": "tests.test_kmc_state_tracker_boundaries:yaml_config_test_callback",
                "name": "cfg_callback",
                "interval": 3,
                "enabled": True,
            }
        ],
    )
    kmc._configure_properties_from_runtime_config(runtime_config)

    assert kmc.property_plan.global_interval == 7
    assert kmc.property_plan.builtin_enabled["msd"] is False
    assert kmc.property_plan.builtin_enabled["conductivity"] is False
    assert kmc.list_attachments() == ["cfg_callback"]


@pytest.mark.unit
def test_tracker_follows_ion_locations_changed_outside():
    tracker, state = _make_tracker()
    event = types.SimpleNamespace(mobile_ion_indices=(0, 1))

    tracker.update(event=event, dt=0.0)  # ion 0 hops from site 0 to site 1
    state.apply_event(event, dt=0.0)
    np.testing.assert_allclose(tracker.displacement[0], [0.5, 0.0, 0.0])

    # Move the ion back by hand; the next hop starts from site 0 again.
    tracker.mobile_ion_specie_locations[0] = 0
    state.occupations = [0, 1, 1]
    tracker.update(event=event, dt=0.0)
    assert tracker.mobile_ion_specie_locations.tolist() == [1]
    assert tracker.hop_counter.tolist() == [2]
    np.testing.assert_allclose(tracker.displacement[0], [1.0, 0.0, 0.0])
