"""The tracker on hand-made structures: ion bookkeeping and property sampling."""

import types

import numpy as np
import pytest

from kmcpy.event.hop import HopStateLookup
from kmcpy.simulator.property import PropertyPlan
from tests.helpers import make_state
from kmcpy.simulator.tracker import CallbackExecutionError, Tracker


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


def _make_tracker(symbols=("Na", "Na", "O"), occupations=(0, 1, 1), mobile_species="Na", plan=None, lookup=None):
    state = make_state(list(occupations), time=0.0, step=0)
    tracker = Tracker(
        structure=_DummyStructure(list(symbols)),
        initial_state=state,
        mobile_species=mobile_species,
        mobile_charge=1.0,
        dimension=3,
        temperature=300.0,
        hop_state_lookup=lookup,
        property_plan=plan,
        default_property_interval=100,
    )
    return tracker, state


def _sample(tracker, state, steps, dt):
    for step in steps:
        state.step = step
        state.time = step * dt
        tracker.sample_properties(step=step, sim_time=state.time)


@pytest.mark.unit
def test_tracker_update_does_not_advance_state_time():
    tracker, state = _make_tracker()
    event = types.SimpleNamespace(mobile_site_indices=(0, 1), probability=1.0)

    tracker.update(event=event, dt=0.25)

    assert state.time == 0.0
    assert int(np.sum(tracker.hop_counter)) == 1


@pytest.mark.unit
def test_mobile_species_without_lookup_matches_symbols_exactly():
    # "N" is a substring of "Na"; only the "N" site holds the mobile species.
    tracker, _ = _make_tracker(symbols=("N", "Na", "O"), occupations=(0, 0, 1), mobile_species="N")
    assert tracker.n_mobile_ion_specie_site == 1
    assert tracker.mobile_ion_specie_locations.tolist() == [0]


@pytest.mark.unit
def test_tracker_uses_precomputed_nonzero_mobile_state():
    lookup = HopStateLookup(
        mobile_state_by_site=np.array([2, 2, -1], dtype=np.int64),
        vacancy_state_by_site=np.array([1, 1, -1], dtype=np.int64),
    )
    event = types.SimpleNamespace(mobile_site_indices=(0, 1), probability=1.0)
    event.hop_state_codes = tuple(lookup.hop_codes([event.mobile_site_indices])[0].tolist())
    tracker, _ = _make_tracker(occupations=(2, 1, 0), lookup=lookup)

    tracker.update(event=event, dt=0.25)

    assert tracker.mobile_ion_specie_locations.tolist() == [1]
    assert int(np.sum(tracker.hop_counter)) == 1


@pytest.mark.unit
def test_tracker_custom_property_step_interval():
    plan = PropertyPlan(interval=100)
    plan.attach(lambda sim_state, step, sim_time: {"step": step, "sites": len(sim_state.occupations)},
                name="custom", interval=2)
    tracker, state = _make_tracker(plan=plan)
    _sample(tracker, state, range(1, 6), 0.1)

    records = tracker.records("custom")
    assert [record["step"] for record in records] == [2, 4]
    assert records[-1]["value"]["sites"] == 3


@pytest.mark.unit
def test_tracker_applies_property_plan_with_fresh_specs():
    plan = PropertyPlan(interval=3, builtin_enabled={"msd": False})
    plan.attach(lambda sim_state, step, sim_time: step, name="custom")

    tracker, _ = _make_tracker(plan=plan)
    assert tracker._global_interval == 3
    assert tracker._enabled_builtin_properties["msd"] is False
    assert list(tracker._properties) == ["custom"]

    tracker._properties["custom"].last_trigger_time = 99.0
    tracker2, _ = _make_tracker(plan=plan)
    assert tracker2._properties["custom"].last_trigger_time is None


@pytest.mark.unit
def test_tracker_without_a_plan_schedule_samples_once_per_pass():
    tracker, _ = _make_tracker(plan=PropertyPlan())
    assert tracker._global_interval == 100


@pytest.mark.unit
def test_tracker_custom_property_time_interval():
    plan = PropertyPlan(interval=100)
    plan.attach(lambda sim_state, step, sim_time: (step, sim_time), name="time_prop", time_interval=1.0)
    tracker, state = _make_tracker(plan=plan)
    _sample(tracker, state, range(1, 7), 0.4)

    assert [record["step"] for record in tracker.records("time_prop")] == [3, 6]


@pytest.mark.unit
def test_tracker_property_time_interval_ignores_the_run_step_interval():
    # A property with its own time_interval is not also sampled on the run's step schedule.
    plan = PropertyPlan(interval=2)
    plan.attach(lambda sim_state, step, sim_time: step, name="time_prop", time_interval=1.0)
    tracker, state = _make_tracker(plan=plan)
    _sample(tracker, state, range(1, 7), 0.4)

    assert [record["step"] for record in tracker.records("time_prop")] == [3, 6]
    assert len(tracker.series["time"]) == 3   # the transport series keeps the run's schedule


@pytest.mark.unit
def test_tracker_builtin_disable_emits_nan():
    tracker, state = _make_tracker(plan=PropertyPlan(interval=1, builtin_enabled={"msd": False}))
    _sample(tracker, state, [1], 1.0)

    assert np.isnan(tracker.series["msd"][-1])
    assert not np.isnan(tracker.series["time"][-1])


@pytest.mark.unit
def test_tracker_callback_error_handling():
    def bad_callback(sim_state, step, sim_time):
        raise RuntimeError("boom")

    called = {"count": 0}

    def on_error(exc, sim_state, step, sim_time):
        called["count"] += 1
        return True

    plan = PropertyPlan(interval=1)
    plan.attach(bad_callback, name="recoverable", interval=1, on_error=on_error)
    tracker, state = _make_tracker(plan=plan)
    _sample(tracker, state, [1], 1.0)
    assert called["count"] == 1

    plan.attach(bad_callback, name="fatal", interval=1)
    tracker, state = _make_tracker(plan=plan)
    with pytest.raises(CallbackExecutionError):
        _sample(tracker, state, [1], 1.0)


@pytest.mark.unit
def test_tracker_follows_ion_locations_changed_outside():
    tracker, state = _make_tracker()
    event = types.SimpleNamespace(mobile_site_indices=(0, 1))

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
