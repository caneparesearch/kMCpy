"""Tests for SimulationState."""

import pytest

from kmcpy.event import HopEvent
from kmcpy.structure.state import SimulationState
from kmcpy.structure import Occupation
from tests.helpers import line_lattice, make_state


@pytest.mark.unit
def test_state_holds_an_occupation_and_its_list():
    state = make_state([0, 1, 0])
    assert isinstance(state.occupation, Occupation)
    assert state.occupations is state.occupation.values
    assert state.occupation.counts() == {"Li": 2, "X": 1}
    with pytest.raises(TypeError, match="must be an Occupation"):
        SimulationState([0, 1, 0])


@pytest.mark.unit
def test_apply_event_swaps_endpoints_and_advances_counters():
    state = make_state([0, 1, 0])
    state.apply_event(HopEvent(mobile_site_indices=(0, 1), local_site_indices=(2,)), dt=0.5)

    assert state.occupations.tolist() == [1, 0, 0]
    assert state.occupation.species == ["X", "Li", "Li"]
    assert state.time == 0.5
    assert state.step == 1


@pytest.mark.unit
def test_copy_does_not_share_occupations():
    state = make_state([0, 1], time=1.0, step=3)
    copy = state.copy()

    copy.occupations[1] = 0
    assert state.occupations.tolist() == [0, 1]
    assert (copy.time, copy.step) == (1.0, 3)
    assert copy.lattice_structure is state.lattice_structure


@pytest.mark.unit
def test_setting_occupations_checks_the_values():
    state = make_state([0, 1])
    state.occupations = [1, 0]
    assert state.occupation.species == ["X", "Li"]
    with pytest.raises(ValueError, match="allows states 0..1"):
        state.occupations = [0, 2]


@pytest.mark.unit
def test_dict_and_file_round_trip(tmp_path):
    state = make_state([1, 0, 2], time=2.5, step=4)

    assert SimulationState.from_dict(state.as_dict(), state.lattice_structure) == state
    state.to(tmp_path / "state.json")
    assert SimulationState.from_file(tmp_path / "state.json", state.lattice_structure) == state
    # The state file is also an initial occupation.
    assert Occupation.from_file(tmp_path / "state.json", state.lattice_structure) == state.occupation

    with pytest.raises(ValueError, match="different active sites"):
        SimulationState.from_dict(state.as_dict(), line_lattice(3, 4))
