from pathlib import Path
import types

import numpy as np
from pymatgen.core import Lattice, Structure

from kmcpy.event import EventLibrary, HopEvent
from kmcpy.event.hop import (
    HopStateLookup,
    endpoint_direction_from_codes,
    event_direction,
)
from kmcpy.structure.active_site_order import ActiveSiteOrder


def test_endpoint_direction_uses_precomputed_state_codes():
    codes = (2, 1, 1, 2)

    assert endpoint_direction_from_codes(2, 1, codes) == 1
    assert endpoint_direction_from_codes(1, 2, codes) == -1
    assert endpoint_direction_from_codes(0, 1, codes) == 0
    assert endpoint_direction_from_codes(2, 0, codes) == 0


def test_event_direction_defaults_to_binary_state_indices():
    event = HopEvent(mobile_site_indices=(0, 1), local_site_indices=())

    assert event_direction([0, 1], event) == 1
    assert event_direction([1, 0], event) == -1
    assert event_direction([0, 0], event) == 0


def test_hop_state_lookup_annotates_multistate_mobile_sites():
    lattice = Lattice.cubic(4.0)
    structure = Structure(
        lattice,
        ["Na", "Na"],
        [[0, 0, 0], [0.5, 0.5, 0.5]],
    )
    active_site_order = ActiveSiteOrder.from_structure_and_mapping(
        structure,
        {"Na": ["Mg", "X", "Na"]},
    )
    lookup = HopStateLookup.from_active_site_order(active_site_order, "Na")
    event = HopEvent(mobile_site_indices=(0, 1), local_site_indices=())

    event.hop_state_codes = tuple(lookup.hop_codes([event.mobile_site_indices])[0].tolist())

    assert event.hop_state_codes == (2, 1, 1, 2)
    assert event_direction([2, 1], event) == 1
    assert event_direction([1, 2], event) == -1
    assert event_direction([0, 1], event) == 0


def test_hop_state_lookup_annotates_event_libraries():
    event_lib = EventLibrary()
    event_lib.add_event(HopEvent(mobile_site_indices=(0, 1), local_site_indices=()))
    event_lib.add_event(HopEvent(mobile_site_indices=(1, 0), local_site_indices=()))
    lookup = HopStateLookup(
        mobile_state_by_site=np.array([2, 2], dtype=np.int64),
        vacancy_state_by_site=np.array([1, 1], dtype=np.int64),
    )

    lookup.annotate_event_lib(event_lib)

    assert event_lib.events[0].hop_state_codes == (2, 1, 1, 2)
    assert event_lib.events[1].hop_state_codes == (2, 1, 1, 2)


def test_hop_state_lookup_marks_non_mobile_endpoints_unavailable():
    event = types.SimpleNamespace(mobile_site_indices=(0, 1))
    lookup = HopStateLookup(
        mobile_state_by_site=np.array([-1, 2], dtype=np.int64),
        vacancy_state_by_site=np.array([1, 1], dtype=np.int64),
    )

    event.hop_state_codes = tuple(lookup.hop_codes([event.mobile_site_indices])[0].tolist())

    assert event_direction([0, 1], event) == 0


def test_event_files_from_before_0_5_load(tmp_path):
    from monty.serialization import loadfn

    data = loadfn(Path(__file__).parent / "files" / "input" / "events.json", cls=None)
    first = data["events"][0]
    assert "mobile_ion_indices" in first and "mobile_site_indices" not in first
    event = HopEvent.from_dict(first)
    assert event.mobile_site_indices == tuple(first["mobile_ion_indices"])
    assert event.local_site_indices == tuple(first["local_env_indices"])
    assert set(event.as_dict()) == {"mobile_site_indices", "local_site_indices"}
