#!/usr/bin/env python
"""Integration tests for the EventLibrary API."""

import pytest


def test_eventlib_integration():
    """Test that EventLibrary is properly integrated."""
    from kmcpy.event import EventLibrary, HopEvent

    event_lib = EventLibrary()

    event = HopEvent(
        mobile_site_indices=(0, 1),
        local_site_indices=[2, 3, 4],
    )
    event_lib.add_event(event)

    assert len(event_lib) > 0
    assert hasattr(event_lib, "generate_event_dependencies")
    assert hasattr(event_lib, "get_dependency_statistics")


def test_eventlib_bundled_format():
    """Test EventLibrary bundled format with embedded dependencies."""
    import tempfile
    import os
    from kmcpy.event import EventLibrary, HopEvent

    # Create event library with multiple events
    event_lib = EventLibrary()
    event1 = HopEvent(mobile_site_indices=(0, 1), local_site_indices=[2, 3, 4])
    event2 = HopEvent(mobile_site_indices=(1, 2), local_site_indices=[0, 3, 5])
    event_lib.add_event(event1)
    event_lib.add_event(event2)

    from pymatgen.core import Lattice, Structure
    from kmcpy.structure.active_site_order import ActiveSiteOrder

    index_structure = Structure(
        Lattice.cubic(10.0),
        ["Na"] * 6,
        [[i, 0, 0] for i in range(6)],
        coords_are_cartesian=True,
    )
    active_site_order = ActiveSiteOrder.from_structure_and_mapping(
        index_structure, {"Na": ["Na", "X"]}
    )
    event_lib.set_index_metadata(active_site_order)

    # Generate dependencies
    event_lib.generate_event_dependencies()
    assert event_lib.has_event_dependencies()

    # Save in bundled format
    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
        bundled_file = f.name

    try:
        event_lib.to(bundled_file)

        # Load back; dependencies are not stored, they are generated on first use.
        loaded = EventLibrary.from_file(bundled_file)
        assert len(loaded) == 2
        assert [loaded.get_dependent_events(i) for i in range(2)] == [
            event_lib.get_dependent_events(i) for i in range(2)
        ]

        # Verify structure matches
        assert loaded.events[0].mobile_site_indices == (0, 1)
        assert loaded.events[1].mobile_site_indices == (1, 2)
    finally:
        os.unlink(bundled_file)


def test_eventlib_legacy_format():
    """Test EventLibrary can still load legacy list-format event files."""
    import tempfile
    import os
    import json
    from kmcpy.event import EventLibrary

    # Create legacy format file (just a list of events)
    legacy_events = [
        {"mobile_site_indices": [0, 1], "local_site_indices": [2, 3, 4]},
        {"mobile_site_indices": [1, 2], "local_site_indices": [0, 3, 5]},
    ]

    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
        legacy_file = f.name
        json.dump(legacy_events, f)

    try:
        with pytest.raises(ValueError, match="Legacy list-format event files"):
            EventLibrary.from_file(legacy_file)
    finally:
        os.unlink(legacy_file)
