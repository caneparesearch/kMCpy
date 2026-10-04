"""Deprecated: moved to ``kmcpy.simulator.simulation`` (``HopEvents`` to ``kmcpy.event``)."""

import warnings

from kmcpy.event import HopEvents
from kmcpy.simulator.simulation import (
    EVENT_SOURCES,
    SIMULATION_SECTIONS,
    STATE_BUILDERS,
    RandomOccupation,
    Simulation,
    is_simulation_input,
    register_event_source,
    register_state_builder,
    validate_simulation_input,
)

warnings.warn(
    "kmcpy.simulation moved to kmcpy.simulator.simulation (HopEvents to kmcpy.event).",
    DeprecationWarning,
    stacklevel=2,
)

__all__ = [
    "EVENT_SOURCES",
    "SIMULATION_SECTIONS",
    "STATE_BUILDERS",
    "HopEvents",
    "RandomOccupation",
    "Simulation",
    "is_simulation_input",
    "register_event_source",
    "register_state_builder",
    "validate_simulation_input",
]
