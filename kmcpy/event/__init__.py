"""Events: the hops a simulation can make.

``HopEvents`` generates them for a lattice (``events=`` of a ``Simulation``);
``Event``/``EventLib`` hold them; ``EventGenerator`` is the engine behind
``HopEvents``; ``event_direction`` tells which way an event can go in a state.
"""

from .base import Event, EventLib
from .generators import EventGenerator, HopEvents
from .hop import event_direction

__all__ = ["Event", "EventLib", "EventGenerator", "HopEvents", "event_direction"]

_MOVED = {"HopStateLookup", "INVALID_STATE", "endpoint_direction_from_codes"}


def __getattr__(name):
    if name in _MOVED:
        import warnings

        from . import hop

        warnings.warn(
            f"kmcpy.event.{name} is internal; import it from kmcpy.event.hop.",
            DeprecationWarning,
            stacklevel=2,
        )
        return getattr(hop, name)
    raise AttributeError(f"module 'kmcpy.event' has no attribute {name!r}")
