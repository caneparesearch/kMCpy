"""Events: the hops a simulation can make.

``HopEvents`` generates them for a lattice (``events=`` of a ``Simulation``);
``Event``/``EventLib`` hold them; ``EventGenerator`` is the engine behind
``HopEvents``; ``event_direction`` tells which way an event can go in a state.
"""

from .base import Event, EventLib
from .generators import EventGenerator, HopEvents
from .hop import event_direction

__all__ = ["Event", "EventLib", "EventGenerator", "HopEvents", "event_direction"]
