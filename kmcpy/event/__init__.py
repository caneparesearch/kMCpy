"""Events: the hops a simulation can make.

``HopEvents`` generates them for a lattice (``events=`` of a ``Simulation``);
``HopEvent`` is one hop (``Event`` its experimental base class) and
``EventLib`` holds them; ``EventGenerator`` is the engine behind
``HopEvents``; ``event_direction`` tells which way an event can go in a state.
"""

from .base import Event, EventLib, HopEvent
from .generators import EventGenerator, HopEvents
from .hop import event_direction

__all__ = ["Event", "HopEvent", "EventLib", "EventGenerator", "HopEvents", "event_direction"]
