"""The kMC engine and its inputs and outputs.

``Simulation`` describes a run (a lattice structure, its events, model and
initial occupation, and ``SimulationSettings``); ``Simulation.run`` returns
the ``Results`` (with a ``Trajectory`` when one was recorded). ``State``
holds the occupations, time and step count while a simulation runs.
"""

from kmcpy.simulator.settings import SimulationSettings
from kmcpy.simulator.state import State

__all__ = [
    "Simulation",
    "SimulationSettings",
    "Results",
    "Trajectory",
    "State",
]


def __getattr__(name):
    # Imported on first use: these import the models, which import this package.
    if name == "Simulation":
        from kmcpy.simulator.simulation import Simulation

        return Simulation
    if name in ("Results", "Trajectory"):
        from kmcpy.simulator import results

        return getattr(results, name)
    raise AttributeError(f"module 'kmcpy.simulator' has no attribute {name!r}")
