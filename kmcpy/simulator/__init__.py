"""The kMC engine and its inputs and outputs.

``Simulation`` describes a run (a lattice structure, its events, model and
initial occupation, and ``SimulationSettings``); ``Simulation.run`` returns
the ``Results`` (with a ``Trajectory`` when one was recorded);
``Results.transport()`` gives the transport coefficients with errors as a
``TransportEstimate``.
``SimulationState`` holds the occupation, time and step count while a
simulation runs.
"""

from kmcpy.simulator.settings import SimulationSettings
from kmcpy.simulator.transport import TransportEstimate, TransportSystem
from kmcpy.structure.state import SimulationState

__all__ = [
    "Simulation",
    "SimulationSettings",
    "Results",
    "EnsembleResults",
    "Trajectory",
    "SimulationState",
    "TransportEstimate",
    "TransportSystem",
]


def __getattr__(name):
    # Imported on first use: these import the models, which import this package.
    if name == "Simulation":
        from kmcpy.simulator.simulation import Simulation

        return Simulation
    if name in ("Results", "Trajectory"):
        from kmcpy.simulator import results

        return getattr(results, name)
    if name == "EnsembleResults":
        from kmcpy.simulator.ensemble import EnsembleResults

        return EnsembleResults
    raise AttributeError(f"module 'kmcpy.simulator' has no attribute {name!r}")
