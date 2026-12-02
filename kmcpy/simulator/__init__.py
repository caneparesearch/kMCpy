"""The kMC engine and its inputs and outputs.

``Simulation`` assembles a run from a lattice and its events, model, and
state (``kmcpy.Simulation``); ``KMC`` is the engine it builds.
``Configuration`` (with ``SystemConfig`` and ``RuntimeConfig``) is the flat
input format and ``run(config)`` runs it in one call; ``State`` holds the
occupations, time, and step count; ``Tracker`` records the results.
"""

from kmcpy.simulator.config import Configuration, RuntimeConfig, SystemConfig
from kmcpy.simulator.state import State

__all__ = [
    "Simulation",
    "KMC",
    "Tracker",
    "run",
    "Configuration",
    "SystemConfig",
    "RuntimeConfig",
    "State",
]


def __getattr__(name):
    # Imported on first use: these import the models, which import this package.
    if name == "Simulation":
        from kmcpy.simulator.simulation import Simulation

        return Simulation
    if name == "KMC":
        from kmcpy.simulator.kmc import KMC

        return KMC
    if name == "Tracker":
        from kmcpy.simulator.tracker import Tracker

        return Tracker
    if name == "run":
        from kmcpy.simulator.kmc import run

        return run
    raise AttributeError(f"module 'kmcpy.simulator' has no attribute {name!r}")
