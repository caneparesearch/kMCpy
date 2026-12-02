"""Where a run is now: the occupation, the simulated time and the step count."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping

import numpy as np
from monty.serialization import dumpfn

from kmcpy.io.files import load_raw_data
from kmcpy.structure.occupation import Occupation

if TYPE_CHECKING:
    from kmcpy.event.base import Event
    from kmcpy.structure.lattice_structure import LatticeStructure


class SimulationState:
    """The current ``Occupation`` of a run, its simulated time (s) and step count.

    Models and attached properties receive the state. ``state.occupation``
    is an ``Occupation`` (``state.occupation.counts()``,
    ``state.occupation.as_structure()``); ``state.occupations`` is the same
    list of species indices (one per active site), which rate models read.
    Accepted events change it in place.
    """

    __slots__ = ("occupation", "time", "step")

    def __init__(self, occupation: Occupation, time: float = 0.0, step: int = 0) -> None:
        if not isinstance(occupation, Occupation):
            raise TypeError(
                f"occupation must be an Occupation, not {type(occupation).__name__}; "
                "use Occupation(lattice_structure, values)"
            )
        self.occupation = occupation
        self.time = float(time)
        self.step = int(step)

    @property
    def occupations(self) -> np.ndarray:
        """Species index on each active site (the array held by ``occupation``)."""
        return self.occupation.values

    @occupations.setter
    def occupations(self, values) -> None:
        self.occupation = Occupation(self.occupation.lattice_structure, values)

    @property
    def lattice_structure(self) -> "LatticeStructure":
        return self.occupation.lattice_structure

    def apply_event(self, event: "Event", dt: float) -> None:
        """Swap the hop's two sites and advance the time by ``dt`` and the step by one."""
        values = self.occupation.values
        from_site, to_site = event.mobile_site_indices
        values[from_site], values[to_site] = values[to_site], values[from_site]
        self.time += dt
        self.step += 1

    def copy(self) -> "SimulationState":
        """An independent copy."""
        return SimulationState(self.occupation.copy(), time=self.time, step=self.step)

    def as_dict(self) -> dict[str, Any]:
        return {
            "@module": type(self).__module__,
            "@class": type(self).__name__,
            "occupation": self.occupation.as_dict(),
            "time": self.time,
            "step": self.step,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], lattice_structure: "LatticeStructure") -> "SimulationState":
        """Restore on ``lattice_structure``, which must have the same active sites."""
        return cls(
            Occupation.from_dict(data["occupation"], lattice_structure),
            time=data.get("time", 0.0),
            step=data.get("step", 0),
        )

    def to(self, filename: str | Path) -> None:
        """Write the state to a JSON/YAML file (a checkpoint)."""
        dumpfn(self.as_dict(), str(filename))

    @classmethod
    def from_file(cls, filename: str | Path, lattice_structure: "LatticeStructure") -> "SimulationState":
        """Read a file written by ``to``."""
        return cls.from_dict(load_raw_data(filename), lattice_structure)

    def __eq__(self, other) -> bool:
        return (
            isinstance(other, SimulationState)
            and self.occupation == other.occupation
            and (self.time, self.step) == (other.time, other.step)
        )

    def __repr__(self) -> str:
        return f"SimulationState(time={self.time:.4g} s, step={self.step}, {len(self.occupation)} active sites)"
