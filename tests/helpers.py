"""Small objects shared by tests."""

from functools import lru_cache

from pymatgen.core import Lattice, Structure

from kmcpy.simulator.state import SimulationState
from kmcpy.structure import LatticeStructure, Occupation

_SPECIES = ("Li", "Na", "K", "Rb", "Cs", "Fr")


@lru_cache(maxsize=None)
def line_lattice(n_sites: int, n_states: int = 2) -> LatticeStructure:
    """``n_sites`` active sites in a row, each allowing ``n_states`` species (the last is a vacancy)."""
    if not 2 <= n_states <= len(_SPECIES) + 1:
        raise ValueError(f"n_states must be 2..{len(_SPECIES) + 1}")
    structure = Structure(
        Lattice.orthorhombic(3.0 * n_sites, 10.0, 10.0),
        ["Li"] * n_sites,
        [[index / n_sites, 0.0, 0.0] for index in range(n_sites)],
    )
    return LatticeStructure(structure, {"Li": [*_SPECIES[: n_states - 1], "X"]})


def make_state(values, time: float = 0.0, step: int = 0) -> SimulationState:
    """A state with these species indices on a ``line_lattice`` with just enough states per site."""
    values = [int(value) for value in values]
    n_states = max(2, max(values, default=0) + 1)
    return SimulationState(Occupation(line_lattice(len(values), n_states), values), time=time, step=step)
