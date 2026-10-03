"""One NEB calculation as a plain data record."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np
from monty.json import MSONable
from pymatgen.core import Structure

EV_TO_MEV = 1000.0


@dataclass(eq=False)
class NEBEntry(MSONable):
    """One NEB calculation: the two endpoints and the energy of every image.

    Like pymatgen's ``PDEntry``, an entry is pure data and knows nothing about
    models: which hop it is, and the occupations of a model's local
    environment, are read from ``initial``/``final`` when a model is fitted
    (``CompositeLCEModel.fit``). One list of entries can therefore be reused
    with different models.

    Args:
        initial: Endpoint structure before the hop (image ``00``). Relaxed
            structures and any supercell are fine.
        final: Endpoint structure after the hop (last image), with the same
            cell and atom order as ``initial``.
        energies: Total energy of every image in eV, from ``initial`` to
            ``final``. Three values (initial, transition state, final) are
            enough.
        name: Label used in fit reports, ``weights``, and ``exclude``.
        data: Free-form metadata (source folder, functional, notes, ...).
    """

    initial: Structure
    final: Structure
    energies: Sequence[float]
    name: str = ""
    data: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        self.energies = [float(energy) for energy in self.energies]
        if len(self.energies) < 2:
            raise ValueError("NEBEntry needs the energies of at least the two endpoints")
        if len(self.initial) != len(self.final) or [
            site.species for site in self.initial
        ] != [site.species for site in self.final]:
            raise ValueError(
                f"NEB entry {self.name!r}: initial and final structures must have "
                "the same atoms in the same order"
            )
        if not np.allclose(self.initial.lattice.matrix, self.final.lattice.matrix, atol=1e-3):
            raise ValueError(f"NEB entry {self.name!r}: initial and final cells differ")
        self.data = dict(self.data)

    @property
    def e_kra(self) -> float:
        """Kinetically resolved activation barrier E_ts - (E_initial + E_final) / 2, in meV."""
        e_ts = max(self.energies)
        return (e_ts - (self.energies[0] + self.energies[-1]) / 2) * EV_TO_MEV

    @property
    def delta_e(self) -> float:
        """Energy change of the hop, E_final - E_initial, in meV."""
        return (self.energies[-1] - self.energies[0]) * EV_TO_MEV

    @property
    def barrier(self) -> float:
        """Forward barrier E_ts - E_initial, in meV."""
        return (max(self.energies) - self.energies[0]) * EV_TO_MEV

    @property
    def moving_site(self) -> int:
        """Index of the hopping atom: the atom that moves most between the endpoints."""
        return int(np.argmax(self.displacements()))

    def displacements(self) -> np.ndarray:
        """Distance (Angstrom) each atom moves from ``initial`` to ``final``, minimum image."""
        delta = self.final.frac_coords - self.initial.frac_coords
        delta -= np.round(delta)
        return np.linalg.norm(self.initial.lattice.get_cartesian_coords(delta), axis=1)

    def reversed(self) -> "NEBEntry":
        """The same calculation read from ``final`` to ``initial``."""
        return NEBEntry(
            self.final, self.initial, self.energies[::-1], name=self.name, data=self.data
        )

    @classmethod
    def from_neb_analysis(cls, neb, name: str = "", data: Mapping[str, Any] | None = None) -> "NEBEntry":
        """Create an entry from a pymatgen ``NEBAnalysis``."""
        return cls(
            neb.structures[0],
            neb.structures[-1],
            list(neb.energies),
            name=name,
            data=dict(data or {}),
        )

    @classmethod
    def from_vasp_dir(
        cls,
        path: str | os.PathLike[str],
        relaxation_dirs: tuple[str, str] | None = None,
        name: str | None = None,
        data: Mapping[str, Any] | None = None,
    ) -> "NEBEntry":
        """Read a VASP NEB folder (``00``, ``01``, ..., each with an OUTCAR).

        Uses pymatgen's ``NEBAnalysis.from_dir``: endpoint energies are read
        from the OUTCARs in the first and last image folders, or from
        ``relaxation_dirs`` (``(initial_dir, final_dir)``) when the endpoint
        relaxations live elsewhere.
        """
        from pymatgen.analysis.transition_state import NEBAnalysis

        neb = NEBAnalysis.from_dir(str(path), relaxation_dirs=relaxation_dirs)
        metadata = {"source": str(path), **dict(data or {})}
        return cls.from_neb_analysis(neb, name=str(path) if name is None else name, data=metadata)

    def as_dict(self) -> dict[str, Any]:
        return {
            "@module": self.__class__.__module__,
            "@class": self.__class__.__name__,
            "name": self.name,
            "initial": self.initial.as_dict(),
            "final": self.final.as_dict(),
            "energies": list(self.energies),
            "data": self.data,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "NEBEntry":
        return cls(
            Structure.from_dict(d["initial"]),
            Structure.from_dict(d["final"]),
            d["energies"],
            name=d.get("name", ""),
            data=d.get("data") or {},
        )

    def __repr__(self) -> str:
        return (
            f"NEBEntry({self.name!r}, {self.initial.composition.reduced_formula}, "
            f"E_KRA={self.e_kra:.1f} meV, dE={self.delta_e:.1f} meV)"
        )
