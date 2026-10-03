"""One NEB calculation as a plain data record."""

from __future__ import annotations

import os
import warnings
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np
from monty.json import MSONable
from pymatgen.core import Structure

EV_TO_MEV = 1000.0
# Largest relative difference between the endpoint cells: endpoints relaxed
# separately with a free cell differ by a few percent.
ENDPOINT_CELL_TOLERANCE = 0.05
# A dip along the path deeper than this (meV) on both sides is an intermediate minimum.
INTERMEDIATE_MINIMUM_DEPTH = 25.0


@dataclass(eq=False)
class NEBEntry(MSONable):
    """One NEB calculation: the two endpoints and the energy of every image.

    Like pymatgen's ``PDEntry``, an entry is pure data and knows nothing about
    models: which hop it is, and the occupations of a model's local
    environment, are read from ``initial``/``final`` when a model is fitted
    (``CompositeLCEModel.fit``). One list of entries can therefore be reused
    with different models.

    An entry is one hop between neighboring sites. An NEB through an
    intermediate site (e.g. Na2 -> Na1 -> Na2') holds two hops: read each
    half with ``images=(start, end)`` (see :meth:`from_vasp_dir`). An entry
    whose energies have a minimum part-way along warns.

    Args:
        initial: Endpoint structure before the hop (image ``00``). Relaxed
            structures and any supercell are fine.
        final: Endpoint structure after the hop (last image), with the same
            atom order as ``initial``. Its cell may differ by a few percent
            (endpoints relaxed with a free cell).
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
        cells = self.initial.lattice.matrix, self.final.lattice.matrix
        if np.linalg.norm(cells[1] - cells[0]) > ENDPOINT_CELL_TOLERANCE * np.linalg.norm(cells[0]):
            raise ValueError(
                f"NEB entry {self.name!r}: the initial and final cells differ by more than "
                f"{ENDPOINT_CELL_TOLERANCE:.0%}"
            )
        self.data = dict(self.data)
        minima = self.intermediate_minima()
        if minima:
            warnings.warn(
                f"NEB entry {self.name!r} has an energy minimum part-way along the path "
                f"(image {', '.join(map(str, minima))}): it may pass through an "
                "intermediate site, so read each hop separately with images=(start, "
                "end), e.g. images=(0, k) and (k, last).",
                UserWarning,
                stacklevel=3,
            )

    def intermediate_minima(self) -> list[int]:
        """Images (not the endpoints) where the energy dips by more than
        ``INTERMEDIATE_MINIMUM_DEPTH`` meV below a higher image on each side."""
        energies = np.asarray(self.energies) * EV_TO_MEV
        return [
            index
            for index in range(1, len(energies) - 1)
            if energies[index] <= energies[index - 1]
            and energies[index] <= energies[index + 1]
            and energies[:index].max() - energies[index] > INTERMEDIATE_MINIMUM_DEPTH
            and energies[index + 1:].max() - energies[index] > INTERMEDIATE_MINIMUM_DEPTH
        ]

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
    def from_neb_analysis(
        cls,
        neb,
        name: str = "",
        data: Mapping[str, Any] | None = None,
        images: tuple[int, int] | None = None,
    ) -> "NEBEntry":
        """Create an entry from a pymatgen ``NEBAnalysis``.

        ``images=(start, end)`` takes only that part of the path: image
        ``start`` is the initial and image ``end`` the final structure, e.g.
        one hop of a path through an intermediate site.
        """
        last = len(neb.structures) - 1
        start, end = (0, last) if images is None else (int(images[0]), int(images[1]))
        if not 0 <= start < end <= last:
            raise ValueError(f"images must be (start, end) with 0 <= start < end <= {last}; got {images}")
        metadata = dict(data or {})
        if images is not None:
            metadata["images"] = [start, end]
        return cls(
            neb.structures[start],
            neb.structures[end],
            list(neb.energies[start:end + 1]),
            name=name,
            data=metadata,
        )

    @classmethod
    def from_vasp_dir(
        cls,
        path: str | os.PathLike[str],
        relaxation_dirs: tuple[str, str] | None = None,
        name: str | None = None,
        data: Mapping[str, Any] | None = None,
        images: tuple[int, int] | None = None,
    ) -> "NEBEntry":
        """Read a VASP NEB folder (``00``, ``01``, ..., each with an OUTCAR).

        Uses pymatgen's ``NEBAnalysis.from_dir``: endpoint energies are read
        from the OUTCARs in the first and last image folders, or from
        ``relaxation_dirs`` (``(initial_dir, final_dir)``) when the endpoint
        relaxations live elsewhere. ``images=(start, end)`` reads one hop of
        a path through an intermediate site; the default name then ends in
        ``[start-end]``.
        """
        from pymatgen.analysis.transition_state import NEBAnalysis

        neb = NEBAnalysis.from_dir(str(path), relaxation_dirs=relaxation_dirs)
        metadata = {"source": str(path), **dict(data or {})}
        if name is None:
            name = str(path) if images is None else f"{path}[{images[0]}-{images[1]}]"
        return cls.from_neb_analysis(neb, name=name, data=metadata, images=images)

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
