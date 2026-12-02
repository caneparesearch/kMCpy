"""Which species sits on each active site of a lattice."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping, Sequence

import numpy as np
from pymatgen.core import Structure

from kmcpy.structure.species import is_vacancy_species, normalize_species, species_label

if TYPE_CHECKING:
    from kmcpy.structure.lattice_structure import LatticeStructure


class Occupation:
    """One configuration of a lattice: the state of every active site.

    ``values`` is an array (``int8``) with one state index per active site
    of ``lattice_structure`` (the simulated cell): index ``i`` is the
    ``i``-th allowed species of that site, e.g. ``0`` = Na and ``1`` = vacancy for a site allowing
    ``["Na", "X"]``. Fixed sites are not included.

    Create one with ``random`` or ``from_structure``, from values
    (``Occupation(lattice, [0, 1, ...])``), or from an input-file entry or
    initial-state file (``from_dict``, ``from_file``); pass it as a
    simulation's ``occupation``. Values of the full structure (fixed sites
    included) are accepted too and reduced to the active sites.
    """

    def __init__(self, lattice_structure: "LatticeStructure", values: Sequence[int]):
        order = lattice_structure.active_site_order
        values = _integer_array(values)
        if len(values) == order.original_site_count and len(values) != order.active_site_count:
            values = values[order.active_to_original]
        if len(values) != order.active_site_count:
            raise ValueError(
                f"Expected {order.active_site_count} occupation values (one per active site) or "
                f"{order.original_site_count} (one per site), got {len(values)}"
            )
        counts = _state_counts(order)
        rows = values.reshape(len(counts), order.n_cells)
        for position, count in enumerate(counts):
            bad = np.flatnonzero((rows[position] < 0) | (rows[position] >= count))
            if len(bad):
                site = position * order.n_cells + int(bad[0])
                raise ValueError(f"Active site {site} allows states 0..{count - 1}, got {int(values[site])}")
        self.lattice_structure = lattice_structure
        self.values = values.astype(occupation_dtype(max(counts, default=1)))

    @classmethod
    def random(
        cls,
        lattice_structure: "LatticeStructure",
        fractions: Mapping[str, float],
        seed: int | None = None,
    ) -> "Occupation":
        """Random occupation with given species fractions.

        Each ``species: fraction`` puts ``species`` on that fraction (rounded)
        of the active sites that allow it, chosen at random among the sites
        no earlier entry took. The remaining sites get their first allowed
        species that is not listed (e.g. the vacancy when only ``"Na"`` and
        ``"K"`` are given); sites whose allowed species are all listed (left
        over from rounding) get the listed species furthest below its target.
        Sites not covered by any entry keep their first allowed species. Use
        ``"X"`` (or ``"Va"``) for vacancies.

        Example: ``Occupation.random(lattice, {"Na": 0.75, "P": 0.5}, seed=1)``
        fills 75% of the Na/vacancy sites with Na and half of the Si/P sites
        with P; on Na/K/vacancy sites, ``{"Na": 0.5, "K": 0.25}`` gives 50% Na,
        25% K and 25% vacancies.
        """
        order = lattice_structure.active_site_order
        unit_states = _unit_states(order)
        n_cells = order.n_cells
        rng = np.random.default_rng(seed)
        tokens = {}
        for species, fraction in fractions.items():
            if not 0.0 <= float(fraction) <= 1.0:
                raise ValueError(f"Fraction for {species!r} must be between 0 and 1")
            tokens[species_label(normalize_species(species))] = (species, float(fraction))
        # Active site ``position * n_cells + cell`` is row ``position``, column ``cell``.
        values = np.full((len(unit_states), n_cells), -1, dtype=np.int64)
        shortfall = {}
        for token, (species, fraction) in tokens.items():
            positions = [position for position, states in enumerate(unit_states) if token in states]
            if not positions:
                raise ValueError(f"No active site allows species {species!r}")
            n_sites = len(positions) * n_cells
            count = round(fraction * n_sites)
            free = np.concatenate(
                [position * n_cells + np.flatnonzero(values[position] < 0) for position in positions]
            )
            if count > len(free):
                raise ValueError(
                    f"Fraction for {species!r} needs {count} sites, but only {len(free)} of the "
                    f"{n_sites} sites allowing it are left; the fractions add up to more than 1"
                )
            chosen = rng.choice(free, size=count, replace=False)
            state_of_position = np.array([states.index(token) if token in states else -1 for states in unit_states])
            values.flat[chosen] = state_of_position[chosen // n_cells]
            shortfall[token] = fraction * n_sites - count
        for position, states in enumerate(unit_states):
            row = values[position]
            unlisted = [state for state, label in enumerate(states) if label not in tokens]
            if unlisted:
                row[row < 0] = unlisted[0]
                continue
            for cell in np.flatnonzero(row < 0).tolist():
                token = max(states, key=lambda label: shortfall[label])
                shortfall[token] -= 1
                row[cell] = states.index(token)
        return cls(lattice_structure, values.ravel())

    @classmethod
    def from_structure(
        cls, lattice_structure: "LatticeStructure", structure: Structure, tol: float | None = None
    ) -> "Occupation":
        """Read an ordered structure of the simulated cell, e.g. a relaxed one.

        ``structure`` has the cell of ``lattice_structure`` (lattice vectors
        within 5%, so a strained cell is fine), all its fixed atoms, and one atom
        within ``tol`` Angstrom (default 1) of each occupied active site;
        vacancies are left out. Atom order does not matter. Raises
        ``ValueError`` instead of guessing when an atom is not on a site that
        allows it (for example a structure shifted against the cell), two atoms
        share a site, or a fixed atom is missing.
        """
        order = lattice_structure.active_site_order
        site_of_atom = order.sites_of_atoms(structure, tol=tol)
        missing = sorted(set(order.fixed_original_indices) - set(site_of_atom.tolist()))
        if missing:
            raise ValueError(
                f"{len(missing)} fixed site(s) of the cell have no atom, e.g. site {missing[0]}; "
                "give the whole structure, not only the mobile atoms."
            )
        unit_states = _unit_states(order)
        active_of = np.full(order.original_site_count, -1, dtype=np.int64)
        active_of[order.active_to_original] = np.arange(order.active_site_count)
        values = np.full(order.active_site_count, -1, dtype=np.int64)
        for atom, active in zip(structure, active_of[site_of_atom].tolist()):
            if active >= 0:
                values[active] = unit_states[active // order.n_cells].index(species_label(atom.specie))
        for site in np.flatnonzero(values < 0).tolist():
            states = unit_states[site // order.n_cells]
            if "X" not in states:
                raise ValueError(f"Active site {site} ({'/'.join(states)}) has no atom and no vacancy state")
            values[site] = states.index("X")
        return cls(lattice_structure, values)

    @property
    def species(self) -> list[str]:
        """Species label on each active site (``"X"`` for a vacancy)."""
        order = self.lattice_structure.active_site_order
        rows = self.values.reshape(-1, order.n_cells)
        return [label for states, row in zip(_unit_states(order), rows) for label in np.asarray(states)[row].tolist()]

    def counts(self) -> dict[str, int]:
        """Number of active sites holding each species, e.g. ``{"Na": 21, "X": 7}``."""
        order = self.lattice_structure.active_site_order
        counts: Counter = Counter()
        for states, row in zip(_unit_states(order), self.values.reshape(-1, order.n_cells)):
            for state, count in enumerate(np.bincount(row, minlength=len(states)).tolist()):
                if count:
                    counts[states[state]] += count
        return dict(counts)

    def as_structure(self) -> Structure:
        """This configuration as an ordered pymatgen ``Structure`` (vacancies left out).

        Sites are in the order of ``LatticeStructure.as_structure``; the
        reverse is ``from_structure``.
        """
        order = self.lattice_structure.active_site_order
        structure = order.full_structure()
        vacancies = []
        for original, label in zip(order.active_to_original, self.species):
            if is_vacancy_species(label):
                vacancies.append(original)
                continue
            template_specie = structure[original].specie
            # Keep the template species (with its oxidation state) for its own label.
            specie = template_specie if label == species_label(template_specie) else normalize_species(label)
            structure.replace(original, specie, properties=structure[original].properties)
        structure.remove_sites(vacancies)
        return structure

    def copy(self) -> "Occupation":
        """An independent copy on the same lattice structure."""
        copy = object.__new__(Occupation)
        copy.lattice_structure = self.lattice_structure
        copy.values = self.values.copy()
        return copy

    def as_dict(self) -> dict[str, Any]:
        """Values and the fingerprint of the lattice's active sites."""
        return {
            "@module": self.__class__.__module__,
            "@class": self.__class__.__name__,
            "values": self.values.tolist(),
            "active_site_fingerprint": self.lattice_structure.active_site_order.fingerprint,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any], lattice_structure: "LatticeStructure") -> "Occupation":
        """An occupation on ``lattice_structure`` from ``as_dict`` or an input-file entry.

        Accepted forms:

        - ``{"values": [...]}`` (``as_dict``; its active-site fingerprint
          must match), or ``{"occupations": [...]}``;
        - ``{"type": "random", "fractions": {"Na": 0.75}, "seed": 1}``
          (``random``);
        - ``{"structure": <Structure.as_dict()>}`` (``from_structure``);
        - an initial-state file's ``{"occupation": [...]}``.
        """
        d = {key: value for key, value in d.items() if not str(key).startswith("@")}
        kind = d.pop("type", None)
        if kind is not None:
            if kind != "random":
                raise ValueError(f"Unknown occupation type {kind!r}; the only type is 'random'")
            unknown = sorted(set(d) - {"fractions", "seed"})
            if unknown or "fractions" not in d:
                raise ValueError(f"A random occupation takes fractions and seed, got {sorted(d)}")
            return cls.random(lattice_structure, d["fractions"], seed=d.get("seed"))
        if set(d) == {"structure"}:
            structure = d["structure"]
            if not isinstance(structure, Structure):
                structure = Structure.from_dict(structure)
            return cls.from_structure(lattice_structure, structure)
        fingerprint = d.pop("active_site_fingerprint", None)
        if fingerprint and not lattice_structure.active_site_order.matches_fingerprint(fingerprint):
            raise ValueError("This occupation belongs to a lattice with different active sites")
        for key in ("values", "occupations", "occupation"):
            if key in d:
                values = d[key]
                if isinstance(values, Mapping):  # a SimulationState's {"occupation": {"values": ...}}
                    return cls.from_dict(values, lattice_structure)
                return cls(lattice_structure, values)
        raise ValueError(
            f"Cannot read an occupation from keys {sorted(d)}: expected values, type: random, "
            "structure, or occupation"
        )

    @classmethod
    def from_file(cls, filename: str | Path, lattice_structure: "LatticeStructure") -> "Occupation":
        """Read an initial-state file (JSON/YAML; any form ``from_dict`` accepts).

        kMCpy initial-state files hold ``{"occupation": [...]}`` with one
        species index per site of the supercell or per active site; a
        ``SimulationState`` file works too.
        """
        from kmcpy.io.files import load_raw_data

        data = load_raw_data(filename)
        if not isinstance(data, Mapping):
            if isinstance(data, Sequence):
                return cls(lattice_structure, data)
            raise ValueError(f"{filename} does not hold an occupation")
        return cls.from_dict(data, lattice_structure)

    def __len__(self) -> int:
        return len(self.values)

    def __iter__(self):
        return iter(self.values.tolist())

    def __getitem__(self, index):
        return self.values[index]

    def __eq__(self, other) -> bool:
        return (
            isinstance(other, Occupation)
            and np.array_equal(self.values, other.values)
            and self.lattice_structure.active_site_order.fingerprint
            == other.lattice_structure.active_site_order.fingerprint
        )

    def __repr__(self) -> str:
        counts = ", ".join(f"{label}: {count}" for label, count in sorted(self.counts().items()))
        return f"Occupation({len(self)} active sites; {counts})"


def occupation_dtype(n_states: int) -> type:
    """The smallest integer type for state indices ``0..n_states-1`` (``int8`` up to 127 states)."""
    return np.int8 if n_states <= 127 else np.int16 if n_states <= 32767 else np.int32


def _unit_states(order) -> list[tuple[str, ...]]:
    """Allowed species of each active unit-cell site, in active-site order."""
    allowed = order.allowed_species_by_primitive_site
    return [tuple(allowed[unit]) for unit in order.primitive_active_indices]


def _state_counts(order) -> list[int]:
    return [len(states) for states in _unit_states(order)]


def _integer_array(values) -> np.ndarray:
    """``values`` as a 1-D ``int64`` array; floats must be whole numbers."""
    array = np.asarray(values)
    if array.ndim != 1:
        raise ValueError(f"Occupation values must be a flat sequence, got shape {array.shape}")
    if array.dtype.kind in "iub":
        return array.astype(np.int64, copy=False)
    try:
        converted = array.astype(np.int64)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Occupation values must be integers: {error}") from None
    if not np.array_equal(converted, array.astype(float)):
        raise ValueError("Occupation values must be whole numbers")
    return converted
