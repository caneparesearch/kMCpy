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

    ``values`` holds one state index per active site of ``lattice_structure``
    (the simulated cell): index ``i`` is the ``i``-th allowed species of that
    site, e.g. ``0`` = Na and ``1`` = vacancy for a site allowing
    ``["Na", "X"]``. Fixed sites are not included.

    Create one with ``random`` or ``from_structure``, from values
    (``Occupation(lattice, [0, 1, ...])``), or from an input-file entry or
    initial-state file (``from_dict``, ``from_file``); pass it as a
    simulation's ``occupation``. Values of the full structure (fixed sites
    included) are accepted too and reduced to the active sites.
    """

    def __init__(self, lattice_structure: "LatticeStructure", values: Sequence[int]):
        order = lattice_structure.active_site_order
        allowed = order.allowed_species_by_active_site
        values = [int(value) for value in values]
        if len(values) == order.original_site_count and len(values) != len(allowed):
            values = [values[index] for index in order.active_to_original]
        if len(values) != len(allowed):
            raise ValueError(
                f"Expected {len(allowed)} occupation values (one per active site) or "
                f"{order.original_site_count} (one per site), got {len(values)}"
            )
        for site, (value, states) in enumerate(zip(values, allowed)):
            if not 0 <= value < len(states):
                raise ValueError(f"Active site {site} allows states 0..{len(states) - 1}, got {value}")
        self.lattice_structure = lattice_structure
        self.values = values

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
        allowed = lattice_structure.active_site_order.allowed_species_by_active_site
        rng = np.random.default_rng(seed)
        tokens = {}
        for species, fraction in fractions.items():
            if not 0.0 <= float(fraction) <= 1.0:
                raise ValueError(f"Fraction for {species!r} must be between 0 and 1")
            tokens[species_label(normalize_species(species))] = (species, float(fraction))
        values: list[int | None] = [None] * len(allowed)
        shortfall = {}
        for token, (species, fraction) in tokens.items():
            sites = [index for index, states in enumerate(allowed) if token in states]
            if not sites:
                raise ValueError(f"No active site allows species {species!r}")
            count = round(fraction * len(sites))
            free = [index for index in sites if values[index] is None]
            if count > len(free):
                raise ValueError(
                    f"Fraction for {species!r} needs {count} sites, but only {len(free)} of the "
                    f"{len(sites)} sites allowing it are left; the fractions add up to more than 1"
                )
            for index in rng.choice(free, size=count, replace=False).tolist():
                values[index] = allowed[index].index(token)
            shortfall[token] = fraction * len(sites) - count
        for index, value in enumerate(values):
            if value is not None:
                continue
            states = allowed[index]
            unlisted = [state for state, label in enumerate(states) if label not in tokens]
            if unlisted:
                values[index] = unlisted[0]
            else:
                token = max(states, key=lambda label: shortfall[label])
                shortfall[token] -= 1
                values[index] = states.index(token)
        return cls(lattice_structure, values)

    @classmethod
    def from_structure(
        cls,
        lattice_structure: "LatticeStructure",
        structure: Structure,
        tol: float | None = None,
        align: bool = False,
    ) -> "Occupation":
        """Read an ordered structure of the simulated cell, e.g. a relaxed one.

        ``structure`` has the cell of ``lattice_structure`` (lattice vectors
        within 5%, so a strained cell is fine), all its fixed atoms, and one atom
        within ``tol`` Angstrom (default 1) of each occupied active site;
        vacancies are left out. Atom order does not matter. Raises
        ``ValueError`` instead of guessing when an atom is not on a site that
        allows it (for example a structure shifted against the cell), two atoms
        share a site, or a fixed atom is missing.

        With ``align=True`` the structure may also be shifted, turned, or
        written in another cell with the same periodicity (e.g. a
        Monte Carlo snapshot from smol or CLEASE, or a cell reduced by a
        structure tool): it is first placed on the lattice with
        ``kmcpy.structure.alignment.CellAlignment`` and then mapped onto the
        simulated cell. A cell built from the lattice keeps its orientation.
        Any other cell is matched with ``atommatch``, which takes the first
        of several equally good symmetry operations, so a structure is read
        as one of its symmetry-equivalent configurations (the same physics,
        not necessarily the same site indices). A structure whose
        periodicity differs from the simulated cell (e.g. a larger
        supercell) raises ``ValueError``.
        """
        order = lattice_structure.active_site_order
        if align:
            site_of_atom = _aligned_sites_of_atoms(lattice_structure, structure, tol)
        else:
            site_of_atom = order.sites_of_atoms(structure, tol=tol)
        missing = sorted(set(order.fixed_original_indices) - set(site_of_atom.tolist()))
        if missing:
            raise ValueError(
                f"{len(missing)} fixed site(s) of the cell have no atom, e.g. site {missing[0]}; "
                "give the whole structure, not only the mobile atoms."
            )
        allowed = order.allowed_species_by_active_site
        original_to_active = order.original_to_active
        values: list[int | None] = [None] * len(allowed)
        for atom, original in zip(structure, site_of_atom.tolist()):
            active = original_to_active.get(original)
            if active is not None:
                values[active] = allowed[active].index(species_label(atom.specie))
        for site, value in enumerate(values):
            if value is None:
                if "X" not in allowed[site]:
                    raise ValueError(f"Active site {site} ({'/'.join(allowed[site])}) has no atom and no vacancy state")
                values[site] = allowed[site].index("X")
        return cls(lattice_structure, values)

    @property
    def species(self) -> list[str]:
        """Species label on each active site (``"X"`` for a vacancy)."""
        allowed = self.lattice_structure.active_site_order.allowed_species_by_active_site
        return [states[value] for states, value in zip(allowed, self.values)]

    def counts(self) -> dict[str, int]:
        """Number of active sites holding each species, e.g. ``{"Na": 21, "X": 7}``."""
        return dict(Counter(self.species))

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
        copy.values = list(self.values)
        return copy

    def as_dict(self) -> dict[str, Any]:
        """Values and the fingerprint of the lattice's active sites."""
        return {
            "@module": self.__class__.__module__,
            "@class": self.__class__.__name__,
            "values": list(self.values),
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
        if fingerprint and fingerprint != lattice_structure.active_site_order.fingerprint:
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
        return iter(self.values)

    def __getitem__(self, index):
        return self.values[index]

    def __eq__(self, other) -> bool:
        return (
            isinstance(other, Occupation)
            and self.values == other.values
            and self.lattice_structure.active_site_order.fingerprint
            == other.lattice_structure.active_site_order.fingerprint
        )

    def __repr__(self) -> str:
        counts = ", ".join(f"{label}: {count}" for label, count in sorted(self.counts().items()))
        return f"Occupation({len(self)} active sites; {counts})"


def _aligned_sites_of_atoms(lattice_structure: "LatticeStructure", structure: Structure, tol: float | None) -> np.ndarray:
    """Index (in the full simulated supercell) of the site of each atom, after ``CellAlignment``.

    Each atom's unit-cell site and lattice translation are taken modulo the
    simulated cell, which needs the same translation lattice.
    """
    from kmcpy.structure.alignment import CellAlignment
    from kmcpy.structure.sites import kmc_supercell_sites

    order = lattice_structure.active_site_order
    shape = np.array(order.supercell_shape, dtype=int)
    alignment = CellAlignment.find(lattice_structure, structure)
    matrix = np.asarray(alignment.supercell_matrix, dtype=int)
    in_simulated_cell = matrix / shape[None, :]
    if round(abs(np.linalg.det(matrix))) != int(np.prod(shape)) or not np.allclose(
        in_simulated_cell, np.round(in_simulated_cell)
    ):
        raise ValueError(
            f"The structure is a {round(abs(np.linalg.det(matrix)))}-cell supercell of the lattice "
            f"(matrix {matrix.tolist()}), which does not have the periodicity of the simulated "
            f"cell {shape.tolist()}; give a structure of the simulated cell."
        )
    template = lattice_structure.template_structure
    site_frac, unit_site = alignment.supercell_sites
    atom_site = alignment.site_indices(structure, tol)
    # Unit-cell translation of each atom's site, taken modulo the simulated cell.
    cells = np.rint(site_frac[atom_site] @ matrix - template.frac_coords[unit_site[atom_site]]).astype(int)
    cells = np.mod(cells, shape)
    _, _, simulated_unit_site, simulated_cells = kmc_supercell_sites(template, shape)
    lookup = {
        (int(site), *map(int, np.mod(cell, shape))): index
        for index, (site, cell) in enumerate(zip(simulated_unit_site, simulated_cells))
    }
    return np.array(
        [lookup[(int(unit_site[site]), *map(int, cell))] for site, cell in zip(atom_site, cells)], dtype=int
    )
