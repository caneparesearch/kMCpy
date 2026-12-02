from pathlib import Path
from typing import Any, Mapping, Sequence

from monty.serialization import dumpfn, loadfn
from pymatgen.core.structure import Structure
import numpy as np
from abc import ABC
import logging
import warnings
from kmcpy.structure.species import (
    SiteMapping,
    normalize_species,
    species_equivalent,
    species_label,
)
from kmcpy.structure.sites import ATOM_SITE_TOLERANCE, assign_atoms_to_sites

logger = logging.getLogger(__name__) 


class LatticeStructure(ABC):
    '''The lattice of a kMC study: every site and the species it may hold.

    Think of it as the disordered structure: a site that "can be Na or a
    vacancy" is one lattice site with two possible states. A configuration
    (``Occupation``) picks one species per site.

    Build it from a disordered structure or CIF, where partial occupancies
    define the possible species, or from an ordered structure plus
    ``site_mapping``::

        lattice = LatticeStructure.from_cif("Li_xCoO2.cif")          # Li: 0.5 -> Li or X
        lattice = LatticeStructure.from_cif(
            "nasicon.cif", site_mapping={"Na": ["Na", "X"], "Si": ["Si", "P"]}
        )
        lattice.make_supercell((2, 1, 1))
    '''
    def __init__(self, template_structure: Structure,
                 site_mapping: Mapping[Any, Any] | None = None,
                 supercell_shape: Sequence[int] = (1, 1, 1)):
        '''
        Args:
            template_structure: Structure with every site that can be occupied.
                Disordered sites (partial occupancies) define their possible
                species; a site whose occupancies sum to less than 1 can also
                be a vacancy ``"X"``. The possibilities apply per species: if
                any Na site is partially occupied, every Na site (including
                fully occupied ones) may hold Na or a vacancy, and a warning
                names the fully occupied sites this makes variable. Ordered
                sites of other species hold their species.
            site_mapping: Optional ``{species: [allowed species]}`` for the
                species whose sites vary, e.g. ``{"Na": ["Na", "X"]}``.
                Entries override possibilities derived from partial
                occupancies; species that are not listed are fixed. The order
                of the allowed species defines the state indices.
            supercell_shape: Repetitions of the template that are simulated
                (see ``make_supercell``).
        '''
        template_structure, site_mapping = _ordered_template_and_mapping(
            template_structure, site_mapping
        )
        self.template_structure = template_structure
        self.supercell_shape = _supercell_shape(supercell_shape)

        mapping = SiteMapping(site_mapping)
        # Plain {label: [labels]} for every template species; fixed species map to themselves.
        self.site_mapping = site_mapping

        # allowed_species is like [["Na","X"],["Na","X"], ... ,["Sb","W"],["Sb","W"]];
        # sites without a site_mapping entry get None.
        self.allowed_species = [
            list(allowed) if allowed is not None else None
            for allowed in mapping.allowed_species_by_site(
                self.template_structure, strict=False
            )
        ]

        self.active_site_order = self._active_site_order_or_none(self.supercell_shape)

    @classmethod
    def from_cif(
        cls,
        filename: str | Path,
        site_mapping: Mapping[Any, Any] | None = None,
        primitive: bool = False,
        supercell_shape: Sequence[int] = (1, 1, 1),
    ) -> "LatticeStructure":
        """Load the lattice from a CIF, keeping its site labels.

        Partial occupancies in the CIF define the possible species; see the
        constructor for ``site_mapping``. With ``primitive=True`` the CIF is
        reduced to its primitive cell first.
        """
        from kmcpy.io.cif import load_labeled_structure_from_cif

        structure = load_labeled_structure_from_cif(str(filename), primitive=primitive)
        return cls(
            structure,
            site_mapping,
            supercell_shape=supercell_shape,
        )

    def make_supercell(self, scaling_matrix, in_place: bool = True) -> "LatticeStructure":
        """Repeat the lattice into a supercell, like pymatgen's ``Structure.make_supercell``.

        ``scaling_matrix`` is an int, three ints ``(a, b, c)``, or a diagonal
        3x3 matrix; it multiplies the current ``supercell_shape``. The template
        stays the unit cell. Simulations run on the supercell; site indices in
        events, states, and results refer to its active sites.

        Returns the supercell: this object (``in_place=True``) or a new one.
        """
        matrix = np.array(scaling_matrix, dtype=int)
        if matrix.ndim == 0:
            shape = (int(matrix),) * 3
        elif matrix.shape == (3,):
            shape = tuple(int(value) for value in matrix)
        elif matrix.shape == (3, 3) and np.count_nonzero(matrix - np.diag(np.diag(matrix))) == 0:
            shape = tuple(int(value) for value in np.diag(matrix))
        else:
            raise ValueError(
                "scaling_matrix must be an int, three ints, or a diagonal 3x3 matrix; "
                f"got {scaling_matrix!r}"
            )
        shape = _supercell_shape(shape)
        supercell_shape = tuple(a * b for a, b in zip(self.supercell_shape, shape))
        if not in_place:
            return LatticeStructure(
                self.template_structure,
                self.site_mapping,
                supercell_shape=supercell_shape,
            )
        # Build the new order first, so a failure leaves this lattice unchanged.
        active_site_order = self._active_site_order_or_none(supercell_shape)
        self.supercell_shape = supercell_shape
        self.active_site_order = active_site_order
        return self

    def site_index(self, label: str) -> int:
        """Template index of the first site with CIF label ``label`` (e.g. ``"Na1"``)."""
        for index, site in enumerate(self.template_structure):
            if site.properties.get("label") == label:
                return index
        labels = sorted({str(site.properties.get("label")) for site in self.template_structure})
        raise ValueError(f"No site labelled {label!r}; labels: {labels}")

    def _active_site_order_or_none(self, supercell_shape) -> "ActiveSiteOrder | None":
        """The active-site order of ``supercell_shape``, or ``None`` if no site can change."""
        if not any(allowed and len(allowed) > 1 for allowed in self.allowed_species):
            return None
        return self.get_active_site_order(supercell_shape)

    @property
    def n_active_sites(self) -> int:
        """Number of sites whose occupation can change (in the supercell)."""
        return self.active_site_order.active_site_count if self.active_site_order is not None else 0

    @property
    def mobile_species(self) -> list[str]:
        """Species whose possible states include a vacancy."""
        return SiteMapping(self.site_mapping).mobile_species()

    def active_structure(self) -> Structure:
        """Supercell structure with only the active sites, in active-site order."""
        return self.active_site_order.active_structure()

    def as_structure(self) -> Structure:
        """The simulated cell as a pymatgen ``Structure``, with what each site may hold.

        A site that can hold several species is disordered, with equal
        occupancies (Na or vacancy -> ``Na: 0.5``; Si or P -> ``Si: 0.5, P: 0.5``;
        a vacancy is the missing occupancy). Fixed sites are ordered, so a
        lattice without variable sites gives an ordered structure. The cell is
        repeated by ``supercell_shape``; CIF site labels are kept.

        ``LatticeStructure(lattice.as_structure())`` describes the same
        sites again (when the vacancy is listed last in ``site_mapping``).
        One configuration is a ``kmcpy.structure.Occupation``.
        """
        order = self.active_site_order
        if order is None:  # no variable sites
            structure = self.template_structure.copy()
            structure.make_supercell(self.supercell_shape)
            for name in [key for key in structure.site_properties if key.startswith("_kmcpy_")]:
                structure.remove_site_property(name)
            return structure
        structure = order.full_structure()
        for original, states in zip(order.active_to_original, order.allowed_species_by_active_site):
            template_specie = structure[original].specie
            share = 1.0 / len(states)
            # Keep the template species (with its oxidation state) for its own label.
            species = {
                template_specie if label == species_label(template_specie) else normalize_species(label): share
                for label in states
                if label != "X"
            }
            structure.replace(original, species, properties=structure[original].properties)
        return structure

    def get_active_site_order(self, supercell_shape=None):
        """Return the compact active-site order (of ``supercell_shape``, default this supercell)."""
        from kmcpy.structure.active_site_order import ActiveSiteOrder

        return ActiveSiteOrder.from_lattice_structure(
            self,
            supercell_shape=supercell_shape if supercell_shape is not None else self.supercell_shape,
        )

    def get_active_lattice_structure(self, supercell_shape=None):
        """Return a lattice structure containing only mutable active sites."""
        active_site_order = self.get_active_site_order(supercell_shape)
        active_lattice_structure = LatticeStructure(
            active_site_order.active_structure(),
            self.site_mapping.copy(),
        )
        active_lattice_structure.source_active_site_order = active_site_order
        return active_lattice_structure

    def get_occ_from_structure(
        self,
        structure: Structure,
        tol: float | None = None,
        sc_matrix=None,
        structure_site_mapping=None,
    ) -> np.ndarray:
        """
        Species index of every site of the template (or of the supercell of
        the template that ``structure`` is), read from ``structure``.

        Each atom is read onto the one site within ``tol`` Angstrom (default 1)
        that allows its species, in the structure's own lattice, so relaxed and
        strained (up to 5%) structures read correctly; see
        ``kmcpy.structure.sites.assign_atoms_to_sites``. Sites without an atom
        get their vacancy index.

        Args:
            structure (Structure): An ordered structure on this lattice, possibly
                a supercell of the template and with vacancies left out.
            tol (float, optional): Largest atom-site distance in Angstrom.
            sc_matrix (np.ndarray, optional): Supercell matrix; found from the
                lattices if not given.
            structure_site_mapping (Sequence[int], optional): Supercell-template
                site of each atom of ``structure``; skips the position matching.

        Returns:
            np.ndarray: One species index per site of the (supercell) template,
            in pymatgen ``make_supercell`` order.

        Raises:
            ValueError: If an atom is not on a site that allows it, two atoms
                share a site, or a site without an atom allows no vacancy.
        """
        template_lattice = self.template_structure.lattice.matrix
        if sc_matrix is None:
            sc_matrix = np.round(structure.lattice.matrix @ np.linalg.inv(template_lattice)).astype(int)
            if round(abs(np.linalg.det(sc_matrix))) < 1:
                raise ValueError(
                    "No mapping found: the structure's cell is not a supercell of the template "
                    f"(lattice a, b, c = {np.round(structure.lattice.abc, 3).tolist()} Angstrom)."
                )
        sc_matrix = np.asarray(sc_matrix, dtype=int)

        supercell_template = self.template_structure.copy()
        supercell_template.add_site_property(
            "_kmcpy_template_index",
            list(range(len(supercell_template))),
        )
        supercell_template.make_supercell(sc_matrix)
        site_species = [
            tuple(species_label(specie) for specie in self.allowed_species[int(template_index)])
            for template_index in supercell_template.site_properties["_kmcpy_template_index"]
        ]

        if structure_site_mapping is None:
            site_of_atom = assign_atoms_to_sites(
                structure,
                supercell_template.frac_coords,
                site_species,
                supercell_template.lattice.matrix,
                tol=ATOM_SITE_TOLERANCE if tol is None else tol,
            )
        else:
            site_of_atom = np.array(structure_site_mapping, dtype=int)
            if len(site_of_atom) != len(structure):
                raise ValueError(
                    "structure_site_mapping length must match the number of "
                    "input structure sites"
                )
            if len(site_of_atom) and (site_of_atom.min() < 0 or site_of_atom.max() >= len(supercell_template)):
                raise ValueError(
                    "structure_site_mapping contains indices outside the "
                    "supercell template"
                )
            if len(set(site_of_atom.tolist())) != len(site_of_atom):
                raise ValueError("No mapping found: multiple atoms map to the same template site")

        occupation = np.full(len(supercell_template), -1, dtype=np.int64)
        for atom, site in zip(structure, site_of_atom.tolist()):
            label = species_label(atom.specie)
            if label not in site_species[site]:
                raise ValueError(
                    f"No mapping found: species {label} is not allowed at template site {site}"
                )
            occupation[site] = site_species[site].index(label)
        for site in np.flatnonzero(occupation < 0).tolist():
            if "X" not in site_species[site]:
                raise ValueError(
                    f"Template site {site} ({'/'.join(site_species[site])}) has no atom and no vacancy state."
                )
            occupation[site] = site_species[site].index("X")
        return occupation

    def state_index_for_species(
        self,
        site_index: int,
        specie,
        allowed_species=None,
    ) -> int:
        """Index of ``specie`` among the allowed species of a template site."""
        allowed_species = (
            self.allowed_species[int(site_index)]
            if allowed_species is None
            else allowed_species
        )
        if not allowed_species:
            raise ValueError(f"No allowed species defined for site {site_index}")
        for state_index, allowed in enumerate(allowed_species):
            if species_equivalent(specie, allowed):
                return state_index
        raise ValueError(f"Species {specie} is not allowed at site {site_index}")

    def species_for_state_index(self, site_index: int, state_index: int):
        """The allowed species with index ``state_index`` at a template site."""
        allowed_species = self.allowed_species[int(site_index)]
        if not allowed_species:
            raise ValueError(f"No allowed species defined for site {site_index}")
        if not 0 <= int(state_index) < len(allowed_species):
            raise ValueError(f"Site {site_index} allows states 0..{len(allowed_species) - 1}, got {state_index}")
        return allowed_species[int(state_index)]
        
    def copy(self):
        '''Create a copy of the LatticeStructure'''
        return LatticeStructure(self.template_structure.copy(),
                                self.site_mapping.copy(),
                                supercell_shape=self.supercell_shape)
    
    def __str__(self):
        return f"""LatticeStructure with {len(self.template_structure)} sites
        Template structure:\n {self.template_structure}
        Allowed species: {self.allowed_species}
        Site mapping: {self.site_mapping}"""
    
    def __repr__(self):
        return self.__str__()
    
    def as_dict(self):
        """
        Convert the model object to a dictionary representation.
        """
        return {
            "@module": self.__class__.__module__,
            "@class": self.__class__.__name__,
            "template_structure": self.template_structure.as_dict(),
            "site_mapping": self.site_mapping,
            "supercell_shape": list(self.supercell_shape),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "LatticeStructure":
        return cls(
            Structure.from_dict(data["template_structure"]),
            data.get("site_mapping"),
            supercell_shape=tuple(data.get("supercell_shape", (1, 1, 1))),
        )

    def to(self, filename: str | Path) -> None:
        """Write the lattice (including its structure) to a JSON file."""
        dumpfn(self.as_dict(), str(filename), indent=2)

    @classmethod
    def from_file(cls, filename: str | Path) -> "LatticeStructure":
        return cls.from_dict(loadfn(str(filename), cls=None))


def _supercell_shape(values: Sequence[int]) -> tuple[int, int, int]:
    shape = tuple(int(value) for value in values)
    if len(shape) != 3 or any(value <= 0 for value in shape):
        raise ValueError("supercell_shape must contain three positive integers")
    return shape


def _ordered_template_and_mapping(
    structure: Structure, site_mapping: Mapping[Any, Any] | None
) -> tuple[Structure, dict[str, list[str]]]:
    """Return an ordered template and a complete ``{label: [labels]}`` site mapping.

    Disordered sites become their first species, and their species (plus a
    vacancy if the occupancies sum to less than 1) become the allowed states
    of that species, on every site of it. ``site_mapping`` entries override
    those; species left unmapped are fixed.
    """
    structure = _with_site_labels(structure)
    derived: dict[str, list[str]] = {}
    if not structure.is_ordered:
        first_species = []
        ordered_sites: dict[str, list[str]] = {}
        for index, site in enumerate(structure):
            species = list(site.species.items())
            labels = [species_label(specie) for specie, _ in species]
            if sum(amount for _, amount in species) < 1 - 1e-4:
                labels.append("X")
            if len(labels) == 1:
                ordered_sites.setdefault(labels[0], []).append(f"{index} ({site.properties['label']})")
            else:
                allowed = derived.setdefault(labels[0], [])
                allowed.extend(label for label in labels if label not in allowed)
            first_species.append(species[0][0])
        structure = Structure(
            structure.lattice,
            first_species,
            structure.frac_coords,
            site_properties=structure.site_properties,
        )

    mapping = dict(derived)
    for key, value in (site_mapping or {}).items():
        values = value if isinstance(value, (list, tuple)) else [value]
        mapping[species_label(normalize_species(key))] = [
            species_label(normalize_species(item)) for item in values
        ]
    for label, allowed in derived.items():
        if mapping[label] is allowed and ordered_sites.get(label):
            warnings.warn(
                f"{label} is partially occupied on some sites, so every {label} site may "
                f"hold {allowed}, including the fully occupied template sites "
                f"{', '.join(ordered_sites[label])}. "
                f"Possible species apply per species; pass site_mapping={{{label!r}: "
                f"{allowed!r}}} to confirm this.",
                UserWarning,
                stacklevel=3,
            )
    for site in structure:
        label = species_label(site.specie)
        if not any(species_equivalent(site.specie, normalize_species(key)) for key in mapping):
            mapping[label] = [label]
    return structure, mapping


def _with_site_labels(structure: Structure) -> Structure:
    """Return ``structure`` with ``label``/``local_index``/``wyckoff_sequence`` site properties.

    Structures loaded from CIF already have them; event generation uses them.
    """
    properties = structure.site_properties
    if {"label", "local_index", "wyckoff_sequence"} <= set(properties):
        return structure
    structure = structure.copy()
    labels = properties.get("label") or [
        species_label(next(iter(site.species))) for site in structure
    ]
    counts: dict[str, int] = {}
    sequence = []
    for label in labels:
        sequence.append(counts.get(label, 0))
        counts[label] = sequence[-1] + 1
    structure.add_site_property("label", labels)
    structure.add_site_property("local_index", list(range(len(structure))))
    structure.add_site_property("wyckoff_sequence", sequence)
    return structure
