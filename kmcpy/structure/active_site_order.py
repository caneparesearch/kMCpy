"""Active-site order utilities for compact KMC occupation vectors."""

from __future__ import annotations

import hashlib
import json
import warnings
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np
from monty.json import MSONable
from pymatgen.core import Lattice, Structure

from kmcpy.structure.sites import (
    ATOM_SITE_TOLERANCE,
    assign_atoms_to_sites,
    nearest_image_vectors,
    kmc_supercell_sites,
    make_kmc_supercell,
)
from kmcpy.structure.species import SiteMapping, species_label


ACTIVE_SITE_ORDER_FORMAT = "kmcpy.active_site_order.v1"
ORIGINAL_SITE_PROPERTY = "_kmcpy_original_site_index"
PRIMITIVE_SITE_PROPERTY = "_kmcpy_primitive_site_index"
PRIMITIVE_ACTIVE_SITE_PROPERTY = "_kmcpy_primitive_active_site_index"
ACTIVE_SITE_PROPERTY = "_kmcpy_active_site_index"
GEOMETRY_TOLERANCE = 1e-2  # Angstrom


@dataclass(frozen=True)
class ActiveSiteOrder(MSONable):
    """Map full template sites to compact mutable active-site indices."""

    primitive_site_count: int
    original_site_count: int
    primitive_active_indices: tuple[int, ...]
    active_to_original: tuple[int, ...]
    active_to_primitive: tuple[int, ...]
    fixed_original_indices: tuple[int, ...]
    supercell_shape: tuple[int, int, int]
    species_by_primitive_site: tuple[str, ...]
    allowed_species_by_primitive_site: tuple[tuple[str, ...], ...]
    fingerprint: str
    template_structure: Structure | None = field(
        default=None, repr=False, compare=False
    )
    # Supercell lattice (rows, Angstrom) and fractional active-site positions.
    # Site indices only make sense for this geometry; see assert_same_order().
    supercell_lattice: tuple[tuple[float, float, float], ...] | None = field(
        default=None, repr=False, compare=False
    )
    active_site_frac_coords: tuple[tuple[float, float, float], ...] | None = field(
        default=None, repr=False, compare=False
    )

    @classmethod
    def from_lattice_structure(
        cls,
        lattice_structure,
        supercell_shape: Sequence[int] | None = None,
    ) -> "ActiveSiteOrder":
        """Build from a ``LatticeStructure`` instance."""
        return cls.from_structure_and_mapping(
            lattice_structure.template_structure,
            lattice_structure.site_mapping,
            supercell_shape=supercell_shape,
        )

    @classmethod
    def from_structure_and_mapping(
        cls,
        template_structure: Structure,
        site_mapping: Mapping[Any, Any],
        supercell_shape: Sequence[int] | None = None,
    ) -> "ActiveSiteOrder":
        """Build an active-site order from a full template and site mapping."""
        shape = _normalize_supercell_shape(supercell_shape)
        allowed_species = SiteMapping(site_mapping).allowed_species_by_site(
            template_structure
        )
        primitive_active_indices = tuple(
            index
            for index, allowed in enumerate(allowed_species)
            if len(allowed) > 1
        )
        if not primitive_active_indices:
            raise ValueError(
                "site_mapping does not define any mutable active sites"
            )

        primitive_active_lookup = {
            original_index: active_index
            for active_index, original_index in enumerate(primitive_active_indices)
        }
        lattice, frac_coords, unit_site, cells = kmc_supercell_sites(template_structure, shape)
        is_active = np.isin(unit_site, primitive_active_indices)
        active_to_original = np.flatnonzero(is_active).tolist()
        active_to_primitive = unit_site[is_active].tolist()
        fixed_original_indices = np.flatnonzero(~is_active).tolist()

        species_by_primitive_site = tuple(
            species_label(site.specie) for site in template_structure
        )
        allowed_species_by_primitive_site = tuple(
            tuple(species_label(specie) for specie in allowed)
            for allowed in allowed_species
        )
        fingerprint = _fingerprint(
            {
                "format": ACTIVE_SITE_ORDER_FORMAT,
                "primitive_site_count": len(template_structure),
                "original_site_count": len(unit_site),
                "primitive_active_indices": primitive_active_indices,
                "active_to_original": active_to_original,
                "active_to_primitive": active_to_primitive,
                "supercell_shape": shape,
                "species_by_primitive_site": species_by_primitive_site,
                "allowed_species_by_primitive_site": (
                    allowed_species_by_primitive_site
                ),
            }
        )
        order = cls(
            primitive_site_count=len(template_structure),
            original_site_count=len(unit_site),
            primitive_active_indices=primitive_active_indices,
            active_to_original=tuple(active_to_original),
            active_to_primitive=tuple(active_to_primitive),
            fixed_original_indices=tuple(fixed_original_indices),
            supercell_shape=shape,
            species_by_primitive_site=species_by_primitive_site,
            allowed_species_by_primitive_site=allowed_species_by_primitive_site,
            fingerprint=fingerprint,
            template_structure=template_structure.copy(),
            supercell_lattice=_rounded_rows(lattice.matrix),
            active_site_frac_coords=_rounded_rows(frac_coords[active_to_original]),
        )
        object.__setattr__(order, "_cached_supercell_sites", (lattice, frac_coords, unit_site))
        object.__setattr__(order, "_cached_supercell_cells", cells)
        return order

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ActiveSiteOrder":
        """Restore serialized active-site order metadata."""
        if data.get("format") != ACTIVE_SITE_ORDER_FORMAT:
            raise ValueError(
                f"Unsupported active-site order format: {data.get('format')}"
            )
        return cls(
            primitive_site_count=int(data["primitive_site_count"]),
            original_site_count=int(data["original_site_count"]),
            primitive_active_indices=tuple(
                int(index) for index in data["primitive_active_indices"]
            ),
            active_to_original=tuple(
                int(index) for index in data["active_to_original"]
            ),
            active_to_primitive=tuple(
                int(index) for index in data["active_to_primitive"]
            ),
            fixed_original_indices=tuple(
                int(index) for index in data.get("fixed_original_indices", ())
            ),
            supercell_shape=tuple(int(value) for value in data["supercell_shape"]),
            species_by_primitive_site=tuple(data["species_by_primitive_site"]),
            allowed_species_by_primitive_site=tuple(
                tuple(site_species) for site_species in data[
                    "allowed_species_by_primitive_site"
                ]
            ),
            fingerprint=str(data["fingerprint"]),
            template_structure=None,
            supercell_lattice=_optional_rows(data.get("supercell_lattice")),
            active_site_frac_coords=_optional_rows(data.get("active_site_frac_coords")),
        )

    @property
    def active_site_count(self) -> int:
        return len(self.active_to_original)

    @property
    def allowed_species_by_active_site(self) -> tuple[tuple[str, ...], ...]:
        """Allowed species labels of each active site; occupation ``i`` is entry ``i``."""
        return tuple(
            self.allowed_species_by_primitive_site[primitive_site]
            for primitive_site in self.active_to_primitive
        )

    @property
    def original_to_active(self) -> dict[int, int]:
        return {
            int(original_index): active_index
            for active_index, original_index in enumerate(self.active_to_original)
        }

    @property
    def primitive_to_active(self) -> dict[int, int]:
        return {
            int(original_index): active_index
            for active_index, original_index in enumerate(self.primitive_active_indices)
        }

    def as_dict(self) -> dict[str, Any]:
        """Serialize active-site order metadata without storing the full structure."""
        return {
            "format": ACTIVE_SITE_ORDER_FORMAT,
            "primitive_site_count": self.primitive_site_count,
            "original_site_count": self.original_site_count,
            "primitive_active_indices": list(self.primitive_active_indices),
            "active_to_original": list(self.active_to_original),
            "active_to_primitive": list(self.active_to_primitive),
            "fixed_original_indices": list(self.fixed_original_indices),
            "supercell_shape": list(self.supercell_shape),
            "species_by_primitive_site": list(self.species_by_primitive_site),
            "allowed_species_by_primitive_site": [
                list(species) for species in self.allowed_species_by_primitive_site
            ],
            "fingerprint": self.fingerprint,
            **(
                {
                    "supercell_lattice": [list(row) for row in self.supercell_lattice],
                    "active_site_frac_coords": [
                        list(row) for row in self.active_site_frac_coords
                    ],
                }
                if self.has_geometry
                else {}
            ),
        }

    def assert_same_order(self, other: "ActiveSiteOrder | Mapping[str, Any]") -> None:
        """Raise if another order or metadata payload describes different active sites."""
        other_order = (
            ActiveSiteOrder.from_dict(other)
            if isinstance(other, Mapping)
            else other
        )
        if self.fingerprint != other_order.fingerprint:
            raise ValueError(
                "Active-site order metadata does not match the current "
                "site_mapping and structure."
            )
        if not (self.has_geometry and other_order.has_geometry):
            warnings.warn(
                "Active-site order metadata has no site positions, so it cannot "
                "be checked against the current structure geometry. Regenerate "
                "the file with the current kMCpy to enable this check.",
                UserWarning,
                stacklevel=2,
            )
            return
        mismatch = self._geometry_mismatch(other_order)
        if mismatch:
            raise ValueError(
                "Active-site positions in the metadata do not match the current "
                f"structure ({mismatch}). The file was generated for a different "
                "cell or lattice basis, so its site indices refer to other sites. "
                "Regenerate it for this structure."
            )

    @property
    def has_geometry(self) -> bool:
        return (
            self.supercell_lattice is not None
            and self.active_site_frac_coords is not None
        )

    def _geometry_mismatch(
        self, other: "ActiveSiteOrder", tol: float = GEOMETRY_TOLERANCE
    ) -> str | None:
        """Describe the first lattice or site-position difference above ``tol`` (Angstrom)."""
        lattice = np.array(self.supercell_lattice)
        lattice_difference = np.max(np.abs(lattice - np.array(other.supercell_lattice)))
        if lattice_difference > tol:
            return f"supercell lattice differs by {lattice_difference:.3g} Angstrom"
        delta = np.array(self.active_site_frac_coords) - np.array(
            other.active_site_frac_coords
        )
        delta -= np.round(delta)
        distances = np.linalg.norm(delta @ lattice, axis=1)
        worst = int(np.argmax(distances))
        if distances[worst] > tol:
            return f"active site {worst} is {distances[worst]:.3g} Angstrom away"
        return None

    def validate_active_indices(
        self,
        indices: Sequence[int],
        field_name: str = "indices",
    ) -> None:
        """Validate compact active-site indices."""
        invalid = [
            int(index)
            for index in indices
            if int(index) < 0 or int(index) >= self.active_site_count
        ]
        if invalid:
            raise IndexError(
                f"{field_name} contains indices outside the active-site range: {invalid}"
            )

    def select_active_values(self, values: Sequence[Any]) -> list[Any]:
        """Return compact active-site values from active or full-supercell input."""
        values = list(values)
        if len(values) == self.active_site_count:
            return values
        if len(values) == self.original_site_count:
            return [values[index] for index in self.active_to_original]
        raise ValueError(
            "Occupation length must match either the active-site count "
            f"({self.active_site_count}) or full site count ({self.original_site_count}); "
            f"got {len(values)}."
        )

    def _cache_structure(self, name: str, structure: Structure) -> Structure:
        """Keep ``structure`` for later calls (not a field: not compared or serialized)."""
        object.__setattr__(self, f"_cached_{name}_structure", structure)
        return structure

    def supercell_sites(self) -> tuple[Lattice, np.ndarray, np.ndarray]:
        """Every site of the supercell, as arrays: lattice, fractional coordinates, unit-cell site.

        Sites are in full-supercell order (see
        ``kmcpy.structure.sites.kmc_supercell_sites``); computed once.
        """
        cached = self.__dict__.get("_cached_supercell_sites")
        if cached is None:
            if self.template_structure is None:
                raise ValueError(
                    "Cannot build structures from serialized active-site order metadata only"
                )
            lattice, frac_coords, unit_site, cells = kmc_supercell_sites(
                self.template_structure, self.supercell_shape
            )
            cached = (lattice, frac_coords, unit_site)
            object.__setattr__(self, "_cached_supercell_sites", cached)
            object.__setattr__(self, "_cached_supercell_cells", cells)
        return cached

    def supercell_cells(self) -> np.ndarray:
        """The unit cell (a whole lattice vector, ``(n, 3)`` ints in ``[0, shape)``) of every supercell site.

        In full-supercell order, like ``supercell_sites``; computed once.
        """
        if "_cached_supercell_cells" not in self.__dict__:
            self.__dict__.pop("_cached_supercell_sites", None)  # recompute both
            self.supercell_sites()
        return self.__dict__["_cached_supercell_cells"]

    def active_site_vectors(self, site_pairs) -> np.ndarray:
        """Cartesian vectors (Angstrom) from the first to the second active site of each pair.

        ``site_pairs`` is an ``(n, 2)`` array of active-site indices; each
        vector goes to the nearest periodic image of the second site (the
        displacement the tracker records for a hop).
        """
        lattice, frac_coords, _ = self.supercell_sites()
        pairs = np.asarray(site_pairs, dtype=np.int64).reshape(-1, 2)
        original = np.asarray(self.active_to_original, dtype=np.int64)
        delta = frac_coords[original[pairs[:, 1]]] - frac_coords[original[pairs[:, 0]]]
        return nearest_image_vectors(delta, lattice.matrix)

    def _full_structure(self) -> Structure:
        """The full supercell with index-space site properties, built once."""
        cached = self.__dict__.get("_cached_full_structure")
        if cached is not None:
            return cached
        if self.template_structure is None:
            raise ValueError(
                "Cannot build structures from serialized active-site order metadata only"
            )
        return self._cache_structure(
            "full",
            _make_supercell_with_properties(
                template_structure=self.template_structure,
                primitive_active_lookup=self.primitive_to_active,
                supercell_shape=self.supercell_shape,
            ),
        )

    def full_structure_with_properties(self) -> Structure:
        """Return the full supercell with index-space site properties (a new copy)."""
        return self._full_structure().copy()

    def full_structure(self) -> Structure:
        """The full simulated cell (all sites), without kMCpy's index site properties."""
        structure = self.full_structure_with_properties()
        for name in [key for key in structure.site_properties if key.startswith("_kmcpy_")]:
            structure.remove_site_property(name)
        return structure

    def active_sites(self) -> "ActiveSites":
        """The active sites as arrays (cell, fractional coordinates, species labels), without a ``Structure``."""
        lattice, frac_coords, unit_site = self.supercell_sites()
        original = np.asarray(self.active_to_original, dtype=np.int64)
        labels = np.asarray(self.species_by_primitive_site, dtype=object)
        return ActiveSites(lattice, frac_coords[original], labels[unit_site[original]])

    def active_structure(self) -> Structure:
        """Return active sites only, ordered by compact active index (a new copy)."""
        cached = self.__dict__.get("_cached_active_structure")
        if cached is None:
            full_structure = self._full_structure()
            active_sites = [
                full_structure[original_index]
                for original_index in self.active_to_original
            ]
            cached = type(full_structure).from_sites(active_sites)
            cached.add_site_property(
                ACTIVE_SITE_PROPERTY, list(range(self.active_site_count))
            )
            self._cache_structure("active", cached)
        return cached.copy()

    def sites_of_atoms(self, structure: Structure, tol: float | None = None) -> np.ndarray:
        """Index (in the full supercell) of the site each atom of ``structure`` is on.

        ``structure`` is a configuration of this supercell: same cell (within
        5%), atoms within ``tol`` Angstrom (default 1) of a site that allows
        their species. See ``kmcpy.structure.sites.assign_atoms_to_sites``.
        """
        lattice, frac_coords, unit_site = self.supercell_sites()
        allowed = self.allowed_species_by_primitive_site
        return assign_atoms_to_sites(
            structure,
            frac_coords,
            [allowed[index] for index in unit_site.tolist()],
            lattice.matrix,
            tol=ATOM_SITE_TOLERANCE if tol is None else tol,
        )

    def filter_active_structure(
        self,
        structure: Structure,
        tol: float | None = None,
    ) -> Structure:
        """The atoms of ``structure`` that are on active sites, ordered by active index.

        Each atom is read onto a site with ``sites_of_atoms``; the kept atoms get
        their active index as a site property.
        """
        if (
            len(structure) == self.active_site_count
            and ACTIVE_SITE_PROPERTY in structure.site_properties
        ):
            return structure.copy()
        original_to_active = self.original_to_active
        kept = sorted(
            (original_to_active[int(site)], atom)
            for atom, site in enumerate(self.sites_of_atoms(structure, tol=tol))
            if int(site) in original_to_active
        )
        if not kept:
            return type(structure)(structure.lattice, [], [])
        active_structure = type(structure).from_sites([structure[atom] for _, atom in kept])
        active_structure.add_site_property(ACTIVE_SITE_PROPERTY, [active for active, _ in kept])
        return active_structure


@dataclass(frozen=True)
class ActiveSites:
    """Active sites of a supercell as arrays: what the tracker needs instead of a ``Structure``.

    ``frac_coords`` are fractional coordinates in ``lattice`` (active-site
    order) and ``species`` the template species label of each site.
    """

    lattice: Lattice
    frac_coords: np.ndarray
    species: np.ndarray

    @property
    def volume(self) -> float:
        return float(self.lattice.volume)


def _normalize_supercell_shape(
    supercell_shape: Sequence[int] | None,
) -> tuple[int, int, int]:
    if supercell_shape is None:
        return (1, 1, 1)
    shape = tuple(int(value) for value in supercell_shape)
    if len(shape) != 3:
        raise ValueError("supercell_shape must contain three integers")
    if any(value <= 0 for value in shape):
        raise ValueError("supercell_shape values must be positive")
    return shape


def _make_supercell_with_properties(
    template_structure: Structure,
    primitive_active_lookup: Mapping[int, int],
    supercell_shape: tuple[int, int, int],
) -> Structure:
    base = template_structure.copy()
    primitive_indices = list(range(len(base)))
    base.add_site_property(PRIMITIVE_SITE_PROPERTY, primitive_indices)
    base.add_site_property(
        PRIMITIVE_ACTIVE_SITE_PROPERTY,
        [primitive_active_lookup.get(index, -1) for index in primitive_indices],
    )
    supercell = make_kmc_supercell(base, supercell_shape)
    supercell.add_site_property(
        ORIGINAL_SITE_PROPERTY, list(range(len(supercell)))
    )
    active_indices = []
    for site in supercell:
        primitive_index = int(site.properties[PRIMITIVE_SITE_PROPERTY])
        active_indices.append(primitive_active_lookup.get(primitive_index, -1))
    supercell.add_site_property(ACTIVE_SITE_PROPERTY, active_indices)
    return supercell


def _fingerprint(payload: Mapping[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _rounded_rows(values) -> tuple[tuple[float, ...], ...]:
    return tuple(tuple(round(float(value), 8) for value in row) for row in values)


def _optional_rows(values) -> tuple[tuple[float, ...], ...] | None:
    return _rounded_rows(values) if values is not None else None

