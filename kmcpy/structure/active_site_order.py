"""Active-site order utilities for compact KMC occupation vectors."""

from __future__ import annotations

import hashlib
import json
import warnings
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any, Mapping, Sequence

import numpy as np
from monty.json import MSONable
from pymatgen.core import Lattice, Structure

from kmcpy.structure.sites import (
    ATOM_SITE_TOLERANCE,
    assign_atoms_to_sites,
    nearest_image_vectors,
    kmc_supercell_frac_coords, kmc_supercell_sites,
    make_kmc_supercell,
)
from kmcpy.structure.species import AllowedSpecies, species_label


ACTIVE_SITE_ORDER_FORMAT = "kmcpy.active_site_order.v2"
LEGACY_ACTIVE_SITE_ORDER_FORMAT = "kmcpy.active_site_order.v1"
# The fields that determine every active-site index (hashed into the fingerprint).
FINGERPRINT_FIELDS = (
    "primitive_site_count",
    "primitive_active_indices",
    "supercell_shape",
    "species_by_primitive_site",
    "allowed_species_by_primitive_site",
)
ORIGINAL_SITE_PROPERTY = "_kmcpy_original_site_index"
PRIMITIVE_SITE_PROPERTY = "_kmcpy_primitive_site_index"
PRIMITIVE_ACTIVE_SITE_PROPERTY = "_kmcpy_primitive_active_site_index"
ACTIVE_SITE_PROPERTY = "_kmcpy_active_site_index"
GEOMETRY_TOLERANCE = 1e-2  # Angstrom
# Second-nearest image of a hop closer than this (Angstrom) makes the hop ambiguous.
MINIMUM_IMAGE_MARGIN = 0.01


@dataclass(frozen=True)
class ActiveSiteOrder(MSONable):
    """Map full supercell sites to compact active-site indices.

    The supercell repeats the unit cell (``template_structure``)
    ``supercell_shape`` times; full site ``i * n_cells + k`` is unit-cell site
    ``i`` in cell ``k``. The active sites are the copies of the unit-cell
    sites in ``primitive_active_indices`` (those with more than one allowed
    species), in full-site order. Everything per site is computed from
    these few fields, as arrays, when first used; the ``fingerprint`` hashes
    them (it identifies the active-site index space). ``unit_lattice`` and
    ``unit_frac_coords`` record the unit-cell geometry so that metadata read
    back from a file can be checked against a structure (see
    ``assert_same_order``).
    """

    primitive_site_count: int
    primitive_active_indices: tuple[int, ...]
    supercell_shape: tuple[int, int, int]
    species_by_primitive_site: tuple[str, ...]
    allowed_species_by_primitive_site: tuple[tuple[str, ...], ...]
    fingerprint: str
    template_structure: Structure | None = field(default=None, repr=False, compare=False)
    unit_lattice: tuple[tuple[float, float, float], ...] | None = field(default=None, repr=False, compare=False)
    unit_frac_coords: tuple[tuple[float, float, float], ...] | None = field(default=None, repr=False, compare=False)
    # Per-site metadata of a payload written before 0.5 (format v1), for comparisons.
    legacy: Mapping[str, Any] | None = field(default=None, repr=False, compare=False)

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
        allowed_species = AllowedSpecies(site_mapping).allowed_species_by_site(template_structure)
        primitive_active_indices = tuple(index for index, allowed in enumerate(allowed_species) if len(allowed) > 1)
        if not primitive_active_indices:
            raise ValueError("site_mapping does not define any mutable active sites")
        return cls._create(
            primitive_site_count=len(template_structure),
            primitive_active_indices=primitive_active_indices,
            supercell_shape=shape,
            species_by_primitive_site=tuple(species_label(site.specie) for site in template_structure),
            allowed_species_by_primitive_site=tuple(
                tuple(species_label(specie) for specie in allowed) for allowed in allowed_species
            ),
            template_structure=template_structure.copy(),
        )

    @classmethod
    def _create(cls, **fields) -> "ActiveSiteOrder":
        """An order from its fields, with the fingerprint computed and the unit-cell geometry recorded."""
        template = fields.get("template_structure")
        if template is not None:
            fields.setdefault("unit_lattice", _rounded_rows(template.lattice.matrix))
            fields.setdefault("unit_frac_coords", _rounded_rows(template.frac_coords))
        fields["fingerprint"] = _fingerprint(
            {
                "format": ACTIVE_SITE_ORDER_FORMAT,
                **{key: fields[key] for key in FINGERPRINT_FIELDS},
            }
        )
        return cls(**fields)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ActiveSiteOrder":
        """Restore serialized active-site order metadata (format v2, or v1 from before 0.5)."""
        file_format = data.get("format")
        if file_format not in (ACTIVE_SITE_ORDER_FORMAT, LEGACY_ACTIVE_SITE_ORDER_FORMAT):
            raise ValueError(f"Unsupported active-site order format: {file_format}")
        shape = tuple(int(value) for value in data["supercell_shape"])
        fields = dict(
            primitive_site_count=int(data["primitive_site_count"]),
            primitive_active_indices=tuple(int(index) for index in data["primitive_active_indices"]),
            supercell_shape=shape,
            species_by_primitive_site=tuple(data["species_by_primitive_site"]),
            allowed_species_by_primitive_site=tuple(
                tuple(site_species) for site_species in data["allowed_species_by_primitive_site"]
            ),
            unit_lattice=_optional_rows(data.get("unit_lattice")),
            unit_frac_coords=_optional_rows(data.get("unit_frac_coords")),
        )
        if file_format == LEGACY_ACTIVE_SITE_ORDER_FORMAT:
            fields["legacy"] = {
                key: data.get(key)
                for key in ("fingerprint", "active_to_original", "supercell_lattice", "active_site_frac_coords")
            }
        order = cls._create(**fields)
        if order.legacy is not None and order.legacy["active_to_original"] is not None:
            if list(order.legacy["active_to_original"]) != order.active_to_original.tolist():
                raise ValueError("Active-site order metadata from before 0.5 does not use kMCpy's site order")
        return order

    @cached_property
    def n_cells(self) -> int:
        return int(np.prod(self.supercell_shape))

    @property
    def original_site_count(self) -> int:
        return self.primitive_site_count * self.n_cells

    @property
    def active_site_count(self) -> int:
        return len(self.primitive_active_indices) * self.n_cells

    @cached_property
    def active_to_original(self) -> np.ndarray:
        """Full-supercell index of each active site (``int64``)."""
        units = np.asarray(self.primitive_active_indices, dtype=np.int64)
        return (units[:, None] * self.n_cells + np.arange(self.n_cells, dtype=np.int64)[None, :]).ravel()

    @cached_property
    def active_to_primitive(self) -> np.ndarray:
        """Unit-cell site of each active site (``int64``)."""
        return np.repeat(np.asarray(self.primitive_active_indices, dtype=np.int64), self.n_cells)

    @cached_property
    def fixed_original_indices(self) -> np.ndarray:
        """Full-supercell indices of the fixed (not active) sites."""
        is_active = np.zeros(self.original_site_count, dtype=bool)
        is_active[self.active_to_original] = True
        return np.flatnonzero(~is_active)

    @property
    def allowed_species_by_active_site(self) -> tuple[tuple[str, ...], ...]:
        """Allowed species labels of each active site; occupation ``i`` is entry ``i``."""
        allowed = self.allowed_species_by_primitive_site
        return tuple(allowed[unit] for unit in self.active_to_primitive.tolist())

    @cached_property
    def original_to_active(self) -> dict[int, int]:
        return {original: active for active, original in enumerate(self.active_to_original.tolist())}

    @property
    def primitive_to_active(self) -> dict[int, int]:
        return {int(original): active for active, original in enumerate(self.primitive_active_indices)}

    @property
    def supercell_lattice(self) -> np.ndarray | None:
        """The supercell's lattice vectors (rows, Angstrom), or ``None`` without geometry."""
        if self.unit_lattice is None:
            return None
        return np.asarray(self.supercell_shape, dtype=float)[:, None] * np.asarray(self.unit_lattice, dtype=float)

    @property
    def active_site_frac_coords(self) -> np.ndarray | None:
        """Fractional coordinates of the active sites in the supercell, or ``None`` without geometry."""
        if self.template_structure is None and self.unit_frac_coords is None:
            return None
        return self._active_frac_coords()

    def _active_frac_coords(self) -> np.ndarray:
        """``supercell_sites()`` coordinates of the active sites only (the same numbers), in blocks."""
        unit_cell = self._unit_cell()
        original = np.asarray(self.active_to_original, dtype=np.int64)
        frac = np.empty((len(original), 3))
        for first in range(0, len(original), 1 << 20):
            part = original[first:first + (1 << 20)]
            frac[first:first + len(part)] = kmc_supercell_frac_coords(unit_cell, self.supercell_shape, part)
        return frac

    @cached_property
    def legacy_fingerprint(self) -> str:
        """The fingerprint kMCpy wrote before 0.5 (a hash of every per-site index; computed on request)."""
        return _fingerprint(
            {
                "format": LEGACY_ACTIVE_SITE_ORDER_FORMAT,
                "primitive_site_count": self.primitive_site_count,
                "original_site_count": self.original_site_count,
                "primitive_active_indices": self.primitive_active_indices,
                "active_to_original": self.active_to_original.tolist(),
                "active_to_primitive": self.active_to_primitive.tolist(),
                "supercell_shape": self.supercell_shape,
                "species_by_primitive_site": self.species_by_primitive_site,
                "allowed_species_by_primitive_site": self.allowed_species_by_primitive_site,
            }
        )

    def matches_fingerprint(self, fingerprint: str) -> bool:
        """Whether ``fingerprint`` identifies this order (the fingerprint from before 0.5 too)."""
        return fingerprint == self.fingerprint or fingerprint == self.legacy_fingerprint

    def as_dict(self) -> dict[str, Any]:
        """Serialize active-site order metadata (no per-site data, no structure)."""
        payload = {
            "format": ACTIVE_SITE_ORDER_FORMAT,
            **{key: getattr(self, key) for key in FINGERPRINT_FIELDS},
            "fingerprint": self.fingerprint,
        }
        payload["primitive_active_indices"] = list(self.primitive_active_indices)
        payload["supercell_shape"] = list(self.supercell_shape)
        payload["species_by_primitive_site"] = list(self.species_by_primitive_site)
        payload["allowed_species_by_primitive_site"] = [list(species) for species in self.allowed_species_by_primitive_site]
        if self.unit_lattice is not None and self.unit_frac_coords is not None:
            payload["unit_lattice"] = [list(row) for row in self.unit_lattice]
            payload["unit_frac_coords"] = [list(row) for row in self.unit_frac_coords]
        return payload

    def assert_same_order(self, other: "ActiveSiteOrder | Mapping[str, Any]") -> None:
        """Raise if another order or metadata payload describes different active sites."""
        other_order = ActiveSiteOrder.from_dict(other) if isinstance(other, Mapping) else other
        if self.fingerprint != other_order.fingerprint:
            raise ValueError("Active-site order metadata does not match the current site_mapping and structure.")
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
        legacy = self.legacy or {}
        return (self.unit_lattice is not None and self.unit_frac_coords is not None) or (
            legacy.get("supercell_lattice") is not None and legacy.get("active_site_frac_coords") is not None
        )

    def _geometry_mismatch(self, other: "ActiveSiteOrder", tol: float = GEOMETRY_TOLERANCE) -> str | None:
        """Describe the first lattice or site-position difference above ``tol`` (Angstrom)."""
        first, second = self, other
        if (first.unit_lattice is None) != (second.unit_lattice is None):
            # One side is per-site metadata from before 0.5: compare per site.
            pairs = [first._per_site_geometry(), second._per_site_geometry()]
            label = "active site"
        elif first.unit_lattice is None:
            pairs = [first._per_site_geometry(), second._per_site_geometry()]
            label = "active site"
        else:
            pairs = [
                (np.asarray(order.unit_lattice, dtype=float), np.asarray(order.unit_frac_coords, dtype=float))
                for order in (first, second)
            ]
            label = "unit-cell site"
        (lattice, frac), (other_lattice, other_frac) = pairs
        lattice_difference = np.max(np.abs(lattice - other_lattice))
        if lattice_difference > tol:
            return f"lattice differs by {lattice_difference:.3g} Angstrom"
        if frac.shape != other_frac.shape:
            return "different number of sites"
        delta = frac - other_frac
        delta -= np.round(delta)
        distances = np.linalg.norm(delta @ lattice, axis=1)
        worst = int(np.argmax(distances)) if len(distances) else 0
        if len(distances) and distances[worst] > tol:
            return f"{label} {worst} is {distances[worst]:.3g} Angstrom away"
        return None

    def _per_site_geometry(self) -> tuple[np.ndarray, np.ndarray]:
        """Supercell lattice and active-site fractional coordinates."""
        legacy = self.legacy or {}
        if legacy.get("supercell_lattice") is not None:
            return np.asarray(legacy["supercell_lattice"], dtype=float), np.asarray(legacy["active_site_frac_coords"], dtype=float)
        return self.supercell_lattice, self.active_site_frac_coords

    def validate_active_indices(self, indices: Sequence[int], field_name: str = "indices") -> None:
        """Validate compact active-site indices."""
        values = np.asarray(indices, dtype=np.int64).ravel()
        invalid = values[(values < 0) | (values >= self.active_site_count)].tolist()
        if invalid:
            raise IndexError(f"{field_name} contains indices outside the active-site range: {invalid}")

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

    def _unit_cell(self) -> Structure:
        """The unit cell the supercell sites are made from (positions only, without a template)."""
        if self.template_structure is not None:
            return self.template_structure
        if self.unit_lattice is None or self.unit_frac_coords is None:
            raise ValueError("Cannot build structures from serialized active-site order metadata only")
        cached = self.__dict__.get("_cached_unit_cell")
        if cached is None:
            # Only positions matter here; the species are placeholders.
            cached = Structure(Lattice(self.unit_lattice), ["H"] * self.primitive_site_count, self.unit_frac_coords)
            object.__setattr__(self, "_cached_unit_cell", cached)
        return cached

    def supercell_sites(self) -> tuple[Lattice, np.ndarray, np.ndarray]:
        """Every site of the supercell, as arrays: lattice, fractional coordinates, unit-cell site.

        Sites are in full-supercell order (see
        ``kmcpy.structure.sites.kmc_supercell_sites``); computed once.
        """
        cached = self.__dict__.get("_cached_supercell_sites")
        if cached is None:
            lattice, frac_coords, unit_site, cells = kmc_supercell_sites(self._unit_cell(), self.supercell_shape)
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

    def active_site_vectors(self, site_pairs, check_unique: bool = False) -> np.ndarray:
        """Cartesian vectors (Angstrom) from the first to the second active site of each pair.

        ``site_pairs`` is an ``(n, 2)`` array of active-site indices; each
        vector goes to the nearest periodic image of the second site (the
        displacement the tracker records for a hop). With ``check_unique``,
        raises ``ValueError`` when a second image is as close (within 0.01
        Angstrom): the hop vector is then ambiguous in this supercell.
        """
        unit_cell = self._unit_cell()
        matrix = np.dot(np.diag(self.supercell_shape), unit_cell.lattice.matrix)
        pairs = np.asarray(site_pairs).reshape(-1, 2)
        units = np.asarray(self.primitive_active_indices, dtype=np.int64)
        vectors = np.empty((len(pairs), 3))
        for first in range(0, len(pairs), 1 << 20):
            part = pairs[first:first + (1 << 20)].astype(np.int64)
            position, cell = np.divmod(part, self.n_cells)
            sites = (units[position] * self.n_cells + cell).ravel()
            frac = kmc_supercell_frac_coords(unit_cell, self.supercell_shape, sites).reshape(-1, 2, 3)
            vectors[first:first + len(part)], margin = nearest_image_vectors(
                frac[:, 1] - frac[:, 0], matrix, return_margin=True
            )
            if check_unique and np.any(margin < MINIMUM_IMAGE_MARGIN):
                bad = first + int(np.argmax(margin < MINIMUM_IMAGE_MARGIN))
                start, end = (int(site) for site in pairs[bad])
                raise ValueError(
                    f"The hop between active sites {start} and {end} "
                    f"({np.linalg.norm(vectors[bad]):.3f} Angstrom) has two equally near periodic "
                    f"images in the {tuple(self.supercell_shape)} supercell, so its direction is "
                    "ambiguous; use a larger supercell."
                )
        return vectors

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
            make_supercell_with_properties(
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
        lattice = Lattice(np.dot(np.diag(self.supercell_shape), self._unit_cell().lattice.matrix))
        labels = np.asarray(self.species_by_primitive_site, dtype=object)
        return ActiveSites(lattice, self._active_frac_coords(), labels[np.asarray(self.active_to_original, dtype=np.int64) // self.n_cells])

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


def make_supercell_with_properties(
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

