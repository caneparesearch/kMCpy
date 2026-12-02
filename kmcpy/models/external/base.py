"""Shared machinery of models that take their values from an external library.

``ExternalPropertyModel`` keeps an external runtime (smol, CLEASE, ASE,
project code) in sync with the kMCpy occupation: ``initialize_state`` builds
the external occupation once through an ``ExternalSiteMapping``,
``apply_event`` updates the two changed sites (and calls ``apply_fn``), and
``extra_sites`` widens rate updates to ``interaction_cutoff``. Subclasses
implement ``predict`` (e.g. ``ExternalDeltaEModel``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Optional
import warnings

import numpy as np
from pymatgen.core import Lattice, Structure

from kmcpy.callables import resolve_callable_reference, supported_keyword_names
from kmcpy.models.base import PropertyModel
from kmcpy.models.external.site_mapping import ExternalSiteMapping
from kmcpy.structure.active_site_order import ActiveSiteOrder

_UNIT_FACTORS_TO_MEV = {
    "mev": 1.0,
    "ev": 1000.0,
}


@dataclass(frozen=True)
class MappedOccupationChange:
    """One local occupation change in both kMCpy and external coordinates."""

    kmcpy_site: int
    external_site: int
    old_state: int
    new_state: int
    old_value: Any
    new_value: Any

    def as_flip(self) -> tuple[int, Any]:
        """Return ``(external_site, new_value)`` for smol-style APIs."""
        return (self.external_site, self.new_value)

    def as_system_change_tuple(self) -> tuple[int, Any, Any]:
        """Return ``(external_site, old_value, new_value)``."""
        return (self.external_site, self.old_value, self.new_value)


class ExternalPropertyModel(PropertyModel):
    """Base of models whose values come from an external runtime (see the module docstring).

    ``runtime`` (or ``runtime_ref`` + ``runtime_kwargs``, a factory) is the
    external object; ``external_sites``, ``state_mapping``, ... describe the
    external occupation (see ``ExternalSiteMapping``); ``apply_fn`` (or
    ``apply_ref``) commits an accepted event to the runtime, called as
    ``apply_fn(runtime=, external_occupation=, changes=, event=, state=,
    **apply_kwargs)`` before the cached external occupation is updated.
    ``interaction_cutoff`` (Angstrom) is how far the external model reaches
    from an event's end sites (see ``extra_sites``). Values returned in
    ``units`` (``"eV"`` or ``"meV"``) are converted to meV.
    """

    def __init__(
        self,
        *,
        apply_fn=None,
        apply_ref: str | None = None,
        apply_kwargs: Optional[dict[str, Any]] = None,
        runtime: Any = None,
        runtime_ref: str | None = None,
        runtime_kwargs: Optional[dict[str, Any]] = None,
        external_sites: Mapping[Any, Any] | Sequence[Any] | None = None,
        state_mapping: Mapping[Any, Any] | Sequence[Any] | None = None,
        state_mapping_by_site: Mapping[Any, Any] | Sequence[Any] | None = None,
        initial_occupation: Sequence[Any] | np.ndarray | None = None,
        external_size: int | None = None,
        external_fill_value: Any = 0,
        external_dtype: str | None = None,
        active_site_order: ActiveSiteOrder | Mapping[str, Any] | None = None,
        active_site_order_hash: str | None = None,
        units: str = "eV",
        interaction_cutoff: float | None = None,
        name: str | None = None,
    ) -> None:
        super().__init__(name=name or type(self).__name__)
        if interaction_cutoff is not None and not float(interaction_cutoff) > 0:
            raise ValueError(f"{type(self).__name__} interaction_cutoff must be positive (Angstrom)")
        self.interaction_cutoff = None if interaction_cutoff is None else float(interaction_cutoff)
        self.apply_fn = apply_fn
        self.apply_ref = normalize_ref(apply_ref)
        self.apply_kwargs = dict(apply_kwargs or {})
        self.runtime = runtime
        self.runtime_ref = normalize_ref(runtime_ref)
        self.runtime_kwargs = dict(runtime_kwargs or {})
        self.external_mapping = ExternalSiteMapping(
            external_sites=external_sites,
            state_mapping=state_mapping,
            state_mapping_by_site=state_mapping_by_site,
            initial_occupation=initial_occupation,
            external_size=external_size,
            external_fill_value=external_fill_value,
            external_dtype=external_dtype,
        )
        self.active_site_order = _normalize_active_site_order(active_site_order)
        normalized_site_order_hash = normalize_ref(active_site_order_hash)
        if (
            self.active_site_order is not None
            and normalized_site_order_hash is not None
            and not self.active_site_order.matches_fingerprint(normalized_site_order_hash)
        ):
            raise ValueError(
                f"{type(self).__name__} active_site_order_hash does not match "
                "the active_site_order fingerprint."
            )
        self.active_site_order_hash = (
            self.active_site_order.fingerprint
            if self.active_site_order is not None
            else normalized_site_order_hash
        )
        self.units = _normalize_energy_units(units)

        self.external_occupation: np.ndarray | None = None
        self._resolved: dict[str, Any] = {}

    def _external_changed(self) -> None:
        """Called when the external occupation is (re)built or an event is applied; for caches."""

    def initialize_state(self, *, state, event_library=None, settings=None) -> None:
        """Build and validate external occupation caches once."""
        occupations = list(state.occupations)
        self._set_active_site_order(state.lattice_structure.active_site_order)
        self._validate_kmcpy_site_order(len(occupations))
        self.external_mapping.prepare(len(occupations))
        self.external_occupation = self.external_mapping.build_external_occupation(occupations)
        self._validate_event_mappings(event_library, occupations)
        self._external_changed()
        self._resolve_runtime()

    @property
    def unit_factor_to_mev(self) -> float:
        """Conversion factor from configured units to meV."""
        return _unit_factor_to_mev(self.units)

    @property
    def external_site_order_hash(self) -> str:
        """Order-sensitive hash of the active-site to external-site mapping."""
        return self.external_mapping.order_hash

    def _resolve_runtime(self):
        if self.runtime is None and self.runtime_ref is not None:
            self.runtime = resolve_callable_reference(self.runtime_ref)(
                **self.runtime_kwargs
            )
        return self.runtime

    def _resolve_fn(self, kind: str):
        """The ``<kind>_fn`` callable (from ``<kind>_fn`` or ``<kind>_ref``)."""
        func = getattr(self, f"{kind}_fn")
        if func is not None:
            return func
        ref = getattr(self, f"{kind}_ref")
        if ref is None:
            return None
        if kind not in self._resolved:
            self._resolved[kind] = resolve_callable_reference(ref)
        return self._resolved[kind]

    def _check_kwargs(self, func, kwargs: dict[str, Any], label: str) -> None:
        accepted = supported_keyword_names(func)
        if accepted is not None:
            unused = sorted(set(kwargs) - accepted)
            if unused:
                raise TypeError(f"{type(self).__name__} {label} contains keys not accepted by {func}: {unused}")

    def extra_sites(self, event_library):
        """Active sites each event's value uses (see ``Model.extra_sites``).

        With ``interaction_cutoff``: the event's own sites plus every active
        site within the cutoff of either end site. Without it: ``None`` (the
        event's own sites and ``local_site_indices``), with a warning.
        """
        if self.interaction_cutoff is None:
            warnings.warn(
                f"{type(self).__name__} has no interaction_cutoff, so an event's rate is "
                "only updated when its own sites or local environment change. If "
                "the external model reaches beyond the event cutoff, rates "
                "go stale; set interaction_cutoff (Angstrom) to its largest "
                "cluster diameter.",
                UserWarning,
                stacklevel=2,
            )
            return None
        neighbors = self._active_site_neighbors(event_library)
        return [
            sorted(
                {
                    *(int(site) for site in event.mobile_site_indices),
                    *(int(site) for site in event.local_site_indices),
                    *(
                        neighbor
                        for site in event.mobile_site_indices
                        for neighbor in neighbors[int(site)]
                    ),
                }
            )
            for event in event_library.events
        ]

    def _active_site_neighbors(self, event_library) -> list[set[int]]:
        """Active sites within ``interaction_cutoff`` of each active site."""
        order = self.active_site_order
        if (order is None or not order.has_geometry) and getattr(
            event_library, "index_metadata", None
        ) is not None:
            order = ActiveSiteOrder.from_dict(event_library.index_metadata)
        if order is None or not order.has_geometry:
            raise ValueError(
                f"{type(self).__name__} interaction_cutoff needs active-site positions; "
                "pass active_site_order or use events generated from a LatticeStructure."
            )
        active_sites = Structure(
            Lattice(order.supercell_lattice),
            ["H"] * order.active_site_count,
            order.active_site_frac_coords,
        )
        centers, points, _, _ = active_sites.get_neighbor_list(self.interaction_cutoff)
        neighbors = [set() for _ in range(order.active_site_count)]
        for center, point in zip(centers.tolist(), points.tolist()):
            neighbors[center].add(point)
        return neighbors

    def _set_active_site_order(self, active_site_order) -> None:
        if active_site_order is None:
            return
        normalized = _normalize_active_site_order(active_site_order)
        if (
            self.active_site_order_hash is not None
            and not normalized.matches_fingerprint(self.active_site_order_hash)
        ):
            raise ValueError(
                f"{type(self).__name__} active-site order hash does not "
                "match the current kMCpy active-site order."
            )
        self.active_site_order = normalized
        self.active_site_order_hash = normalized.fingerprint

    def _validate_kmcpy_site_order(self, occupation_count: int) -> None:
        if self.active_site_order is None:
            return
        if self.active_site_order.active_site_count != int(occupation_count):
            raise ValueError(
                f"{type(self).__name__} active-site order contains "
                f"{self.active_site_order.active_site_count} active sites, "
                f"but the simulation state contains {occupation_count} occupations."
            )

    def _ensure_initialized(self, state) -> None:
        if self.external_occupation is None or not self.external_mapping.is_prepared:
            self.initialize_state(state=state)

    def _changes_from_pre_state(self, event, occupations) -> list[MappedOccupationChange]:
        from_site, to_site = (int(site) for site in event.mobile_site_indices)
        from_state = int(occupations[from_site])
        to_state = int(occupations[to_site])
        return self._mapped_changes(
            (
                (from_site, from_state, to_state),
                (to_site, to_state, from_state),
            )
        )

    def _changes_from_post_state(self, event, occupations) -> list[MappedOccupationChange]:
        from_site, to_site = (int(site) for site in event.mobile_site_indices)
        from_state = int(occupations[from_site])
        to_state = int(occupations[to_site])
        return self._mapped_changes(
            (
                (from_site, to_state, from_state),
                (to_site, from_state, to_state),
            )
        )

    def _mapped_changes(
        self, changes: Sequence[tuple[int, int, int]]
    ) -> list[MappedOccupationChange]:
        mapping = self.external_mapping
        mapped = []
        for kmcpy_site, old_state, new_state in changes:
            external_site = mapping.external_site(kmcpy_site)
            old_value = mapping.external_value(kmcpy_site, old_state)
            new_value = mapping.external_value(kmcpy_site, new_state)
            if old_value == new_value:
                continue
            mapped.append(
                MappedOccupationChange(
                    kmcpy_site=int(kmcpy_site),
                    external_site=external_site,
                    old_state=int(old_state),
                    new_state=int(new_state),
                    old_value=old_value,
                    new_value=new_value,
                )
            )
        return mapped

    def _validate_event_mappings(self, event_library, occupations: Sequence[int]) -> None:
        events = getattr(event_library, "events", None)
        if events is None:
            return
        for event_index, event in enumerate(events):
            try:
                self._changes_from_pre_state(event, occupations)
            except (IndexError, KeyError, ValueError) as exc:
                raise ValueError(
                    f"{type(self).__name__} occupation mapping is incompatible "
                    f"with event {event_index}"
                ) from exc

    def apply_event(self, *, event, state) -> None:
        """Commit one accepted event to the external runtime and cache."""
        self._ensure_initialized(state)
        changes = self._changes_from_post_state(event, state.occupations)
        if not changes:
            return

        self._external_changed()
        apply_fn = self._resolve_fn("apply")
        if apply_fn is not None:
            apply_fn(
                runtime=self._resolve_runtime(),
                external_occupation=self.external_occupation,
                changes=changes,
                event=event,
                state=state,
                **self.apply_kwargs,
            )

        for change in changes:
            self.external_occupation[change.external_site] = change.new_value

    def _external_payload(self) -> dict[str, Any]:
        """The serialized fields this base class owns (see ``as_dict`` of the subclasses)."""
        return {
            "apply_ref": self.apply_ref,
            "apply_kwargs": dict(self.apply_kwargs),
            "runtime_ref": self.runtime_ref,
            "runtime_kwargs": dict(self.runtime_kwargs),
            **self.external_mapping.as_dict(),
            "active_site_order": (
                self.active_site_order.as_dict() if self.active_site_order is not None else None
            ),
            "active_site_order_hash": self.active_site_order_hash,
            "external_site_order_hash": self.external_site_order_hash,
            "units": self.units,
            "interaction_cutoff": self.interaction_cutoff,
        }

    @staticmethod
    def _external_options(data: dict[str, Any]) -> dict[str, Any]:
        """Constructor arguments of the base class from a payload (``site_mapping`` before 0.5)."""
        return dict(
            apply_ref=data.get("apply_ref"),
            apply_kwargs=data.get("apply_kwargs"),
            runtime_ref=data.get("runtime_ref"),
            runtime_kwargs=data.get("runtime_kwargs"),
            external_sites=data.get("external_sites", data.get("site_mapping")),
            state_mapping=data.get("state_mapping"),
            state_mapping_by_site=data.get("state_mapping_by_site"),
            initial_occupation=data.get("initial_occupation"),
            external_size=data.get("external_size"),
            external_fill_value=data.get("external_fill_value", 0),
            external_dtype=data.get("external_dtype"),
            active_site_order=data.get("active_site_order"),
            active_site_order_hash=data.get("active_site_order_hash"),
            units=data.get("units", "eV"),
            interaction_cutoff=data.get("interaction_cutoff"),
        )

    def _check_stored_hash(self, data: dict[str, Any]) -> None:
        stored = data.get("external_site_order_hash")
        if stored is not None and str(stored) != self.external_site_order_hash:
            raise ValueError(
                f"{type(self).__name__} external_site_order_hash does not "
                "match its external_sites/external_size metadata."
            )


def _normalize_energy_units(units: str) -> str:
    token = str(units).strip()
    if token.lower() not in _UNIT_FACTORS_TO_MEV:
        raise ValueError("External model units must be 'meV' or 'eV'")
    return "meV" if token.lower() == "mev" else "eV"


def _unit_factor_to_mev(units: str) -> float:
    return _UNIT_FACTORS_TO_MEV[str(units).lower()]


def as_number(value, factor: float, source: str) -> float:
    """``value`` (returned by a user function, named ``source`` in errors) times ``factor``."""
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise TypeError(f"{source} must return a number")
    return float(value) * factor


def normalize_ref(ref: str | None) -> str | None:
    if ref is None:
        return None
    token = str(ref).strip()
    return token or None


def _normalize_active_site_order(
    active_site_order: ActiveSiteOrder | Mapping[str, Any] | None,
) -> ActiveSiteOrder | None:
    if active_site_order is None:
        return None
    if isinstance(active_site_order, ActiveSiteOrder):
        return active_site_order
    if isinstance(active_site_order, Mapping):
        return ActiveSiteOrder.from_dict(active_site_order)
    raise TypeError(
        "active_site_order must be an ActiveSiteOrder, a serialized "
        "mapping, or None"
    )
