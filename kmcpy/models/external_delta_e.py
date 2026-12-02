"""ΔE of each event from an external library (smol, CLEASE, ASE, project code)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import logging
from typing import Any, Optional
import warnings

import numpy as np
from pymatgen.core import Lattice, Structure

from kmcpy.callables import (
    call_with_supported_keywords,
    resolve_callable_reference,
    supported_keyword_names,
)
from kmcpy.models.base import PropertyModel
from kmcpy.models.external_site_mapping import ExternalSiteMapping
from kmcpy.structure.active_site_order import ActiveSiteOrder

logger = logging.getLogger(__name__)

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


class ExternalDeltaEModel(PropertyModel):
    """ΔE = ``E_after_hop - E_before_hop`` of each event from an external library.

    Give one of:

    - ``delta_fn`` (fast): the library computes the energy change of the
      changed sites. It is called as::

          delta_fn(
              runtime=runtime,
              external_occupation=external_occupation,
              changes=changes,
              event=event,
              state=state,
              **delta_kwargs,
          )

      where ``changes`` lists the ``MappedOccupationChange`` of the event's
      two end sites (old -> new). It may accept only the keywords it needs.
    - ``energy_fn`` (simple, slower): the library gives the total energy of
      an external occupation, called as
      ``energy_fn(runtime=runtime, external_occupation=occupation, **energy_kwargs)``.
      kMCpy computes the energy after the hop and subtracts the energy before
      it (cached until an event is applied), so each rate update costs one
      total-energy evaluation.

    Values are in ``units`` (``"eV"`` or ``"meV"``) and converted to meV.

    ``external_sites`` (``{kmcpy_site: external_site}`` or a sequence) and
    ``state_mapping`` translate kMCpy active sites and state indices to the
    library's site order and occupation values (see ``ExternalSiteMapping``);
    without them the library sees kMCpy indices. ``initialize_state`` builds
    the external occupation once; ``apply_event`` updates the accepted end
    sites in place and calls ``apply_fn`` (same keywords as ``delta_fn``)
    first, to keep a live external evaluator in sync.

    ``interaction_cutoff`` (Angstrom) tells kMCpy how far the external energy
    reaches: an event's energy change uses the sites within that distance of
    its two end sites, so its rate is updated when one of them changes. Set it
    to the largest cluster diameter of the external model. Without it, kMCpy
    assumes the energy change only uses the event's own sites and
    ``local_site_indices``, and warns that rates go stale if the external model
    reaches further.
    """

    MODEL_TYPE = "external_delta_e"
    LEGACY_MODEL_TYPES = ("site_energy",)
    PAYLOAD_KEY = "external_delta_e"

    def __init__(
        self,
        delta_fn=None,
        *,
        delta_ref: str | None = None,
        delta_kwargs: Optional[dict[str, Any]] = None,
        energy_fn=None,
        energy_ref: str | None = None,
        energy_kwargs: Optional[dict[str, Any]] = None,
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
        name: str = "ExternalDeltaEModel",
    ) -> None:
        super().__init__(name=name)
        if interaction_cutoff is not None and not float(interaction_cutoff) > 0:
            raise ValueError("ExternalDeltaEModel interaction_cutoff must be positive (Angstrom)")
        self.interaction_cutoff = (
            None if interaction_cutoff is None else float(interaction_cutoff)
        )
        self.delta_fn = delta_fn
        self.delta_ref = _normalize_optional_ref(delta_ref)
        self.delta_kwargs = dict(delta_kwargs or {})
        self.energy_fn = energy_fn
        self.energy_ref = _normalize_optional_ref(energy_ref)
        self.energy_kwargs = dict(energy_kwargs or {})
        has_delta = self.delta_fn is not None or self.delta_ref is not None
        has_energy = self.energy_fn is not None or self.energy_ref is not None
        if has_delta and has_energy:
            raise ValueError("ExternalDeltaEModel takes delta_fn or energy_fn, not both")
        self.apply_fn = apply_fn
        self.apply_ref = _normalize_optional_ref(apply_ref)
        self.apply_kwargs = dict(apply_kwargs or {})
        self.runtime = runtime
        self.runtime_ref = _normalize_optional_ref(runtime_ref)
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
        self.active_site_order = _normalize_active_site_order(
            active_site_order
        )
        normalized_site_order_hash = _normalize_optional_ref(active_site_order_hash)
        if (
            self.active_site_order is not None
            and normalized_site_order_hash is not None
            and normalized_site_order_hash != self.active_site_order.fingerprint
        ):
            raise ValueError(
                "ExternalDeltaEModel active_site_order_hash does not match "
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
        # Energy of the current external occupation (energy_fn only); reset by apply_event.
        self._energy_before: float | None = None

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
        """The ``delta``, ``energy`` or ``apply`` callable (from ``<kind>_fn`` or ``<kind>_ref``)."""
        func = getattr(self, f"{kind}_fn")
        if func is not None:
            return func
        ref = getattr(self, f"{kind}_ref")
        if ref is None:
            return None
        if kind not in self._resolved:
            self._resolved[kind] = resolve_callable_reference(ref)
        return self._resolved[kind]

    def _energy_mode(self) -> bool:
        if self._resolve_fn("delta") is not None:
            return False
        if self._resolve_fn("energy") is not None:
            return True
        raise RuntimeError("ExternalDeltaEModel needs delta_fn (or delta_ref) or energy_fn (or energy_ref)")

    def _check_kwargs(self, func, kwargs: dict[str, Any], label: str) -> None:
        accepted = supported_keyword_names(func)
        if accepted is not None:
            unused = sorted(set(kwargs) - accepted)
            if unused:
                raise TypeError(f"ExternalDeltaEModel {label} contains keys not accepted by {func}: {unused}")

    def initialize_state(self, *, state, event_library=None, settings=None) -> None:
        """Build and validate external occupation caches once."""
        occupations = list(state.occupations)
        self._set_active_site_order(state.lattice_structure.active_site_order)
        self._validate_kmcpy_site_order(len(occupations))
        self.external_mapping.prepare(len(occupations))
        self.external_occupation = self.external_mapping.build_external_occupation(
            occupations
        )
        self._validate_event_mappings(event_library, occupations)
        self._energy_before = None
        self._resolve_runtime()

    def extra_sites(self, event_library):
        """Active sites each event's energy change uses (see ``Model.extra_sites``).

        With ``interaction_cutoff``: the event's own sites plus every active
        site within the cutoff of either end site. Without it: ``None`` (the
        event's own sites and ``local_site_indices``), with a warning.
        """
        if self.interaction_cutoff is None:
            warnings.warn(
                "ExternalDeltaEModel has no interaction_cutoff, so an event's rate is "
                "only updated when its own sites or local environment change. If "
                "the external energy model reaches beyond the event cutoff, rates "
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
                "ExternalDeltaEModel interaction_cutoff needs active-site positions; "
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
            and normalized.fingerprint != self.active_site_order_hash
        ):
            raise ValueError(
                "ExternalDeltaEModel active-site order hash does not "
                "match the current kMCpy active-site order."
            )
        self.active_site_order = normalized
        self.active_site_order_hash = normalized.fingerprint

    def _validate_kmcpy_site_order(self, occupation_count: int) -> None:
        if self.active_site_order is None:
            return
        if self.active_site_order.active_site_count != int(occupation_count):
            raise ValueError(
                "ExternalDeltaEModel active-site order contains "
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
                    "ExternalDeltaEModel occupation mapping is incompatible "
                    f"with event {event_index}"
                ) from exc

    def predict(self, *, events, event_indices, state) -> np.ndarray:
        """``E_after_hop - E_before_hop`` in meV of ``events[i]`` for each ``i`` in ``event_indices``.

        Each event is taken in the direction it would happen from ``state``.
        """
        self._ensure_initialized(state)
        runtime = self._resolve_runtime()
        values = np.zeros(len(event_indices), dtype=np.float64)
        if self._energy_mode():
            energy_fn = self._resolve_fn("energy")
            self._check_kwargs(energy_fn, self.energy_kwargs, "energy_kwargs")
            if self._energy_before is None:
                self._energy_before = self._energy(energy_fn, runtime, self.external_occupation)
            for position, event_index in enumerate(event_indices):
                changes = self._changes_from_pre_state(events[event_index], state.occupations)
                if not changes:
                    continue
                after = self.external_occupation.copy()
                for change in changes:
                    after[change.external_site] = change.new_value
                values[position] = self._energy(energy_fn, runtime, after) - self._energy_before
            return values * self.unit_factor_to_mev

        delta_fn = self._resolve_fn("delta")
        self._check_kwargs(delta_fn, self.delta_kwargs, "delta_kwargs")
        for position, event_index in enumerate(event_indices):
            event = events[event_index]
            changes = self._changes_from_pre_state(event, state.occupations)
            if not changes:
                continue
            raw_value = call_with_supported_keywords(
                delta_fn,
                {
                    "runtime": runtime,
                    "external_occupation": self.external_occupation,
                    "changes": changes,
                    "event": event,
                    "state": state,
                    **self.delta_kwargs,
                },
            )
            values[position] = _numeric_delta_to_mev(raw_value, self.unit_factor_to_mev)
        return values

    def _energy(self, energy_fn, runtime, occupation: np.ndarray) -> float:
        """Total energy of an external occupation, in ``units``."""
        value = call_with_supported_keywords(
            energy_fn,
            {"runtime": runtime, "external_occupation": occupation, **self.energy_kwargs},
        )
        return _numeric_delta_to_mev(value, 1.0)

    def apply_event(self, *, event, state) -> None:
        """Commit one accepted event to the external runtime and cache."""
        self._ensure_initialized(state)
        changes = self._changes_from_post_state(event, state.occupations)
        if not changes:
            return

        self._energy_before = None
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

    def as_dict(self) -> dict[str, Any]:
        return {
            "@module": self.__class__.__module__,
            "@class": self.__class__.__name__,
            "name": self.name,
            "delta_ref": self.delta_ref,
            "delta_kwargs": dict(self.delta_kwargs),
            "energy_ref": self.energy_ref,
            "energy_kwargs": dict(self.energy_kwargs),
            "apply_ref": self.apply_ref,
            "apply_kwargs": dict(self.apply_kwargs),
            "runtime_ref": self.runtime_ref,
            "runtime_kwargs": dict(self.runtime_kwargs),
            **self.external_mapping.as_dict(),
            "active_site_order": (
                self.active_site_order.as_dict()
                if self.active_site_order is not None
                else None
            ),
            "active_site_order_hash": self.active_site_order_hash,
            "external_site_order_hash": self.external_site_order_hash,
            "units": self.units,
            "interaction_cutoff": self.interaction_cutoff,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ExternalDeltaEModel":
        if not isinstance(data, dict):
            raise ValueError("ExternalDeltaEModel payload must be a JSON object")
        data = cls._unwrap_model_file(data)
        model = cls(
            # compute_ref/compute_kwargs/site_mapping: names before 0.5
            delta_ref=data.get("delta_ref", data.get("compute_ref")),
            delta_kwargs=data.get("delta_kwargs", data.get("compute_kwargs")),
            energy_ref=data.get("energy_ref"),
            energy_kwargs=data.get("energy_kwargs"),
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
            name=data.get("name", "ExternalDeltaEModel"),
        )
        stored_external_hash = data.get("external_site_order_hash")
        if (
            stored_external_hash is not None
            and str(stored_external_hash) != model.external_site_order_hash
        ):
            raise ValueError(
                "ExternalDeltaEModel external_site_order_hash does not "
                "match its external_sites/external_size metadata."
            )
        return model

    def __repr__(self) -> str:
        source = (
            f"delta_ref={self.delta_ref!r}" if self.energy_fn is None and self.energy_ref is None
            else f"energy_ref={self.energy_ref!r}"
        )
        return f"ExternalDeltaEModel({source}, runtime_ref={self.runtime_ref!r}, units={self.units!r})"


def constant_delta_e(
    event=None,
    state=None,
    value: float = 0.0,
    **kwargs,
) -> float:
    """``delta_fn`` that returns ``value`` for every event (for examples and tests)."""
    return float(value)


def _normalize_energy_units(units: str) -> str:
    token = str(units).strip()
    if token.lower() not in _UNIT_FACTORS_TO_MEV:
        raise ValueError("ExternalDeltaEModel units must be 'meV' or 'eV'")
    return "meV" if token.lower() == "mev" else "eV"


def _unit_factor_to_mev(units: str) -> float:
    return _UNIT_FACTORS_TO_MEV[str(units).lower()]


def _numeric_delta_to_mev(value, unit_factor_to_mev: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise TypeError(
            "ExternalDeltaEModel delta_fn/energy_fn must return a number"
        )
    return float(value) * unit_factor_to_mev


def _normalize_optional_ref(ref: str | None) -> str | None:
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
