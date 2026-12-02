"""ΔE of each event from an external library (smol, CLEASE, ASE, project code)."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from kmcpy.callables import call_with_supported_keywords
from kmcpy.models.external.base import ExternalPropertyModel, as_number, normalize_ref


class ExternalDeltaEModel(ExternalPropertyModel):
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
        name: str = "ExternalDeltaEModel",
        **options,
    ) -> None:
        """``options`` are those of ``ExternalPropertyModel`` (runtime, mapping, units, ...)."""
        super().__init__(name=name, **options)
        self.delta_fn = delta_fn
        self.delta_ref = normalize_ref(delta_ref)
        self.delta_kwargs = dict(delta_kwargs or {})
        self.energy_fn = energy_fn
        self.energy_ref = normalize_ref(energy_ref)
        self.energy_kwargs = dict(energy_kwargs or {})
        has_delta = self.delta_fn is not None or self.delta_ref is not None
        has_energy = self.energy_fn is not None or self.energy_ref is not None
        if has_delta and has_energy:
            raise ValueError("ExternalDeltaEModel takes delta_fn or energy_fn, not both")
        # Energy of the current external occupation (energy_fn only); reset when it changes.
        self._energy_before: float | None = None

    def _external_changed(self) -> None:
        self._energy_before = None

    def _energy_mode(self) -> bool:
        if self._resolve_fn("delta") is not None:
            return False
        if self._resolve_fn("energy") is not None:
            return True
        raise RuntimeError("ExternalDeltaEModel needs delta_fn (or delta_ref) or energy_fn (or energy_ref)")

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
            values[position] = as_number(raw_value, self.unit_factor_to_mev, "delta_fn")
        return values

    def _energy(self, energy_fn, runtime, occupation: np.ndarray) -> float:
        """Total energy of an external occupation, in ``units``."""
        value = call_with_supported_keywords(
            energy_fn,
            {"runtime": runtime, "external_occupation": occupation, **self.energy_kwargs},
        )
        return as_number(value, 1.0, "energy_fn")

    def as_dict(self) -> dict[str, Any]:
        return {
            "@module": self.__class__.__module__,
            "@class": self.__class__.__name__,
            "name": self.name,
            "delta_ref": self.delta_ref,
            "delta_kwargs": dict(self.delta_kwargs),
            "energy_ref": self.energy_ref,
            "energy_kwargs": dict(self.energy_kwargs),
            **self._external_payload(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ExternalDeltaEModel":
        if not isinstance(data, dict):
            raise ValueError("ExternalDeltaEModel payload must be a JSON object")
        data = cls._unwrap_model_file(data)
        model = cls(
            # compute_ref/compute_kwargs: names before 0.5
            delta_ref=data.get("delta_ref", data.get("compute_ref")),
            delta_kwargs=data.get("delta_kwargs", data.get("compute_kwargs")),
            energy_ref=data.get("energy_ref"),
            energy_kwargs=data.get("energy_kwargs"),
            name=data.get("name", "ExternalDeltaEModel"),
            **cls._external_options(data),
        )
        model._check_stored_hash(data)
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
