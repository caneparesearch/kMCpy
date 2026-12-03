"""Batched, compiled rates of an ``LCEBarrierModel`` of plain LCE parts (internal).

``LCEBatchRates`` keeps the arrays the compiled kernel ``lce_barrier_rates``
needs (event sites, environments, an ``int64`` copy of the occupations, a
table of rates per environment configuration) and evaluates rates of many
events in one call. ``LCEBarrierModel`` builds one in ``initialize_state``
when both parts evaluate exactly like ``LocalClusterExpansion.predict``.
"""

import numpy as np

from kmcpy.event.base import EventLibrary
from kmcpy.event.hop import DEFAULT_HOP_STATE_CODES
from kmcpy.models.base import CompiledRates
from kmcpy.models.lce_kernels import LCEKernelInputs, lce_barrier_rates
from kmcpy.models.local_cluster_expansion import LocalClusterExpansion
from kmcpy.models.local_cluster_space import LocalClusterSpace
from kmcpy.units import BOLTZMANN_CONSTANT_MEV_PER_K


def uses_default_lce_evaluation(model) -> bool:
    """Return whether ``model`` evaluates exactly like ``LocalClusterExpansion.predict``."""
    model_type = type(model)
    return (
        isinstance(model, LocalClusterExpansion)
        and model_type.predict is LocalClusterExpansion.predict
        and model.cluster_space is not None
        and type(model.cluster_space).fill_correlations is LocalClusterSpace.fill_correlations
        and model.has_parameters()
        and model.cluster_space.cluster_site_indices is not None
    )


# Largest number of environment configurations whose rates are stored (two
# float64 per configuration, so at most 16 MiB).
MAX_RATE_TABLE_ROWS = 1 << 20


def _kernel_inputs_key(model) -> tuple:
    """Objects that ``model.kernel_inputs()`` is built from, compared by identity."""
    space = model.cluster_space
    return (
        model.keci,
        model.empty_cluster,
        model.parameter_orbit_fingerprints,
        model.parameter_local_environment_hash,
        space,
        space.cluster_site_indices,
        space.correlation_basis_indices,
        space.site_basis_values,
    )


def _same_correlations(a: LCEKernelInputs, b: LCEKernelInputs) -> bool:
    """Whether two parts compute the same correlation vector (the same cluster space)."""
    return a.correlation_count == b.correlation_count and all(
        np.array_equal(getattr(a, name), getattr(b, name))
        for name in ("orbit_offsets", "cluster_offsets", "sites", "basis", "site_basis_values", "cluster_masks")
    )


class LCEBatchRates:
    """Batched rates of an ``LCEBarrierModel`` whose parts are plain LCEs.

    It reads the state's occupation array in place (no copy), and rechecks
    the range of state values when the ``SimulationState`` object, its
    occupation array or its step counter changes unexpectedly.

    Rates are also stored per environment configuration and hop direction
    (see ``lce_barrier_rates``), because a rate depends on nothing else.
    The stored rates are dropped when the parameters (compared by identity,
    so assign new ``keci`` arrays rather than editing them in place), the
    temperature, or the attempt frequency change.
    """

    def __init__(self, kra_model, delta_e_model, event_library, state, events=None):
        self.kra_model = kra_model
        self.delta_e_model = delta_e_model
        # The sequence compute_rates is called with (checked by identity in can_evaluate).
        self.events = event_library.events if events is None else events
        self.event_count = len(event_library)
        mobile = event_library.mobile_site_indices
        self.from_sites = np.ascontiguousarray(mobile[:, 0])
        self.to_sites = np.ascontiguousarray(mobile[:, 1])
        self.hop_codes = (
            event_library.hop_codes
            if event_library.hop_codes is not None
            else np.tile(np.asarray(DEFAULT_HOP_STATE_CODES, dtype=np.int8), (self.event_count, 1))
        )
        self.site_source = event_library.site_source()
        self.env_buffer = np.empty(max(event_library.max_local_sites(), 1), dtype=self.site_source[1].dtype)
        if event_library.periodic is not None:
            self.env_length = event_library.periodic.width - 2
        else:
            env_lengths = np.diff(event_library.local_offsets)
            self.env_length = (
                int(env_lengths[0])
                if len(env_lengths) and np.all(env_lengths == env_lengths[0])
                else None
            )
        self._inputs_key = None
        self._sync_occupations(state)

    @classmethod
    def build(cls, model, *, event_library, state):
        """Return an evaluator, or ``None`` when the model/events are not eligible."""
        if event_library is None or state is None:
            return None
        if not uses_default_lce_evaluation(model.kra_model):
            return None
        if model.delta_e_model is not None and not uses_default_lce_evaluation(
            model.delta_e_model
        ):
            return None
        if isinstance(event_library, EventLibrary):
            return cls(model.kra_model, model.delta_e_model, event_library, state)
        # A plain sequence of hop events.
        library = EventLibrary()
        try:
            for event in event_library:
                library.add_event(event)
        except (TypeError, ValueError):
            return None
        return cls(model.kra_model, model.delta_e_model, library, state, events=event_library)

    def _sync_occupations(self, state) -> None:
        self.state = state
        self.occupations = state.occupations
        self.state_step = state.step
        # Events only swap occupations, so the range of values stays the
        # same until the occupations are replaced.
        if len(self.occupations):
            code_min = int(self.occupations.min())
            code_base = int(self.occupations.max()) - code_min + 1
        else:
            code_min, code_base = 0, 1
        if (code_min, code_base) != getattr(self, "_code_range", None):
            self._code_range = (code_min, code_base)
            self._inputs_key = None  # start a new rate table

    def can_evaluate(self, model, events, state) -> bool:
        return (
            events is self.events
            and len(events) == self.event_count
            and model.kra_model is self.kra_model
            and model.delta_e_model is self.delta_e_model
            and state is not None
        )

    def apply_event(self, event, state) -> None:
        if state is not self.state or state.occupations is not self.occupations:
            self._sync_occupations(state)
            return
        self.state_step = state.step

    def _kernel_arguments(self, settings) -> tuple:
        """Model and settings arguments of ``lce_barrier_rates``, rebuilt when they change."""
        attempt_frequency = float(settings.attempt_frequency)
        temperature = settings.temperature
        objects = _kernel_inputs_key(self.kra_model) + (
            () if self.delta_e_model is None else _kernel_inputs_key(self.delta_e_model)
        )
        runtime = (attempt_frequency, temperature)
        cached = self._inputs_key
        if (
            cached is not None
            and cached[1] == runtime
            and len(cached[0]) == len(objects)
            and all(old is new for old, new in zip(cached[0], objects))
        ):
            return cached[2]

        site_inputs = (
            self.delta_e_model.kernel_inputs()
            if self.delta_e_model is not None
            else LCEKernelInputs.empty()
        )
        code_min, code_base = self._code_range
        rows = None
        if self.env_length is not None and code_base ** self.env_length <= MAX_RATE_TABLE_ROWS:
            rows = code_base ** self.env_length
        rate_table = np.full((rows or 0, 2), np.nan)
        kra_inputs = self.kra_model.kernel_inputs()
        arguments = (
            *kra_inputs,
            self.delta_e_model is not None,
            self.delta_e_model is not None and _same_correlations(kra_inputs, site_inputs),
            *site_inputs,
            attempt_frequency,
            float(BOLTZMANN_CONSTANT_MEV_PER_K * temperature),
            rate_table,
            np.int64(code_min),
            np.int64(code_base),
        )
        # Compared by identity, so the key keeps these objects alive.
        self._inputs_key = (objects, runtime, arguments)
        return arguments

    def compiled_rates(self, settings, state) -> CompiledRates:
        if state is not self.state or state.occupations is not self.occupations or state.step != self.state_step:
            self._sync_occupations(state)
        arguments = (
            self.from_sites,
            self.to_sites,
            self.hop_codes,
            *self.site_source,
            self.env_buffer,
            *self._kernel_arguments(settings),
        )
        return CompiledRates(lce_barrier_rates, arguments, self.occupations, self._steps_applied)

    def _steps_applied(self, state) -> None:
        """Compiled steps updated ``self.occupations`` along with ``state``."""
        self.state = state
        self.state_step = state.step

    def compute(self, *, event_indices, settings, state) -> np.ndarray:
        kernel, arguments, occupations, _ = self.compiled_rates(settings, state)
        rates = np.empty(len(event_indices), dtype=np.float64)
        kernel(rates, np.asarray(event_indices, dtype=np.int64), occupations, *arguments)
        return rates
