"""
Base model classes used across kMCpy.
"""
from abc import ABC, abstractmethod
import logging
from typing import Callable, NamedTuple

import numpy as np
from monty.json import MSONable
from monty.serialization import dumpfn, loadfn

from kmcpy.event.hop import event_direction
from kmcpy.models.lce_kernels import arrhenius_rate
from kmcpy.units import BOLTZMANN_CONSTANT_MEV_PER_K
from kmcpy.models.registry import model_class_for_payload, model_class_for_type

logger = logging.getLogger(__name__) 
logging.getLogger('pymatgen').setLevel(logging.WARNING)


MODEL_FILETYPE = "kmcpy.model_file"


class CompiledRates(NamedTuple):
    """A model's rates as a numba kernel, for KMC steps run in compiled code.

    ``kernel(rates, event_indices, occupations, *arguments)`` must be an
    ``njit`` function that writes the rate in Hz of each event in
    ``event_indices`` into ``rates``, giving the same values as
    ``compute_rates``. ``occupations`` is the model's own ``int64``
    copy of the active-site occupations: the compiled steps swap the hop end
    sites in it as events happen, copy the result into the ``SimulationState``, and
    then call ``steps_applied(state)`` so the model knows its copy is current.
    """

    kernel: Callable
    arguments: tuple
    occupations: np.ndarray
    steps_applied: Callable
SUPPORTED_MODEL_FILETYPES = frozenset({MODEL_FILETYPE})


def require_model_file_payload(payload):
    """Validate and return a serialized model envelope dictionary."""
    if not isinstance(payload, dict):
        raise ValueError("Model file must be a JSON object")

    if payload.get("filetype") not in SUPPORTED_MODEL_FILETYPES:
        raise ValueError(
            f"Unsupported model filetype. Expected '{MODEL_FILETYPE}'."
        )

    return payload


def require_model_type(payload, model_type: str, legacy_types: tuple[str, ...] = ()):
    """Validate that a serialized model envelope declares the expected type (or an older name of it)."""
    data = require_model_file_payload(payload)
    observed = data.get("model_type")
    if observed != model_type and observed not in legacy_types:
        raise ValueError(f"Expected model_type '{model_type}', got '{observed}'")
    return data


class Model(MSONable, ABC):
    """Base class of every kMCpy model: serialization, files and state hooks.

    Two branches derive from it: ``PropertyModel`` (one number per event,
    e.g. a barrier or an energy change in meV) and ``RateModel`` (event rates
    in Hz, what a simulation needs). ``BarrierModel`` is a ``RateModel`` that
    gives barriers and turns them into Arrhenius rates.

    Constructor convention (pymatgen-style):
    - `as_dict` and `from_dict` handle structured data.
    - `to` and `from_file` handle file I/O.

    Model files come in two forms, both handled by ``from_file``:

    - the ``as_dict`` payload written by ``to``, with ``@module`` and
      ``@class``;
    - an envelope ``{"filetype": "kmcpy.model_file", "model_type": MODEL_TYPE,
      PAYLOAD_KEY: payload}``. Subclasses set ``MODEL_TYPE`` and, when the
      payload is nested, ``PAYLOAD_KEY``.

    The state hooks (``initialize_state``, ``apply_event``, ``extra_sites``)
    receive no lattice types: a model that needs the lattice reads
    ``state.lattice_structure``.

    Attributes:
        name (str, optional): Name of the model instance.
    """
    MODEL_TYPE: str | None = None
    #: Older names of ``MODEL_TYPE`` (also older payload keys); files with them still load.
    LEGACY_MODEL_TYPES: tuple[str, ...] = ()
    PAYLOAD_KEY: str | None = None

    def __init__(self, *args, **kwargs):
        self.name = kwargs.get("name", None)

    def extra_sites(self, event_library):
        """Sites each event's value depends on beyond its own, or ``None`` for none.

        The simulator updates an event's rate when one of its sites changes:
        its ``mobile_site_indices`` and ``local_site_indices``, plus these.
        Override this in models whose values use sites beyond those (e.g. a
        long-ranged external energy model); return one site list per event.
        """
        return None

    @property
    def uses_local_sites(self) -> bool:
        """Whether an event's value reads the occupations of its local sites.

        ``False`` means it depends only on the event's two end sites (and
        ``extra_sites``, if any), so the simulator leaves the local sites out
        of the event dependencies: fewer rates to update after each step.
        """
        return True

    def initialize_state(self, *, state, event_library=None, settings=None) -> None:
        """Build model-side caches from the starting state, once per run.

        Stateless models ignore this hook. Stateful adapters build their own
        occupation representation here instead of in every rate evaluation.
        """
        return None

    def apply_event(self, *, event, state) -> None:
        """Commit an accepted event (already applied to ``state``) to model-side state.

        Stateless models ignore this hook. Stateful adapters update only the
        changed sites here so their caches stay aligned with ``state``.
        """
        return None

    @staticmethod
    def load(model_file, model_type: str | None = None) -> "Model":
        """Load a model file of any registered model type.

        The class is taken from the file: the ``model_type`` of a
        ``kmcpy.model_file`` envelope, or the ``@module``/``@class`` of a
        payload written by ``to``. ``model_type`` (default
        ``"lce_barrier"``) is only used for files that carry neither.
        """
        payload = loadfn(model_file, cls=None)
        if isinstance(payload, dict) and "filetype" in payload:
            require_model_file_payload(payload)
            file_model_type = payload.get("model_type")
            if not isinstance(file_model_type, str) or not file_model_type.strip():
                raise ValueError("Model file must include a non-empty 'model_type'")
            return model_class_for_type(file_model_type).from_file(model_file)
        if isinstance(payload, dict) and "@module" in payload and "@class" in payload:
            model_class = model_class_for_payload(payload)
            if not callable(getattr(model_class, "from_file", None)):
                raise ValueError(
                    f"Serialized model class '{payload['@module']}."
                    f"{payload['@class']}' does not provide from_file()."
                )
            return model_class.from_file(model_file)
        return model_class_for_type(model_type or "lce_barrier").from_file(model_file)

    def __str__(self):
        """Return a compact string representation."""
        return self.__repr__()
    
    def __repr__(self):
        """Return a compact debug representation."""
        name = getattr(self, "name", None)
        if name is None:
            return f"{self.__class__.__name__}()"
        return f"{self.__class__.__name__}(name={name!r})"
    
    @abstractmethod
    def as_dict(self):
        """
        Convert the model object to a dictionary representation.
        """
        raise NotImplementedError("Subclasses must implement this method.")

    @classmethod
    @abstractmethod
    def from_dict(cls, d):
        """
        Create a model object from a dictionary representation.
        """
        raise NotImplementedError("Subclasses must implement this method.")

    @classmethod
    def from_file(cls, fname):
        """Create a model object from a serialized file or model-file envelope.

        Called on ``Model`` (or ``RateModel``, ``PropertyModel``), the model
        class is taken from the file (see ``load``).
        """
        if cls in (Model, RateModel, PropertyModel, BarrierModel):
            return Model.load(fname)
        logger.info("Loading %s from: %s", cls.__name__, fname)
        return cls.from_dict(loadfn(fname, cls=None))

    def to(self, fname, indent: int = 2):
        """Save the model's ``as_dict`` payload to a JSON file."""
        logger.info("Saving %s to: %s", self.__class__.__name__, fname)
        dumpfn(self.as_dict(), fname, indent=indent)

    @classmethod
    def _unwrap_model_file(cls, data):
        """Return the model payload from a model-file envelope, or ``data`` unchanged.

        Envelopes with ``filetype`` are validated against ``MODEL_TYPE``. For
        compatibility, an envelope without ``filetype`` is unwrapped when its
        ``model_type`` matches.
        """
        if not isinstance(data, dict) or cls.MODEL_TYPE is None:
            return data
        types = (cls.MODEL_TYPE, *cls.LEGACY_MODEL_TYPES)
        key = cls.PAYLOAD_KEY
        if key is not None and key not in data:
            # A file from before a rename keeps its payload under the old key.
            key = next((name for name in cls.LEGACY_MODEL_TYPES if name in data), key)
        if "filetype" in data:
            require_model_type(data, cls.MODEL_TYPE, cls.LEGACY_MODEL_TYPES)
        elif data.get("model_type") not in types or (key is not None and key not in data):
            return data
        if key is None:
            return data
        payload = data.get(key)
        if not isinstance(payload, dict):
            raise ValueError(
                f"{cls.__name__} model file is missing object key '{cls.PAYLOAD_KEY}'"
            )
        return payload


class PropertyModel(Model):
    """A model that gives one number per event, e.g. ``E_KRA`` or ``Delta E`` in meV.

    The value is for the event as it would happen from the current
    occupation of ``state``; a model whose value depends on the direction
    reads it from the occupation itself.
    """

    unit: str = "meV"

    @abstractmethod
    def predict(self, *, events, event_indices, state) -> np.ndarray:
        """Values of ``events[i]`` for each ``i`` in ``event_indices``, in ``unit``."""


class RateModel(Model):
    """A model that gives event rates in Hz: what a simulation runs on.

    ``compute_rates`` is batched, the same shape the simulation's hot loop
    uses; ``compute_rate`` derives one event's rate from it.
    """

    @abstractmethod
    def compute_rates(self, *, events, event_indices, settings, state) -> np.ndarray:
        """Rates in Hz of ``events[i]`` for each ``i`` in ``event_indices``.

        The simulation calls this once for all events, then after every step
        for the events that depend on it. ``settings`` is the run's
        ``SimulationSettings`` (temperature, attempt frequency, ...).
        """

    def compute_rate(self, *, event, settings, state) -> float:
        """Rate in Hz of one event (``compute_rates`` for that event)."""
        return float(
            self.compute_rates(
                events=[event], event_indices=np.zeros(1, dtype=np.int64), settings=settings, state=state
            )[0]
        )

    def compiled_rates(self, *, events, settings, state) -> "CompiledRates | None":
        """Return this model's rates as a ``CompiledRates`` kernel, or ``None``.

        With a kernel, KMC runs whole stretches of steps in compiled code
        instead of calling ``compute_rates`` and ``apply_event`` per step;
        ``apply_event`` is then not called for those steps. Models without
        one (the default) run step by step in Python. Experimental.
        """
        return None


class BarrierModel(RateModel):
    """A rate model whose rates come from barriers: ``rate = nu exp(-E / kT)``.

    Subclasses give barriers in meV (``compute_barriers``); the Arrhenius
    step, with the attempt frequency and temperature of the settings, is
    done here. An event that cannot happen from the current occupation (hop
    direction 0) has rate 0 and its barrier is not used.
    """

    @abstractmethod
    def compute_barriers(self, *, events, event_indices, settings, state) -> np.ndarray:
        """Barriers in meV of ``events[i]`` for each ``i`` in ``event_indices``.

        Only called for events that can happen from the current occupation.
        """

    def compute_rates(self, *, events, event_indices, settings, state) -> np.ndarray:
        event_indices = np.asarray(event_indices, dtype=np.int64)
        occupations = state.occupations
        possible = np.array(
            [event_direction(occupations, events[index]) != 0 for index in event_indices], dtype=bool
        )
        rates = np.zeros(len(event_indices), dtype=np.float64)
        if possible.any():
            barriers = np.asarray(
                self.compute_barriers(
                    events=events, event_indices=event_indices[possible], settings=settings, state=state
                ),
                dtype=np.float64,
            )
            attempt_frequency = float(settings.attempt_frequency)
            k_times_temperature = float(BOLTZMANN_CONSTANT_MEV_PER_K * settings.temperature)
            rates[possible] = [
                arrhenius_rate(attempt_frequency, float(barrier), k_times_temperature) for barrier in barriers
            ]
        return rates
