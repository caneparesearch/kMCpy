"""Settings of a simulation: what the user chose, one flat object.

``SimulationSettings`` holds the run settings of a ``Simulation``: the
keyword arguments of ``Simulation(...)`` and the ``run:`` section of an
input file. Values derived from the simulation parts (the mobile species
and its charge, when not given) are worked out when the simulation is run
and are never written back here.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from typing import Any, Mapping, Optional

from kmcpy.simulator.property import BUILTIN_PROPERTY_FIELDS, validate_schedule
from kmcpy.simulator.rate_sums import RATE_SUM_MODES
from kmcpy.simulator.transport import TRANSPORT_ESTIMATORS

# Keys a property callback spec may have (``property_callbacks`` entries).
PROPERTY_CALLBACK_KEYS = frozenset(
    {"callable", "name", "interval", "time_interval", "store", "max_records", "enabled"}
)

SETTING_UNITS = {
    "temperature": "K",
    "attempt_frequency": "Hz",
    "mobile_charge": "|e|",
    "property_sampling_interval": "steps",
    "property_sampling_time_interval": "s",
    "trajectory_keyframe_interval": "steps",
    "write_interval": "s (wall clock)",
}


@dataclass(frozen=True)
class SimulationSettings:
    """Run settings of a ``Simulation`` (units in ``SETTING_UNITS``).

    Attributes:
        temperature: Temperature in K.
        kmc_passes: Production passes. A pass is one step per site that can
            hold the mobile species.
        equilibration_passes: Passes run first without recording or
            advancing time.
        attempt_frequency: Attempt frequency in Hz.
        random_seed: Seed of the random numbers that pick events; ``None``
            gives a different run each time.
        rate_sum: How rates are summed to pick events: ``"tree"`` (fast for
            large cells) or ``"sequential"`` (picks events as kMCpy 0.3 did).
        name: Label of the run, recorded in the result file.
        dimension: Dimension of diffusion (1, 2 or 3) in the transport
            properties.
        mobile_species: Species whose hops are tracked. ``None``: the one
            species with a vacancy state in the site mapping (hop events).
        mobile_charge: Charge of the mobile species in units of |e| for the
            conductivity. ``None``: its oxidation state in the structure.
        property_sampling_interval: Steps between samples of the built-in
            and attached properties. ``None`` (with no time interval): once
            per pass.
        property_sampling_time_interval: Simulated time between samples in s.
        builtin_properties: Built-in properties to compute; all by default.
        property_callbacks: Attached properties given by import path, for
            input files: ``{"callable": "module:function", "name": ...,
            "interval": ..., "time_interval": ..., "store": ...,
            "max_records": ..., "enabled": ...}``. In Python, use
            ``Simulation.attach``.
        trajectory_keyframe_interval: Steps between full occupations stored
            in the trajectory. ``None``: no trajectory.
        trajectory_events: Also store the event and time of every step, so
            every step can be replayed from a keyframe.
        n_blocks: Blocks of equal passes the production run is cut into for
            the ``"blocks"`` transport estimator (values with jackknife
            errors over blocks; see ``kmcpy.simulator.transport``).
        transport_estimator: Estimator behind ``Results.jump_diffusivity``
            and the other transport attributes: ``"blocks"`` (with errors)
            or ``"start"`` (from the start of production, no errors), or a
            registered one. ``Results.transport(estimator)`` gives any of
            them after the run.
        write_interval: Wall-clock seconds between writes of the result
            file (with ``output=``); it is always written at the end, also
            when the run stops with an error. ``0``: after every pass. Writing
            often costs time (a few ms per write) but loses less of a run
            that is killed.
    """

    temperature: float
    kmc_passes: int
    equilibration_passes: int = 1000
    attempt_frequency: float = 1e13
    random_seed: Optional[int] = None
    rate_sum: str = "tree"
    name: str = "kmc"
    dimension: int = 3
    mobile_species: Optional[str] = None
    mobile_charge: Optional[float] = None
    property_sampling_interval: Optional[int] = None
    property_sampling_time_interval: Optional[float] = None
    builtin_properties: tuple[str, ...] = BUILTIN_PROPERTY_FIELDS
    property_callbacks: tuple[Mapping[str, Any], ...] = field(default_factory=tuple)
    trajectory_keyframe_interval: Optional[int] = None
    trajectory_events: bool = False
    n_blocks: int = 10
    transport_estimator: str = "blocks"
    write_interval: float = 10.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "builtin_properties", tuple(self.builtin_properties))
        object.__setattr__(
            self, "property_callbacks", tuple(dict(spec) for spec in self.property_callbacks)
        )
        if not self.temperature > 0:
            raise ValueError(f"temperature must be positive, not {self.temperature!r}")
        if not self.attempt_frequency > 0:
            raise ValueError(f"attempt_frequency must be positive, not {self.attempt_frequency!r}")
        _require_int("kmc_passes", self.kmc_passes, minimum=1)
        _require_int("equilibration_passes", self.equilibration_passes, minimum=0)
        if self.random_seed is not None:
            _require_int("random_seed", self.random_seed, minimum=0)
        if self.rate_sum not in RATE_SUM_MODES:
            raise ValueError(f"rate_sum must be one of {list(RATE_SUM_MODES)}, not {self.rate_sum!r}")
        if self.dimension not in (1, 2, 3):
            raise ValueError(f"dimension must be 1, 2 or 3, not {self.dimension!r}")
        if self.mobile_charge is not None and not self.mobile_charge > 0:
            raise ValueError(f"mobile_charge must be positive, not {self.mobile_charge!r}")
        validate_schedule(
            interval=self.property_sampling_interval,
            time_interval=self.property_sampling_time_interval,
        )
        unknown = sorted(set(self.builtin_properties) - set(BUILTIN_PROPERTY_FIELDS))
        if unknown:
            raise ValueError(
                f"Unknown built-in properties {unknown}; choose from {list(BUILTIN_PROPERTY_FIELDS)}"
            )
        for spec in self.property_callbacks:
            _validate_callback_spec(spec)
        if self.trajectory_keyframe_interval is not None:
            _require_int("trajectory_keyframe_interval", self.trajectory_keyframe_interval, minimum=1)
        _require_int("n_blocks", self.n_blocks, minimum=1)
        if self.transport_estimator not in TRANSPORT_ESTIMATORS:
            raise ValueError(
                f"transport_estimator must be one of {sorted(TRANSPORT_ESTIMATORS)}, "
                f"not {self.transport_estimator!r}"
            )
        if not (isinstance(self.write_interval, (int, float)) and self.write_interval >= 0):
            raise ValueError(f"write_interval must be a number of seconds >= 0, not {self.write_interval!r}")
        if not isinstance(self.trajectory_events, bool):
            raise TypeError("trajectory_events must be True or False")
        if self.trajectory_events and self.trajectory_keyframe_interval is None:
            raise ValueError(
                "trajectory_events needs trajectory_keyframe_interval: events are "
                "replayed from a keyframe"
            )

    @property
    def builtin_enabled(self) -> dict[str, bool]:
        """Each built-in property and whether it is computed."""
        return {name: name in self.builtin_properties for name in BUILTIN_PROPERTY_FIELDS}

    def as_dict(self) -> dict[str, Any]:
        """Plain values (lists, not tuples), as in the ``run:`` section of an input file."""
        data = asdict(self)
        data["builtin_properties"] = list(self.builtin_properties)
        data["property_callbacks"] = [dict(spec) for spec in self.property_callbacks]
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "SimulationSettings":
        unknown = sorted(set(data) - set(SETTING_NAMES))
        if unknown:
            raise ValueError(f"Unknown settings {unknown}; valid settings: {sorted(SETTING_NAMES)}")
        return cls(**data)


SETTING_NAMES = frozenset(item.name for item in fields(SimulationSettings))


def _require_int(name: str, value: Any, *, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer, not {value!r}")
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}, not {value}")


def _validate_callback_spec(spec: Mapping[str, Any]) -> None:
    unknown = sorted(set(spec) - PROPERTY_CALLBACK_KEYS)
    if unknown:
        raise ValueError(f"Unknown keys in property callback spec: {unknown}")
    callable_ref = spec.get("callable")
    if not isinstance(callable_ref, str) or not callable_ref.strip():
        raise ValueError("Each property callback spec needs 'callable': 'module:function'")
    validate_schedule(interval=spec.get("interval"), time_interval=spec.get("time_interval"))
    if spec.get("max_records") is not None:
        _require_int("property callback max_records", spec["max_records"], minimum=1)
    for key in ("store", "enabled"):
        if key in spec and not isinstance(spec[key], bool):
            raise TypeError(f"property callback {key!r} must be True or False")
