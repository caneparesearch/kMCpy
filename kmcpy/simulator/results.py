"""Results of a run: ``Results``, ``Trajectory`` and the HDF5 result file.

``Simulation.run`` returns a ``Results``; ``Results.from_file`` reads one
back. A run with ``output=`` writes one HDF5 file while it runs (layout
below; every ``write_interval`` seconds of wall time, after the pass in
which it passes), so a run stopped early keeps what was already written;
the file is marked ``complete`` at the end.

::

    run.h5
    ├── attrs: filetype="kmcpy.results", format_version, kmcpy_version,
    │          numpy_version, numba_version, h5py_version, random_seed, complete
    ├── simulation            JSON text: Simulation.as_dict() (inputs and settings)
    ├── units                 attrs: quantity -> unit
    ├── series/               time, msd, jump_diffusivity, ..., total_displacement_x/y/z
    │                         (1-D float64; values from the start of production)
    ├── blocks/               start_step, end_step, start_time, end_time,
    │                         total_displacement_x/y/z, squared_displacement_sum,
    │                         squared_hop_sum (1-D float64, one entry per block);
    │                         attrs n_ions, volume, charge, temperature, dimension
    ├── properties/<name>/    step (int64), time (float64), value (numeric, or
    │                         JSON text for other values)
    ├── final/                occupation (int8), displacement (float64 [ions, 3]),
    │                         hop_counter (int64), squared_hop_sum (float64 [ions]),
    │                         step, time
    ├── events/sites          int32 [n_events, 2]: the two sites of each event
    ├── events/library/       the index arrays of an EventLibrary given as events
                              (mobile_site_indices, local_offsets, local_sites; the
                              simulation JSON refers to them with "arrays_in")
    └── trajectory/           only with trajectory_keyframe_interval;
        │                     attrs keyframe_interval, start_step, includes_equilibration
        ├── keyframe_step         int64 [k]
        ├── keyframe_time         float64 [k]
        ├── keyframe_occupation   int8 [k, n_active_sites]
        ├── event                 int32 [n_steps]   only with trajectory_events
        └── time                  float64 [n_steps] only with trajectory_events

Occupations are species indices of the active sites. Numeric datasets are
chunked and compressed. A change to the layout increases ``format_version``.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterator, Mapping, Sequence

import h5py
import numba as nb
import numpy as np
import pandas as pd
from monty.json import jsanitize

from kmcpy.simulator.transport import (
    BLOCK_FIELDS,
    TRANSPORT_ESTIMATORS,
    TransportEstimate,
    TransportSystem,
)
from kmcpy.units import TRANSPORT_PROPERTY_UNITS

if TYPE_CHECKING:
    from kmcpy.simulator.settings import SimulationSettings
    from kmcpy.structure.lattice_structure import LatticeStructure
    from kmcpy.structure.occupation import Occupation

RESULTS_FILETYPE = "kmcpy.results"
RESULTS_FORMAT_VERSION = 1

SERIES_FIELDS = (
    "time",
    "msd",
    "jump_diffusivity",
    "tracer_diffusivity",
    "conductivity",
    "havens_ratio",
    "correlation_factor",
    # R(t) = sum_i r_i, the displacement of all mobile ions together.
    "total_displacement_x",
    "total_displacement_y",
    "total_displacement_z",
)

RESULT_UNITS = {
    **TRANSPORT_PROPERTY_UNITS,
    "total_displacement_x": "Angstrom",
    "total_displacement_y": "Angstrom",
    "total_displacement_z": "Angstrom",
    **{f"block_{name}": unit for name, unit in BLOCK_FIELDS.items() if unit},
    "displacement": "Angstrom",
    "keyframe_time": "s",
}

_COMPRESSION = {"compression": "gzip", "compression_opts": 4}
# Index arrays of an EventLibrary in the simulation record, stored as datasets.
EVENT_LIBRARY_ARRAYS = ("mobile_site_indices", "local_offsets", "local_sites")


def _versions() -> dict[str, str]:
    import numba

    from kmcpy._version import __version__

    return {
        "kmcpy": __version__,
        "numpy": np.__version__,
        "numba": numba.__version__,
        "h5py": h5py.__version__,
    }


@nb.njit(cache=True)
def _replay_swaps(occupation, event_sites, events):
    """Apply hop events (swap the two sites of each event) to ``occupation`` in place."""
    for event in events:
        first = event_sites[event, 0]
        second = event_sites[event, 1]
        swap = occupation[first]
        occupation[first] = occupation[second]
        occupation[second] = swap


class _ArraySource:
    """Arrays of a trajectory, held in memory or read from a result file on use."""

    def __init__(self, arrays: Mapping[str, np.ndarray] | None = None, path: Path | None = None):
        self.arrays = dict(arrays) if arrays is not None else None
        self.path = path

    def has(self, name: str) -> bool:
        if self.arrays is not None:
            return name in self.arrays
        with h5py.File(self.path, "r") as handle:
            return f"trajectory/{name}" in handle

    def read(self, name: str, selection=slice(None)) -> np.ndarray:
        if self.arrays is not None:
            return np.asarray(self.arrays[name][selection])
        with h5py.File(self.path, "r") as handle:
            return handle[f"trajectory/{name}"][selection]

    def length(self, name: str) -> int:
        if self.arrays is not None:
            return len(self.arrays[name])
        with h5py.File(self.path, "r") as handle:
            return handle[f"trajectory/{name}"].shape[0]


class Trajectory:
    """Occupations recorded during a run: keyframes, and optionally every event.

    Keyframes are the full occupation every ``keyframe_interval`` steps
    (and at the start of production, ``start_step``). With the event log,
    applying the logged events to a keyframe reproduces every later step
    exactly. Step numbers count all steps, equilibration included; only
    production steps are recorded.
    """

    def __init__(
        self,
        source: _ArraySource,
        *,
        keyframe_interval: int,
        start_step: int,
        event_sites: np.ndarray,
        lattice_structure: "LatticeStructure | None" = None,
    ) -> None:
        self._source = source
        self.keyframe_interval = int(keyframe_interval)
        self.start_step = int(start_step)
        self.event_sites = np.asarray(event_sites, dtype=np.int64)
        self.lattice_structure = lattice_structure

    @property
    def keyframe_steps(self) -> np.ndarray:
        """Step of each keyframe."""
        return self._source.read("keyframe_step")

    @property
    def keyframe_times(self) -> np.ndarray:
        """Simulated time of each keyframe in s."""
        return self._source.read("keyframe_time")

    @property
    def has_events(self) -> bool:
        """Whether every step was recorded (``trajectory_events``)."""
        return self._source.has("event")

    @property
    def events(self) -> np.ndarray:
        """Index of the event of every recorded step (``trajectory_events``)."""
        self._require_events()
        return self._source.read("event")

    @property
    def times(self) -> np.ndarray:
        """Simulated time after every recorded step in s (``trajectory_events``)."""
        self._require_events()
        return self._source.read("time")

    @property
    def last_step(self) -> int:
        """Last step that can be reconstructed."""
        if self.has_events:
            return self.start_step + self._source.length("event")
        return int(self.keyframe_steps[-1])

    def _require_events(self) -> None:
        if not self.has_events:
            raise ValueError("This trajectory has keyframes only; run with trajectory_events=True")

    def occupation_at(self, step: int) -> "Occupation | np.ndarray":
        """Occupation after ``step``, replayed from the nearest earlier keyframe.

        Without the event log only keyframe steps are available. Returns an
        ``Occupation`` when the lattice structure is known, else the array
        of species indices.
        """
        step = int(step)
        steps = self.keyframe_steps
        index = int(np.searchsorted(steps, step, side="right")) - 1
        if index < 0 or step > self.last_step:
            raise ValueError(
                f"Step {step} is outside the recorded steps {self.start_step}..{self.last_step}"
            )
        occupation = self._source.read("keyframe_occupation", index).astype(np.int64)
        if step != steps[index]:
            self._require_events()
            first = int(steps[index]) - self.start_step
            events = self._source.read("event", slice(first, step - self.start_step))
            _replay_swaps(occupation, self.event_sites, events.astype(np.int64))
        return self._as_occupation(occupation)

    def frames(self, every: int | None = None) -> Iterator[tuple[int, float, "Occupation | np.ndarray"]]:
        """Yield ``(step, time, occupation)`` for the keyframes, or every ``every`` steps.

        ``every`` needs the event log; steps are counted from ``start_step``.
        """
        if every is None:
            for step, time, index in zip(self.keyframe_steps, self.keyframe_times, range(len(self.keyframe_steps))):
                occupation = self._source.read("keyframe_occupation", index).astype(np.int64)
                yield int(step), float(time), self._as_occupation(occupation)
            return
        self._require_events()
        if every < 1:
            raise ValueError("every must be a positive number of steps")
        events = self.events.astype(np.int64)
        times = self.times
        occupation = self._source.read("keyframe_occupation", 0).astype(np.int64)
        yield self.start_step, float(self.keyframe_times[0]), self._as_occupation(occupation.copy())
        done = 0
        for offset in range(every, len(events) + 1, every):
            _replay_swaps(occupation, self.event_sites, events[done:offset])
            done = offset
            yield self.start_step + offset, float(times[offset - 1]), self._as_occupation(occupation.copy())

    def _as_occupation(self, values: np.ndarray):
        if self.lattice_structure is None:
            return values
        from kmcpy.structure.occupation import Occupation

        return Occupation(self.lattice_structure, values.tolist())

    def __repr__(self) -> str:
        return (
            f"Trajectory({len(self.keyframe_steps)} keyframes every {self.keyframe_interval} "
            f"steps{', with events' if self.has_events else ''})"
        )


class Results:
    """What a run recorded (data only).

    Attributes:
        series: Every sample of the built-in properties (``pandas.DataFrame``;
            units in ``units``).
        properties: Attached properties: name -> list of
            ``{"step", "time", "value"}`` records.
        units: Unit of each quantity.
        settings: The run's ``SimulationSettings``.
        simulation: The simulation input (``Simulation.as_dict()``).
        versions: kMCpy, numpy, numba and h5py versions of the run.
        random_seed: Seed of the run.
        complete: ``False`` if the run stopped before the end.
        final_occupation: Occupation at the end (an ``Occupation``), to
            continue with ``Simulation(..., occupation=results.final_occupation)``.
        final_displacement: Displacement of each mobile ion in Angstrom
            ``[ions, 3]``.
        final_hop_counter: Hops of each mobile ion.
        final_step, final_time: Steps (equilibration included) and simulated
            time in s at the end.
        trajectory: A ``Trajectory``, or ``None`` if none was recorded.
        path: The result file, if one was written or read.
    """

    def __init__(
        self,
        *,
        settings: "SimulationSettings",
        simulation: Mapping[str, Any],
        series: Mapping[str, Sequence[float]],
        properties: Mapping[str, list[dict[str, Any]]],
        final_occupation: "Occupation | np.ndarray",
        final_displacement: np.ndarray,
        final_hop_counter: np.ndarray,
        final_step: int,
        final_time: float,
        trajectory: Trajectory | None = None,
        units: Mapping[str, str] | None = None,
        versions: Mapping[str, str] | None = None,
        complete: bool = True,
        path: Path | None = None,
        blocks: Mapping[str, Sequence[float]] | None = None,
        transport_system: TransportSystem | None = None,
        final_squared_hop_sum: np.ndarray | None = None,
    ) -> None:
        self.settings = settings
        self.simulation = dict(simulation)
        self._series = {name: np.asarray(series.get(name, ()), dtype=np.float64) for name in SERIES_FIELDS}
        self.properties = {name: list(records) for name, records in properties.items()}
        self.final_occupation = final_occupation
        self.final_displacement = np.asarray(final_displacement, dtype=np.float64)
        self.final_hop_counter = np.asarray(final_hop_counter, dtype=np.int64)
        # Sum of squared hop lengths of each ion (Angstrom^2), for the correlation factor.
        self.final_squared_hop_sum = (
            np.asarray(final_squared_hop_sum, dtype=np.float64) if final_squared_hop_sum is not None else None
        )
        self.final_step = int(final_step)
        self.final_time = float(final_time)
        self.trajectory = trajectory
        self.units = dict(units) if units is not None else dict(RESULT_UNITS)
        self.versions = dict(versions) if versions is not None else _versions()
        self.complete = bool(complete)
        self.path = path
        blocks = blocks or {}
        self._blocks = {name: np.asarray(blocks.get(name, ()), dtype=np.float64) for name in BLOCK_FIELDS}
        self.transport_system = transport_system
        self._estimates: dict[str, TransportEstimate] = {}

    @property
    def blocks(self) -> pd.DataFrame:
        """Displacements recorded per block of the production run, one row per block.

        Columns: ``start_step``, ``end_step``, ``start_time``, ``end_time``
        (s), ``total_displacement_x/y/z`` (dR of all mobile ions together,
        Angstrom), ``squared_displacement_sum`` (sum_i |dr_i|^2, Angstrom^2)
        and ``squared_hop_sum`` (sum of squared hop lengths, Angstrom^2).
        """
        return pd.DataFrame(self._blocks)

    def transport(self, estimator: str | None = None) -> TransportEstimate:
        """Transport coefficients with errors from ``estimator``.

        ``"blocks"`` (jackknife over the ``n_blocks`` blocks), ``"start"``
        (from the start of production, no errors) or a registered estimator
        (``kmcpy.simulator.transport.register_transport_estimator``);
        default: the ``transport_estimator`` setting.
        """
        name = estimator or self.settings.transport_estimator
        if name not in self._estimates:
            try:
                function = TRANSPORT_ESTIMATORS[name]
            except KeyError:
                raise ValueError(f"Unknown transport estimator {name!r}; choose from {sorted(TRANSPORT_ESTIMATORS)}") from None
            self._estimates[name] = function(self)
        return self._estimates[name]

    @property
    def random_seed(self) -> int | None:
        return self.settings.random_seed

    @property
    def series(self) -> pd.DataFrame:
        """All samples of the built-in properties, one row per sample."""
        return pd.DataFrame(self._series)

    def _last(self, name: str) -> float:
        values = self._series[name]
        return float(values[-1]) if len(values) else math.nan

    @property
    def time(self) -> float:
        """Simulated time of the last sample in s."""
        return self._last("time")

    @property
    def msd(self) -> float:
        """Mean squared displacement of the mobile ions at the last sample in Angstrom^2."""
        return self._last("msd")

    @property
    def jump_diffusivity(self) -> float:
        """Jump diffusivity in cm^2/s (``transport()``; error in ``jump_diffusivity_error``)."""
        return self.transport().jump_diffusivity

    @property
    def jump_diffusivity_error(self) -> float:
        return self.transport().jump_diffusivity_error

    @property
    def tracer_diffusivity(self) -> float:
        """Tracer diffusivity in cm^2/s (``transport()``)."""
        return self.transport().tracer_diffusivity

    @property
    def tracer_diffusivity_error(self) -> float:
        return self.transport().tracer_diffusivity_error

    @property
    def conductivity(self) -> float:
        """Conductivity in mS/cm (``transport()``)."""
        return self.transport().conductivity

    @property
    def conductivity_error(self) -> float:
        return self.transport().conductivity_error

    @property
    def havens_ratio(self) -> float:
        """Haven ratio D_tracer / D_jump (``transport()``)."""
        return self.transport().havens_ratio

    @property
    def havens_ratio_error(self) -> float:
        return self.transport().havens_ratio_error

    @property
    def correlation_factor(self) -> float:
        """Correlation factor (``transport()``)."""
        return self.transport().correlation_factor

    @property
    def correlation_factor_error(self) -> float:
        return self.transport().correlation_factor_error

    def __repr__(self) -> str:
        state = "complete" if self.complete else "incomplete"
        return (
            f"Results({self.settings.name!r}, {len(self._series['time'])} samples, "
            f"time={self.time:.4g} s, {state})"
        )

    def to(self, path: str | Path) -> None:
        """Write everything to one HDF5 result file."""
        trajectory = self.trajectory
        writer = LatticeResultsWriter(
            path,
            settings=self.settings,
            simulation=self.simulation,
            event_sites=trajectory.event_sites if trajectory is not None else self._event_sites(),
            versions=self.versions,
            units=self.units,
        )
        try:
            writer.append_series({name: values.tolist() for name, values in self._series.items()})
            if self.transport_system is not None:
                writer.write_blocks(self._blocks, self.transport_system)
            writer.write_properties(self.properties)
            if trajectory is not None:
                writer.start_trajectory(
                    keyframe_interval=trajectory.keyframe_interval,
                    start_step=trajectory.start_step,
                    n_sites=len(_values(self.final_occupation)),
                    events=trajectory.has_events,
                )
                for step, time, occupation in trajectory.frames():
                    writer.append_keyframe(step, time, _values(occupation))
                if trajectory.has_events:
                    writer.append_events(trajectory.events, trajectory.times)
            writer.write_final(
                _values(self.final_occupation),
                self.final_displacement,
                self.final_hop_counter,
                step=self.final_step,
                time=self.final_time,
                squared_hop_sum=self.final_squared_hop_sum,
            )
            writer.finish(complete=self.complete)
        finally:
            writer.close()

    def _event_sites(self) -> np.ndarray:
        if self.path is not None:
            with h5py.File(self.path, "r") as handle:
                return handle["events/sites"][()]
        return np.zeros((0, 2), dtype=np.int32)

    @classmethod
    def from_file(cls, path: str | Path) -> "Results":
        """Read a result file written by a run or by ``Results.to``."""
        from kmcpy.simulator.settings import SimulationSettings

        path = Path(path)
        with h5py.File(path, "r") as handle:
            if handle.attrs.get("filetype") != RESULTS_FILETYPE:
                raise ValueError(f"{path} is not a kMCpy result file")
            version = int(handle.attrs["format_version"])
            if version > RESULTS_FORMAT_VERSION:
                raise ValueError(
                    f"{path} has result format {version}; this kMCpy reads up to "
                    f"{RESULTS_FORMAT_VERSION}. Update kMCpy."
                )
            simulation = json.loads(handle["simulation"][()])
            events = simulation.get("events")
            if isinstance(events, dict) and "arrays_in" in events:
                group = handle[events.pop("arrays_in")]
                events.update({name: group[name][()] for name in EVENT_LIBRARY_ARRAYS})
            units = {key: str(value) for key, value in handle["units"].attrs.items()}
            versions = {
                name: str(handle.attrs[f"{name}_version"])
                for name in ("kmcpy", "numpy", "numba", "h5py")
                if f"{name}_version" in handle.attrs
            }
            series, properties = _read_series_and_properties(handle)
            blocks, transport_system = _read_blocks(handle)
            final = handle["final"]
            occupation = final["occupation"][()].astype(np.int64)
            displacement = final["displacement"][()]
            hop_counter = final["hop_counter"][()]
            squared_hop_sum = final["squared_hop_sum"][()] if "squared_hop_sum" in final else None
            final_step = int(final.attrs["step"])
            final_time = float(final.attrs["time"])
            event_sites = handle["events/sites"][()]
            complete = bool(handle.attrs["complete"])
            trajectory_attrs = dict(handle["trajectory"].attrs) if "trajectory" in handle else None

        settings = SimulationSettings.from_dict(_settings_from_simulation(simulation))
        lattice = _lattice_from_simulation(simulation)
        final_occupation = occupation
        if lattice is not None:
            from kmcpy.structure.occupation import Occupation

            final_occupation = Occupation(lattice, occupation)
        trajectory = None
        if trajectory_attrs is not None:
            trajectory = Trajectory(
                _ArraySource(path=path),
                keyframe_interval=int(trajectory_attrs["keyframe_interval"]),
                start_step=int(trajectory_attrs["start_step"]),
                event_sites=event_sites,
                lattice_structure=lattice,
            )
        return cls(
            settings=settings,
            simulation=simulation,
            series=series,
            properties=properties,
            final_occupation=final_occupation,
            final_displacement=displacement,
            final_hop_counter=hop_counter,
            final_step=final_step,
            final_time=final_time,
            trajectory=trajectory,
            units=units,
            versions=versions,
            complete=complete,
            path=path,
            blocks=blocks,
            transport_system=transport_system,
            final_squared_hop_sum=squared_hop_sum,
        )


def _read_blocks(handle: h5py.File) -> tuple[dict[str, np.ndarray], TransportSystem | None]:
    group = handle.get("blocks")
    if group is None:
        return {}, None
    blocks = {name: group[name][()] for name in BLOCK_FIELDS if name in group}
    return blocks, TransportSystem.from_dict(dict(group.attrs))


def _values(occupation) -> np.ndarray:
    values = getattr(occupation, "values", occupation)
    return np.asarray(values, dtype=np.int64)


def _settings_from_simulation(simulation: Mapping[str, Any]) -> dict[str, Any]:
    run = dict(simulation.get("run") or {})
    run.pop("output", None)
    return run


def _lattice_from_simulation(simulation: Mapping[str, Any]):
    """The lattice structure recorded in a simulation dict, when it is embedded."""
    lattice = simulation.get("lattice_structure")
    if not isinstance(lattice, Mapping) or not isinstance(lattice.get("structure"), Mapping):
        return None
    from kmcpy.simulator.simulation import lattice_structure_from_spec

    return lattice_structure_from_spec(lattice, Path("."))


def default_output(settings: "SimulationSettings") -> Path:
    """The result file ``kmcpy run`` writes when given no output: ``<name>.h5`` in the working directory."""
    return Path(f"{settings.name}.h5")


def read_series_and_properties(path: str | Path) -> tuple[dict[str, np.ndarray], dict[str, list[dict[str, Any]]]]:
    """The sampled series and the attached-property records stored in a result file."""
    with h5py.File(path, "r") as handle:
        return _read_series_and_properties(handle)


def _read_series_and_properties(handle: h5py.File):
    series = {name: handle[f"series/{name}"][()] for name in SERIES_FIELDS if f"series/{name}" in handle}
    properties = {name: _read_property(group) for name, group in handle.get("properties", {}).items()}
    return series, properties


def _read_property(group: h5py.Group) -> list[dict[str, Any]]:
    steps = group["step"][()]
    times = group["time"][()]
    if group.attrs.get("encoding") == "json":
        values = [json.loads(text) for text in group["value"].asstr()[()]]
    else:
        stored = group["value"][()]
        values = [stored[index] if stored.ndim > 1 else stored[index].item() for index in range(len(steps))]
    return [
        {"step": int(step), "time": float(time), "value": value}
        for step, time, value in zip(steps, times, values)
    ]


def _numeric(value: Any) -> np.ndarray | None:
    """``value`` as a numeric array, or ``None`` if it is not numeric."""
    if isinstance(value, (str, bytes)) or value is None:
        return None
    try:
        array = np.asarray(value)
    except (ValueError, TypeError):
        return None
    if array.dtype.kind not in "biuf":
        return None
    return array


def _json_text(value: Any) -> str:
    return json.dumps(jsanitize(value, strict=False, allow_bson=False), default=repr)


class ResultsWriter:
    """Writes the parts of a result file that any KMC run has (internal).

    Settings, input, units, versions, the ``series``, attached properties,
    the transport blocks, the final per-ion displacements and the
    ``complete`` flag, block by block (see the module docstring). Lattice
    runs use ``LatticeResultsWriter``, which adds the event sites,
    occupations and trajectory; an off-lattice code can write the shared
    part with this class.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        settings: "SimulationSettings",
        simulation: Mapping[str, Any],
        versions: Mapping[str, str] | None = None,
        units: Mapping[str, str] | None = None,
    ) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.handle = h5py.File(self.path, "w")
        handle = self.handle
        handle.attrs["filetype"] = RESULTS_FILETYPE
        handle.attrs["format_version"] = RESULTS_FORMAT_VERSION
        for name, version in (versions or _versions()).items():
            handle.attrs[f"{name}_version"] = version
        handle.attrs["random_seed"] = -1 if settings.random_seed is None else settings.random_seed
        handle.attrs["complete"] = False
        simulation = dict(simulation)
        events = simulation.get("events")
        if isinstance(events, Mapping) and events.get("@class") == "EventLibrary" and all(
            name in events for name in EVENT_LIBRARY_ARRAYS
        ):
            # Millions of events are far smaller (and faster) as compressed datasets than as JSON.
            for name in EVENT_LIBRARY_ARRAYS:
                handle.create_dataset(f"events/library/{name}", data=np.asarray(events[name]), **_COMPRESSION)
            simulation["events"] = {
                **{key: value for key, value in events.items() if key not in EVENT_LIBRARY_ARRAYS},
                "arrays_in": "events/library",
            }
        handle["simulation"] = json.dumps(jsanitize(simulation, strict=False, allow_bson=False))
        unit_group = handle.create_group("units")
        for quantity, unit in (units or RESULT_UNITS).items():
            unit_group.attrs[quantity] = unit
        series = handle.create_group("series")
        for name in SERIES_FIELDS:
            series.create_dataset(name, shape=(0,), maxshape=(None,), dtype=np.float64, chunks=(4096,))
        handle.create_group("properties")
        self._property_modes: dict[str, str] = {}
        handle.flush()

    @staticmethod
    def _append(dataset: h5py.Dataset, values: np.ndarray) -> None:
        if len(values) == 0:
            return
        start = dataset.shape[0]
        dataset.resize(start + len(values), axis=0)
        dataset[start:] = values

    def append_series(self, rows: Mapping[str, Sequence[float]]) -> None:
        for name in SERIES_FIELDS:
            self._append(self.handle[f"series/{name}"], np.asarray(rows.get(name, ()), dtype=np.float64))

    def append_property(self, name: str, records: Sequence[Mapping[str, Any]]) -> None:
        """Append records of one attached property (numeric values, else JSON text)."""
        if not records:
            return
        group = self.handle["properties"].require_group(name)
        mode = self._property_modes.get(name)
        if mode is None:
            first = _numeric(records[0]["value"])
            mode = "numeric" if first is not None else "json"
            group.create_dataset("step", shape=(0,), maxshape=(None,), dtype=np.int64, chunks=(1024,))
            group.create_dataset("time", shape=(0,), maxshape=(None,), dtype=np.float64, chunks=(1024,))
            if mode == "numeric":
                group.create_dataset(
                    "value",
                    shape=(0, *first.shape),
                    maxshape=(None, *first.shape),
                    dtype=np.float64 if first.dtype.kind == "f" else np.int64,
                    chunks=(max(1, min(1024, 2**20 // max(1, first.size * 8))), *first.shape),
                    **_COMPRESSION,
                )
            else:
                group.create_dataset(
                    "value", shape=(0,), maxshape=(None,), dtype=h5py.string_dtype(), chunks=(256,)
                )
                group.attrs["encoding"] = "json"
            self._property_modes[name] = mode
        if mode == "numeric":
            shape = group["value"].shape[1:]
            arrays = [_numeric(record["value"]) for record in records]
            if any(array is None or array.shape != shape for array in arrays):
                self._convert_property_to_json(name)
                mode = "json"
        self._append(group["step"], np.array([record["step"] for record in records], dtype=np.int64))
        self._append(group["time"], np.array([record["time"] for record in records], dtype=np.float64))
        if mode == "numeric":
            self._append(group["value"], np.array(arrays, dtype=group["value"].dtype))
        else:
            self._append(group["value"], np.array([_json_text(record["value"]) for record in records], dtype=object))

    def _convert_property_to_json(self, name: str) -> None:
        group = self.handle[f"properties/{name}"]
        stored = group["value"][()]
        texts = [_json_text(stored[index].tolist()) for index in range(len(stored))]
        del group["value"]
        group.create_dataset(
            "value", data=np.array(texts, dtype=object), maxshape=(None,), dtype=h5py.string_dtype(), chunks=(256,)
        )
        group.attrs["encoding"] = "json"
        self._property_modes[name] = "json"

    def write_properties(self, properties: Mapping[str, Sequence[Mapping[str, Any]]]) -> None:
        """Replace the stored records of each property in ``properties``."""
        for name, records in properties.items():
            if name in self.handle["properties"]:
                del self.handle["properties"][name]
            self._property_modes.pop(name, None)
            self.append_property(name, records)

    def write_blocks(self, blocks: Mapping[str, Sequence[float]], system: TransportSystem) -> None:
        """Write (or overwrite) the block records and the transport constants."""
        if "blocks" in self.handle:
            del self.handle["blocks"]
        group = self.handle.create_group("blocks")
        for name in BLOCK_FIELDS:
            group.create_dataset(name, data=np.asarray(blocks.get(name, ()), dtype=np.float64))
        for key, value in system.as_dict().items():
            group.attrs[key] = value

    def write_final_displacements(
        self,
        displacement: np.ndarray,
        hop_counter: np.ndarray,
        *,
        step: int,
        time: float,
        squared_hop_sum: np.ndarray | None = None,
    ) -> h5py.Group:
        """Write (or overwrite) the ``final`` group: per-ion displacements and hop counts."""
        if "final" in self.handle:
            del self.handle["final"]
        group = self.handle.create_group("final")
        group.create_dataset("displacement", data=np.asarray(displacement, dtype=np.float64).reshape(-1, 3))
        group.create_dataset("hop_counter", data=np.asarray(hop_counter, dtype=np.int64))
        if squared_hop_sum is not None:
            group.create_dataset("squared_hop_sum", data=np.asarray(squared_hop_sum, dtype=np.float64))
        group.attrs["step"] = int(step)
        group.attrs["time"] = float(time)
        return group

    def flush(self) -> None:
        self.handle.flush()

    def finish(self, complete: bool = True) -> None:
        self.handle.attrs["complete"] = bool(complete)
        self.handle.flush()

    def close(self) -> None:
        if self.handle.id.valid:
            self.handle.close()


class LatticeResultsWriter(ResultsWriter):
    """``ResultsWriter`` plus the lattice parts: event sites, occupations, trajectory (internal)."""

    def __init__(self, path: str | Path, *, event_sites: np.ndarray, **options: Any) -> None:
        super().__init__(path, **options)
        self.handle.create_dataset("events/sites", data=np.asarray(event_sites, dtype=np.int32), **_COMPRESSION)
        self.handle.flush()

    def start_trajectory(self, *, keyframe_interval: int, start_step: int, n_sites: int, events: bool) -> None:
        group = self.handle.create_group("trajectory")
        group.attrs["keyframe_interval"] = int(keyframe_interval)
        group.attrs["start_step"] = int(start_step)
        group.attrs["includes_equilibration"] = False
        group.create_dataset("keyframe_step", shape=(0,), maxshape=(None,), dtype=np.int64, chunks=(1024,))
        group.create_dataset("keyframe_time", shape=(0,), maxshape=(None,), dtype=np.float64, chunks=(1024,))
        rows = max(1, min(64, 2**22 // max(1, n_sites)))
        group.create_dataset(
            "keyframe_occupation",
            shape=(0, n_sites),
            maxshape=(None, n_sites),
            dtype=np.int8,
            chunks=(rows, max(1, n_sites)),
            **_COMPRESSION,
        )
        if events:
            group.create_dataset("event", shape=(0,), maxshape=(None,), dtype=np.int32, chunks=(2**16,), **_COMPRESSION)
            group.create_dataset("time", shape=(0,), maxshape=(None,), dtype=np.float64, chunks=(2**16,), **_COMPRESSION)

    def append_keyframe(self, step: int, time: float, occupation: np.ndarray) -> None:
        group = self.handle["trajectory"]
        self._append(group["keyframe_step"], np.array([step], dtype=np.int64))
        self._append(group["keyframe_time"], np.array([time], dtype=np.float64))
        self._append(group["keyframe_occupation"], np.asarray(occupation, dtype=np.int8)[np.newaxis, :])

    def append_events(self, events: np.ndarray, times: np.ndarray) -> None:
        group = self.handle["trajectory"]
        self._append(group["event"], np.asarray(events, dtype=np.int32))
        self._append(group["time"], np.asarray(times, dtype=np.float64))

    def write_final(
        self,
        occupation: np.ndarray,
        displacement: np.ndarray,
        hop_counter: np.ndarray,
        *,
        step: int,
        time: float,
        squared_hop_sum: np.ndarray | None = None,
    ) -> None:
        """Write (or overwrite) the latest occupation, displacements and hop counts."""
        group = self.write_final_displacements(
            displacement, hop_counter, step=step, time=time, squared_hop_sum=squared_hop_sum
        )
        group.create_dataset("occupation", data=np.asarray(occupation, dtype=np.int8), **_COMPRESSION)
