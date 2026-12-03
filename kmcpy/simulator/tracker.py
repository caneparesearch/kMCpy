"""Records a run while it happens (internal).

The ``Tracker`` follows the mobile ions (displacements and hop counts),
samples the built-in and attached properties on their schedules, records
the trajectory, and writes everything block by block into the result file.
At the end it hands the data to a ``Results``; it keeps no copy users read.
"""

from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING, Any, Optional

import numba as nb
import numpy as np
import pandas as pd

from pymatgen.core import Structure
from kmcpy.simulator.property import (
    BUILTIN_PROPERTY_FIELDS,
    PropertyPlan,
    PropertyRecord,
    PropertySpec,
    append_record,
    compute_transport_properties,
    make_property_spec,
    set_property_enabled_flag,
    should_trigger,
    validate_schedule,
)
from kmcpy.simulator.results import (
    RESULT_UNITS,
    SERIES_FIELDS,
    Results,
    LatticeResultsWriter,
    Trajectory,
    _ArraySource,
    read_series_and_properties,
)
from kmcpy.simulator.transport import BLOCK_FIELDS, TransportSystem
from kmcpy.event import event_direction
from kmcpy.event.hop import INVALID_STATE
from kmcpy.structure.sites import nearest_image_vectors

if TYPE_CHECKING:
    from kmcpy.structure.state import SimulationState

logger = logging.getLogger(__name__)


@nb.njit(cache=True)
def index_ions_by_site(locations, ion_at_site):
    """Fill ``ion_at_site`` with the first ion row on each site, -1 elsewhere."""
    ion_at_site[:] = -1
    for ion in range(len(locations) - 1, -1, -1):
        ion_at_site[locations[ion]] = ion


class CallbackExecutionError(RuntimeError):
    """Raised when an attached property callback fails and cannot be recovered."""


class _GrowingArray:
    """A 1-D array that grows by appending blocks (amortized doubling)."""

    def __init__(self, dtype) -> None:
        self.data = np.empty(1024, dtype=dtype)
        self.size = 0

    def extend(self, values: np.ndarray) -> None:
        needed = self.size + len(values)
        if needed > len(self.data):
            grown = np.empty(max(needed, 2 * len(self.data)), dtype=self.data.dtype)
            grown[: self.size] = self.data[: self.size]
            self.data = grown
        self.data[self.size : needed] = values
        self.size = needed

    def values(self) -> np.ndarray:
        return self.data[: self.size]

    def clear(self) -> None:
        self.size = 0


#: Logged events (``trajectory_events``) kept in memory before they are
#: written, whatever ``write_interval`` is: about 12 MB.
EVENT_BUFFER_STEPS = 1_000_000


class Tracker:
    """Track mobile ions, sample properties, and record the trajectory of one run."""

    def __init__(
        self,
        *,
        structure: Structure,
        initial_state: "SimulationState",
        mobile_species: str,
        mobile_charge: float,
        dimension: int,
        temperature: float,
        hop_state_lookup: Any = None,
        property_plan: Optional[PropertyPlan] = None,
        default_property_interval: Optional[int] = None,
        keyframe_interval: Optional[int] = None,
        record_events: bool = False,
        writer: LatticeResultsWriter | None = None,
        write_interval: float = 0.0,
        kmc_passes: int | None = None,
        n_blocks: int = 10,
        hop_vectors: np.ndarray | None = None,
    ) -> None:
        self.structure = structure
        # The engine's hop vectors (event i: row i % len), so Python and
        # compiled steps add the same displacements.
        self.hop_vectors = hop_vectors
        self.state = initial_state
        self.mobile_species = mobile_species
        self.mobile_charge = float(mobile_charge)
        self.dimension = int(dimension)
        self.temperature = float(temperature)
        self.hop_state_lookup = hop_state_lookup
        self.writer = writer
        # Wall-clock seconds between writes at the end of a pass (0: every pass).
        self.write_interval = float(write_interval)
        self._last_write = time.monotonic()
        self.volume = structure.volume
        self.lattice = structure.lattice
        self.frac_coords = np.asarray(structure.frac_coords)
        self._hop_displacement_cache: dict = {}

        self._initialize_mobile_ion_tracking(initial_state.occupations)
        self.transport_system = TransportSystem(
            n_ions=self.n_mobile_ion_specie,
            volume=float(self.volume),
            charge=self.mobile_charge,
            temperature=self.temperature,
            dimension=self.dimension,
        )

        # Blocks of equal passes for the "blocks" transport estimator: each
        # records its displacements at its last pass (see kmcpy.simulator.transport).
        self._block_end_passes: frozenset[int] = frozenset()
        if kmc_passes is not None:
            ends = np.round(np.arange(1, n_blocks + 1) * kmc_passes / n_blocks).astype(int) - 1
            self._block_end_passes = frozenset(int(end) for end in ends if end >= 0)
        self.blocks: dict[str, list[float]] = {name: [] for name in BLOCK_FIELDS}
        self._block_start = (int(initial_state.step), float(initial_state.time))
        self._block_start_displacement = self.displacement.copy()
        self._block_start_squared_hops = 0.0

        self.series: dict[str, list[float]] = {name: [] for name in SERIES_FIELDS}
        self._series_written = 0
        self.current_pass = 0

        self._global_interval: Optional[int] = 1
        self._global_time_interval: Optional[float] = None
        self._enabled_builtin_properties = {name: True for name in BUILTIN_PROPERTY_FIELDS}
        self._properties: dict[str, PropertySpec] = {}
        self._property_records: dict[str, list[PropertyRecord]] = {}
        self._records_written: dict[str, int] = {}
        self._last_summary_trigger_time: Optional[float] = None
        if property_plan is not None:
            self.apply_property_plan(property_plan, default_interval=default_property_interval)

        # Trajectory: keyframes from the start of production, and the event log.
        self.keyframe_interval = keyframe_interval
        self.record_events = bool(record_events) and keyframe_interval is not None
        self.start_step = int(initial_state.step)
        self._keyframes: list[tuple[int, float, np.ndarray]] = []
        self._last_keyframe_step: int | None = None
        self._logged_events = _GrowingArray(np.int32)
        self._logged_times = _GrowingArray(np.float64)
        self._events_in_memory: list[tuple[np.ndarray, np.ndarray]] = []
        if keyframe_interval is not None:
            if writer is not None:
                writer.start_trajectory(
                    keyframe_interval=keyframe_interval,
                    start_step=self.start_step,
                    n_sites=len(initial_state.occupations),
                    events=self.record_events,
                )
            self._record_keyframe(self.start_step, float(initial_state.time))

        logger.info("Tracking %d mobile %s ions", self.n_mobile_ion_specie, self.mobile_species)

    def _initialize_mobile_ion_tracking(self, initial_occ: list[int]) -> None:
        """Find the sites that hold a mobile ion and allocate per-ion arrays."""
        if self.hop_state_lookup is None:
            symbols = [getattr(element, "symbol", element) for element in self.structure.species]
            self.n_mobile_ion_specie_site = sum(symbol == self.mobile_species for symbol in symbols)
            initial_active_occ = np.array(initial_occ[0 : self.n_mobile_ion_specie_site])
            mobile_state_mask = initial_active_occ == 0
        else:
            mobile_states = self.hop_state_lookup.mobile_state_by_site
            self.n_mobile_ion_specie_site = int(np.sum(mobile_states != INVALID_STATE))
            initial_active_occ = np.array(initial_occ[0 : len(mobile_states)])
            mobile_state_mask = (mobile_states != INVALID_STATE) & (initial_active_occ == mobile_states)
        self.mobile_ion_specie_locations = np.where(mobile_state_mask)[0]
        self._ion_at_site = None
        self.n_mobile_ion_specie = len(self.mobile_ion_specie_locations)
        self.displacement = np.zeros((self.n_mobile_ion_specie, 3))
        self.hop_counter = np.zeros(self.n_mobile_ion_specie, dtype=np.int64)
        # Sum of squared hop lengths per ion (Angstrom^2), for the correlation factor.
        self.squared_hop_sum = np.zeros(self.n_mobile_ion_specie)

    # ----- property schedules ---------------------------------------------

    def set_global_property_frequency(
        self,
        interval: Optional[int] = None,
        time_interval: Optional[float] = None,
    ) -> None:
        """Set the default sampling schedule of all properties."""
        validate_schedule(interval=interval, time_interval=time_interval)
        self._global_interval = interval
        self._global_time_interval = time_interval

    def apply_property_plan(self, property_plan: PropertyPlan, default_interval: Optional[int] = None) -> None:
        """Take the schedule, built-in switches and attached properties of a plan."""
        interval = property_plan.global_interval
        time_interval = property_plan.global_time_interval
        if interval is None and time_interval is None and default_interval is not None:
            interval = default_interval
        self.set_global_property_frequency(interval=interval, time_interval=time_interval)
        for name, enabled in property_plan.builtin_enabled.items():
            set_property_enabled_flag(
                builtin_enabled=self._enabled_builtin_properties,
                attached_properties=self._properties,
                name=name,
                enabled=enabled,
            )
        for spec in property_plan.fresh_attachment_specs():
            spec = make_property_spec(
                spec.callback,
                interval=spec.interval,
                time_interval=spec.time_interval,
                name=spec.name,
                store=spec.store,
                max_records=spec.max_records,
                on_error=spec.on_error,
                enabled=spec.enabled,
                existing_names=set(self._properties),
            )
            self._properties[spec.name] = spec
            self._property_records[spec.name] = []
            self._records_written[spec.name] = 0

    def _schedule_of(self, spec) -> tuple[Optional[int], Optional[float]]:
        """``(interval, time_interval)`` of a property: its own if it sets either, else the run's."""
        if spec.interval is None and spec.time_interval is None:
            return self._global_interval, self._global_time_interval
        return spec.interval, spec.time_interval

    def sampling_schedules(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Everything ``sample_properties`` checks, as ``schedule_due`` arguments.

        Returns ``(intervals, time_intervals, last_trigger_times)`` arrays
        with one entry per schedule (0, 0.0 and NaN where unset). Compiled
        KMC steps stop at the first step where one of them is due, so this
        must follow ``sample_properties``. Keyframes are a step schedule.
        """
        schedules = [(self._global_interval, self._global_time_interval, self._last_summary_trigger_time)]
        for spec in self._properties.values():
            if spec.enabled:
                schedules.append((*self._schedule_of(spec), spec.last_trigger_time))
        if self.keyframe_interval is not None:
            schedules.append((self.keyframe_interval, None, None))
        intervals, time_intervals, last_times = zip(*schedules)
        return (
            np.array([value or 0 for value in intervals], dtype=np.int64),
            np.array([value or 0.0 for value in time_intervals], dtype=np.float64),
            np.array([np.nan if value is None else value for value in last_times], dtype=np.float64),
        )

    def _compute_transport_summary(self) -> dict[str, float]:
        return compute_transport_properties(
            self.displacement,
            self.squared_hop_sum,
            sim_time=float(self.state.time),
            dimension=self.dimension,
            n_mobile_ion_specie=self.n_mobile_ion_specie,
            volume=self.volume,
            mobile_ion_charge=self.mobile_charge,
            temperature=self.temperature,
            enabled=self._enabled_builtin_properties,
        )

    def _sample_transport_summary(self, step: int, sim_time: float) -> None:
        if not should_trigger(
            step=step,
            sim_time=sim_time,
            interval=self._global_interval,
            time_interval=self._global_time_interval,
            last_trigger_time=self._last_summary_trigger_time,
        ):
            return
        metrics = self._compute_transport_summary()
        self.series["time"].append(sim_time)
        for name in BUILTIN_PROPERTY_FIELDS:
            self.series[name].append(metrics[name])
        total = self.displacement.sum(axis=0)
        for axis, name in enumerate(("total_displacement_x", "total_displacement_y", "total_displacement_z")):
            self.series[name].append(float(total[axis]))
        self._last_summary_trigger_time = sim_time

    def _handle_callback_error(self, spec: PropertySpec, exc: Exception, step: int, sim_time: float) -> None:
        """Handle a failed callback with its ``on_error`` policy."""
        if spec.on_error is None:
            raise CallbackExecutionError(
                f"Property callback '{spec.name}' failed at step={step}, time={sim_time}"
            ) from exc
        try:
            keep_running = bool(spec.on_error(exc, self.state, step, sim_time))
        except Exception as handler_exc:
            raise CallbackExecutionError(f"Error handler for callback '{spec.name}' failed") from handler_exc
        if not keep_running:
            raise CallbackExecutionError(
                f"Property callback '{spec.name}' failed and requested termination"
            ) from exc

    def sample_properties(self, step: int, sim_time: float) -> None:
        """Run every property (and keyframe) whose schedule is due at this step."""
        self._sample_transport_summary(step=step, sim_time=sim_time)

        for spec in list(self._properties.values()):
            if not spec.enabled:
                continue
            interval, time_interval = self._schedule_of(spec)
            if not should_trigger(
                step=step,
                sim_time=sim_time,
                interval=interval,
                time_interval=time_interval,
                last_trigger_time=spec.last_trigger_time,
            ):
                continue
            try:
                value = spec.callback(self.state, step, sim_time)
            except Exception as exc:
                self._handle_callback_error(spec=spec, exc=exc, step=step, sim_time=sim_time)
                spec.last_trigger_time = sim_time
                continue
            if spec.store:
                append_record(
                    records=self._property_records[spec.name],
                    spec=spec,
                    step=step,
                    sim_time=sim_time,
                    value=value,
                )
            spec.last_trigger_time = sim_time

        if self.keyframe_interval is not None and step % self.keyframe_interval == 0:
            self._record_keyframe(step, sim_time)

    # ----- trajectory -----------------------------------------------------

    def _record_keyframe(self, step: int, time: float) -> None:
        if step == self._last_keyframe_step:
            return
        occupation = np.array(self.state.occupations, dtype=np.int8)  # a copy: the state array changes
        if self.writer is not None:
            self.writer.append_keyframe(step, time, occupation)
        else:
            self._keyframes.append((step, time, occupation))
        self._last_keyframe_step = step

    def record_steps(self, events: np.ndarray, times: np.ndarray) -> None:
        """Log the event index and the time after each of these production steps."""
        if self.record_events:
            self._logged_events.extend(events)
            self._logged_times.extend(times)
            if self.writer is not None and self._logged_events.size >= EVENT_BUFFER_STEPS:
                self._write_events()

    # ----- ion tracking ---------------------------------------------------

    def update(self, event, dt, event_index: int | None = None) -> None:
        """Move the mobile ion of ``event`` (called before the state changes).

        With ``event_index`` and the engine's ``hop_vectors`` the hop is
        read from them, as the compiled steps do.
        """
        _ = dt
        direction = event_direction(self.state.occupations, event)
        if direction == 0:
            logger.error("Proposed event does not match current endpoint occupations")
            return
        mobile_ion_index = self._record_mobile_ion_hop(event, direction)
        if event_index is not None and self.hop_vectors is not None:
            hop = self.hop_vectors[event_index % len(self.hop_vectors)]
            hop = hop if direction == 1 else -hop
        else:
            hop = self.hop_displacement(event, direction)
        self.displacement[mobile_ion_index] += hop
        self.hop_counter[mobile_ion_index] += 1
        # Summed as in the compiled steps, so both give the same bits.
        self.squared_hop_sum[mobile_ion_index] += hop[0] * hop[0] + hop[1] * hop[1] + hop[2] * hop[2]

    def _record_mobile_ion_hop(self, event, direction: int) -> int:
        """Move the tracked mobile ion identity and return its row index."""
        from_site, to_site = event.mobile_site_indices
        source_site = from_site if direction == 1 else to_site
        destination_site = to_site if direction == 1 else from_site

        locations = self.mobile_ion_specie_locations
        ion_at_site = self.ion_at_site()
        mobile_ion_index = int(ion_at_site[source_site])
        if mobile_ion_index < 0 or locations[mobile_ion_index] != source_site:
            # The locations were changed from outside; rebuild the index.
            index_ions_by_site.py_func(locations, ion_at_site)
            mobile_ion_index = int(ion_at_site[source_site])
            if mobile_ion_index < 0:
                raise RuntimeError(
                    "Tracker mobile-ion locations are inconsistent with the "
                    f"accepted event source site {source_site}."
                )
        locations[mobile_ion_index] = destination_site
        ion_at_site[source_site] = -1
        ion_at_site[destination_site] = mobile_ion_index
        return mobile_ion_index

    def ion_at_site(self) -> np.ndarray:
        """Row of the tracked ion on each active site (-1: none), built on first use.

        Each hop looks up the ion on its source site, so this avoids
        scanning all ion locations every step. Python and compiled steps
        keep it current as ions move, and rebuild it (``index_ions_by_site``)
        when it disagrees with ``mobile_ion_specie_locations``.
        """
        if self._ion_at_site is None:
            self._ion_at_site = np.empty(len(self.state.occupations), dtype=np.int64)
            index_ions_by_site.py_func(self.mobile_ion_specie_locations, self._ion_at_site)
        return self._ion_at_site

    def hop_displacement(self, event, direction: int) -> np.ndarray:
        """Nearest-image Cartesian displacement of one hop, cached per hop and direction.

        Treat the returned array as read-only.
        """
        from_site, to_site = event.mobile_site_indices
        key = (from_site, to_site, direction)
        displacement = self._hop_displacement_cache.get(key)
        if displacement is None:
            displacement_frac = direction * (self.frac_coords[to_site] - self.frac_coords[from_site])
            displacement = nearest_image_vectors(displacement_frac, self.lattice.matrix)[0]
            self._hop_displacement_cache[key] = displacement
        return displacement

    # ----- passes and output ----------------------------------------------

    def end_pass(self, current_pass: int) -> None:
        """Log the latest sample; write what was recorded if ``write_interval`` has passed."""
        self.current_pass = current_pass
        if current_pass in self._block_end_passes:
            self._end_block()
        self._log_summary()
        if time.monotonic() - self._last_write >= self.write_interval:
            self.flush()

    def _end_block(self) -> None:
        """Record the displacements since the last block boundary and start a new block."""
        moved = self.displacement - self._block_start_displacement
        total = moved.sum(axis=0)
        squared_hops = float(self.squared_hop_sum.sum())
        step, time = int(self.state.step), float(self.state.time)
        row = {
            "start_step": self._block_start[0],
            "end_step": step,
            "start_time": self._block_start[1],
            "end_time": time,
            "total_displacement_x": float(total[0]),
            "total_displacement_y": float(total[1]),
            "total_displacement_z": float(total[2]),
            "squared_displacement_sum": float(np.einsum("ij,ij->", moved, moved)),
            "squared_hop_sum": squared_hops - self._block_start_squared_hops,
        }
        for name, value in row.items():
            self.blocks[name].append(value)
        self._block_start = (step, time)
        self._block_start_displacement = self.displacement.copy()
        self._block_start_squared_hops = squared_hops

    def _log_summary(self) -> None:
        if not logger.isEnabledFor(logging.INFO):
            return  # formatting the table is costly and runs every pass
        if not self.series["time"]:
            logger.info("Pass %d has no sampled properties yet.", self.current_pass)
            return
        rows = [["pass", self.current_pass, ""]]
        rows += [[name, self.series[name][-1], RESULT_UNITS[name]] for name in SERIES_FIELDS]
        for name, records in self._property_records.items():
            rows.append([name, records[-1].value if records else float("nan"), "user-defined"])
        logger.info("Tracker Summary:\n%s", pd.DataFrame(rows, columns=["Property", "Value", "Unit"]).to_string(index=False))

    def records(self, name: str, start: int = 0) -> list[dict[str, Any]]:
        return [
            {"step": record.step, "time": record.time, "value": record.value}
            for record in self._property_records[name][start:]
        ]

    def _write_events(self) -> None:
        """Write the logged events (or keep them, without a result file) and empty the buffer."""
        if not (self.record_events and self._logged_events.size):
            return
        block = (self._logged_events.values().copy(), self._logged_times.values().copy())
        if self.writer is not None:
            self.writer.append_events(*block)
        else:
            self._events_in_memory.append(block)
        self._logged_events.clear()
        self._logged_times.clear()

    def flush(self) -> None:
        """Write the samples, records, events and latest state recorded since the last flush."""
        self._last_write = time.monotonic()
        self._write_events()
        writer = self.writer
        if writer is None:
            return
        # What is written is kept only in the file; the last sample stays for the log.
        writer.append_series({name: values[self._series_written :] for name, values in self.series.items()})
        for values in self.series.values():
            del values[:-1]
        self._series_written = len(self.series["time"])
        for name, spec in self._properties.items():
            if spec.max_records is not None:
                # Old records are dropped, so the stored ones are replaced.
                writer.write_properties({name: self.records(name)})
            else:
                records = self._property_records[name]
                writer.append_property(name, self.records(name, self._records_written[name]))
                del records[:-1]
                self._records_written[name] = len(records)
        writer.write_blocks(self.blocks, self.transport_system)
        writer.write_final(
            np.asarray(self.state.occupations),
            self.displacement,
            self.hop_counter,
            step=self.state.step,
            time=self.state.time,
            squared_hop_sum=self.squared_hop_sum,
        )
        writer.flush()

    def results(self, *, settings, simulation, event_sites, lattice_structure, complete: bool = True) -> Results:
        """Finish the result file and return the run's ``Results``."""
        self.flush()
        trajectory = None
        if self.keyframe_interval is not None:
            if self.writer is not None:
                source = _ArraySource(path=self.writer.path)
            else:
                arrays = {
                    "keyframe_step": np.array([frame[0] for frame in self._keyframes], dtype=np.int64),
                    "keyframe_time": np.array([frame[1] for frame in self._keyframes], dtype=np.float64),
                    "keyframe_occupation": np.array([frame[2] for frame in self._keyframes], dtype=np.int8),
                }
                if self.record_events:
                    blocks = self._events_in_memory
                    arrays["event"] = np.concatenate([b[0] for b in blocks]) if blocks else np.zeros(0, np.int32)
                    arrays["time"] = np.concatenate([b[1] for b in blocks]) if blocks else np.zeros(0)
                source = _ArraySource(arrays)
            trajectory = Trajectory(
                source,
                keyframe_interval=self.keyframe_interval,
                start_step=self.start_step,
                event_sites=event_sites,
                lattice_structure=lattice_structure,
            )
        path = None
        series = self.series
        properties = {name: self.records(name) for name in self._property_records}
        if self.writer is not None:
            self.writer.finish(complete=complete)
            self.writer.close()
            path = self.writer.path
            # Written samples and records are no longer in memory: read them back.
            series, properties = read_series_and_properties(path)
        return Results(
            settings=settings,
            simulation=simulation,
            series=series,
            properties=properties,
            final_occupation=self.state.occupation.copy(),
            final_displacement=self.displacement.copy(),
            final_hop_counter=self.hop_counter.copy(),
            final_step=self.state.step,
            final_time=self.state.time,
            trajectory=trajectory,
            complete=complete,
            path=path,
            blocks=self.blocks,
            transport_system=self.transport_system,
            final_squared_hop_sum=self.squared_hop_sum.copy(),
        )
