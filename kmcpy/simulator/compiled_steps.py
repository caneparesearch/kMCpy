"""KMC steps run in compiled code, for models with a compiled rate kernel.

``KMCEngine.run`` hands stretches of steps to ``CompiledSteps`` when the model
returns a kernel from ``RateModel.compiled_rates``. Each stretch ends at the
end of a pass or at the first step where the tracker has something to sample,
so the tracker and property callbacks see the same states as in the Python
loop. The steps draw from the same random-number stream and do the same
arithmetic, so seeded runs give identical results either way.
"""

from __future__ import annotations

import math
from functools import partial
from typing import TYPE_CHECKING

import numba as nb
import numpy as np

from kmcpy.event.hop import DEFAULT_HOP_STATE_CODES
from kmcpy.event.periodic import fill_dependents
from kmcpy.models.base import CompiledRates
from kmcpy.models.lce_kernels import lce_barrier_rates
from kmcpy.models.rule_barrier_rates import rule_barrier_rates
from kmcpy.simulator.property import schedule_due
from kmcpy.simulator.rate_sums import cumulative_sum_from, select_from_rate_tree, update_rate_tree
from kmcpy.simulator.tracker import Tracker, index_ions_by_site

if TYPE_CHECKING:
    from kmcpy.simulator.engine import KMCEngine

STATUS_DONE = 0
STATUS_NO_RATE = 1
STATUS_UNTRACKED_ION = 2


@nb.njit(cache=True)
def _sampling_due(step, time, intervals, time_intervals, last_times):
    """Whether any of the tracker's schedules (``Tracker.sampling_schedules``) is due."""
    for index in range(len(intervals)):
        if schedule_due(step, time, intervals[index], time_intervals[index], last_times[index]):
            return True
    return False


# Not cached: numba's cache key would include the kernel object, which is new
# in every process, so each run would compile again and add a cache file.
# Inlined into run_lce_barrier_steps and run_rule_barrier_steps, where the kernel is a direct call.
@nb.njit(inline="always")
def run_steps(
    rate_kernel,
    rate_arguments,
    max_steps,
    track,
    rng,
    occupations,
    rates,
    cumulative_rates,
    rate_tree,
    dependency_source,
    dependent_buffer,
    from_sites,
    to_sites,
    hop_codes,
    time,
    step,
    intervals,
    time_intervals,
    last_times,
    ion_at_site,
    ion_locations,
    displacement,
    hop_counter,
    squared_hop_sum,
    hop_displacement,
    executed,
    executed_times,
    rate_buffer,
    node_buffer,
):
    """Run up to ``max_steps`` KMC steps; return ``(status, steps, time, step, total_rate)``.

    Mirrors ``KMCEngine.propose``/``Tracker.update``/``KMCEngine.update`` step by step.
    With ``track`` the steps are production steps: the tracker arrays are
    updated, time advances, and the run stops after the first step at which
    a sampling schedule is due. Otherwise (equilibration) time advances by 0.
    The index of each event is written to ``executed`` and the time after it
    to ``executed_times``. Rates are summed in
    ``rate_tree`` when it is not empty, else in ``cumulative_rates``. The
    events to update after each step come from ``fill_dependents`` with the
    arrays of ``EventLibrary.dependency_source()`` (``dependency_source``),
    written to ``dependent_buffer``. Keep the number of arguments at 30 or
    fewer: Python passes more as a tuple, which numba cannot inline.
    """
    use_tree = len(rate_tree) > 0
    done = 0
    while done < max_steps:
        total = rate_tree[1] if use_tree else cumulative_rates[-1]
        if not total > 0:
            return STATUS_NO_RATE, done, time, step, total
        draw = rng.random()
        if use_tree:
            event = select_from_rate_tree(rate_tree, draw * total)
        else:
            # Normalized sums, as in RateSums.pick (kMCpy 0.3 order).
            event = np.searchsorted(cumulative_rates / total, draw, side="right")
        dt = (-1.0 / total) * math.log(rng.random())

        from_site = from_sites[event]
        to_site = to_sites[event]
        if track:
            from_occ = occupations[from_site]
            to_occ = occupations[to_site]
            direction = 0
            if from_occ == hop_codes[event, 0] and to_occ == hop_codes[event, 1]:
                direction = 1
            elif from_occ == hop_codes[event, 2] and to_occ == hop_codes[event, 3]:
                direction = -1
            if direction != 0:
                source = from_site if direction == 1 else to_site
                destination = to_site if direction == 1 else from_site
                ion = ion_at_site[source]
                if ion < 0 or ion_locations[ion] != source:
                    # As Tracker._record_mobile_ion_hop: rebuild a stale index.
                    index_ions_by_site(ion_locations, ion_at_site)
                    ion = ion_at_site[source]
                    if ion < 0:
                        return STATUS_UNTRACKED_ION, done, time, step, total
                ion_locations[ion] = destination
                ion_at_site[source] = -1
                ion_at_site[destination] = ion
                column = 0 if direction == 1 else 1
                row = event % len(hop_displacement)  # one row per template for periodic events
                for axis in range(3):
                    displacement[ion, axis] += hop_displacement[row, column, axis]
                hop_counter[ion] += 1
                dx = hop_displacement[row, column, 0]
                dy = hop_displacement[row, column, 1]
                dz = hop_displacement[row, column, 2]
                squared_hop_sum[ion] += dx * dx + dy * dy + dz * dz
        else:
            dt = 0.0

        swap = occupations[from_site]
        occupations[from_site] = occupations[to_site]
        occupations[to_site] = swap
        time += dt
        step += 1
        executed[done] = event
        executed_times[done] = time
        done += 1

        count = fill_dependents(
            dependent_buffer, event, dependency_source[0], dependency_source[1], dependency_source[2],
            dependency_source[3], dependency_source[4], dependency_source[5],
        )
        if count > 0:
            updated = dependent_buffer[:count]
            new_rates = rate_buffer[:count]
            rate_kernel(new_rates, updated, occupations, *rate_arguments)
            for position in range(count):
                rates[updated[position]] = new_rates[position]
            if use_tree:
                update_rate_tree(rate_tree, rates, updated, node_buffer)
            else:
                cumulative_sum_from(rates, cumulative_rates, updated[0])  # rows are sorted

        if track and _sampling_due(step, time, intervals, time_intervals, last_times):
            break
    return STATUS_DONE, done, time, step, 0.0


@nb.njit(cache=True)
def run_lce_barrier_steps(
    rate_arguments,
    max_steps,
    track,
    rng,
    occupations,
    rates,
    cumulative_rates,
    rate_tree,
    dependency_source,
    dependent_buffer,
    from_sites,
    to_sites,
    hop_codes,
    time,
    step,
    intervals,
    time_intervals,
    last_times,
    ion_at_site,
    ion_locations,
    displacement,
    hop_counter,
    squared_hop_sum,
    hop_displacement,
    executed,
    executed_times,
    rate_buffer,
    node_buffer,
):
    """``run_steps`` with the built-in LCE kernel, cached between processes."""
    return run_steps(
        lce_barrier_rates,
        rate_arguments,
        max_steps,
        track,
        rng,
        occupations,
        rates,
        cumulative_rates,
        rate_tree,
        dependency_source,
        dependent_buffer,
        from_sites,
        to_sites,
        hop_codes,
        time,
        step,
        intervals,
        time_intervals,
        last_times,
        ion_at_site,
        ion_locations,
        displacement,
        hop_counter,
        squared_hop_sum,
        hop_displacement,
        executed,
        executed_times,
        rate_buffer,
        node_buffer,
    )


@nb.njit(cache=True)
def run_rule_barrier_steps(
    rate_arguments,
    max_steps,
    track,
    rng,
    occupations,
    rates,
    cumulative_rates,
    rate_tree,
    dependency_source,
    dependent_buffer,
    from_sites,
    to_sites,
    hop_codes,
    time,
    step,
    intervals,
    time_intervals,
    last_times,
    ion_at_site,
    ion_locations,
    displacement,
    hop_counter,
    squared_hop_sum,
    hop_displacement,
    executed,
    executed_times,
    rate_buffer,
    node_buffer,
):
    """``run_steps`` with the built-in rule-barrier kernel, cached between processes."""
    return run_steps(
        rule_barrier_rates,
        rate_arguments,
        max_steps,
        track,
        rng,
        occupations,
        rates,
        cumulative_rates,
        rate_tree,
        dependency_source,
        dependent_buffer,
        from_sites,
        to_sites,
        hop_codes,
        time,
        step,
        intervals,
        time_intervals,
        last_times,
        ion_at_site,
        ion_locations,
        displacement,
        hop_counter,
        squared_hop_sum,
        hop_displacement,
        executed,
        executed_times,
        rate_buffer,
        node_buffer,
    )


# Kernels with a cached steps function; other kernels use run_steps.
CACHED_STEPS = {lce_barrier_rates: run_lce_barrier_steps, rule_barrier_rates: run_rule_barrier_steps}


class CompiledSteps:
    """Runs a KMC engine's steps in compiled code (see the module docstring)."""

    def __init__(self, kmc: "KMCEngine") -> None:
        self.kmc = kmc
        library = kmc.event_lib
        n_events = len(library)
        self.from_sites = np.ascontiguousarray(library.mobile_site_indices[:, 0])
        self.to_sites = np.ascontiguousarray(library.mobile_site_indices[:, 1])
        self.hop_codes = (
            library.hop_codes
            if library.hop_codes is not None
            else np.tile(np.asarray(DEFAULT_HOP_STATE_CODES, dtype=np.int64), (n_events, 1))
        )
        # The same dependencies as the engine's Python steps (CSR arrays or periodic templates).
        self.dependency_source = library.dependency_source()
        size = max(library.max_dependents(), 1)
        self.dependent_buffer = np.empty(size, dtype=np.int64)
        self.rate_buffer = np.empty(size, dtype=np.float64)
        self.node_buffer = np.empty(size, dtype=np.int64)
        self._hop_displacement = None

    @classmethod
    def for_kmc(cls, kmc: "KMCEngine") -> "CompiledSteps | None":
        """Compiled steps for ``kmc``, or ``None`` when its steps must run in Python.

        That is the case when the model has no compiled kernel or there are
        no events. ``KMCEngine`` itself checks that its step methods are not
        replaced.
        """
        if not len(kmc.event_lib):
            return None
        if cls._rate_kernel(kmc) is None:
            return None
        return cls(kmc)

    @staticmethod
    def _rate_kernel(kmc: "KMCEngine") -> CompiledRates | None:
        return kmc.model.compiled_rates(
            events=kmc.event_lib.events,
            settings=kmc.settings,
            state=kmc.state,
        )

    def _tracked_hop_displacement(self, tracker: "Tracker") -> np.ndarray:
        """Displacement of the events in each direction (the tracker's ``hop_displacement``; row ``event % len``)."""
        if self._hop_displacement is None:
            vectors = self.kmc.hop_vectors
            self._hop_displacement = np.ascontiguousarray(np.stack([vectors, -vectors], axis=1))
        return self._hop_displacement

    def run(self, n_steps: int, tracker: "Tracker | None" = None) -> int:
        """Run up to ``n_steps`` steps; return how many were done.

        Without a tracker these are equilibration steps (no time, no
        tracking). With one, ``tracker.sample_properties`` runs after every
        stretch, as the Python loop runs it after every step. Fewer than
        ``n_steps`` means the next step must run in Python: the model stopped
        offering a kernel, the tracker is not a plain ``Tracker``, or the
        next stretch would be a single step (the last of ``n_steps``, or one
        a step schedule samples right after), which is faster in Python than
        a call into compiled code.
        """
        if tracker is not None and type(tracker) is not Tracker:
            return 0  # the compiled steps update a Tracker's arrays directly
        kmc = self.kmc
        state = kmc.state
        done_total = 0
        empty_int = np.zeros(0, dtype=np.int64)
        empty_float = np.zeros(0, dtype=np.float64)
        while done_total < n_steps:
            remaining = n_steps - done_total
            if remaining == 1:
                break
            if tracker is not None:
                schedules = tracker.sampling_schedules()
                next_step = int(state.step) + 1
                if any(
                    schedule_due.py_func(next_step, 0.0, interval, 0.0, math.nan)
                    for interval in schedules[0].tolist()
                ):
                    break
            compiled = self._rate_kernel(kmc)
            if compiled is None:
                break
            occupations = compiled.occupations
            if tracker is not None:
                arrays = (
                    *schedules,
                    tracker.ion_at_site(), tracker.mobile_ion_specie_locations,
                    tracker.displacement, tracker.hop_counter, tracker.squared_hop_sum,
                    self._tracked_hop_displacement(tracker),
                )
            else:
                arrays = (
                    empty_int, empty_float, empty_float,
                    empty_int, empty_int, np.zeros((0, 3)), empty_int, empty_float, np.zeros((0, 2, 3)),
                )
            executed = np.empty(remaining, dtype=np.int64)
            executed_times = np.empty(remaining, dtype=np.float64)
            cached = CACHED_STEPS.get(compiled.kernel)
            steps = cached if cached is not None else partial(run_steps, compiled.kernel)
            status, done, time, step, total = steps(
                compiled.arguments,
                remaining,
                tracker is not None,
                kmc.rng,
                occupations,
                kmc.prob_list,
                kmc.rate_sums.cumulative,
                kmc.rate_sums.tree,
                self.dependency_source,
                self.dependent_buffer,
                self.from_sites,
                self.to_sites,
                self.hop_codes,
                float(state.time),
                int(state.step),
                *arrays,
                executed,
                executed_times,
                self.rate_buffer,
                self.node_buffer,
            )
            self._write_back(state, occupations, executed[:done], time, step)
            compiled.steps_applied(state)
            done_total += done
            if status == STATUS_NO_RATE:
                raise RuntimeError(f"No event can happen: the total rate is {total} Hz")
            if status == STATUS_UNTRACKED_ION:
                raise RuntimeError(
                    "Tracker mobile-ion locations are inconsistent with the "
                    "accepted event source site."
                )
            if tracker is not None:
                tracker.record_steps(executed[:done], executed_times[:done])
                tracker.sample_properties(step=int(state.step), sim_time=float(state.time))
        return done_total

    def _write_back(self, state, occupations, executed, time, step) -> None:
        """Copy the steps' results into ``state``, touching only changed sites when few changed."""
        state.time = time
        state.step = step
        if len(executed) == 0:
            return
        target = state.occupations
        if target is occupations:  # the kernel stepped the state's own array
            return
        if 4 * len(executed) < len(occupations):
            sites = np.unique(np.concatenate([self.from_sites[executed], self.to_sites[executed]]))
            target[sites] = occupations[sites]
        else:
            target[:] = occupations
