"""KMC steps run in compiled code, for models with a compiled rate kernel.

``KMC.run`` hands stretches of steps to :class:`CompiledSteps` when the model
returns a kernel from ``BaseModel.compiled_rates``. Each stretch ends at the
end of a pass or at the first step where the tracker has something to sample,
so the tracker and property callbacks see the same states as in the Python
loop. The steps draw from the same random-number stream and do the same
arithmetic, so seeded runs give identical results either way.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numba as nb
import numpy as np

from kmcpy.event.hop import DEFAULT_HOP_STATE_CODES
from kmcpy.models.base import BaseModel, CompiledRates

if TYPE_CHECKING:
    from kmcpy.simulator.kmc import KMC
    from kmcpy.simulator.tracker import Tracker

STATUS_DONE = 0
STATUS_NO_RATE = 1
STATUS_UNTRACKED_ION = 2


@nb.njit
def cumulative_sum_from(values, cumulative, start):
    """Recompute ``cumulative = np.cumsum(values)`` from index ``start`` on.

    Entries before ``start`` are unchanged when only ``values[start:]``
    changed. The sums are added in the same order as ``np.cumsum``, so the
    result is identical to recomputing all of it.
    """
    total = cumulative[start - 1] if start > 0 else 0.0
    for index in range(start, len(values)):
        total += values[index]
        cumulative[index] = total


@nb.njit
def build_rate_tree(rates):
    """Return a binary tree of partial sums of ``rates``.

    Leaves ``tree[size + i]`` hold the rates (``size`` is the smallest power
    of two not below ``len(rates)``, extra leaves are 0), every node holds
    the sum of its two children, and ``tree[1]`` is the total. A changed rate
    then updates one path to the root instead of all later cumulative sums.
    """
    size = 1
    while size < len(rates):
        size *= 2
    tree = np.zeros(2 * size, dtype=np.float64)
    for index in range(len(rates)):
        tree[size + index] = rates[index]
    for node in range(size - 1, 0, -1):
        tree[node] = tree[2 * node] + tree[2 * node + 1]
    return tree


@nb.njit
def update_rate_tree(tree, rates, indices):
    """Copy ``rates[indices]`` into the leaves of ``tree`` and recompute their ancestors.

    Each node is recomputed from its children, so the tree depends only on
    the current rates, not on the order of earlier updates.
    """
    size = len(tree) // 2
    for index in indices:
        tree[size + index] = rates[index]
    for index in indices:
        node = (size + index) // 2
        while node >= 1:
            tree[node] = tree[2 * node] + tree[2 * node + 1]
            node //= 2


@nb.njit
def select_from_rate_tree(tree, target):
    """Index of the event whose share of the summed rates contains ``target``.

    Walks down from the root, never into a subtree whose rates are all zero,
    so an event with zero rate is never picked even when rounding puts
    ``target`` on a boundary.
    """
    size = len(tree) // 2
    node = 1
    while node < size:
        left = tree[2 * node]
        if tree[2 * node + 1] == 0.0 or (target < left and left > 0.0):
            node = 2 * node
        else:
            target -= left
            node = 2 * node + 1
    return node - size


@nb.njit
def _sampling_due(step, time, step_intervals, time_intervals, last_times, has_last_time):
    """``should_trigger`` for any of the tracker's schedules."""
    for interval in step_intervals:
        if step > 0 and step % interval == 0:
            return True
    for index in range(len(time_intervals)):
        if has_last_time[index]:
            if (time - last_times[index]) >= time_intervals[index]:
                return True
        elif time >= time_intervals[index]:
            return True
    return False


@nb.njit
def run_steps(
    max_steps,
    track,
    rng,
    occupations,
    rates,
    cumulative_rates,
    rate_tree,
    dependency_offsets,
    dependencies,
    first_dependency,
    from_sites,
    to_sites,
    hop_codes,
    time,
    step,
    step_intervals,
    time_intervals,
    last_times,
    has_last_time,
    ion_at_site,
    ion_locations,
    displacement,
    hop_counter,
    hop_displacement,
    executed,
    rate_buffer,
    rate_kernel,
    rate_arguments,
):
    """Run up to ``max_steps`` KMC steps; return ``(status, steps, time, step, total_rate)``.

    Mirrors ``KMC.propose``/``Tracker.update``/``KMC.update`` step by step.
    With ``track`` the steps are production steps: the tracker arrays are
    updated, time advances, and the run stops after the first step at which
    a sampling schedule is due. Otherwise (equilibration) time advances by 0.
    The index of each event is written to ``executed``. Rates are summed in
    ``rate_tree`` when it is not empty, else in ``cumulative_rates``.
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
            event = np.searchsorted(cumulative_rates, draw * total, side="right")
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
                if ion < 0:
                    return STATUS_UNTRACKED_ION, done, time, step, total
                ion_locations[ion] = destination
                ion_at_site[source] = -1
                ion_at_site[destination] = ion
                column = 0 if direction == 1 else 1
                for axis in range(3):
                    displacement[ion, axis] += hop_displacement[event, column, axis]
                hop_counter[ion] += 1
        else:
            dt = 0.0

        swap = occupations[from_site]
        occupations[from_site] = occupations[to_site]
        occupations[to_site] = swap
        time += dt
        step += 1
        executed[done] = event
        done += 1

        start = dependency_offsets[event]
        stop = dependency_offsets[event + 1]
        if stop > start:
            updated = dependencies[start:stop]
            new_rates = rate_buffer[: stop - start]
            rate_kernel(new_rates, updated, occupations, *rate_arguments)
            for position in range(stop - start):
                rates[updated[position]] = new_rates[position]
            if use_tree:
                update_rate_tree(rate_tree, rates, updated)
            else:
                cumulative_sum_from(rates, cumulative_rates, first_dependency[event])

        if track and _sampling_due(
            step, time, step_intervals, time_intervals, last_times, has_last_time
        ):
            break
    return STATUS_DONE, done, time, step, 0.0


class CompiledSteps:
    """Runs a KMC object's steps in compiled code (see the module docstring)."""

    def __init__(self, kmc: "KMC") -> None:
        self.kmc = kmc
        events = kmc.event_lib.events
        n_events = len(events)
        self.from_sites = np.array([event.mobile_ion_indices[0] for event in events], dtype=np.int64)
        self.to_sites = np.array([event.mobile_ion_indices[1] for event in events], dtype=np.int64)
        self.hop_codes = np.array(
            [getattr(event, "hop_state_codes", DEFAULT_HOP_STATE_CODES) for event in events],
            dtype=np.int64,
        ).reshape(n_events, 4)
        rows = [kmc.event_lib.get_dependent_events(index) for index in range(n_events)]
        self.dependency_offsets = np.zeros(n_events + 1, dtype=np.int64)
        self.dependency_offsets[1:] = np.cumsum([len(row) for row in rows])
        self.dependencies = np.array([index for row in rows for index in row], dtype=np.int64)
        self.first_dependency = np.array([min(row) if row else 0 for row in rows], dtype=np.int64)
        self.rate_buffer = np.empty(max((len(row) for row in rows), default=0), dtype=np.float64)
        self._hop_displacement = None

    @classmethod
    def for_kmc(cls, kmc: "KMC") -> "CompiledSteps | None":
        """Compiled steps for ``kmc``, or ``None`` when its steps must run in Python.

        That is the case when the model has no compiled kernel, when an event
        does not have exactly two end sites, or when a subclass changes how
        KMC steps work.
        """
        from kmcpy.simulator.kmc import KMC

        kmc_type = type(kmc)
        if any(
            getattr(kmc_type, name) is not getattr(KMC, name)
            for name in ("propose", "update", "_propose_event", "_update_after_proposal", "_apply_model_event")
        ):
            return None
        events = kmc.event_lib.events
        if not events or any(len(event.mobile_ion_indices) != 2 for event in events):
            return None
        if cls._rate_kernel(kmc) is None:
            return None
        return cls(kmc)

    @staticmethod
    def _rate_kernel(kmc: "KMC") -> CompiledRates | None:
        compiled_rates = getattr(getattr(kmc, "model", None), "compiled_rates", None)
        if getattr(compiled_rates, "__func__", BaseModel.compiled_rates) is BaseModel.compiled_rates:
            return None
        return compiled_rates(
            events=kmc.event_lib.events,
            runtime_config=kmc.config.runtime_config,
            simulation_state=kmc.simulation_state,
        )

    def _tracked_hop_displacement(self, tracker: "Tracker") -> np.ndarray:
        """Displacement of every event in each direction, from the tracker's own method."""
        if self._hop_displacement is None or self._hop_displacement[0] is not tracker:
            values = np.empty((len(self.from_sites), 2, 3), dtype=np.float64)
            for index, event in enumerate(self.kmc.event_lib.events):
                values[index, 0] = tracker._wrapped_hop_displacement(event, 1)
                values[index, 1] = tracker._wrapped_hop_displacement(event, -1)
            self._hop_displacement = (tracker, values)
        return self._hop_displacement[1]

    def run(self, n_steps: int, tracker: "Tracker | None" = None) -> int:
        """Run ``n_steps`` steps, or as many as possible before the kernel goes away.

        Without a tracker these are equilibration steps (no time, no
        tracking). With one, ``tracker.sample_properties`` runs after every
        stretch, as the Python loop runs it after every step. Returns the
        number of steps done; fewer than ``n_steps`` means the rest must run
        in Python (the model stopped offering a kernel, or the tracker is not
        a plain ``Tracker``).
        """
        from kmcpy.simulator.tracker import Tracker

        if tracker is not None and type(tracker) is not Tracker:
            return 0  # the compiled steps update a Tracker's arrays directly
        kmc = self.kmc
        state = kmc.simulation_state
        done_total = 0
        empty_int = np.zeros(0, dtype=np.int64)
        empty_float = np.zeros(0, dtype=np.float64)
        empty_bool = np.zeros(0, dtype=np.bool_)
        while done_total < n_steps:
            compiled = self._rate_kernel(kmc)
            if compiled is None:
                break
            occupations = compiled.occupations
            remaining = n_steps - done_total
            if tracker is not None:
                schedules = tracker.sampling_schedules()
                step_intervals = np.array([s[0] for s in schedules if s[0] is not None], dtype=np.int64)
                timed = [s for s in schedules if s[1] is not None]
                time_intervals = np.array([s[1] for s in timed], dtype=np.float64)
                last_times = np.array([s[2] if s[2] is not None else 0.0 for s in timed], dtype=np.float64)
                has_last_time = np.array([s[2] is not None for s in timed], dtype=np.bool_)
                locations = tracker.mobile_ion_specie_locations
                ion_at_site = np.full(len(occupations), -1, dtype=np.int64)
                for ion, site in reversed(list(enumerate(locations.tolist()))):
                    ion_at_site[site] = ion
                arrays = (
                    step_intervals, time_intervals, last_times, has_last_time,
                    ion_at_site, locations, tracker.displacement, tracker.hop_counter,
                    self._tracked_hop_displacement(tracker),
                )
            else:
                arrays = (
                    empty_int, empty_float, empty_float, empty_bool,
                    empty_int, empty_int, np.zeros((0, 3)), empty_int, np.zeros((0, 2, 3)),
                )
            executed = np.empty(remaining, dtype=np.int64)
            status, done, time, step, total = run_steps(
                remaining,
                tracker is not None,
                kmc.rng,
                occupations,
                kmc.prob_list,
                kmc.prob_cum_list if kmc.prob_cum_list is not None else empty_float,
                kmc.rate_tree if kmc.rate_tree is not None else empty_float,
                self.dependency_offsets,
                self.dependencies,
                self.first_dependency,
                self.from_sites,
                self.to_sites,
                self.hop_codes,
                float(state.time),
                int(state.step),
                *arrays,
                executed,
                self.rate_buffer,
                compiled.kernel,
                compiled.arguments,
            )
            self._write_back(state, occupations, executed[:done], time, step)
            compiled.steps_applied(state)
            if tracker is not None:
                tracker._ion_at_site = None  # locations changed in place
            done_total += done
            if status == STATUS_NO_RATE:
                raise RuntimeError(f"No event can happen: the total rate is {total} Hz")
            if status == STATUS_UNTRACKED_ION:
                raise RuntimeError(
                    "Tracker mobile-ion locations are inconsistent with the "
                    "accepted event source site."
                )
            if tracker is not None:
                tracker.sample_properties(step=int(state.step), sim_time=float(state.time))
        return done_total

    def _write_back(self, state, occupations, executed, time, step) -> None:
        """Copy the steps' results into ``state``, touching only changed sites when few changed."""
        state.time = time
        state.step = step
        if len(executed) == 0:
            return
        target = state.occupations
        if 4 * len(executed) < len(occupations):
            sites = np.unique(np.concatenate((self.from_sites[executed], self.to_sites[executed])))
            values = occupations[sites].tolist()
            for site, value in zip(sites.tolist(), values):
                target[site] = value
        else:
            target[:] = occupations.tolist()
