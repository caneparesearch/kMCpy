"""The engine that runs a ``Simulation`` (internal).

``KMCEngine(simulation)`` resolves the simulation's parts (lattice
structure, events, model, initial occupation), derives the transport
constants, computes the initial rates, and runs: equilibration passes
without time, then production passes that a ``Tracker`` records. Users run
simulations with ``Simulation.run``.

Each step picks an event in proportion to its rate (``propose``), applies it
to the state, lets the model commit it, and recomputes the rates of the
events that depend on it (``update``). With a model that offers a compiled
rate kernel, stretches of steps run in compiled code (``CompiledSteps``)
with the same results.
"""

from __future__ import annotations

import logging
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from kmcpy.callables import resolve_callable_reference
from kmcpy.event.hop import INVALID_STATE, HopStateLookup
from kmcpy.models.base import RateModel
from kmcpy.simulator.compiled_steps import CompiledSteps
from kmcpy.simulator.property import PropertyPlan
from kmcpy.simulator.rate_sums import RateSums
from kmcpy.simulator.results import Results, ResultsWriter
from kmcpy.simulator.tracker import Tracker

if TYPE_CHECKING:
    from kmcpy.simulator.simulation import Simulation
    from kmcpy.structure.lattice_structure import LatticeStructure

logger = logging.getLogger(__name__)
logging.getLogger("numba").setLevel(logging.WARNING)


class KMCEngine:
    """Runs one ``Simulation``; build a new engine for each run."""

    def __init__(self, simulation: "Simulation") -> None:
        self.simulation = simulation
        self.settings = settings = simulation.settings
        self.lattice_structure = lattice_structure = simulation.lattice_structure
        self.model = simulation._resolved_model()
        if not isinstance(self.model, RateModel):
            raise TypeError(
                f"model must be a kmcpy RateModel, not {type(self.model).__name__}; "
                "subclass RateModel (or BarrierModel) to get its default hooks"
            )
        self.event_lib = simulation._resolved_events()
        self.state = simulation._initial_state()

        self.active_site_order = order = lattice_structure.active_site_order
        self.event_lib.validate_index_metadata(order)
        if len(self.state.occupations) != order.active_site_count:
            raise ValueError(
                f"The occupation has {len(self.state.occupations)} sites, but the "
                f"lattice structure has {order.active_site_count} active sites."
            )

        # Transport constants derived from the parts; never written back to the settings.
        self.mobile_species = settings.mobile_species or _mobile_species(lattice_structure)
        self.mobile_charge = settings.mobile_charge or _mobile_charge(lattice_structure, self.mobile_species)
        # Every event's hop (Cartesian, Angstrom, first end site to second): fixed by the
        # lattice and the events, so computed once.
        self.hop_vectors = order.active_site_vectors(
            [event.mobile_site_indices for event in self.event_lib.events]
        )
        self.hop_distance = _hop_distance(self.hop_vectors)

        self.active_sites = order.active_sites()
        self.hop_state_lookup = HopStateLookup.from_active_site_order(order, self.mobile_species)
        self.hop_state_lookup.annotate_event_lib(self.event_lib)
        self.rng: np.random.Generator | None = None

        # Let stateful models build their caches once.
        self.model.initialize_state(state=self.state, event_library=self.event_lib, settings=settings)

        # Events whose rates change after each event: those using its end
        # sites (plus any sites the model's rates use beyond the events' own).
        self.event_lib.generate_event_dependencies(self.model.extra_sites(self.event_lib))
        self._dependency_offsets, self._dependencies = self.event_lib.dependency_arrays()

        # Rates of all events, through the same batched call that refreshes
        # them after each step, so a rate does not depend on which call
        # computed it.
        self.prob_list = np.array(
            self.model.compute_rates(
                events=self.event_lib.events,
                event_indices=np.arange(len(self.event_lib), dtype=np.int64),
                settings=settings,
                state=self.state,
            ),
            dtype=np.float64,
        )
        self.rate_sums = RateSums(self.prob_list, settings.rate_sum)
        self.property_plan = self._property_plan()
        logger.info("%d events, total rate %s Hz", len(self.event_lib), self.rate_sums.total)

    def _property_plan(self) -> PropertyPlan:
        """Sampling schedule, built-in switches and attached properties of this run."""
        settings = self.settings
        plan = PropertyPlan(
            interval=settings.property_sampling_interval,
            time_interval=settings.property_sampling_time_interval,
            builtin_enabled=settings.builtin_enabled,
        )
        for spec in settings.property_callbacks:
            plan.attach(
                resolve_callable_reference(spec["callable"]),
                interval=spec.get("interval"),
                time_interval=spec.get("time_interval"),
                name=spec.get("name"),
                store=spec.get("store", True),
                max_records=spec.get("max_records"),
                enabled=spec.get("enabled", True),
            )
        for func, options in self.simulation._attachments:
            plan.attach(func, **options)
        return plan

    def propose(self) -> tuple[int, float]:
        """Pick the next event in proportion to its rate: ``(event index, waiting time in s)``."""
        return self.rate_sums.pick(self.rng)

    def update(self, event_index: int, dt: float = 0.0) -> None:
        """Apply an event: update the state and the rates of the events it affects.

        The state swaps the hop's end sites and advances time by ``dt`` (0
        during equilibration), the model commits the event
        (``apply_event``), and the events that depend on it get new rates.
        """
        event = self.event_lib.events[event_index]
        self.state.apply_event(event, dt)
        # Keep model-side state, such as external CE occupancy caches,
        # aligned with the accepted event before future rates use it.
        self.model.apply_event(event=event, state=self.state)
        start = self._dependency_offsets[event_index]
        stop = self._dependency_offsets[event_index + 1]
        if stop > start:
            updated = self._dependencies[start:stop]
            self.prob_list[updated] = self.model.compute_rates(
                events=self.event_lib.events,
                event_indices=updated,
                settings=self.settings,
                state=self.state,
            )
            self.rate_sums.update(self.prob_list, updated)

    def _mobile_site_count_for_pass(self) -> int:
        """Number of active sites that can hold the mobile species (one pass)."""
        mobile_states = self.hop_state_lookup.mobile_state_by_site
        return int(np.count_nonzero(mobile_states != INVALID_STATE))

    def _compiled_steps(self) -> CompiledSteps | None:
        """Compiled steps for this run, or ``None`` to run every step in Python.

        Steps run in Python when the model has no compiled kernel, or when
        ``propose`` or ``update`` is replaced (by a subclass or on the
        instance), since the compiled steps do their work themselves.
        """
        for name in ("propose", "update"):
            if getattr(type(self), name) is not getattr(KMCEngine, name) or name in vars(self):
                return None
        return CompiledSteps.for_kmc(self)

    def _run_steps(self, n_steps: int, compiled_steps: CompiledSteps | None, tracker: Tracker | None = None) -> None:
        """Run ``n_steps`` steps, in compiled code where possible.

        Without a tracker these are equilibration steps: time does not
        advance and nothing is recorded. Steps the compiled code hands back
        (see ``CompiledSteps.run``) run here in Python, one at a time.
        """
        events = self.event_lib.events
        state = self.state
        done = 0
        while done < n_steps:
            if compiled_steps is not None:
                done += compiled_steps.run(n_steps - done, tracker)
                if done == n_steps:
                    break
            event_index, dt = self.propose()
            if tracker is None:
                self.update(event_index, 0.0)
            else:
                tracker.update(events[event_index], dt)
                self.update(event_index, dt)
                if tracker.record_events:
                    tracker.record_steps(np.array([event_index]), np.array([state.time]))
                tracker.sample_properties(step=int(state.step), sim_time=float(state.time))
            done += 1

    def run(self, output: str | Path | None = None) -> Results:
        """Run the equilibration and production passes; return the ``Results``.

        With ``output`` the results are written to that HDF5 file during the
        run (see ``kmcpy.simulator.results``) and only the samples not yet
        written are kept in memory; without it every sample stays in memory.
        """
        settings = self.settings
        self.rng = np.random.default_rng(seed=settings.random_seed)
        # One pass is one attempt per active site that can hold the mobile species.
        pass_length = self._mobile_site_count_for_pass()
        compiled_steps = self._compiled_steps()
        logger.info("Steps run in %s", "compiled code" if compiled_steps else "Python")
        # The inputs with the occupation the run starts from (before
        # equilibration), so the recorded simulation runs again the same way.
        record = self.simulation._record(self.state.occupations)

        for _ in range(settings.equilibration_passes):
            self._run_steps(pass_length, compiled_steps)

        event_sites = np.array([event.mobile_site_indices for event in self.event_lib.events], dtype=np.int64)
        writer = None
        if output is not None:
            writer = ResultsWriter(output, settings=settings, simulation=record, event_sites=event_sites)
        tracker = None
        try:
            tracker = Tracker(
                structure=self.active_sites,
                initial_state=self.state,
                mobile_species=self.mobile_species,
                mobile_charge=self.mobile_charge,
                hop_distance=self.hop_distance,
                dimension=settings.dimension,
                temperature=settings.temperature,
                hop_state_lookup=self.hop_state_lookup,
                property_plan=self.property_plan,
                default_property_interval=max(pass_length, 1),
                keyframe_interval=settings.trajectory_keyframe_interval,
                record_events=settings.trajectory_events,
                writer=writer,
                write_interval=settings.write_interval,
            )
            self._active_tracker = tracker
            for current_pass in range(settings.kmc_passes):
                self._run_steps(pass_length, compiled_steps, tracker)
                tracker.end_pass(current_pass)
            return tracker.results(
                settings=settings,
                simulation=record,
                event_sites=event_sites,
                lattice_structure=self.lattice_structure,
            )
        except BaseException:
            if writer is not None and tracker is not None:
                # Keep what was recorded since the last write (see write_interval).
                try:
                    tracker.flush()
                except Exception:
                    logger.exception("Could not write the results recorded before the run stopped")
            raise
        finally:
            if writer is not None:
                writer.close()


def _mobile_species(lattice_structure: "LatticeStructure") -> str:
    """The one species with a vacancy state in the site mapping."""
    mobile_species = lattice_structure.mobile_species
    if len(mobile_species) != 1:
        raise ValueError(
            f"Cannot infer one mobile species from the site mapping (found {mobile_species}); "
            "pass mobile_species=..."
        )
    return mobile_species[0]


def _mobile_charge(lattice_structure: "LatticeStructure", species: str) -> float:
    """Oxidation state of ``species`` in the structure, guessed if the CIF has none."""
    structure = lattice_structure.template_structure.copy()
    charges = {getattr(site.specie, "oxi_state", None) for site in structure if site.specie.symbol == species}
    if charges in ({None}, {0}, set()):
        structure.remove_oxidation_states()
        try:
            structure.add_oxidation_state_by_guess()
        except ValueError:
            pass
        charges = {getattr(site.specie, "oxi_state", None) for site in structure if site.specie.symbol == species}
    charges.discard(None)
    if len(charges) != 1 or not next(iter(charges)):
        warnings.warn(
            f"Could not determine the charge of {species!r}; using 1. "
            "Pass mobile_charge=... for the conductivity.",
            UserWarning,
            stacklevel=4,
        )
        return 1.0
    return float(abs(next(iter(charges))))


def _hop_distance(hop_vectors: np.ndarray) -> float:
    """Hop length of the events in Angstrom (root mean square if they differ).

    Used for the correlation factor until it takes each hop's own length (D22).
    """
    lengths = np.linalg.norm(hop_vectors, axis=1)
    if np.ptp(lengths) > 1e-3:
        rms = float(np.sqrt(np.mean(lengths**2)))
        warnings.warn(
            f"Events have hop lengths from {lengths.min():.3f} to {lengths.max():.3f} "
            f"Angstrom; the correlation factor uses their root-mean-square {rms:.3f} Angstrom.",
            UserWarning,
            stacklevel=4,
        )
        return rms
    return float(np.mean(lengths))
