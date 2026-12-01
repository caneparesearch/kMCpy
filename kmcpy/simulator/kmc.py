#!/usr/bin/env python
"""
This module provides the KMC class and associated functions for performing Kinetic Monte Carlo (kMC) simulations, 
particularly for modeling processes in materials such as ion diffusion. The KMC class manages the 
initialization, event handling, rate calculations, and simulation loop for kMC workflows. It supports
loading input data from various sources, updating system states, and tracking simulation results.
"""
import math

from pymatgen.core import Structure
import numpy as np
from kmcpy.simulator.tracker import (
    CallbackExecutionError,  # noqa: F401  re-exported for `from kmcpy.simulator.kmc import ...`
    Tracker,
)
from kmcpy.simulator.property import PropertyPlan
from kmcpy.simulator.compiled_steps import (
    CompiledSteps,
    build_rate_tree,
    cumulative_sum_from,
    select_from_rate_tree,
    update_rate_tree,
)
from kmcpy.callables import accepts_keyword, resolve_callable_reference
from kmcpy.event import Event, EventLib
from kmcpy.event.hop import INVALID_STATE, HopStateLookup
import logging
from kmcpy.logo import get_logo
from typing import TYPE_CHECKING, Any, Callable, Optional

if TYPE_CHECKING:
    from kmcpy.simulator.config import Configuration
    from kmcpy.simulator.state import State
    from kmcpy.models.base import BaseModel

logger = logging.getLogger(__name__) 
logging.getLogger('numba').setLevel(logging.WARNING)



class KMC:
    """Kinetic Monte Carlo Simulation Class.

    This class implements a Kinetic Monte Carlo (kMC) simulation for modeling
    stochastic processes in materials, such as ion diffusion. It provides
    methods for initializing the simulation from various input sources,
    managing events, updating system states, and running the simulation loop.
    """
    def __init__(self, 
                structure: Structure,
                model: 'BaseModel',
                event_lib: EventLib,
                config: "Configuration",
                simulation_state: "State" = None,
                hop_state_lookup: HopStateLookup | None = None,
                active_site_order=None,
                **kwargs) -> None:
        """Initialize the Kinetic Monte Carlo (kMC) simulation.

        Args:
            structure (Structure): The structure object (already processed).
            model (BaseModel): The loaded model implementing compute_probability(...).
            event_lib (EventLib): The event library with all events loaded.
            config (Configuration): Configuration object containing all simulation parameters.
            simulation_state (State, optional): State object for state management.
            **kwargs: Additional keyword arguments.

        Note:
            State is the preferred way to manage mutable simulation state.
            The config object contains all immutable configuration parameters.
        """
        logger.info(get_logo())
        logger.info("Initializing kMC calculations ...")

        self._ensure_property_state()
        
        # Store configuration
        self.config = config
        
        # Store simulation state reference
        self.simulation_state = simulation_state
        
        # Store the already loaded structure
        self.structure = structure
        
        # Store the pre-configured model
        self.model = model
        
        # Store the event library (already loaded)
        self.event_lib = event_lib

        # Store and apply precomputed hop-state metadata for fast direction checks.
        self.hop_state_lookup = hop_state_lookup
        self.active_site_order = active_site_order
        if self.hop_state_lookup is not None:
            self.hop_state_lookup.annotate_event_lib(self.event_lib)
        
        if simulation_state is not None:
            logger.info("Using State for occupation management")
            logger.debug(f"State occupations length: {len(simulation_state.occupations)}")
        else:
            raise ValueError("State must be provided for clean architecture")

        self._initialize_model_state()

        # Events whose rates change after each event: those using its end
        # sites (plus any sites the model's rates use beyond the events' own).
        rate_sites = getattr(self.model, "rate_sites", None)
        self.event_lib.generate_event_dependencies(
            rate_sites(self.event_lib) if callable(rate_sites) else None
        )

        # Calculate initial event rates from runtime configuration and state.
        logger.info("Initializing event rates...")
        
        # Calculate rates for all events using configured model. The historical
        # prob_list name is kept as an internal compatibility detail.
        self.prob_list = np.empty(len(self.event_lib), dtype=np.float64)
        for i, event in enumerate(self.event_lib.events):
            self.prob_list[i] = self.model.compute_probability(
                event=event,
                runtime_config=self.config.runtime_config,
                simulation_state=self.simulation_state
            )
        
        # Rates are summed either in a tree of partial sums (rate_tree) or as
        # a running total (prob_cum_list, which reproduces kMCpy 0.3 runs).
        self.rate_tree = None
        self.prob_cum_list = None
        if self.config.runtime_config.rate_sum == "tree":
            self.rate_tree = build_rate_tree(self.prob_list)
        else:
            self.prob_cum_list = np.cumsum(self.prob_list)
        
        logger.info(f"Event dependency matrix with {len(self.event_lib)} events")
        logger.info(f"Hopping rates: {self.prob_list}")
        
        # Display dependency matrix statistics
        stats = self.event_lib.get_dependency_statistics()
        logger.info(f"Dependency matrix statistics: {stats}")

        # Apply property controls provided by RuntimeConfig/YAML.
        self._configure_properties_from_runtime_config(self.config.runtime_config)

        logger.info("kMC initialization complete!")

    def _initialize_model_state(self) -> None:
        """Let stateful models initialize external occupancy/cache state once."""
        initialize_state = getattr(self.model, "initialize_state", None)
        if callable(initialize_state):
            kwargs = {
                "simulation_state": self.simulation_state,
                "event_lib": self.event_lib,
                "structure": self.structure,
                "config": self.config,
            }
            if self.active_site_order is not None and accepts_keyword(
                initialize_state,
                "active_site_order",
            ):
                kwargs["active_site_order"] = self.active_site_order
            initialize_state(**kwargs)

    def _apply_model_event(self, event: Event) -> None:
        """Let stateful models commit an accepted event after State updates."""
        apply_event = getattr(self.model, "apply_event", None)
        if callable(apply_event):
            apply_event(event=event, simulation_state=self.simulation_state)

    def _ensure_property_state(self) -> None:
        """Initialize the KMC property plan if missing."""
        if not hasattr(self, "property_plan"):
            self.property_plan = PropertyPlan()
        if not hasattr(self, "_active_tracker"):
            self._active_tracker: Optional[Tracker] = None

    def _configure_properties_from_runtime_config(self, runtime_config: Any) -> None:
        """Apply runtime property controls from configuration."""
        self._ensure_property_state()

        interval = getattr(runtime_config, "property_sampling_interval", None)
        time_interval = getattr(runtime_config, "property_sampling_time_interval", None)
        if interval is not None or time_interval is not None:
            self.set_property_frequency(interval=interval, time_interval=time_interval)

        for property_name, enabled in getattr(runtime_config, "builtin_property_enabled", {}).items():
            self.set_property_enabled(property_name, bool(enabled))

        for callback_spec in getattr(runtime_config, "property_callbacks", []):
            callback_ref = callback_spec["callable"]
            callback_func = resolve_callable_reference(callback_ref)
            self.attach(
                callback_func,
                interval=callback_spec.get("interval"),
                time_interval=callback_spec.get("time_interval"),
                name=callback_spec.get("name"),
                store=callback_spec.get("store", True),
                max_records=callback_spec.get("max_records"),
                enabled=callback_spec.get("enabled", True),
            )
        
    @classmethod
    def from_config(cls, config: "Configuration") -> "KMC":
        """Create a KMC instance from a Configuration whose inputs are files."""
        from kmcpy.models.base import BaseModel
        from kmcpy.simulator.state import State
        from kmcpy.structure.lattice_structure import LatticeStructure

        if config.site_mapping is None:
            raise ValueError(
                "site_mapping is required so kMC state, events, and model "
                "data use the same active-site index space."
            )

        lattice_structure = LatticeStructure.from_cif(
            config.structure_file,
            site_mapping=config.site_mapping,
            primitive=config.convert_to_primitive_cell,
            supercell_shape=config.supercell_shape,
        )
        model = BaseModel.from_config(config)
        event_lib = EventLib.from_file(config.event_file)

        if config.initial_occupations is not None:
            simulation_state = State.from_occupations(
                config.initial_occupations,
                active_site_order=lattice_structure.active_site_order,
            )
        elif config.initial_state_file:
            simulation_state = State.from_file(
                config.initial_state_file,
                supercell_shape=config.supercell_shape,
                active_site_order=lattice_structure.active_site_order,
            )
        else:
            raise ValueError("Initial occupations could not be determined.")

        return cls.from_parts(lattice_structure, model, event_lib, simulation_state, config)

    @classmethod
    def from_parts(
        cls,
        lattice_structure,
        model: "BaseModel",
        event_lib: EventLib,
        simulation_state: "State",
        config: "Configuration",
    ) -> "KMC":
        """Create a KMC instance from a lattice structure (the simulated
        supercell), model, events, and state held in memory.

        ``event_lib`` must have been generated for ``lattice_structure``
        (checked against its active-site order and positions).
        """
        active_site_order = lattice_structure.active_site_order
        event_lib.validate_index_metadata(active_site_order)
        if len(simulation_state.occupations) != active_site_order.active_site_count:
            raise ValueError(
                f"State has {len(simulation_state.occupations)} occupations, but the "
                f"lattice structure has {active_site_order.active_site_count} active sites."
            )
        hop_state_lookup = HopStateLookup.from_active_site_order(
            active_site_order,
            config.mobile_ion_specie,
        )
        return cls(
            structure=active_site_order.active_structure(),
            model=model,
            event_lib=event_lib,
            config=config,
            simulation_state=simulation_state,
            hop_state_lookup=hop_state_lookup,
            active_site_order=active_site_order,
        )

    def show_project_info(self):
        """Log current event-rate vectors for quick diagnostics."""
        try:
            logger.info("Rates:")
            logger.info(self.prob_list)
            logger.info("Cumulative rate fractions:")
            logger.info(self.prob_cum_list / sum(self.prob_list))
        except Exception:
            pass

    def set_property_frequency(
        self,
        interval: Optional[int] = None,
        time_interval: Optional[float] = None,
    ) -> None:
        """
        Set global sampling frequency for built-in and attached properties.

        Args:
            interval: Global event-step interval.
            time_interval: Global simulation-time interval.
        """
        self._ensure_property_state()
        self.property_plan.set_frequency(
            interval=interval,
            time_interval=time_interval,
        )

        if self._active_tracker is not None:
            self._active_tracker.set_global_property_frequency(
                interval=interval,
                time_interval=time_interval,
            )

    def attach(
        self,
        func: Callable[["State", int, float], Any],
        interval: Optional[int] = None,
        time_interval: Optional[float] = None,
        name: Optional[str] = None,
        store: bool = True,
        max_records: Optional[int] = None,
        on_error: Optional[Callable[[Exception, "State", int, float], bool]] = None,
        enabled: bool = True,
    ) -> str:
        """
        Attach a custom property callback to the KMC run.

        Args:
            func: Callback with signature `(state, step, time)`.
            interval: Event-step interval override for this callback.
            time_interval: Simulation-time interval override for this callback.
            name: Optional callback name; defaults to function `__name__`.
            store: Whether callback return values should be stored.
            max_records: Optional cap on stored record count for this callback.
            on_error: Optional error handler. Return True to continue.

        Returns:
            str: The callback name used for registration.
        """
        self._ensure_property_state()
        callback_name = self.property_plan.attach(
            func,
            interval=interval,
            time_interval=time_interval,
            name=name,
            store=store,
            max_records=max_records,
            on_error=on_error,
            enabled=enabled,
        )

        if self._active_tracker is not None:
            self._active_tracker.attach(
                func,
                interval=interval,
                time_interval=time_interval,
                name=callback_name,
                store=store,
                max_records=max_records,
                on_error=on_error,
                enabled=enabled,
            )

        return callback_name

    def detach(self, name: str) -> None:
        """Detach a previously attached custom property callback."""
        self._ensure_property_state()
        self.property_plan.detach(name)

        if self._active_tracker is not None:
            self._active_tracker.detach(name)

    def clear_attachments(self) -> None:
        """Remove all attached custom property callbacks."""
        self._ensure_property_state()
        self.property_plan.clear_attachments()
        if self._active_tracker is not None:
            self._active_tracker.clear_attachments()

    def list_attachments(self) -> list[str]:
        """Return names of currently attached custom property callbacks."""
        self._ensure_property_state()
        return self.property_plan.list_attachments()

    def list_property_calculations(self) -> dict[str, list[str]]:
        """Return enabled/disabled built-ins and currently attached callbacks."""
        self._ensure_property_state()
        return self.property_plan.list_property_calculations()

    def set_property_enabled(self, name: str, enabled: bool) -> None:
        """Enable or disable a built-in summary field or attached callback."""
        self._ensure_property_state()
        self.property_plan.set_property_enabled(name, bool(enabled))

        if self._active_tracker is not None:
            self._active_tracker.set_property_enabled(name, bool(enabled))

    def _configure_tracker_properties(self, tracker: Tracker, pass_length: int) -> None:
        """Apply the KMC property plan to a tracker instance."""
        self._ensure_property_state()
        tracker.apply_property_plan(
            self.property_plan,
            default_interval=max(pass_length, 1),
        )

    def propose(
        self,
        events: list,
    ) -> tuple[Event, float, int]:
        """Propose a new event to be updated by update().

        Args:
            events (list): List of events.

        Returns:
            tuple[Event, float, int]: The chosen event, the time for this event to occur, and the event index.
        """
        rate_tree = getattr(self, "rate_tree", None)
        if rate_tree is not None:
            proposed_event_index, dt = sample_event_from_tree(rate_tree, self.rng)
        else:
            proposed_event_index, dt = sample_event(prob_cum_list=self.prob_cum_list, rng=self.rng)
        event = events[proposed_event_index]
        return event, dt, proposed_event_index
    

    def update(
        self,
        event: Event,
        dt: float = 0.0,
        event_index: int | None = None,
    ) -> None:
        """
        Updates the system state and event rates after an event occurs.
        
        This method delegates state management to State, following clean
        architecture principles with single responsibility and separation of concerns.
        
        This method performs the following steps:
        1. Delegates occupation updates to State.apply_event()
        2. Automatically finds the event index in the event library
        3. Identifies all events that need rate updates using EventLib
        4. Recalculates rates for affected events
        5. Updates the cumulative rate list for event selection

        Args:
            event: The event object that has just occurred.
            dt (float, optional): Time increment for this event. Used for state tracking.
            event_index: Index of ``event`` in ``self.event_lib``. If omitted,
                the index is resolved by equality for direct/backward-compatible
                calls.
            
        Side Effects:
            Modifies occupation state and rate lists via State delegation.
        """
        self.simulation_state.apply_event(event, dt)

        # Keep optional model-side state, such as external CE occupancy caches,
        # aligned with the accepted KMC event before future rates use it.
        self._apply_model_event(event)
        
        if event_index is None:
            event_index = self.event_lib.events.index(event)
        
        # Use EventLib to get dependent events
        events_to_be_updated = self.event_lib.get_dependent_events(event_index)
        
        # Update rates for dependent events using configured model.
        events = self.event_lib.events
        runtime_config = self.config.runtime_config
        simulation_state = self.simulation_state
        compute_probabilities = getattr(self.model, "compute_probabilities", None)
        if compute_probabilities is not None:
            if events_to_be_updated:
                self.prob_list[events_to_be_updated] = compute_probabilities(
                    events=events,
                    event_indices=events_to_be_updated,
                    runtime_config=runtime_config,
                    simulation_state=simulation_state,
                )
        else:
            compute_probability = self.model.compute_probability
            for e_index in events_to_be_updated:
                self.prob_list[e_index] = compute_probability(
                    event=events[e_index],
                    runtime_config=runtime_config,
                    simulation_state=simulation_state,
                )
        if len(events_to_be_updated):
            rate_tree = getattr(self, "rate_tree", None)
            if rate_tree is not None:
                update_rate_tree(
                    rate_tree, self.prob_list, np.asarray(events_to_be_updated, dtype=np.int64)
                )
            else:
                cumulative_sum_from(self.prob_list, self.prob_cum_list, min(events_to_be_updated))

    def _mobile_site_count_for_pass(self) -> int:
        """Return the number of active sites that can host the mobile species."""
        lookup = getattr(self, "hop_state_lookup", None)
        if lookup is not None:
            mobile_states = lookup.mobile_state_by_site
            return int(np.count_nonzero(mobile_states != INVALID_STATE))

        return len([
            el.symbol
            for el in self.structure.species
            if self.config.mobile_ion_specie in el.symbol
        ])

    def _propose_event(self) -> tuple[Event, float, int | None]:
        """Return a proposed event, dt, and optional event-library index."""
        proposal = self.propose(self.event_lib.events)
        if len(proposal) == 3:
            event, dt, event_index = proposal
            return event, dt, int(event_index)
        event, dt = proposal
        return event, dt, None

    def _update_after_proposal(
        self,
        event: Event,
        dt: float,
        event_index: int | None,
    ) -> None:
        """Update KMC state using the proposed event index when supported."""
        if event_index is not None and self._update_accepts_event_index():
            self.update(event, dt=dt, event_index=event_index)
        else:
            self.update(event, dt=dt)

    def _update_accepts_event_index(self) -> bool:
        """Return whether ``self.update`` takes ``event_index``, cached per function.

        Subclasses and tests may override ``update`` with the older
        ``update(event, dt)`` signature. The signature inspection is cached
        because this check runs on every KMC step.
        """
        update = self.update
        update_function = getattr(update, "__func__", update)
        cache = getattr(self, "_update_signature_cache", None)
        if cache is not None and cache[0] is update_function:
            return cache[1]
        accepts = accepts_keyword(update, "event_index")
        self._update_signature_cache = (update_function, accepts)
        return accepts

    def run(self, label: str = None, output_dir=None) -> Tracker:
        """Run KMC simulation using this instance's Configuration object.

        This is the main method for running KMC simulations using the modern
        Configuration format.

        Args:
            label (str, optional): Label for the simulation run. Defaults to None.
                If None, will use ``self.config.name``.
            output_dir (str | Path, optional): Directory for result files
                (created if needed). Defaults to the working directory.

        Returns:
            kmcpy.simulator.Tracker: Tracker object containing simulation results.
            
        Example::
        
            # Using Configuration
            config = Configuration(name="Test", temperature=400.0, ...)
            tracker = kmc.run()
            
            # Alternative usage patterns:
            # 1. Create KMC and run in one step
            kmc = KMC.from_config(config)
            tracker = kmc.run()
        """
        config = self.config

        # Set label from config if not provided
        if label is None:
            label = config.name
        
        # Initialize random number generator
        if config.random_seed is not None:
            self.rng = np.random.default_rng(seed=config.random_seed)
        else:
            self.rng = np.random.default_rng()

        logger.info(
            "Runtime config: v = %s T = %s",
            config.attempt_frequency,
            config.temperature,
        )
        
        # Calculate pass length from active-site state metadata when available.
        # One pass means one attempt per active site that can host the mobile
        # species, preserving historical kMCpy pass semantics without relying
        # on species-string matching in the active structure.
        pass_length = self._mobile_site_count_for_pass()
        
        logger.info("============================================================")
        logger.info("Start running kMC ... ")
        logger.info("Initial rates and cumulative rates")
        logger.info("Starting Equilibrium ...")
        
        # Models with a compiled rate kernel run their steps in compiled code;
        # the Python steps below give the same results.
        compiled_steps = CompiledSteps.for_kmc(self)
        logger.info("Steps run in %s", "compiled code" if compiled_steps else "Python")

        # Equilibration phase
        for _ in np.arange(config.equilibration_passes):
            done = compiled_steps.run(pass_length) if compiled_steps else 0
            for _ in range(pass_length - done):
                event, dt, event_index = self._propose_event()
                # Keep equilibration out of production time accounting.
                self._update_after_proposal(event, dt=0.0, event_index=event_index)

        logger.info("Start running kMC ...")

        # Create Tracker using clean State architecture
        self._ensure_property_state()
        tracker = Tracker(
            config=config,
            structure=self.structure,
            initial_state=self.simulation_state,
            property_plan=self.property_plan,
            default_property_interval=max(pass_length, 1),
            hop_state_lookup=getattr(self, "hop_state_lookup", None),
        )
        self._active_tracker = tracker
        logger.info("Using clean State architecture")
        
        logger.info("Tracker summaries are reported as dynamic property tables per pass.")

        # Main KMC loop
        for current_pass in np.arange(config.kmc_passes):
            done = compiled_steps.run(pass_length, tracker) if compiled_steps else 0
            for _ in range(pass_length - done):
                event, dt, event_index = self._propose_event()
                
                tracker.update(event, dt)
                # KMC is the single owner of mutable simulation state updates.
                self._update_after_proposal(event, dt=dt, event_index=event_index)
                tracker.sample_properties(
                    step=int(self.simulation_state.step),
                    sim_time=float(self.simulation_state.time),
                )
            
            tracker.update_current_pass(current_pass)
            tracker.show_current_info()

        tracker.write_results(label=label, output_dir=output_dir)
        return tracker

def sample_event(prob_cum_list, rng) -> tuple[int, float]:
    """Sample one event index and waiting time from cumulative rates.

    Plain NumPy: passing a ``Generator`` into an ``njit`` function costs more
    than the sampling itself. The random stream is the same either way.
    The random number is scaled to the total rate rather than the rates
    normalized, so a step searches the cumulative rates without touching
    all of them. ``rng.random()`` is below 1, so ``random_seed * total`` is
    below ``total`` and the search lands on an event with a nonzero rate.
    """
    random_seed = rng.random()
    random_seed_2 = rng.random()
    total = prob_cum_list[-1]
    if not total > 0:
        raise RuntimeError(f"No event can happen: the total rate is {total} Hz")
    proposed_event_index = np.searchsorted(prob_cum_list, random_seed * total, side="right")
    # math.log is the C library log that compiled steps use as well.
    dt = (-1.0 / total) * math.log(random_seed_2)
    return int(proposed_event_index), float(dt)


def sample_event_from_tree(rate_tree, rng) -> tuple[int, float]:
    """``sample_event`` for rates summed in a tree (see ``build_rate_tree``)."""
    random_seed = rng.random()
    random_seed_2 = rng.random()
    total = rate_tree[1]
    if not total > 0:
        raise RuntimeError(f"No event can happen: the total rate is {total} Hz")
    proposed_event_index = select_from_rate_tree(rate_tree, random_seed * total)
    dt = (-1.0 / total) * math.log(random_seed_2)
    return int(proposed_event_index), float(dt)


def run(config: "Configuration", label: str | None = None) -> "Tracker":
    """Run a KMC simulation from a ``Configuration`` in one call.

    Args:
        config: Simulation configuration.
        label: Optional output label. If ``None``, ``config.name`` is used.

    Returns:
        Tracker with simulation results.
    """
    from kmcpy.simulator.config import Configuration

    if not isinstance(config, Configuration):
        raise TypeError("config must be a Configuration instance")

    kmc = KMC.from_config(config)
    return kmc.run(label=label)
