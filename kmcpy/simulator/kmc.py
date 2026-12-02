#!/usr/bin/env python
"""
This module provides the KMC class and associated functions for performing Kinetic Monte Carlo (kMC) simulations, 
particularly for modeling processes in materials such as ion diffusion. The KMC class manages the 
initialization, event handling, rate calculations, and simulation loop for kMC workflows. It supports
loading input data from various sources, updating system states, and tracking simulation results.
"""
from pymatgen.core import Structure
import numpy as np
from kmcpy.models.base import BaseModel
from kmcpy.simulator.tracker import (
    CallbackExecutionError,  # noqa: F401  re-exported for `from kmcpy.simulator.kmc import ...`
    Tracker,
)
from kmcpy.simulator.property import PropertyPlan
from kmcpy.simulator.compiled_steps import CompiledSteps
from kmcpy.simulator.rate_sums import RateSums
from kmcpy.callables import resolve_callable_reference
from kmcpy.event import Event, EventLib
from kmcpy.event.hop import INVALID_STATE, HopStateLookup
import logging
from kmcpy.logo import get_logo
from typing import TYPE_CHECKING, Any, Callable, Optional

if TYPE_CHECKING:
    from kmcpy.simulator.config import Configuration
    from kmcpy.simulator.state import State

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

        if not isinstance(model, BaseModel):
            raise TypeError(
                f"model must be a kmcpy BaseModel, not {type(model).__name__}; "
                "subclass BaseModel to get its default hooks"
            )

        # Properties to record; attach() and friends edit this plan, and the
        # tracker of a running simulation (_active_tracker) follows it.
        self.property_plan = PropertyPlan()
        self._active_tracker: Optional[Tracker] = None
        # Random numbers for picking events; seeded by run().
        self.rng: np.random.Generator | None = None
        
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

        # Let stateful models build their caches once.
        self.model.initialize_state(
            simulation_state=self.simulation_state,
            event_lib=self.event_lib,
            structure=self.structure,
            config=self.config,
            active_site_order=self.active_site_order,
        )

        # Events whose rates change after each event: those using its end
        # sites (plus any sites the model's rates use beyond the events' own).
        self.event_lib.generate_event_dependencies(self.model.rate_sites(self.event_lib))
        self._dependency_offsets, self._dependencies = self.event_lib.dependency_arrays()

        # Calculate initial event rates from runtime configuration and state.
        logger.info("Initializing event rates...")
        
        # Rates of all events, through the same batched call that refreshes
        # them after each step, so a rate does not depend on which call
        # computed it. The historical prob_list name is kept.
        self.prob_list = np.array(
            self.model.compute_probabilities(
                events=self.event_lib.events,
                event_indices=np.arange(len(self.event_lib), dtype=np.int64),
                runtime_config=self.config.runtime_config,
                simulation_state=self.simulation_state,
            ),
            dtype=np.float64,
        )
        
        # Sums of the rates, for picking events (see RateSums).
        self.rate_sums = RateSums(self.prob_list, self.config.runtime_config.rate_sum)
        
        logger.info(f"Event dependency matrix with {len(self.event_lib)} events")
        logger.info(f"Hopping rates: {self.prob_list}")
        
        # Display dependency matrix statistics
        stats = self.event_lib.get_dependency_statistics()
        logger.info(f"Dependency matrix statistics: {stats}")

        # Apply property controls provided by RuntimeConfig/YAML.
        self._configure_properties_from_runtime_config(self.config.runtime_config)

        logger.info("kMC initialization complete!")

    def _configure_properties_from_runtime_config(self, runtime_config: Any) -> None:
        """Apply runtime property controls from configuration."""
        interval = runtime_config.property_sampling_interval
        time_interval = runtime_config.property_sampling_time_interval
        if interval is not None or time_interval is not None:
            self.set_property_frequency(interval=interval, time_interval=time_interval)

        for property_name, enabled in runtime_config.builtin_property_enabled.items():
            self.set_property_enabled(property_name, bool(enabled))

        for callback_spec in runtime_config.property_callbacks:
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
            logger.info("Total rate: %s Hz", self.rate_sums.total)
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
        self.property_plan.detach(name)

        if self._active_tracker is not None:
            self._active_tracker.detach(name)

    def clear_attachments(self) -> None:
        """Remove all attached custom property callbacks."""
        self.property_plan.clear_attachments()
        if self._active_tracker is not None:
            self._active_tracker.clear_attachments()

    def list_attachments(self) -> list[str]:
        """Return names of currently attached custom property callbacks."""
        return self.property_plan.list_attachments()

    def list_property_calculations(self) -> dict[str, list[str]]:
        """Return enabled/disabled built-ins and currently attached callbacks."""
        return self.property_plan.list_property_calculations()

    def set_property_enabled(self, name: str, enabled: bool) -> None:
        """Enable or disable a built-in summary field or attached callback."""
        self.property_plan.set_property_enabled(name, bool(enabled))

        if self._active_tracker is not None:
            self._active_tracker.set_property_enabled(name, bool(enabled))

    def _configure_tracker_properties(self, tracker: Tracker, pass_length: int) -> None:
        """Apply the KMC property plan to a tracker instance."""
        tracker.apply_property_plan(
            self.property_plan,
            default_interval=max(pass_length, 1),
        )

    def propose(self, events: list) -> tuple[Event, float, int]:
        """Pick the next event in proportion to its rate.

        Args:
            events (list): The event library's events.

        Returns:
            tuple[Event, float, int]: The event, its waiting time in s, and its index.
        """
        event_index, dt = self.rate_sums.pick(self.rng)
        return events[event_index], dt, event_index

    def update(
        self,
        event: Event,
        dt: float = 0.0,
        event_index: int | None = None,
    ) -> None:
        """Apply an event: update the state and the rates of the events it affects.

        The ``State`` swaps the hop's end sites and advances time by ``dt``,
        the model commits the event (``apply_event``), and the events that
        depend on it get new rates.

        Args:
            event: The event that happened.
            dt: Its waiting time in s (0 during equilibration).
            event_index: Index of ``event`` in ``self.event_lib``; looked up
                when omitted.
        """
        self.simulation_state.apply_event(event, dt)
        # Keep model-side state, such as external CE occupancy caches,
        # aligned with the accepted event before future rates use it.
        self.model.apply_event(event=event, simulation_state=self.simulation_state)

        if event_index is None:
            event_index = self.event_lib.events.index(event)
        start = self._dependency_offsets[event_index]
        stop = self._dependency_offsets[event_index + 1]
        if stop > start:
            updated = self._dependencies[start:stop]
            self.prob_list[updated] = self.model.compute_probabilities(
                events=self.event_lib.events,
                event_indices=updated,
                runtime_config=self.config.runtime_config,
                simulation_state=self.simulation_state,
            )
            self.rate_sums.update(self.prob_list, updated)

    def _mobile_site_count_for_pass(self) -> int:
        """Return the number of active sites that can host the mobile species."""
        if self.hop_state_lookup is not None:
            mobile_states = self.hop_state_lookup.mobile_state_by_site
            return int(np.count_nonzero(mobile_states != INVALID_STATE))

        return len([
            el.symbol
            for el in self.structure.species
            if el.symbol == self.config.mobile_ion_specie
        ])

    def _compiled_steps(self) -> CompiledSteps | None:
        """Compiled steps for this run, or ``None`` to run every step in Python.

        Steps run in Python when the model has no compiled kernel, or when
        ``propose`` or ``update`` is replaced (by a subclass or on the
        instance), since the compiled steps do their work themselves.
        """
        for name in ("propose", "update"):
            if getattr(type(self), name) is not getattr(KMC, name) or name in vars(self):
                return None
        return CompiledSteps.for_kmc(self)

    def _run_steps(
        self,
        n_steps: int,
        compiled_steps: CompiledSteps | None,
        tracker: Tracker | None = None,
    ) -> None:
        """Run ``n_steps`` steps, in compiled code where possible.

        Without a tracker these are equilibration steps: time does not
        advance and nothing is recorded. Steps the compiled code hands back
        (see ``CompiledSteps.run``) run here in Python, one at a time.
        """
        events = self.event_lib.events
        state = self.simulation_state
        done = 0
        while done < n_steps:
            if compiled_steps is not None:
                done += compiled_steps.run(n_steps - done, tracker)
                if done == n_steps:
                    break
            event, dt, event_index = self.propose(events)
            if tracker is None:
                self.update(event, dt=0.0, event_index=event_index)
            else:
                tracker.update(event, dt)
                # KMC is the single owner of mutable simulation state updates.
                self.update(event, dt=dt, event_index=event_index)
                tracker.sample_properties(step=int(state.step), sim_time=float(state.time))
            done += 1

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
        
        # Initialize random number generator (unseeded when random_seed is None)
        self.rng = np.random.default_rng(seed=config.random_seed)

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
        # Python steps give the same results.
        compiled_steps = self._compiled_steps()
        logger.info("Steps run in %s", "compiled code" if compiled_steps else "Python")

        # Equilibration phase
        for _ in range(config.equilibration_passes):
            self._run_steps(pass_length, compiled_steps)

        logger.info("Start running kMC ...")

        # Create Tracker using clean State architecture
        tracker = Tracker(
            config=config,
            structure=self.structure,
            initial_state=self.simulation_state,
            property_plan=self.property_plan,
            default_property_interval=max(pass_length, 1),
            hop_state_lookup=self.hop_state_lookup,
        )
        self._active_tracker = tracker
        logger.info("Using clean State architecture")
        
        logger.info("Tracker summaries are reported as dynamic property tables per pass.")

        # Main KMC loop
        for current_pass in range(config.kmc_passes):
            self._run_steps(pass_length, compiled_steps, tracker)
            tracker.update_current_pass(current_pass)
            tracker.show_current_info()

        tracker.write_results(label=label, output_dir=output_dir)
        return tracker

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
