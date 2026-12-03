"""Describe a kMC simulation, then run it.

A simulation runs on one ``kmcpy.structure.LatticeStructure`` (every site
of the simulated supercell and the species it may hold) and has one
component per slot; any component that fits the slot can be used:

==========  =======================================================  ==========================
Slot        Accepts                                                  Built-in options
==========  =======================================================  ==========================
events      ``EventLibrary``, an event-file path, or an object with      ``HopEvents``
            ``generate(lattice_structure) -> EventLibrary``; may be
            omitted for a model that records its hop
            (``LCEBarrierModel.build``)
model       a rate model object or a model-file path (any            ``RuleBarrierModel``,
            registered model type)                                   ``LCEBarrierModel``, ...
occupation  an ``Occupation``, an ordered pymatgen ``Structure``,    ``Occupation.random``
            an initial-state file path, a list of species
            indices, a ``{type: random, ...}`` entry
            (``Occupation.from_dict``), or an object with
            ``build(lattice_structure) -> Occupation``
==========  =======================================================  ==========================

Example::

    from kmcpy.structure import Occupation

    lattice = kmcpy.LatticeStructure.from_cif(
        "nasicon.cif", site_mapping={"Na": ["Na", "X"], "Si": ["Si", "P"]}
    ).make_supercell((2, 1, 1))
    sim = kmcpy.Simulation(
        lattice,
        events=kmcpy.HopEvents(cutoff=4.0),
        model=kmcpy.RuleBarrierModel.constant_barrier(300.0),
        occupation=Occupation.random(lattice, {"Na": 0.75}, seed=1),
        temperature=298.0,
        kmc_passes=1000,
        random_seed=1,
    )
    results = sim.run(output="nasicon.h5")

The same simulation as a YAML input file (``Simulation.from_file``,
``kmcpy run --input``); relative paths are resolved from the file's folder::

    lattice_structure:
      structure: nasicon.cif
      site_mapping: {Na: [Na, X], Si: [Si, P]}   # not needed if the CIF has partial occupancies
      supercell_shape: [2, 1, 1]
    events: {type: hop, cutoff: 4.0}          # or: events.json
    model: {type: rule_barrier, default_barrier: 300.0}   # or: model.json
    occupation: {type: random, fractions: {Na: 0.75}, seed: 1}  # or: initial_state.json
    run: {temperature: 298.0, kmc_passes: 1000, random_seed: 1, output: nasicon.h5}

Input files of kMCpy 0.3 and 0.4 (flat ``Configuration`` files and
``state:`` sections) are converted when they are read (``upgrade_input``;
``kmcpy convert`` writes the converted file).
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Mapping, Sequence

from pymatgen.core import Structure

from kmcpy.event import EventLibrary
from kmcpy.event.generators import EVENT_GENERATORS
from kmcpy.io.files import load_raw_data
from kmcpy.models.base import Model, RateModel
from kmcpy.models.registry import model_class_for_payload, model_class_for_type
from kmcpy.simulator.property import BUILTIN_PROPERTY_FIELDS, make_property_spec
from kmcpy.simulator.settings import SETTING_NAMES, SimulationSettings
from kmcpy.structure.state import SimulationState
from kmcpy.structure.lattice_structure import LatticeStructure
from kmcpy.structure.occupation import Occupation

if TYPE_CHECKING:
    from kmcpy.simulator.ensemble import EnsembleResults
    from kmcpy.simulator.results import Results

# Names that are not settings, with where the value goes instead.
_NOT_SETTINGS = {
    "structure_file": "the LatticeStructure",
    "site_mapping": "the LatticeStructure",
    "supercell_shape": "the LatticeStructure",
    "convert_to_primitive_cell": "the LatticeStructure",
    "event_file": "events=",
    "model_file": "model=",
    "model_type": "model=",
    "initial_state_file": "occupation=",
    "initial_occupations": "occupation=",
    "state": "occupation=",
    "output_dir": "output= (one HDF5 file)",
    "mobile_ion_specie": "mobile_species=",
    "mobile_ion_charge": "mobile_charge=",
    "builtin_property_enabled": "builtin_properties= (the properties to compute)",
    "elementary_hop_distance": "nothing: the hop length comes from the events",
}



class Simulation:
    """A kMC simulation: a lattice structure, one component per slot, and settings.

    ``Simulation`` only describes the run; ``run`` runs it (each call starts
    again from the initial occupation) and returns the ``Results``.

    Parameters:
        lattice_structure: The simulated supercell (``LatticeStructure``,
            see ``LatticeStructure.make_supercell``).
        model: Rate-model slot.
        occupation: Initial-occupation slot.
        events: Event slot. ``None`` (the default) uses the events of the
            model's own hop, for a model from ``LCEBarrierModel.build``.
        output: Default HDF5 result file of ``run``; ``None`` keeps the
            results in memory only.
        **settings: The run settings (``SimulationSettings``). Usually
            ``temperature`` (K), ``kmc_passes`` and ``random_seed``.

    ``settings`` is the resulting ``SimulationSettings``. The mobile species
    and its charge, when not given, are worked out from the parts when the
    simulation runs.
    """

    def __init__(
        self,
        lattice_structure: LatticeStructure,
        *,
        model: Any,
        occupation: Any,
        events: Any = None,
        output: str | Path | None = None,
        **settings: Any,
    ) -> None:
        misplaced = sorted(set(settings) & set(_NOT_SETTINGS))
        if misplaced:
            raise ValueError(
                "Not run settings: "
                + "; ".join(f"{name} -> use {_NOT_SETTINGS[name]}" for name in misplaced)
            )
        unknown = sorted(set(settings) - SETTING_NAMES)
        if unknown:
            raise ValueError(f"Unknown settings {unknown}; valid settings: {sorted(SETTING_NAMES)}")
        self.lattice_structure = lattice_structure
        self.events = events
        self.model = model
        self.occupation = occupation
        self.output = Path(output) if output is not None else None
        self.settings = SimulationSettings(**settings)
        self._event_lib: EventLibrary | None = None
        self._model = None
        self.attachments: list[tuple[Callable, dict[str, Any]]] = []

    def attach(
        self,
        func: Callable[[SimulationState, int, float], Any],
        *,
        interval: int | None = None,
        time_interval: float | None = None,
        name: str | None = None,
        store: bool = True,
        max_records: int | None = None,
        on_error: Callable[[Exception, SimulationState, int, float], bool] | None = None,
        enabled: bool = True,
    ) -> "Simulation":
        """Record ``func(state, step, time)`` during the run, as property ``name``.

        Args:
            func: Called with the simulation state, the step and the
                simulated time in s; its return value is stored.
            interval: Steps between calls (default: the run's sampling schedule).
            time_interval: Simulated time between calls in s.
            name: Name of the property in the results (default ``func.__name__``).
            store: Store the return values (``False``: call only).
            max_records: Keep only the latest records.
            on_error: Called with ``(exception, state, step, time)`` when
                ``func`` fails; return ``True`` to continue the run.
            enabled: ``False`` attaches it switched off.

        Returns the simulation, so calls can be chained.
        """
        options = dict(
            interval=interval,
            time_interval=time_interval,
            name=name,
            store=store,
            max_records=max_records,
            on_error=on_error,
            enabled=enabled,
        )
        make_property_spec(
            func,
            **options,
            existing_names={spec.get("name") or getattr(f, "__name__", None) for f, spec in self.attachments},
        )
        self.attachments.append((func, options))
        return self

    def run(self, output: str | Path | None = None) -> "Results":
        """Run the simulation and return its ``Results``.

        ``output`` (default: the ``output`` given at construction) is the
        HDF5 file written during the run; an existing file is replaced.
        With a file, what is written leaves memory, so a long run does not
        grow in memory; without one, the results stay in memory (fine for
        short runs, e.g. in a notebook).
        """
        from kmcpy.simulator.engine import KMCEngine

        return KMCEngine(self).run(output=output if output is not None else self.output)

    def run_seeds(self, seeds: Sequence[int], output: str | Path | None = None) -> "EnsembleResults":
        """Run the simulation once per seed and return an ``EnsembleResults``.

        ``seeds`` are the random seeds, one per run (the ``random_seed``
        setting is ignored), so the same seeds give the same runs whatever
        order or machine they run on. ``output`` is a folder, which gets one
        result file per run, ``<name>_seed<seed>.h5``, or a file name with
        ``{seed}`` in it (e.g. ``"runs/nasicon_{seed}.h5"``); ``None`` keeps the
        results in memory. Runs one after another.
        """
        from dataclasses import replace

        from kmcpy.simulator.engine import KMCEngine
        from kmcpy.simulator.ensemble import EnsembleResults

        seeds = [int(seed) for seed in seeds]
        if not seeds:
            raise ValueError("run_seeds needs at least one seed")
        if len(set(seeds)) != len(seeds):
            raise ValueError(f"Seeds must be different, got {seeds}")
        original = self.settings
        results = []
        try:
            for seed in seeds:
                self.settings = replace(original, random_seed=seed)
                results.append(KMCEngine(self).run(output=_seed_output(output, original.name, seed)))
        finally:
            self.settings = original
        return EnsembleResults(results)

    # ----- the parts, resolved once -----------------------------------------

    def resolved_events(self) -> EventLibrary:
        """The event library, generated or loaded once."""
        if self._event_lib is None:
            events = self.events
            if events is None:
                hop_events = getattr(self.resolved_model(), "hop_events", None)
                events = hop_events() if callable(hop_events) else None
                if events is None:
                    raise ValueError(
                        "events= is needed: this model does not record its hop. Pass "
                        "events=kmcpy.HopEvents(...) or an event file, or build the "
                        "model with LCEBarrierModel.build(...)."
                    )
            self._event_lib = _resolve_events(events, self.lattice_structure)
        return self._event_lib

    def resolved_model(self):
        """The rate model, loaded once if it was given as a file."""
        if self._model is None:
            self._model = _resolve_model(self.model)
        return self._model

    def initial_state(self) -> SimulationState:
        """A fresh state with the initial occupation."""
        return SimulationState(_resolve_occupation(self.occupation, self.lattice_structure))

    # ----- input files --------------------------------------------------------

    def as_dict(self) -> dict[str, Any]:
        """The simulation as input-file sections, with its objects embedded.

        Parts given as files stay file paths; Python objects are written
        out (the lattice structure with its template structure, models with
        their parameters, occupations as species indices).
        """
        return self._sections(_events_spec(self.events))

    def input_record(self, initial_occupation: Sequence[int]) -> dict[str, Any]:
        """``as_dict`` with the initial occupation actually used, for result files.

        An ``EventLibrary`` keeps its index arrays as arrays (the result file
        stores them as datasets, not in the JSON text).
        """
        events = (
            event_library_record(self.events) if isinstance(self.events, EventLibrary) else _events_spec(self.events)
        )
        data = self._sections(events)
        data["occupation"] = {"occupations": [int(value) for value in initial_occupation]}
        return data

    def _sections(self, events: Any) -> dict[str, Any]:
        run = self.settings.as_dict()
        if self.output is not None:
            run["output"] = str(self.output)
        return {
            "@module": type(self).__module__,
            "@class": type(self).__name__,
            "lattice_structure": lattice_structure_spec(self.lattice_structure),
            "events": events,
            "model": _model_spec(self.model),
            "occupation": _occupation_spec(self.occupation),
            "run": run,
        }

    def to(self, filename: str | Path) -> None:
        """Write the simulation as an input file (YAML or JSON, by suffix)."""
        from monty.serialization import dumpfn

        data = self.as_dict()
        data.pop("@module")
        data.pop("@class")
        dumpfn(data, str(filename))

    @classmethod
    def from_file(cls, filename: str | Path) -> "Simulation":
        """Load an input file (YAML/JSON) with ``lattice_structure``/``events``/... sections.

        Relative paths are resolved from the file's folder. kMCpy 0.3/0.4
        input files are converted (``upgrade_input``).
        """
        path = Path(filename)
        return cls.from_dict(load_raw_data(path), base_dir=path.parent)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], base_dir: str | Path = ".") -> "Simulation":
        """Build from input-file sections; relative paths are resolved from ``base_dir``."""
        data = upgrade_input(data)
        validate_simulation_input(data)
        base = Path(base_dir)
        lattice_structure = lattice_structure_from_spec(data["lattice_structure"], base)
        run = dict(data.get("run") or {})
        output = run.pop("output", None)
        return cls(
            lattice_structure,
            events=(
                _component_from_spec(data["events"], EVENT_GENERATORS, base)
                if data.get("events") is not None
                else None
            ),
            model=_model_from_spec(data["model"], base),
            occupation=_occupation_from_spec(data["occupation"], base),
            output=_resolve_path(output, base) if output is not None else None,
            **run,
        )


SIMULATION_SECTIONS = ("lattice_structure", "events", "model", "occupation", "run")
_LATTICE_STRUCTURE_KEYS = {"structure", "site_mapping", "supercell_shape", "primitive"}

# Fields of the flat 0.3/0.4 ``Configuration`` input format.
_FLAT_SYSTEM_FIELDS = {
    "structure_file", "supercell_shape", "dimension", "mobile_ion_specie", "mobile_ion_charge",
    "elementary_hop_distance", "model_type", "model_file", "event_file", "site_mapping",
    "convert_to_primitive_cell", "initial_state_file", "initial_occupations",
}
_FLAT_RUNTIME_FIELDS = {
    "temperature", "attempt_frequency", "equilibration_passes", "kmc_passes", "random_seed",
    "rate_sum", "name", "property_sampling_interval", "property_sampling_time_interval",
    "builtin_property_enabled", "property_callbacks",
}


def _seed_output(output: str | Path | None, name: str, seed: int) -> Path | None:
    """The result file of the run with ``seed`` (see ``Simulation.run_seeds``)."""
    if output is None:
        return None
    text = str(output)
    if "{seed}" in text:
        return Path(text.format(seed=seed))
    return Path(output) / f"{name}_seed{seed}.h5"


def upgrade_input(data: Mapping[str, Any]) -> dict[str, Any]:
    """Convert a kMCpy 0.3/0.4 input to the current sections; current inputs are returned as they are.

    - flat ``Configuration`` fields (optionally under ``kmc: {type: ..., <type>: {...}}``)
      become ``lattice_structure``/``events``/``model``/``occupation``/``run``
      sections, with the results written to ``<name>.h5``;
    - ``state:`` becomes ``occupation:``;
    - in ``run:``, ``output_dir`` becomes ``output: <output_dir>/<name>.h5``,
      ``mobile_ion_specie``/``mobile_ion_charge`` become
      ``mobile_species``/``mobile_charge``, ``builtin_property_enabled``
      becomes the list ``builtin_properties``, and ``elementary_hop_distance``
      is dropped (the hop length comes from the events).
    """
    if not isinstance(data, Mapping):
        raise ValueError("A simulation input must be a mapping of sections")
    data = {key: value for key, value in data.items() if not str(key).startswith("@")}
    notes: list[str] = []
    if "lattice_structure" not in data:
        data = _sections_from_flat(_flat_fields(data), notes)
    if "state" in data:
        if "occupation" in data:
            raise ValueError("Give one of occupation: and state: (the 0.4 name)")
        data["occupation"] = data.pop("state")
        notes.append("state: -> occupation:")
    if isinstance(data.get("lattice_structure"), Mapping) and "basis_type" in data["lattice_structure"]:
        data["lattice_structure"] = {k: v for k, v in data["lattice_structure"].items() if k != "basis_type"}
        notes.append("lattice_structure.basis_type dropped (the cluster expansion uses the Chebyshev basis)")
    run = dict(data.get("run") or {})
    if "output_dir" in run:
        output_dir = run.pop("output_dir")
        if run.get("output") is None and output_dir is not None:
            run["output"] = str(Path(output_dir) / f"{run.get('name') or 'kmc'}.h5")
        notes.append("run.output_dir -> run.output (one HDF5 file)")
    for old, new in (("mobile_ion_specie", "mobile_species"), ("mobile_ion_charge", "mobile_charge")):
        if old in run:
            run[new] = run.pop(old)
            notes.append(f"run.{old} -> run.{new}")
    if "builtin_property_enabled" in run:
        enabled = run.pop("builtin_property_enabled") or {}
        run["builtin_properties"] = [name for name in BUILTIN_PROPERTY_FIELDS if enabled.get(name, True)]
        notes.append("run.builtin_property_enabled -> run.builtin_properties")
    if "elementary_hop_distance" in run:
        run.pop("elementary_hop_distance")
        notes.append("run.elementary_hop_distance dropped (the hop length comes from the events)")
    if "run" in data or run:
        data["run"] = run
    if notes:
        warnings.warn(
            "Converted a kMCpy 0.3/0.4 input: " + "; ".join(notes)
            + ". `kmcpy convert` writes the converted file.",
            UserWarning,
            stacklevel=3,
        )
    return data


def _flat_fields(data: Mapping[str, Any]) -> dict[str, Any]:
    """Fields of a flat input, also from a ``kmc: {type: ..., <type>: {...}}`` section."""
    if not (_FLAT_SYSTEM_FIELDS | _FLAT_RUNTIME_FIELDS) & set(data) and "kmc" in data:
        section = data["kmc"]
        if isinstance(section, Mapping) and "type" in section:
            section = section[section["type"]]
        data = section
    if not isinstance(data, Mapping):
        raise ValueError("The kmc section of a flat input must be a mapping")
    unknown = sorted(set(data) - _FLAT_SYSTEM_FIELDS - _FLAT_RUNTIME_FIELDS)
    if unknown:
        raise ValueError(
            f"Unknown input fields {unknown}: not a simulation input "
            f"(sections {list(SIMULATION_SECTIONS)}) nor a 0.3/0.4 flat input"
        )
    return dict(data)


def _sections_from_flat(fields: dict[str, Any], notes: list[str]) -> dict[str, Any]:
    if not fields.get("structure_file"):
        raise ValueError("A flat (0.3/0.4) input needs structure_file")
    notes.append("flat Configuration fields -> sections")
    lattice = {"structure": fields.pop("structure_file")}
    for old, new in (("site_mapping", "site_mapping"), ("supercell_shape", "supercell_shape"),
                     ("convert_to_primitive_cell", "primitive")):
        if fields.get(old) is not None:
            lattice[new] = fields.pop(old)
        else:
            fields.pop(old, None)
    data: dict[str, Any] = {"lattice_structure": lattice}
    event_file = fields.pop("event_file", None)
    if event_file:
        data["events"] = event_file
    model_file = fields.pop("model_file", None)
    model_type = fields.pop("model_type", None)
    if not model_file:
        raise ValueError("A flat (0.3/0.4) input needs model_file")
    data["model"] = {"file": model_file, "type": model_type} if model_type else model_file
    occupations = fields.pop("initial_occupations", None)
    state_file = fields.pop("initial_state_file", None)
    if occupations is not None:
        data["occupation"] = {"occupations": list(occupations)}
    elif state_file:
        data["occupation"] = state_file
    else:
        raise ValueError("A flat (0.3/0.4) input needs initial_state_file or initial_occupations")
    # Defaults of the 0.4 Configuration, which the current settings do not have.
    fields.setdefault("temperature", 300.0)
    fields.setdefault("kmc_passes", 10000)
    fields.setdefault("name", "DefaultSimulation")
    fields.setdefault("output", f"{fields['name']}.h5")
    data["run"] = fields
    return data


def validate_simulation_input(data: Mapping[str, Any]) -> None:
    """Check sections, ``type`` names and run-setting names without reading any files."""
    if not isinstance(data, Mapping):
        raise ValueError("Simulation input must be a mapping of sections")
    unknown = sorted(set(data) - set(SIMULATION_SECTIONS))
    if unknown:
        raise ValueError(f"Unknown simulation input sections: {unknown}. Expected {list(SIMULATION_SECTIONS)}")
    missing = [section for section in ("lattice_structure", "model", "occupation") if section not in data]
    if missing:
        raise ValueError(f"Simulation input is missing sections: {missing}")

    lattice = data["lattice_structure"]
    if not isinstance(lattice, Mapping) or "structure" not in lattice:
        raise ValueError("lattice_structure needs 'structure' (a CIF path)")
    unknown = sorted(set(lattice) - _LATTICE_STRUCTURE_KEYS)
    if unknown:
        raise ValueError(f"Unknown lattice_structure keys: {unknown}. Expected {sorted(_LATTICE_STRUCTURE_KEYS)}")

    events = data.get("events")
    if isinstance(events, Mapping) and "type" in events and events["type"] not in EVENT_GENERATORS:
        raise ValueError(f"Unknown events type {events['type']!r}. Available: {sorted(EVENT_GENERATORS)}")
    occupation = data["occupation"]
    if isinstance(occupation, Mapping) and occupation.get("type", "random") != "random":
        raise ValueError(f"Unknown occupation type {occupation['type']!r}; the only type is 'random'")
    model = data["model"]
    if isinstance(model, Mapping) and "type" in model and "file" not in model:
        model_class_for_type(model["type"])

    run = data.get("run") or {}
    unknown = sorted(set(run) - SETTING_NAMES - {"output"})
    if unknown:
        raise ValueError(f"Unknown run settings: {unknown}. Valid settings: {sorted(SETTING_NAMES)} and output")


# ----- specs: how each part is written to and read from input files ----------


def lattice_structure_spec(lattice_structure: LatticeStructure) -> dict[str, Any]:
    """The ``lattice_structure`` section of a lattice structure, with its template structure."""
    return {
        "structure": lattice_structure.template_structure.as_dict(),
        "site_mapping": lattice_structure.site_mapping,
        "supercell_shape": list(lattice_structure.supercell_shape),
    }


def lattice_structure_from_spec(spec: Mapping[str, Any], base: Path) -> LatticeStructure:
    """A lattice structure from a ``lattice_structure`` section (CIF path or embedded structure)."""
    structure = spec["structure"]
    supercell_shape = tuple(spec.get("supercell_shape", (1, 1, 1)))
    if isinstance(structure, Mapping):
        return LatticeStructure(
            Structure.from_dict(structure),
            spec.get("site_mapping"),
            supercell_shape=supercell_shape,
        )
    return LatticeStructure.from_cif(
        _resolve_path(structure, base),
        site_mapping=spec.get("site_mapping"),
        primitive=bool(spec.get("primitive", False)),
        supercell_shape=supercell_shape,
    )


def _registered_name(component: Any, registry: Mapping[str, type]) -> str | None:
    for name, component_type in registry.items():
        if type(component) is component_type:
            return name
    return None


def _not_reloadable(component: Any) -> dict[str, Any]:
    return {"not_reloadable": repr(component)}


def event_library_record(library: EventLibrary) -> dict[str, Any]:
    """``_events_spec`` of an ``EventLibrary`` with its index arrays as NumPy arrays.

    A periodic library keeps its (small) templates instead.
    """
    if library.periodic is not None:
        return _events_spec(library)
    return {
        "@module": type(library).__module__,
        "@class": type(library).__name__,
        "mobile_site_indices": library.mobile_site_indices,
        "local_offsets": library.local_offsets,
        "local_sites": library.local_sites,
        "index_metadata": library.index_metadata,
    }


def _events_spec(events: Any) -> Any:
    if events is None:
        return None
    if isinstance(events, (str, Path)):
        return {"file": str(events)}
    if isinstance(events, EventLibrary):
        return {"@module": type(events).__module__, "@class": type(events).__name__, **events.as_dict()}
    name = _registered_name(events, EVENT_GENERATORS)
    if name is not None and callable(getattr(events, "as_dict", None)):
        return {"type": name, **events.as_dict()}
    return _not_reloadable(events)


def _model_spec(model: Any) -> Any:
    if isinstance(model, (str, Path)):
        return {"file": str(model)}
    try:
        return model.as_dict()
    except Exception:  # models of external callables cannot be written out
        return _not_reloadable(model)


def _occupation_spec(occupation: Any) -> Any:
    if isinstance(occupation, (str, Path)):
        return {"file": str(occupation)}
    if isinstance(occupation, Occupation):
        return {"values": occupation.values.tolist()}
    if isinstance(occupation, Structure):
        return {"structure": occupation.as_dict()}
    if isinstance(occupation, Mapping):
        return dict(occupation)
    if isinstance(occupation, Sequence):
        return {"values": [int(value) for value in occupation]}
    return _not_reloadable(occupation)


def _resolve_path(value: str | Path, base: Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else base / path


def _require_reloadable(spec: Any, section: str) -> None:
    if isinstance(spec, Mapping) and "not_reloadable" in spec:
        raise ValueError(
            f"The {section} of this simulation could not be written out "
            f"({spec['not_reloadable']}); pass it again in Python."
        )


def _component_from_spec(spec: Any, registry: Mapping[str, type], base: Path) -> Any:
    """A path (string or ``{file: ...}``), a ``{type: ..., **options}`` spec, or an embedded object."""
    _require_reloadable(spec, "events")
    if isinstance(spec, (str, Path)):
        return _resolve_path(spec, base)
    if isinstance(spec, Mapping) and set(spec) == {"file"}:
        return _resolve_path(spec["file"], base)
    if isinstance(spec, Mapping) and "@class" in spec and spec["@class"] == "EventLibrary":
        return EventLibrary.from_dict({key: value for key, value in spec.items() if not key.startswith("@")})
    if isinstance(spec, Mapping) and "type" in spec:
        options = {key: value for key, value in spec.items() if key != "type"}
        component = registry[spec["type"]]
        from_dict = getattr(component, "from_dict", None)
        return from_dict(options) if callable(from_dict) else component(**options)
    raise ValueError(f"Expected a file path, {{file: ...}}, or {{type: ...}}; got {spec!r}")


def _model_from_spec(spec: Any, base: Path) -> Any:
    _require_reloadable(spec, "model")
    if isinstance(spec, Mapping) and "@module" in spec and "@class" in spec:
        return model_class_for_payload(spec).from_dict(spec)
    if isinstance(spec, Mapping) and "type" in spec and "file" not in spec:
        options = {key: value for key, value in spec.items() if key != "type"}
        return model_class_for_type(spec["type"]).from_dict(options)
    if isinstance(spec, Mapping) and "file" in spec:
        return Model.load(_resolve_path(spec["file"], base), model_type=spec.get("type"))
    return _component_from_spec(spec, {}, base)


def _occupation_from_spec(spec: Any, base: Path) -> Any:
    """A file path, or an ``Occupation.from_dict`` entry (resolved when the simulation runs)."""
    _require_reloadable(spec, "occupation")
    if isinstance(spec, (str, Path)):
        return _resolve_path(spec, base)
    if isinstance(spec, Mapping) and set(spec) == {"file"}:
        return _resolve_path(spec["file"], base)
    if isinstance(spec, Mapping):
        return dict(spec)
    raise ValueError(f"Expected an initial-state file or an occupation entry; got {spec!r}")


def _resolve_events(events: Any, lattice_structure: LatticeStructure) -> EventLibrary:
    if isinstance(events, EventLibrary):
        return events
    if isinstance(events, (str, Path)):
        return EventLibrary.from_file(str(events))
    if callable(getattr(events, "generate", None)):
        return events.generate(lattice_structure)
    raise TypeError(
        "events must be an EventLibrary, an event-file path, or an object with generate(lattice_structure)"
    )


def _resolve_model(model: Any):
    if isinstance(model, (str, Path)):
        return Model.load(str(model))
    if isinstance(model, RateModel):
        return model
    raise TypeError(
        f"model must be a model-file path or a RateModel (rates in Hz), not {type(model).__name__}"
    )


def _resolve_occupation(occupation: Any, lattice_structure: LatticeStructure) -> Occupation:
    """The initial ``Occupation`` from any value the occupation slot accepts."""
    if callable(getattr(occupation, "build", None)):
        occupation = occupation.build(lattice_structure)
    if isinstance(occupation, Occupation):
        if occupation.lattice_structure.active_site_order.fingerprint != lattice_structure.active_site_order.fingerprint:
            raise ValueError(
                "The occupation belongs to a different cell than the simulation; "
                "create it on the simulated lattice (after make_supercell)."
            )
        return occupation.copy()
    if isinstance(occupation, Structure):
        return Occupation.from_structure(lattice_structure, occupation)
    if isinstance(occupation, (str, Path)):
        return Occupation.from_file(occupation, lattice_structure)
    if isinstance(occupation, Mapping):
        return Occupation.from_dict(occupation, lattice_structure)
    if isinstance(occupation, Sequence):
        return Occupation(lattice_structure, occupation)
    raise TypeError(
        "occupation must be an Occupation, an ordered Structure, an initial-state file path, "
        "a list of species indices, an occupation entry such as {'type': 'random', ...}, "
        "or an object with build(lattice_structure) -> Occupation"
    )


__all__ = [
    "Simulation",
    "upgrade_input",
]
