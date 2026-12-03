# Changelog

## 0.5.0 - 2026-12-03

This release describes a run separately from running it: a `Simulation`
(lattice structure, events, model, initial occupation and
`SimulationSettings`) runs and returns `Results`, which are also written to
one HDF5 file during the run. Runs can record their trajectory.
Transport values come with error bars, and several seeds can be run and
combined.

### Migrating from 0.4

The common changes; the entries below give the details. Input files of 0.3
and 0.4 are converted when read (`kmcpy convert` writes the converted file),
and model, event and initial-state files from before still load.

| 0.4 | 0.5 |
|---|---|
| `Configuration(...)`, `KMC.from_config(config)`, `kmcpy.simulator.run(config)` | `kmcpy.Simulation(lattice, events=, model=, occupation=, **settings)`, `simulation.run()` |
| `Simulation(..., state=...)`, input section `state:` | `occupation=...`, `occupation:` |
| `run(output_dir="results")`, CSV/JSON result files | `run(output="run.h5")`, one HDF5 file; `kmcpy.Results.from_file` |
| `tracker = run(...)`, `tracker.return_current_info()` | `results = simulation.run()`, `results.conductivity`, `results.conductivity_error`, `results.transport()` |
| `tracker.get_property_records(name)` | `results.properties[name]` |
| `kmc.attach(...)` | `simulation.attach(...)` |
| `run_kmc --input input.yaml` | `kmcpy run --input input.yaml` |
| `mobile_ion_specie`, `mobile_ion_charge` | `mobile_species`, `mobile_charge` (usually not needed) |
| `elementary_hop_distance` | removed (hop lengths come from the structure) |
| `builtin_property_enabled={...}` | `builtin_properties=[...]` |
| `CompositeLCEModel(site_model=...)` | `LCEBarrierModel(delta_e_model=...)` |
| `LocalBarrierModel` | `RuleBarrierModel` |
| `SiteEnergyModel(compute_fn=, site_mapping=)` | `ExternalDeltaEModel(delta_fn=, external_sites=)` |
| `BaseModel`, `compute_probabilities(...)` | `Model` / `RateModel` / `BarrierModel`, `compute_rates(...)` / `compute_barriers(...)` |
| `model.compute(...)` (LCE, site energy) | `model.predict(events=, event_indices=, state=)` |
| `initialize_state(simulation_state, event_lib, structure, config, ...)` | `initialize_state(state, event_library, settings)` |
| `Event`, `mobile_ion_indices`, `local_env_indices` | `HopEvent`, `mobile_site_indices`, `local_site_indices` |
| `EventLib` | `EventLibrary` |
| `EventGenerator().generate_events(structure_file=, local_env_cutoff_dict=, mobile_ion_identifiers=("Na1", "Na2"), ...)` | `HopEvents(cutoffs=, site="Na1").generate(lattice_structure)` |
| `LocalClusterExpansion.fit_data(correlation_matrix, targets, ...)` | `fit_correlations(correlation_matrix, targets, ...)` |
| `LocalClusterExpansion.fit(corr_fname=, ekra_fname=, ...)` | `LCEBarrierModel.fit(entries)` with `NEBEntry` objects, or `fit_correlations(...)` |
| `State`, `state.occupations` (a list) | `SimulationState`, `state.occupation` (an `Occupation`), `state.occupations` (an `int8` array) |
| `LocalSiteOrder`, `LocalEnvironmentEnumerator`, `SiteMapping`, `LCEModelParameters` | `LocalOrderingConvention`, `LocalStructureEnumerator`, `AllowedSpecies`, `LCEParameters` |
| occupation (0/1) basis, `OccupationBasis`, `BasisOccupation` | removed; `ChebyshevBasis` only (rebuild and refit occupation-basis models) |

Seeded runs give other trajectories than in 0.4 (events are numbered in
spatial order), and the transport attributes are estimates over the whole
run instead of the last sample.

### Breaking API changes

- `KMC`, `Configuration`, `SystemConfig`, `RuntimeConfig`,
  `kmcpy.simulator.run` and `BaseModel.from_config` are removed. Build a
  `kmcpy.Simulation` and call `run()`; load model files with
  `BaseModel.load` or `<ModelClass>.from_file`.
- `Simulation(..., state=...)` is now `occupation=...`, and the input-file
  section `state:` is now `occupation:`.
- `Simulation.run()` returns `Results` instead of a `Tracker`:
  `results.conductivity`, `results.tracer_diffusivity`, ... (with
  `*_error`; see the transport estimators below),
  `results.series` (every sample, a DataFrame), `results.properties`
  (attached properties), `results.final_occupation` (an `Occupation`, to
  continue a run). `return_current_info()`, `get_property_records()` and
  the CSV/JSON result files are gone.
- `output_dir` is replaced by `output`: one HDF5 file (`run(output=...)`,
  `run.output` in input files, `kmcpy run --output`), read back with
  `Results.from_file`. It holds the series, attached properties, final state,
  trajectory, units, the simulation input and the package versions, and is
  marked `complete` at the end, so a stopped run keeps what it wrote.
- Settings are one flat `SimulationSettings`. `mobile_ion_specie` /
  `mobile_ion_charge` are `mobile_species` / `mobile_charge` and are only
  needed to override the values found from the structure;
  `elementary_hop_distance` is removed (it comes from the events);
  `builtin_property_enabled={...}` is `builtin_properties=[...]` (the
  properties to compute). Unknown or misplaced settings raise an error that
  names the replacement.
- The `run_kmc` command is removed; use `kmcpy run`, which only runs input
  files (`--input`, plus `--output`);
  the flags that described a run on the command line are removed.
  `kmcpy init` writes only the sectioned template; `--format configuration`
  is removed.
- kMCpy 0.3/0.4 input files (flat `Configuration` files, `state:` and
  `output_dir`) are converted when they are read, with a warning;
  `kmcpy convert old.yaml -o input.yaml` writes the converted file.
- `h5py` is a new dependency.
- `State` is now `SimulationState` and holds an `Occupation`:
  `state.occupation.counts()`, `state.occupation.as_structure()`.
  `state.occupations` is still the list of species indices (the same list),
  which rate models read. Build a state with
  `SimulationState(Occupation(lattice, values))`; `State.from_occupations`,
  `save_checkpoint` / `load_checkpoint` and HDF5 state files are removed
  (`SimulationState.to` / `from_file` write and read JSON/YAML).
- Initial occupations are read by `Occupation` only:
  `Occupation.from_dict` takes `{type: random, fractions: ..., seed: ...}`,
  `{values: [...]}`, `{structure: ...}` and initial-state entries, and
  `Occupation.from_file` reads initial-state files. `Occupation(lattice,
  values)` also accepts one value per site of the full structure.
  `RandomOccupation` and `register_state_builder` are removed; the
  occupation slot still takes an object with `build(lattice_structure)`,
  which now returns an `Occupation`.
- `SimulationState` moved to `kmcpy.structure.state` (still exported from
  `kmcpy.simulator`). `ChebyshevBasis` moved from `kmcpy.structure` to
  `kmcpy.models` (`kmcpy.models.basis`); model files that name the old
  module still load.
- The occupation (0/1) basis is removed, with `OccupationBasis`,
  `BasisOccupation`, the `BasisFunction` base class, `get_basis` and
  `register_basis`: the cluster expansion only uses `ChebyshevBasis`, which
  keeps `site_basis_values`, `num_site_basis_functions` and its model-file
  entry (no `match_value`, `flip`, `to_occupation`, ... any more). A model
  file with an occupation basis raises an error asking to rebuild and refit:
  its kMC rates were wrong before (see Fixes). Chebyshev model files,
  including all models kMCpy shipped, are unchanged.
- `LatticeStructure` and `LocalLatticeStructure` no longer take
  `basis_type` (and `LocalLatticeStructure` no longer takes
  `is_write_basis`); the cluster expansion always uses the Chebyshev basis.
  `basis_type` in an input file's `lattice_structure:` section is dropped
  with a warning.
- `LatticeStructure.get_occ_from_structure` returns an integer array of
  species indices instead of a `BasisOccupation`, and so do the occupations
  of local-environment enumerations and NEB endpoint pairs.
  `occupation_value_for_species` / `species_for_occupation_value` are
  renamed `state_index_for_species` / `species_for_state_index`.
- NEB endpoint pairs on sites with more than two allowed species leave the
  destination site empty (its vacancy) instead of putting the second
  allowed species there.
- Model contract: `BaseModel` is replaced by `Model` (serialization, model
  files, state hooks) with three branches: `RateModel` (rates in Hz, what a
  simulation runs on), `BarrierModel` (a `RateModel` from barriers in meV
  and the Arrhenius law) and `PropertyModel` (one number per event).
  `CompositeLCEModel` and `LocalBarrierModel` are `BarrierModel`s;
  `LocalClusterExpansion` and `SiteEnergyModel` are `PropertyModel`s.
  `Model.load` / `RateModel.load` load model files.
- Rate methods are batched: `compute_probabilities(events, event_indices,
  runtime_config, simulation_state)` is `compute_rates(events,
  event_indices, settings, state)` and is the method to implement (a
  `BarrierModel` implements `compute_barriers` instead);
  `compute_probability` is `compute_rate(event, settings, state)`, derived
  from it. `CompositeLCEModel` no longer has a separate per-event rate
  path: its Python path is `compute_barriers` plus the Arrhenius step,
  which gives the same rates as its compiled kernel.
- `LocalClusterExpansion.compute(simulation_state, event)` and
  `SiteEnergyModel.compute(event, simulation_state)` are `predict(events,
  event_indices, state)`, batched like `compute_rates`.
  `LocalBarrierModel.compute(...)` is `rule_value(event, state,
  property_name=None)`.
- State hooks take no lattice objects: `initialize_state(state,
  event_library, settings)` (was `simulation_state, event_lib, structure,
  config, active_site_order`; the lattice is `state.lattice_structure`),
  `apply_event(event, state)`, and `rate_sites(event_lib)` is
  `extra_sites(event_library)`. `SiteEnergyModel` callables receive
  `state=` instead of `simulation_state=`.
- A simulation's model must be a `RateModel`; objects that only have a
  `compute_probability` method are rejected.
- The hop event class is `HopEvent` (was `Event`); `Event` is now the
  (experimental) base class of events. Its fields are `mobile_site_indices`
  and `local_site_indices` (were `mobile_ion_indices` and
  `local_env_indices`), also in `LocalBarrierModel` exact rules,
  `endpoint_pairs(mobile_site_indices=...)` and endpoint-pair metadata.
  Event files and rule files with the old names still load; new files use
  the new names.
- `atommatch` (0.3.1 or later) is now a required dependency (it was the
  optional `kmcpy[atommatch]` extra), and `LocalClusterSpace.check_cell` is removed.
- Unused helpers in `kmcpy.structure.sites` are removed:
  `find_site_by_wyckoff_sequence_and_label`,
  `find_site_by_wyckoff_sequence_label_and_supercell`, `kmc_info_key`,
  `site_index_key`, `build_site_index`, and `structure_from_sites` (use
  pymatgen's `Structure.from_sites`).
- The old post-processing scripts `scripts/gather_mc_data.py`,
  `scripts/gather_kmc_data.py` and `scripts/get_data.py` are removed. Read
  Monte Carlo configurations with `Occupation.from_structure` (or, for many
  frames of one cell, `CellAlignment.find` once and `site_indices` per frame).
- Model classes are named by what they compute: `CompositeLCEModel` is
  `LCEBarrierModel` (model type `lce_barrier`) and `LocalBarrierModel` is
  `RuleBarrierModel` (model type `rule_barrier`). The site-energy part is
  called `delta_e` everywhere: `delta_e_model=` (was `site_model=`),
  `delta_e_fit_metadata`, `has_delta_e_model`, `build(..., delta_e=False)`
  (was `site_energy=False`), and the `"delta_e"` key in `alpha=`,
  `weights=`, `cluster_cutoffs=` and `FitReport.parts` (was `"site"`).
  `LCEBarrierModel(...)` takes keyword arguments only. Model files and fit
  reports with the old class names, model types and keys still load.
- `LocalClusterExpansion` has a `target`, `"kra"` (default) or `"delta_e"`.
  A `delta_e` LCE predicts the energy change for the event's current
  direction itself (before, `LCEBarrierModel` flipped the sign), and
  `LCEBarrierModel` rejects a part with the wrong target. A ΔE LCE saved
  before 0.5 loads with `target="kra"` when loaded on its own; set
  `model.target = "delta_e"` (inside an `LCEBarrierModel` file it is set
  for you).
- `SiteEnergyModel` is `ExternalDeltaEModel` (model type `external_delta_e`,
  module `kmcpy.models.external.delta_e`). `ExternalSiteMapping` is in
  `kmcpy.models.external.site_mapping`. The runtime, site mapping and
  `apply_fn` handling is in the new base class `ExternalPropertyModel`
  (`kmcpy.models.external.base`), for later external models. `compute_fn` / `compute_ref` /
  `compute_kwargs` are `delta_fn` / `delta_ref` / `delta_kwargs`, and
  `site_mapping=` is `external_sites=` (also on `ExternalSiteMapping`).
  Arguments after `delta_fn` are keyword-only. Model files from before still
  load, as does the `constant_site_energy_difference` reference (now
  `constant_delta_e`).
- `LocalClusterExpansion` no longer forwards its cluster space's fields and
  methods: use `lce.cluster_space.orbits`, `lce.cluster_space.match_neb_entry`,
  ... (`local_environment_hash` stays on the model).
- `LocalClusterSpace.build(lattice, site= or hop=, cutoff=, cluster_cutoffs=)`
  replaces `from_lattice_structure` and `from_local_lattice_structure` (it
  also takes a `LocalLatticeStructure`), and the classmethod
  `LocalClusterExpansion.build(..., target=)` replaces the instance method
  `build(local_lattice_structure, cutoff_cluster=[pair, triplet, quad])`
  (cluster sizes are now `cluster_cutoffs={2: ..., 3: ...}`).
- The file-based fit is removed: `LocalClusterExpansion.fit(alpha=,
  ekra_fname=, corr_fname=, ...)`, `LCEFitter` and `LCEModelParamHistory`.
  Fit to NEB entries with `LocalClusterExpansion.fit(entries)` (returns a
  `PartFit`; `LCEBarrierModel.fit` calls it for each part) or to a
  correlation matrix and targets with `fit_correlations` (was `fit_data`,
  renamed so the name says what it takes). `kmcpy.models.fitting.lasso` has the Lasso functions
  (`fit_lce_coefficients`, `leave_one_out_rmse`, `select_alpha`). Old
  `fitting_results.json` files load with `LCEParameters.from_file`
  (latest fit).
- NEB reading moved from `LocalClusterSpace` to `kmcpy.io.neb`:
  `match_neb_entry(space, entry)` and `neb_correlations(space, entries)`
  (was `space.features(entries)`). Cluster and orbit building moved to
  `kmcpy.structure.cluster` (`enumerate_clusters`, `orbits_by_shape`,
  `orbits_by_symmetry`, `cluster_orientations`); the `build_clusters`,
  `build_orbits` and `build_symmetry_orbits` methods are removed.
- `EventLib` is `EventLibrary` (event files unchanged), and
  `kmcpy.simulator.simulation.register_event_source` is
  `kmcpy.event.register_event_generator`. `EventGenerator`
  (`generate_events(structure_file=, site_mapping=, supercell_shape=,
  local_env_cutoff_dict=, mobile_ion_identifiers=, event_file=, ...)`) and
  `find_atom_indices` are removed: generate events with
  `HopEvents(cutoff= or cutoffs=, site= or hop=).generate(lattice_structure)`
  and write them with `EventLibrary.to`. The events are the same. The GUI
  command `GenerateEvents` takes the start-site label only (the targets are
  every neighboring site that can hold the ion) and has no
  `--export_local_env_structure` / `--find_nearest_if_fail` options.
- `RuleBarrierModel` rules only use quantities that do not depend on the
  order of the local sites (an environment with a rotation axis or a mirror
  has several equally valid orders):
  - `state_count` and `species_count` are one `count` rule
    (`add_count_rule(species=, sites=, count= / min_count= / max_count=)`).
    Species are named as in the lattice structure (`"X"` is a vacancy) or
    given as species indices; `site_species` is removed. `sites` is
    `"local"` (default), `"mobile"` or `"all"` (the event's sites; before,
    `"all"` meant every site of the configuration).
  - `exact` rules store the hop's local environment (positions, allowed
    species, roles, species) instead of absolute site indices, and match
    every event whose environment is the same in any distance-preserving
    order. Make them with `entry_from_event_state`. `add_exact_rule` is
    removed.
  - `pattern` rules, the `canonical` / `from` / `to` selectors, explicit site
    lists, per-rule event filters (`mobile_site_indices` /
    `local_site_indices` on non-exact rules) and the `occupied` / `vacant`
    aliases are removed.
  - Rule files from before: count rules are converted on load; pattern rules
    and absolute-index rules (including old exact entries) raise an error
    that says why.
- `EventLibrary` stores events as arrays: `mobile_site_indices` (`(n, 2)`),
  `local_offsets` / `local_sites` (local sites, CSR), dependencies as CSR
  arrays (`dependency_arrays()`, generated on first use) and `hop_codes`.
  `events` gives `HopEvent` objects made when first read; changing them does
  not change the library. Build libraries with `EventLibrary.from_arrays` or
  `add_event`. Removed: `site_to_events`, `get_events_involving_site`,
  `event_dependencies` (use `get_dependent_events` / `dependency_arrays`),
  `clear_event_dependencies`, `get_event_dependencies_info`; assigning
  `events`. Event files store the arrays and no dependencies; event files
  from before (a list of events) still load.
- `ActiveSiteOrder` stores only the unit-cell inputs (active unit-cell
  sites, species, allowed species, supercell shape, unit-cell geometry);
  `active_to_original`, `active_to_primitive`, `fixed_original_indices`,
  `supercell_lattice` and `active_site_frac_coords` are NumPy arrays computed
  when first used, and `original_site_count` / `active_site_count` are
  properties. The fingerprint hashes the inputs (format
  `kmcpy.active_site_order.v2`), so metadata no longer grows with the cell.
  Metadata, event files, initial states and external-model files from before
  (v1, per-site lists) still load and match:
  `ActiveSiteOrder.matches_fingerprint` also accepts the old fingerprint.
- `Occupation.values` (and so `SimulationState.occupations`) is a NumPy
  `int8` array instead of a list (`int16` for sites with more than 127
  states). Compare with `.tolist()` or `np.array_equal`; a callback that
  keeps `state.occupations` must copy it, because the array changes in
  place as the run goes on. Event-library site and dependency indices are
  `int32` (`int64` beyond 2**31 sites) and hop codes `int8`; offsets stay
  `int64`.
- Renamed (no aliases): `LocalSiteOrder` -> `LocalOrderingConvention`
  (module `kmcpy.structure.local_ordering_convention`),
  `LocalEnvironmentEnumerator` / `LocalEnvironmentEnumeration` ->
  `LocalStructureEnumerator` / `EnumeratedLocalStructure` (module
  `kmcpy.structure.local_structure_enumerator`), `SiteMapping` -> `AllowedSpecies`,
  `LCEModelParameters` -> `LCEParameters`, and
  `LatticeStructure.site_index(label)` -> `template_site_index(label)` (it
  returns an index of the template structure). `ActiveSiteOrder` is internal
  (`kmcpy.structure.active_site_order`, no longer exported from
  `kmcpy.structure`). `FitReport` is exported from `kmcpy.models`.
- Removed unused helpers: `LocalLatticeStructure.match_with_reference`,
  `is_equivalent_to`, `ordered_neighbor_info_from_finder` and
  `get_environment_signature` (use `to_cluster().signature`);
  `LocalClusterSpace.write_representative_clusters` and
  `get_corr_from_structure` (use `get_occ_corr_from_structure`);
  `LocalClusterExpansion.load_parameters_from_file` (use
  `set_parameters(LCEParameters.from_file(...))`);
  `EventLibrary.get_event` (use `events[i]`) and `get_dependency_statistics`;
  `HopStateLookup.annotate_event` (use `hop_codes`);
  `kmcpy.simulator.property.describe_property_calculations` and
  `BUILTIN_PROPERTY_UNITS`; `kmcpy.units.unit_for`,
  `MODEL_PROPERTY_UNITS` and `ANGSTROM_CUBED_TO_CM_CUBED`; `kmcpy.structure.cluster.match_clusters`
  (use `ClusterMatcher`); `kmcpy.callables.accepts_keyword`;
  `kmcpy.event.generators.normalize_supercell_tuple`.
- Generated events are in spatial order: by the cell of the start site,
  then migrating ion and target (`site=` and default events; `hop=` events
  already were). The events and dependencies are the same as before, but
  numbered differently, so seeded runs give other trajectories (the NASICON
  regression reference was regenerated; initial rates are the old ones,
  permuted). Event files written before keep their order.
  `EventLibrary.take(order)` reorders or selects events.
- The correlation factor is a ratio of sums over ions,
  f = sum_i |r_i|^2 / sum_i sum_k |d_ik|^2, where each hop d_ik has its own
  length from the structure (the tracker adds up the squared hop lengths of
  every ion, also in compiled steps). Before, it was the mean over ions of
  |r_i|^2 / (n_i a^2) with one hop length a, ions that never hopped counted
  as 0 (which pulled f down early in a run), and hops of different lengths
  got their root-mean-square length with a warning. f is NaN until the
  first hop. `compute_transport_properties` takes the per-ion squared hop
  sums instead of `hop_counter` and `elementary_hop_distance`.
- A simulation whose events include a hop with two equally near periodic
  images (a hop of half the supercell) raises an error asking for a larger
  supercell; before, one of the two directions was picked silently.
- `Results.jump_diffusivity`, `tracer_diffusivity`, `conductivity`,
  `havens_ratio` and `correlation_factor` are estimates over the whole
  production run (by default from blocks, see New features), no longer the
  last sample of `series`; `results.transport("start")` gives the old
  values. `builtin_properties` only controls the `series` columns.

### New features

- `kmcpy sample all` writes a simulation that runs as it is: it adds
  `structure.cif` (a cubic cell with one Li site and a fixed Cl), the input
  generates the Li hops (`events: {type: hop, cutoff: 4.1}`) in a 4x4x4
  supercell, and `initial_state.json` has one state per Li site (8 of 64
  vacant). Before, the input named a structure and an event file that were
  not written.
- Error bars for transport. Every transport attribute of `Results` has an
  `<name>_error` (one standard error), and `Results.transport(estimator)`
  returns a `TransportEstimate` with all five values and errors. Estimators:
  `"blocks"` (default; the production run is cut into `n_blocks` blocks of
  equal passes, default 10; values are ratios of sums over blocks and errors
  jackknife errors over blocks) and `"start"` (from the start of production,
  no errors); `register_transport_estimator` adds others, and the
  `transport_estimator` setting picks the one behind the attributes.
  `Results.blocks` holds what each block recorded, and `series` has R(t),
  the displacement of all mobile ions together (`total_displacement_x/y/z`).
  On NASICON (3x3x3, 2000 passes, 64 seeds) the jackknife errors with 10 or
  50 blocks match the spread between seeds, and the block estimates cut the
  seed-to-seed spread of the jump diffusivity about 5x and of the Haven
  ratio about 10x compared with the single value from the start. Plain
  transport functions (`jump_diffusivity`, `tracer_diffusivity`,
  `conductivity`, `correlation_factor`, `estimate_from_sums`) are in
  `kmcpy.simulator.transport`.
- `Simulation.run_seeds(seeds, output=...)` runs the same simulation once
  per seed (serially; one result file per run in a folder, or a file name
  with `{seed}`) and returns an `EnsembleResults`: the per-run `Results` and
  transport values over all runs as ratios of sums, with jackknife errors
  over runs (`"runs"`) or over the pooled blocks (`"blocks"`).
  `EnsembleResults.from_files` reads the runs back. `Results` keeps each
  ion's sum of squared hop lengths (`final_squared_hop_sum`, also in the
  result file).
- `ExternalDeltaEModel(energy_fn=...)` takes a function that gives the total
  energy of an external occupation; kMCpy subtracts the energy before the hop
  (cached until the next accepted event). Slower than `delta_fn`, but works
  with codes that only give total energies.
- Trajectories: `trajectory_keyframe_interval` stores the full occupation
  every that many steps; `trajectory_events=True` also logs the event and
  time of every step (int32 + float64 per step), so
  `results.trajectory.occupation_at(step)` and `frames(every=...)` replay any
  step exactly from the nearest keyframe. The compiled and Python steps log
  the same events.
- The result file embeds the simulation input with the initial occupation,
  so `Simulation.from_dict(results.simulation)` runs the same simulation
  again; `Simulation.to("input.yaml")` writes a simulation (objects
  included) as an input file.
- `kmcpy convert` converts old input files.

### Fixes

- Cluster expansions with the occupation (0/1) basis gave wrong kMC rates:
  NEB fitting read occupied sites as 1 and vacant ones as 0, but the
  simulation passed species-state indices (0 for the first species, so
  occupied) to the same features. The basis is removed (see Breaking API
  changes); the Chebyshev basis, the default and the only one kMCpy shipped
  models with, was not affected.
- GUI (`start_kmcpy_gui`): `fitLCEmodel` failed at once (it read an option
  only the other commands have), and `KMCSimulation` ran the KRA LCE file
  alone as the rate model and ignored the fitting results and the ΔE part;
  it now builds the `LCEBarrierModel` from the four files and writes
  `kmc_results.h5` in the work folder. Paths are taken relative to the work
  folder instead of changing the working directory. The commands are tested
  without Gooey (`build_parser` / `run_command`).
- An attached property with only `time_interval` (or only `interval`) was
  also sampled on the run's default schedule (once per pass); it now follows
  its own schedule only.
- Reading an occupation from a structure (`Occupation.from_structure`, the
  `occupation:` entry with a structure, `LatticeStructure.get_occ_from_structure`
  and `ActiveSiteOrder.filter_active_structure`) works for relaxed
  structures. Before, `Occupation.from_structure` skipped every atom more
  than 0.1 Angstrom from its site and read the site as a vacancy without an
  error (11 of 38 Na sites wrong for 0.05 Angstrom displacements in a
  NASICON cell), lattices more than 0.1 Angstrom (or 1% for
  `get_occ_from_structure`) from the cell were rejected, and
  `filter_active_structure` assumed the atom order of the cell when the atom
  count matched. All four now use one reader,
  `kmcpy.structure.sites.assign_atoms_to_sites`: each atom goes to the
  nearest site that allows its species, within `tol` (Angstrom, default 1;
  `get_occ_from_structure` took a fractional `tol` before), compared in the
  structure's own lattice, so cells strained by up to 5% and any atom order
  read correctly. It raises instead of guessing when an atom is not on a
  site (a shifted or rotated structure), sits between two sites, or shares
  a site, when a fixed atom is missing, and when a site without an atom
  allows no vacancy (`get_occ_from_structure` read an empty Si/P site as P).
  It takes time proportional to the number of atoms: reading an 8381-atom
  NASICON cell takes 0.08 s instead of 2.1 s (`from_structure`) and 0.4 s
  instead of 10 s (`get_occ_from_structure`).

- Local cluster expansions with three or more species per site gave
  features that changed when the local environment was turned by one of its
  own symmetry operations: a decoration was applied to each cluster's sites
  in index order, not in the order the symmetry maps the representative
  cluster's sites to, and decorations related by a cluster's internal
  symmetry (`phi_1 phi_2` and `phi_2 phi_1` on two equivalent sites) were
  separate features. So NEB fitting (which reads environments with one
  symmetry operation) and simulations (which use the event's site order) could
  see different features: for a three-species NASICON model, 486 of 972 event
  features differed. Each decorated feature is now summed over every ordering
  of each cluster that a symmetry of the environment allows (crystal
  operations of the hop for hop-centered models, distance-preserving maps for
  site-centered models, matching how their orbits are built), and related
  decorations are one feature. Binary models (two species per site) give the
  same features as before.
- The site functions for three or more species are now orthonormal on the
  species states (discrete Chebyshev polynomials). The continuous Chebyshev
  polynomials used before are not orthogonal on those points; for three
  species the quadratic function had a nonzero mean, so it overlapped with the
  constant. Two species still use `-1, +1`. Model files record
  `feature_version: 2`; loading a multicomponent model built before 0.5 warns
  that it should be rebuilt and refitted.
- NEB entries are placed on the lattice before their local environments are
  read (`LocalClusterSpace.match_neb_entry`, model fitting). A cell built
  from the lattice is used as it is; any other cell is matched to the
  model's unit cell, with its allowed species and vacancies, by
  `atommatch` (`Matcher.get_occupation`), which gives the supercell (any,
  including non-diagonal ones), the turn and the origin shift of the NEB
  cell. Every atom is then moved to its lattice site
  (`kmcpy.structure.alignment.CellAlignment`); the cell may be strained by
  up to 5%. Before, the environment was
  read straight from the relaxed endpoint: a neighbor more than 1 Angstrom
  from its site was read as a vacancy without an error (1 of 16 hop
  entries with typical relaxations in a NASICON test), and turned or
  shifted cells were rejected. Now they read the same as the ideal cell, and
  an atom that is on no site, or between two, raises. Models record their
  unit cell (`unit_cell` in the model file); models built before 0.5 must be
  rebuilt to read NEB entries.
- `CellAlignment` builds the sites of its supercell once, with numpy, and
  reads any number of structures of that cell: `site_indices(structure)`
  gives the supercell site of every atom (`supercell_sites`), so the frames
  of a Monte Carlo run are aligned once and then read in about 0.1 s each
  for a 21,500-atom NASICON cell. Reading NEB entries is about twice as
  fast. `kmcpy.structure.sites.assign_points_to_sites` is the array form of
  `assign_atoms_to_sites`.
- Supercells are built with numpy (`kmcpy.structure.sites.kmc_supercell_sites`
  gives the sites as arrays; `make_kmc_supercell` builds the structure from
  them), with the same site order and coordinates to the last bit.
  `ActiveSiteOrder` keeps the arrays (`supercell_sites()`) and builds its
  full structure only when it is asked for. Building an 8x8x8 NASICON
  supercell and its events takes 0.3 s instead of 2.6 s.
- The hop vector of every event is computed once, with numpy, when a run
  starts (`ActiveSiteOrder.active_site_vectors`); the hop length for the
  correlation factor and the displacements the compiled steps record come
  from it, instead of a pymatgen distance per event and a tracker call per
  event and direction. Hop displacements are now the nearest periodic image
  also in skewed cells (`kmcpy.structure.sites.nearest_image_vectors`): before,
  the tracker rounded fractional coordinates, which in a small skewed supercell
  could record a hop as a longer, wrong image. Results are unchanged
  otherwise; the hop length can differ from before in the last digits.
- New setting `write_interval` (seconds of wall time, default 10): the
  result file is written at the end of the first pass after that much time
  has passed, at the end of the run, and when the run stops with an error.
  Before, it was written after every pass, which took about 4 ms per pass
  for an 8x8x8 NASICON cell (two thirds of the time of the pass itself).
  `write_interval: 0` writes after every pass as before. The file's content
  does not depend on it.
- With a result file (`output=`), samples, property records and logged
  events that are written leave memory, so memory no longer grows with the
  length of a run; logged events are also written whenever 1,000,000 have
  been collected. Without `output=` the results stay in memory as before.
  The `Results` returned by a run with a file read the samples and records
  back from it, so they are the same as `Results.from_file(...)`: numeric
  property values are numpy arrays (a callback returning a list or a tuple
  gives an array).

### Performance

- A new documentation page, Reference > Performance, gives the time per
  step, setup time, memory, event generation, LCE build time and
  result-file size as the system grows (NASICON up to 11 million atoms),
  and which models run their steps in compiled code.
- Faster compiled LCE rates for large local environments. For sites with
  two species (values -1/+1) each cluster is a 64-bit mask of its sites,
  and its value is the parity of the sites in state 0 (a popcount); for
  other sites the environment's site-function values are gathered once per
  event. The KRA and ΔE parts share one correlation vector when they use
  the same cluster space, and work arrays are allocated once per call. The
  rates are bit-identical to before. NASICON with an 8 A environment
  (48 sites, too large for the rate table): 4.1 -> 0.41 us per rate, and a
  5x5x5 seeded run 38.7 s -> 6.7 s with the same result.
- Event dependencies are generated in compiled code (a counting sort of
  the events by site, then each row once): NASICON 48x48x48 (1.3M events)
  8.8 -> 1.1 s. The dependencies are unchanged.
- A result file stores the index arrays of an `EventLibrary` given as
  `events` as compressed datasets (`events/library/`) instead of JSON text
  in `simulation`; `Results.simulation` reads them back as arrays. NASICON
  24x24x24 (166k events): file 23.7 -> 6.1 MB, run 6.8 -> 2.2 s.
- `RuleBarrierModel` with constant and count rules has a compiled rate
  kernel (`kmcpy.models.rule_barrier_rates`), so its KMC steps run in
  compiled code like the LCE model's, and `initialize_state` no longer
  builds a Python object per event. With exact rules the steps stay in
  Python, and events with the same environment geometry (lattice
  translations) share one match. Rates and seeded results are unchanged.
  NASICON 64x64x64 (11M atoms, 3.1M hop events), constant barrier: 22 ->
  1.1 us per step, engine setup 26 -> 8.6 s, peak memory 8.4 -> 2.7 GB.
- `HopEvents(hop=...)` places the hops of one unit cell in a supercell just
  large enough for their environments (not in the simulated cell, whose
  every atom it looked up), finds each active site's cell by index
  arithmetic, and translates the hops to the other cells a block of cells
  at a time with `int32` indices. The events are unchanged.
- Faster cluster generation for `LocalClusterSpace` / `LCEBarrierModel.build`.
  Clusters are grown site by site from the distance matrix, not tested
  over every combination of sites. Shape orbits compare a cluster only with
  representatives of the same size, species and sorted distances before
  the full match. Symmetry images of all sites are looked up once per
  build. The point group of each orbit is found only when the INFO line
  that shows it is logged. `cluster_site_indices` and
  `correlation_basis_indices` are plain nested lists (were nested
  `numba.typed.List` objects, slow to build and to iterate).
  `kmcpy.models.lce_kernels.typed_nested_indices` is now `nested_indices`.
  The clusters, orbits and model files are unchanged. NASICON, 8 A
  environment: site-centered 1.4 -> 0.09 s (pairs 6 A, triplets 5 A),
  hop-centered 1.1 -> 0.08 s. The cost follows the number of clusters,
  not the number of site combinations: a 12 A environment (170 sites) with
  pairs 10 A, triplets 8 A and quadruplets 7 A (45k clusters) builds in
  about 10 s.
- Setting up large simulations no longer builds pymatgen structures of the
  supercell or anything quadratic in its size. Hop-centered events find each
  site's unit-cell site and cell from the supercell arrays (before, by
  comparing every pair of folded positions), `sites_of` looks sites up in
  arrays, the tracker gets the active sites as arrays
  (`ActiveSiteOrder.active_sites()`), and event dependencies, index checks
  and the site-centered broadcast are vectorized. NASICON 16x16x16 (172k
  atoms, hop events): setup 57 -> 18 us per atom, peak memory 4.1 -> 3.4 KB
  per atom; 12x12x12 hop events 12 s -> 0.5 s (peak 2.4 GB -> 0.3 GB).
  Events, dependencies and seeded results are unchanged.
  `scripts/benchmark_scale.py` measures time and memory per atom.
- Events are stored as arrays, a supercell's active-site order is computed
  from the unit cell, and dependencies are generated once (by the engine,
  with the model's sites). NASICON 24x24x24 (581k atoms) with the fitted
  LCE: setup 17 -> 5.6 us per atom, peak memory 1.6 -> 1.2 KB per atom
  (including about 250 MB of imports).
- Compact dtypes (`int8` occupations, `int32` indices), the compiled LCE
  rates read the state's occupation array instead of an `int64` copy, and
  hop vectors and event dependencies are computed in bounded blocks (hop
  vectors from the unit cell, without the coordinates of the whole
  supercell). NASICON 24x24x24 with the fitted LCE: peak memory 1.2 -> 0.8
  KB per atom (each extra atom 0.65 -> 0.22 KB), compiled step 2.2 -> 1.7
  us. Python steps are about 7% slower (NumPy scalars instead of list
  items). Events, hop vectors and seeded results are unchanged.
- Scaling (NASICON with the fitted LCE, `scripts/benchmark_scale.py` on a
  32-core node): 62x62x62 (10.0 million atoms, 2.9 million events) sets
  up in 12 s with a peak of 2.4 GB (about 0.2 KB per extra atom); a
  compiled step takes 1.3 us (0.9 us at 21k atoms).
- Numba functions are cached on disk, so only the first run compiles them.
  A new process running a small NASICON simulation now takes 3.4 s instead
  of 6.9 s: building the simulation went from 2.1 s to 0.7 s and the run
  from 2.0 s to 0.02 s. The compiled steps for the built-in LCE kernel are a
  cached function; steps for other kernels still compile in each process.
  Seeded results are unchanged.
- An active-site order builds its supercell structure once and hands out
  copies, instead of building it again for every `active_structure()` or
  `full_structure_with_properties()` call. Building a simulation of an
  8x8x8 NASICON cell takes 0.45 s instead of 1.4 s.
- Rate-tree updates skip events whose rate did not change (blocked hops
  stay at 0 Hz) and recompute each shared ancestor once for ascending
  event indices. Seeded results are unchanged.
- Compiled KMC steps no longer slow down with frequent property sampling.
  The tracker keeps its ion-at-site index between compiled stretches
  instead of rebuilding it each time, and a stretch that would be a single
  step (property sampled every step, or the last step of a pass) runs in
  Python. With sampling every step, a step on a 3x3x3 NASICON cell took 70 us compiled
  against 44 us in Python; it now takes 48 us. Seeded results are
  unchanged.
- Python KMC steps no longer build a new dependency array every step:
  `EventLib.dependency_arrays()` gives the dependencies once as CSR arrays,
  shared with the compiled steps.
- Dependency offsets are `int32` when they fit (like the dependency
  indices), and `RuleBarrierModel` compiled rates look up one precomputed
  rate per rule instead of evaluating the Arrhenius factor for every event
  (about 10% fewer instructions per step). Seeded results are unchanged.
- Models can declare that their rates read only the two end sites of an
  event (`Model.uses_local_sites`, `True` by default); the event
  dependencies then leave out the local sites. `RuleBarrierModel` does
  this when it has only constant rules and count rules over `"mobile"`
  sites: for NASICON Na1-Na2 hops, 7 dependent events per event instead
  of 17, and a constant-barrier step on 48x48x48 takes 1.0 instead of
  1.2 us. Seeded results are unchanged.
- Events from `HopEvents` are stored as unit-cell templates
  (`EventLibrary.periodic`, a `PeriodicEventLayout`): the engine and the
  compiled kernels compute each event's local sites and dependent events
  from the templates instead of storing them, and hop vectors are kept
  per template. The tracker uses only the active sites' coordinates
  instead of caching those of every atom of the supercell. A
  64x64x64 NASICON run (11 million atoms) now peaks at 0.75 GB instead of
  2.7 GB, its engine setup takes 0.6 instead of 5 s, and steps are as
  fast as before (slightly faster in large systems, about 5% slower for
  the LCE in small ones). The events, rates and seeded trajectories are
  unchanged; ion displacements can differ in the last bits (a few
  1e-14 Angstrom), as every translation of a hop now has the vector of
  its template. Events added by hand and supercells too small for the
  templates keep the arrays; `local_sites` and `dependency_arrays()`
  write them out when read. Event files (`EventLibrary.to`) and result
  files store the templates (`"periodic"`: shape, units, offsets), so a
  16x16x16 NASICON event file takes 5 kB instead of 5 MB.

### Internal

- Methods other modules or tests call are no longer private:
  `Simulation.resolved_events()`, `resolved_model()`, `initial_state()`,
  `input_record()` and `attachments` (used by the engine);
  `KMCEngine.pass_length()`, `compiled_steps()` and `run_steps()`;
  `Tracker.records(name)`; `LocalOrderingConvention.sort_key`;
  `kmcpy.structure.active_site_order.make_supercell_with_properties`.
- The result-file writer is split: `ResultsWriter` writes what any KMC run
  has (settings, input, units, versions, series, properties, transport
  blocks, final displacements, `complete`), and `LatticeResultsWriter` adds
  the event sites, occupations and trajectory, so an off-lattice code can
  reuse the shared part.

- One numba predicate, `kmcpy.simulator.property.schedule_due`, decides when
  a property is due in both Python (`should_trigger`) and compiled steps, so
  they cannot drift apart.
- `Tracker.sampling_schedules()` returns `(intervals, time_intervals,
  last_trigger_times)` arrays instead of a list of tuples.
- The batched LCE rates (`LCEBatchRates`) are in their own module,
  `kmcpy.models.lce_batch_rates`, and the parts of an `LCEBarrierModel` file
  are read and validated by one `PartPayload` dataclass (files unchanged).

## 0.4.0 - 2026-12-02

This release adds a shorter path from a CIF to a fitted model and a running
simulation, and makes kMC steps much faster:

- A simulation is assembled from one `LatticeStructure` (the disordered
  structure with its allowed species) with `kmcpy.Simulation`, or from a
  sectioned input file (`lattice_structure`, `events`, `model`, `state`,
  `run`).
- LCE models are fitted directly from NEB results: `NEBEntry` reads a VASP NEB
  folder, `CompositeLCEModel.build(lattice, site=... or hop=...)` sets up the
  model, and `model.fit(entries)` returns a `FitReport`. The model lists the
  NEB endpoints to calculate (`model.endpoint_pairs`), optionally merging
  symmetry-equivalent ones with the new optional `atommatch` dependency.
- Hop-centered events and cluster spaces (`hop=("Na1", "Na2")`) use the
  symmetry of the hop.
- A NASICON step is about 50x faster than in 0.3 (98 us to about 2 us on a
  6x6x6 cell): LCE rates run in compiled code, and rates are summed in a tree.

### Breaking API changes

- **Seeded trajectories differ from 0.3**: rates are summed in a tree by
  default. `rate_sum: sequential` picks events exactly as 0.3 did. On the same machine this gives the same seeded trajectory as 0.3; a 0.3 run
  made on a CPU where NumPy used its own `exp` (e.g. with AVX-512) can differ
  in the last digit of a rate, and so in its trajectory.
- The top-level `kmcpy` namespace holds only `LatticeStructure`, `Simulation`,
  `HopEvents`, `LocalBarrierModel`, `CompositeLCEModel`, `NEBEntry`,
  `BaseModel`, and `register_model`. Import the rest from its subpackage
  (`kmcpy.simulator.KMC`, `kmcpy.simulator.Configuration`, `kmcpy.event.Event`,
  ...). `kmcpy.api` and `kmcpy.simulation` are removed.
- `NEBDataLoader` is removed; fit with `model.fit(entries)` on `NEBEntry`
  objects. The fitter registry is removed and `LCEFitter` moved to
  `kmcpy.models.fitting.fitter`.
- `KMC` needs a `BaseModel` subclass. Subclasses that override `propose` or
  `update` use the signatures `propose(events) -> (event, dt, event_index)`
  and `update(event, dt, event_index)`; `prob_cum_list` and `sample_event` are
  replaced by `KMC.rate_sums`.
- `kmcpy.structure.basis.Occupation` is `BasisOccupation`, and
  `kmcpy.structure.Occupation` is a configuration of a lattice.
- `LocalBarrierModel.rules` holds `BarrierRule` objects.
- `HopEvents(labels=...)` and the module functions
  `enumerate_local_environments`, `generate_neb_endpoint_pair`, and
  `enumerate_neb_endpoint_pairs` are removed.

See Removed below for the full list and replacements. Model files, event
files, and flat `Configuration` input files from 0.3 still load.

### Performance

- Rates are summed in a tree of partial sums by default (new runtime field
  `rate_sum: tree`), so updating them after a step costs log(events) instead
  of re-adding every rate after the first changed one. With the compiled
  steps below, a NASICON step takes 2.1 us on a 6x6x6 cell (2,592 events)
  and 3.7 us on a 10x10x10 cell (12,000 events), down from 98 us and 149 us
  in 0.3. Events are picked with the same probabilities, but the sums round
  differently, so **a seed gives a different trajectory than in 0.3**.
  `rate_sum: sequential` (or `run_kmc --rate_sum sequential`) sums and picks
  exactly as 0.3 did, and gives the same seeded NASICON run as 0.3.0 on the
  same machine. An event with zero rate is still never picked.

- KMC runs whole stretches of steps in compiled code (numba) when the model
  provides a rate kernel through the new `BaseModel.compiled_rates` hook
  (`CompiledRates`); `CompositeLCEModel` does. A stretch ends at the end of a
  pass or when the tracker or an attached property is due, so callbacks see
  the same states as before. The steps use the same random-number stream and
  arithmetic as the Python loop, and seeded results are identical: a 6x6x6
  NASICON step takes 3.4 us instead of 39 us (98 us before the change below).
  Models without a kernel, KMC subclasses that override the step methods,
  and custom trackers keep the Python loop. The waiting time now uses
  `math.log` in both loops, the same value as `np.log` except possibly in
  the last bit on CPUs where NumPy uses its own vectorized `log`.

- Steps are 2.5-3x faster, with identical seeded results (6x6x6 NASICON
  cell, 2,592 events): 98 -> 39 us per step with the LCE model and
  233 -> 75 us with a constant `LocalBarrierModel`.
  - `CompositeLCEModel` stores each computed rate by environment
    configuration and hop direction (for NASICON, 4,096 configurations of
    12 sites), so a rate is evaluated once instead of on every update.
    Stored rates are dropped when the parameters, temperature, or attempt
    frequency change; parameters are compared by identity, so assign a new
    `keci` instead of editing it in place.
  - The cumulative rates are recomputed only from the first changed event.
  - The tracker finds the hopping ion through a site index instead of
    scanning all ions, and reuses each hop's displacement.
  - `LocalBarrierModel` validates each event's site indices once instead of
    on every rate evaluation.

- Picking the next event searches the cumulative rates with the random
  number scaled to the total rate, instead of dividing every cumulative rate
  by the total each step: about 7 us per pick whatever the number of events
  (21 us for 5,000 events and 129 us for 50,000 before). The picks agree with
  the old ones except where the two roundings differ, which did not happen
  in 200,000 test draws; the seeded NASICON test run is unchanged. A total
  rate of zero now stops the run with an error instead of picking from NaNs.

- Event dependencies follow what an event actually changes: after a hop,
  only the events that use one of its two end sites get new rates (an event
  used to count as dependent if it shared any site). On a 4x4x4 NASICON cell
  that is 12 instead of 42 rate updates per step, and a constant-barrier run
  is 2.5x faster per step, with identical seeded results. Dependencies are
  built from a site-to-events table in linear time (they compared every
  pair of events) and are rebuilt when a run starts; models whose rates use
  sites beyond an event's own can widen them with `BaseModel.rate_sites`.
  `SiteEnergyModel(interaction_cutoff=...)` (Angstrom) does that for external
  site energies: an event's rate is updated when a site within the cutoff of
  either end site changes. Without it, kMCpy warns that rates go stale if the
  external model reaches beyond the event's local environment.

- Event generation places each hop in the supercell by index arithmetic:
  the environment is matched once per unit-cell site, and every neighbour's
  supercell index follows from its unit-cell site and periodic image
  (`site * n_cells + cell`), instead of rebuilding the supercell and looking
  every neighbour up by position. Events are identical; generation is about
  1.8x faster (0.9 s to 0.5 s for a 6x6x6 NASICON cell).

- `ClusterMatcher(...).match(..., find_nearest_if_fail=True)` no longer
  tries every permutation of each species (7! x 7! for a 14-site
  environment). It repeats the exact search with a doubling tolerance and
  returns the candidate with the smallest distance error, so distorted
  environments of realistic size can be matched.

- `ClusterMatcher` compares distances with plain float arithmetic instead of
  scalar `np.isclose` calls, and a `Cluster` builds its pymatgen `Molecule`
  and distance table only when needed; matching a hop environment is about
  5x faster.

- Building a cluster space is about 6x faster (2.6 s to 0.4 s for the
  NASICON Na1 environment): clusters are checked against the size cutoffs
  before they are built, and the point-group symbol of a cluster (only used
  for display) is computed on first use instead of for every candidate.

- KMC steps are about 8x faster on the NASICON test system (605 to 72 us per
  step), with bit-identical seeded trajectories:
  - `LocalClusterExpansion.compute` gathers only local-environment
    occupations instead of copying the full occupation vector, and validates
    `keci` once per parameter assignment instead of on every call.
  - Correlation kernels use cached flat index arrays instead of nested
    `numba.typed.List` arguments.
  - `CompositeLCEModel` evaluates all dependent-event rates in one compiled
    call when both submodels are plain `LocalClusterExpansion` objects.
  - `EventLib.get_dependent_events` caches dependency rows as Python tuples.
  - Event sampling no longer passes the random generator into numba, the
    tracker caches fractional coordinates, and the per-pass summary table is
    only formatted when INFO logging is enabled.
  - Callable signature checks in `KMC` and `SiteEnergyModel` are cached.

### Added

- `endpoint_pairs(..., unique=True)` (on `CompositeLCEModel` and
  `LocalEnvironmentEnumerator`) keeps one NEB endpoint pair per set of
  symmetry-equivalent ones, recording the set size in
  `metadata["equivalent_pairs"]`; also `merge_equivalent_endpoint_pairs` and
  `NEBEndpointPair.hop_structure()`. Pairs are matched by their hop
  structures (the hopping ion at the hop midpoint, with both ends of the hop
  marked) with the optional `atommatch` package
  (`pip install "kmcpy[atommatch]"`). For Li hops in a 4x4x1 LiCoO2 cell, 256
  pairs are 84 distinct calculations, found in 0.4 s (pymatgen's
  `StructureMatcher` finds the same groups in about 100 s).

- `LatticeStructure.site_index(label)` gives the template index of the first
  site with a CIF label. `HopEvents(site=...)`, `HopEvents(hop=...)`,
  `CompositeLCEModel.build(...)` and `endpoint_pairs` all look labels up
  through it, so an unknown label gives the same error everywhere (with the
  labels that exist).

- `CompositeLCEModel.build(lattice, hop=("Na1", "Na2"), ...)` builds a
  hop-centered model: the sites within `cutoff` of either end, clusters
  grouped by the symmetry of the hop. `fit` reads NEB entries on the
  midpoint of the moving atom's path, turned by the crystal rotation that
  maps the model's hop onto it (direction -1 for a reversed path);
  `model.hop_events()` and `model.endpoint_pairs(cell)` follow the hop. For
  hops between identical sites, KRA coefficients are tied symmetric and
  site-energy coefficients antisymmetric under reversing the hop. The values
  read from an NEB entry equal what kMC computes for the same configuration
  in both directions (tested for NASICON Na1-Na2 and LiCoO2 Li-Li).
- `example/licoo2_van_der_ven.py`: Li diffusion in O3 LixCoO2 after Van der
  Ven et al., PRB 64, 184307 (2001). A custom model switches between the
  oxygen dumbbell hop (two end points, 830 meV) and the tetrahedral site hop
  (three end points, the Fig. 7 local cluster expansion) depending on the two
  sites next to both ends of the hop, with barrier
  `E_KRA + mean(end-point energies) - E_start`. It plugs into the standard
  `Simulation` (events from `HopEvents(hop=...)`, wider rate dependencies
  through `rate_sites`) and checks detailed balance for every hop. The
  end-point energies take pair/triplet ECIs of a configurational cluster
  expansion (Ref. 19 of the paper), which are not included yet.
- `BaseModel.from_file(path)` loads a model file of any registered type
  (the class comes from the file), like `BaseModel.load`.
- `HopEvents(cutoff, hop=("Na1", "Na2"))` generates hop-centered events: one
  per Na1-Na2 hop, with the sites within `cutoff` of either end listed in
  the reference-hop order (`LocalLatticeStructure.sites_of`). The hops that
  start in one unit cell are placed by crystal rotations, and the others are
  lattice translations of them (2592 hops of a 6x6x6 NASICON cell in about
  1 s). A hop between two sites of the same label is listed once. For a
  hop-centered model, the start-up event check also compares the two hop
  ends, so a reversed hop is caught.

- `kmcpy.Simulation`: a simulation is assembled from one shared
  `LatticeStructure` (exported as `kmcpy.LatticeStructure`) and one component
  per slot, so models, event sources, and initial states can be swapped
  independently and used in memory without intermediate files:
  - events: an event file, an `EventLib`, or a generator such as
    `kmcpy.HopEvents(cutoff=...)`;
  - model: a model file of any registered type or a model object;
  - state: an initial-state file, a `State`, occupations, or a builder such as
    an `Occupation` such as `Occupation.random(lattice, {"Na": 0.75}, seed=...)`
    (`kmcpy.structure.Occupation`) (`state: {type: random, ...}` in input files).
  `Configuration`/`KMC.from_config` and input files keep working; both paths
  build the simulation through the new `KMC.from_parts`.
- `Simulation` derives settings that previously had to be entered by hand,
  unless given explicitly: the mobile ion (from `site_mapping`), its charge
  (from the structure's oxidation states, guessed if the CIF has none;
  previously defaulted to 1 for every ion), and `elementary_hop_distance`
  (from the event hop lengths, root mean square with a warning if they
  differ; previously defaulted to 1 Angstrom). A run needs only
  `temperature` and `kmc_passes` (plus `random_seed` for reproducibility);
  the `kmcpy init` template's `run:` section lists only these.
- `LatticeStructure` is the disordered structure a simulation runs on: every
  site that can be occupied and the species it may hold.
  - Partial occupancies in the CIF define the allowed species (`Li: 0.5` is Li
    or vacancy `"X"`), so `site_mapping` is optional. When given, it lists only
    the varying species; unlisted species are fixed.
  - `LatticeStructure.from_cif(...)` loads a CIF; `make_supercell((2, 1, 1))`
    makes the supercell, in place or as a new object (`in_place=False`) as in
    pymatgen. The template stays the unit cell and `supercell_shape` is
    stored and serialized. It replaces the old `make_supercell(sc_matrix)`,
    which expanded the template in place without updating the active-site
    order; `get_structure_from_occ` is replaced by
    `Occupation(lattice, values).as_structure()`. The CIF path and
    `primitive` flag are loading options and are not stored.
  - `as_structure()` returns the simulated cell as a pymatgen
    `Structure`: sites that can hold several species are disordered with
    equal occupancies, fixed sites ordered.
  - Plain pymatgen structures get default `label`/`local_index`/
    `wyckoff_sequence` site properties, so they can generate events like
    CIF-loaded structures.
  - `as_dict`/`from_dict` round-trip it, and `to`/`from_file` write and read
    it.
- `kmcpy.structure.Occupation`: one configuration of a lattice, the species on every
  active site (one state index each). `Occupation.random(lattice, fractions,
  seed=...)` places species on exact fractions of their sites,
  `Occupation.from_structure(lattice, structure)` reads an ordered structure,
  and `occupation.as_structure()`, `.species`, and `.counts()` show it.
  `Simulation(state=...)` accepts it (or an ordered `Structure`) and checks
  that it belongs to the simulated cell.
- Sectioned input files (`lattice_structure`, `events`, `model`, `state`, `run`) for
  `Simulation.from_file` and `kmcpy run --input`. Components are file paths
  or `{type: ..., ...}` plugin specs (`hop` events, `random` state, any
  registered model type); relative paths resolve from the input file's
  folder. `validate_simulation_input` checks an input without reading files.
  `kmcpy init` and `kmcpy sample` write this format by default
  (`--format configuration` for the flat `Configuration` format, which
  `kmcpy run` still accepts). `kmcpy run --output_dir` sets the result folder.
- `HopEvents(site="Na1")` generates the hops from a site to its neighboring
  sites that can hold the mobile ion, with the targets found from the
  lattice.
- `register_event_source` / `register_state_builder` make custom event sources
  and initial-state builders available by `type` name in input files.
- Fitting from NEB results in three steps, without intermediate files:
  - `kmcpy.NEBEntry`: one NEB calculation as plain data (endpoint structures
    and image energies in eV), like pymatgen's `PDEntry`, with `e_kra`,
    `delta_e`, and `barrier` in meV. `NEBEntry.from_vasp_dir` reads a VASP NEB
    folder through pymatgen's `NEBAnalysis`; lists of entries save to one JSON
    file with `dumpfn`. `images=(start, end)` reads one hop of a path through
    an intermediate site, and an entry whose energies have a minimum
    part-way along warns, so a whole path is not fitted as one hop.
  - `CompositeLCEModel.build(lattice, site="Na1", cutoff=4.0,
    cluster_cutoffs={2: 6.0, 3: 6.0})` sets up the unfitted KRA and site LCEs
    on one local environment around the hops' start site, in the local-site
    order of the event generator (`site_energy=False` builds only the KRA
    part).
  - `CompositeLCEModel.fit(entries, alpha=, weights=, exclude=)` fits both
    parts in one call (KRA to `e_kra`, site to `delta_e`) and returns a
    `FitReport` (RMSE, LOOCV, per-entry `table()`, parity `plot()`). Without
    arguments, `alpha` is chosen by leave-one-out cross-validation; each
    choice can be one value or `{"kra": ..., "site": ...}`.
  - Entries are read locally around the hop: NEB cells can be relaxed, any
    supercell, and run in either direction; hops around symmetry-equivalent
    sites are read through the crystal's symmetry. Each NEB cell is first
    checked to be a supercell of the model's lattice in the same orientation
    (within 5% for DFT lattice parameters); rotated cells are rejected. The fitted model gives the
    same E_KRA and dE for a configuration as the kMC evaluation of the
    matching event.
  - `model.json` stores the entries and the report of the last fit, so a
    loaded model can be refitted with more entries.
  - The built model records its hops (from `site`, to the neighboring sites
    that can hold the mobile ion) and local environment: `model.endpoint_pairs(cell, ...)` lists NEB
    endpoints for that hop in the unit cell or a supercell, and
    `Simulation(...)` / input files need no `events` for it
    (`model.hop_events()` generates matching events).
  - `LocalClusterExpansion.fit_data(correlation_matrix, targets, alpha=...)`
    fits arrays in memory (`LCEFitter.fit_arrays` is the shared core of the
    file-based `fit`).
- `LocalLatticeStructure.from_hop(lattice, ("Na1", "Na2"), cutoff=4.0)` is
  the local environment of a hop: the variable sites within `cutoff` of
  either end, without the two hop sites, relative to the hop midpoint.
  `sites_of(cell, start, end)` lists any hop's active sites in its order:
  it places the environment with a crystal rotation that maps the reference
  hop and its whole neighborhood (fixed atoms included) onto the hop, and
  looks the sites up by position. Symmetry rotations are taken from the
  full crystal, since the variable sites alone can have more symmetry.
  `hop_operations` (rotations that keep the hop) and `hop_swaps` (rotations
  that reverse a hop between identical sites) are found automatically.
- `LocalClusterSpace.from_lattice_structure(lattice, hop=("Na1", "Na2"))`
  builds a hop-centered cluster space whose clusters share a coefficient
  only if a symmetry of the hop maps one onto the other. (Site-centered
  spaces keep grouping clusters, and ordering event sites, by equal
  distances with `ClusterMatcher`.) A hop without
  local symmetry (NASICON Na1 -> Na2) has one orbit per cluster, so use
  short clusters (e.g. points and pairs below 4 Angstrom).
- For hops between identical sites (e.g. Li -> Li in LixCoO2), reversing
  the hop pairs up cluster functions (`LocalClusterSpace.feature_partners`).
  Fits tie the coefficients of partners: equal for E_KRA, which does not
  change when the hop is reversed, and opposite with no constant term for
  the site-energy change, which flips sign (`fit_data(..., symmetry=...)`,
  chosen automatically by `CompositeLCEModel.fit`). The fitted model then
  gives exactly the same E_KRA and the opposite energy change for the
  reversed hop. `LCEFitter.fit_arrays` gains `fit_intercept` and
  `tie_matrix`.
- `LocalLatticeStructure.from_lattice_structure(...)` accepts an event as
  `center`, and `LocalEnvironmentEnumerator(lattice)` uses the supercell's
  active-site indices for a supercell lattice, so LCE and NEB steps reuse the
  simulation's structure and `site_mapping`.
- `kmcpy.register_model("name")` registers custom model classes so model files
  and `BaseModel.load(path)` can refer to them by type.
- `output_dir=` for `KMC.run`, `Simulation.run`, and `Tracker.write_results`
  (result files previously always went to the working directory).
- `EventGenerator.generate_events` accepts a loaded `structure=` and
  `event_file=None`; the generated library is available as `generator.event_lib`.
- Active-site metadata (in event files and site-energy models) records the
  supercell lattice and active-site positions. Loading a file whose site
  indices refer to a different cell or lattice basis now raises an error
  instead of running with mismatched sites; older files without positions are
  accepted with a warning.
- `BaseModel.compute_probabilities(...)` batched rate hook. The default calls
  `compute_probability(...)` per event; KMC uses it for dependent-event
  updates.

### Changed

- The documentation is built with Zensical instead of Sphinx: `zensical.toml`
  holds the navigation, and the API reference is generated from the
  docstrings on every build (one page per module), replacing
  `scripts/build_doc.py` and the checked-in `docs/source/modules/*.rst`.
  Build locally with `uv sync --extra doc` and `uv run zensical serve`; Read
  the Docs builds it through `.readthedocs.yaml`. `kmcpy.cli` and
  `kmcpy.models.fitting` are regular packages (with `__init__.py`).

- One step path in `KMC`: `propose(events)` always returns `(event, dt,
  event_index)`, the run loop always passes `event_index` to `update()`, and
  the model hooks (`initialize_state`, `rate_sites`, `apply_event`,
  `compute_probabilities`, `compiled_rates`) are called directly. So `KMC`
  needs a `BaseModel` subclass (it raises `TypeError` otherwise), and
  subclasses that override `propose` or `update` must use these signatures;
  the compatibility shims for the old ones are gone. The rate sums live in
  `KMC.rate_sums` (`kmcpy.simulator.rate_sums.RateSums`, with `pick` and
  `update`), replacing `prob_cum_list` and `kmcpy.simulator.kmc.sample_event`.

- `LocalClusterSpace` (`kmcpy.models`) is the basis set of a local cluster
  expansion: the sites around a hop and the clusters and cluster functions on
  them, built with `LocalClusterSpace.from_lattice_structure(lattice,
  center=, cutoff=, cluster_cutoffs=)`. A `LocalClusterExpansion` is a cluster
  space plus fitted coefficients (`LocalClusterExpansion(space)`); its space
  fields and methods (`orbits`, `correlations`, `match_neb_entry`, ...) are
  still available on the model, and `build(...)` still works.
  `CompositeLCEModel.build` gives both parts one shared space. Model files are
  unchanged.

- Package layout: `Simulation` and the input-file code moved from
  `kmcpy/simulation.py` into `kmcpy.simulator` (`kmcpy.simulator.simulation`),
  `run(config)` from `kmcpy.api` to `kmcpy.simulator`, and `HopEvents` to
  `kmcpy.event`; the old modules are removed.
  `kmcpy.structure` exports its user-facing classes only (lattice,
  occupation, local environments, site order, clusters, basis); helpers such
  as the neighbor lookups and site keys stay in their modules, and
  `kmcpy.event` no longer exports the hop-direction internals.

- Fitting is a method of the models that are fitted
  (`LocalClusterExpansion.fit`/`fit_data`, `CompositeLCEModel.fit`); models
  without parameters, such as `LocalBarrierModel`, have no `fit`. The fitter
  registry (`register_fitter`, `get_fitter_for_model`), `BaseFitter`, and
  `BaseModel.fit`/`get_fitter_class` are removed; `LCEFitter` (the Lasso
  engine, and the reader of `fitting_results.json` files) moved to
  `kmcpy.models.fitting.fitter`.

- The top-level `kmcpy` namespace holds only what a typical script starts
  from: `LatticeStructure`, `Simulation`, `HopEvents`, `LocalBarrierModel`,
  `CompositeLCEModel`, `NEBEntry`, `BaseModel`, and `register_model`. Other
  names live in their subpackage (`kmcpy.simulator.KMC`/`Configuration`/
  `State`/`Tracker`/`run`, `kmcpy.event.Event`/`EventLib`/`EventGenerator`,
  `kmcpy.models.LocalClusterExpansion`/`SiteEnergyModel`, `kmcpy.units`, ...);
  the old `kmcpy.<name>` imports are removed.

- The basis-level occupation array `kmcpy.structure.basis.Occupation` is now
  `BasisOccupation` (used inside cluster expansions and the enumerator). Its
  `random()`, which was
  binary only and reset numpy's global random seed, is removed.

- `LCEFitter.leave_one_out_rmse` is public.

- `LocalBarrierModel.rules` holds `BarrierRule` objects instead of plain
  dictionaries. `BarrierRule.from_dict`/`as_dict` validate and serialize rules;
  model files and the `rules=[...]`/`add_*_rule` inputs are unchanged, and
  `add_rule` also accepts a `BarrierRule`.
- `Configuration` forwards system/runtime fields (`config.temperature`, ...)
  through one `__getattr__` instead of 23 hand-written properties, and the
  routing sets `SYSTEM_FIELD_NAMES`/`RUNTIME_FIELD_NAMES` are derived from the
  `SystemConfig`/`RuntimeConfig` dataclass fields (now `frozenset`s). A new
  config field only needs to be added to its dataclass.
- `SiteEnergyModel`'s mapping onto an external code's sites and occupation
  values is the new `kmcpy.models.ExternalSiteMapping`, held as
  `model.external_mapping`. Constructor arguments and model files are
  unchanged; the mapping fields (`site_mapping`, `state_mapping`,
  `state_mapping_by_site`, `initial_occupation`, `external_size`,
  `external_fill_value`, `external_dtype`) are now read from
  `model.external_mapping` instead of the model itself.
- `LocalClusterExpansion` declares all of its fields in `__init__` (unset
  fields are `None`; `has_parameters()` reports whether `keci` and
  `empty_cluster` are set). `from_dict` decodes the known payload keys
  explicitly instead of setting every key as an attribute: the old
  `MigrationUnit_structure` key is renamed, the unused `clusters` and
  `template_structure` keys are dropped, and other unknown keys are ignored
  with a warning. `str()`/`repr()` no longer fail on a model without orbits.
- `kmcpy.io.cif` uses pymatgen's public `CifParser` instead of a modified copy
  of pymatgen's private parser code (removed with `cif_LICENSE.rst`). Site
  properties `label`, `wyckoff_sequence`, and `local_index` are unchanged.
- Model file I/O lives in `BaseModel`: one `to(fname, indent=2)`, one
  `from_file`, and one envelope unwrapper driven by each class's `MODEL_TYPE`
  and `PAYLOAD_KEY`. `LocalClusterExpansion.to` now writes with indent 2
  (was 4), and `SiteEnergyModel.from_file` now rejects files with an unknown
  `filetype` instead of reading them as a bare payload.
- The model-type registry moved from `kmcpy.io.registry` to
  `kmcpy.models.registry`, with `model_class_for_type` and
  `model_class_for_payload`. `BaseModel.from_config` and `CompositeLCEModel`
  site-model loading both use it, so composite files also fall back to the
  registered class when a site model's module path has moved.
- Local-environment enumeration is implemented by
  `kmcpy.structure.LocalEnvironmentEnumerator`, which builds the active lattice
  once per lattice structure. `LocalLatticeStructure` and the enumerator
  share one local-site selection (`resolve_center_site` and
  `LocalSiteOrder.order_local_env_sites`).
- Numba kernels for LCE correlations and batched composite rates live in
  `kmcpy.models.lce_kernels`; `LocalClusterExpansion.kernel_inputs()` exposes
  a model's arrays to them.
- Callable helpers (`module:function` references and keyword-support checks)
  live in `kmcpy.callables` instead of being duplicated in `KMC`,
  `CompositeLCEModel`, and `SiteEnergyModel`.
- `site_mapping` parsing lives in one place, the new
  `kmcpy.structure.SiteMapping`, used by `LatticeStructure`, `ActiveSiteOrder`,
  and `EventGenerator`.

### Removed

- 0.3 APIs that moved or were replaced (there are no deprecation aliases):
  - `kmcpy.api` and `kmcpy.simulation`: import from `kmcpy.simulator` and
    `kmcpy.simulator.simulation` (`HopEvents` from `kmcpy.event`).
  - Old names at the top level (`kmcpy.KMC`, `kmcpy.Configuration`,
    `kmcpy.State`, `kmcpy.Event`, `kmcpy.UNIT_CONVENTIONS`, ...) and the names
    no longer exported from `kmcpy.event`, `kmcpy.models` (`LCEFitter`), and
    `kmcpy.structure`; import them from their subpackages (see Changed).
    `kmcpy.structure.basis.Occupation` is `BasisOccupation`.
  - `NEBDataLoader` and `NEBDataEntry` (`kmcpy.io.neb.data`): fit with
    `model.fit(entries)` on `NEBEntry` objects (see NEB fitting details).
  - `enumerate_local_environments`, `generate_neb_endpoint_pair`, and
    `enumerate_neb_endpoint_pairs`: use the `LocalEnvironmentEnumerator`
    methods of the same purpose.
  - `HopEvents(labels=(start, target))`: use `HopEvents(site=start)`.
  - `LocalClusterExpansion("name")`: pass the name as `name=`.
  - The unused `angle_tol` parameter of
    `LatticeStructure.get_occ_from_structure`,
    `LocalClusterExpansion.get_occ_corr_from_structure`/`get_corr_from_structure`,
    and `LocalEnvironmentEnumerator.enumerate`.
  - `CompositeLCEModel` no longer checks whether a submodel's
    `initialize_state` accepts `active_site_order`; it always passes it, as
    `BaseModel.initialize_state` does.
  - The GUI's KMC options are named after the configuration fields
    (`model_file`, `structure_file`, `temperature`, `kmc_passes`, ...)
    instead of `lce_fname`, `prim_fname`, `T`, `kmc_pass`, ...

- The `exclude_species` parameters of `LocalLatticeStructure`,
  `LocalClusterExpansion.get_occ_corr_from_structure`/`get_corr_from_structure`,
  `NEBEntry`/`NEBDataLoader`, and the local-environment enumeration functions.
  They only raised "no longer supported" since 0.3.0; encode fixed sites in
  `site_mapping` with a single allowed species.
- `kmcpy.tools` (`gather_kmc_data`, `gather_mc_data`, `get_data`). These
  NASICON/CASM analysis scripts moved to `scripts/`, and `glob2` and `joblib`
  are no longer direct runtime dependencies.
- `kmcpy.structure.SupercellComparator`. It was unused and matched every pair
  of species; use pymatgen's `FrameworkComparator` for species-agnostic
  structure matching.
- `Orbit.get_cluster_function` and `Cluster.get_cluster_function`. They
  assumed the old binary occupation encoding and did not match the correlation
  functions used by `LocalClusterExpansion`.
- Stale example artifacts: `example/files/input/kmc_input.json` (pre-0.3
  input format) and old generated files under `example/output/`, which is now
  ignored.
- `example/input_example.yaml` and `example/lce_only.yaml`. They used a
  pre-0.3 configuration schema and missing input paths and could not be
  loaded; use `kmcpy init` or `kmcpy sample` to generate current inputs.
- Internal pass-through helpers and unreachable `exclude_species` filtering in
  the structure code.

### Fixed

- A site-centered model and its events could list different local sites, so
  the simulation stopped with "Event 0 has 16 local sites but the model
  expects 14", or the model could not be built at all. Two rules differed:
  - The model left out periodic images of the center site (in the unit cell
    they have the center's index), but in the simulated supercell they are
    other sites. The model now removes only the center itself. In LiCoO2,
    where the six in-plane Li neighbours are images of the one Li site, a
    site-centered model could not be built before ("You need at least 1 site
    to make a Molecule").
  - Events left out sites exactly at the cutoff, which the model and
    hop-centered environments included. Every local environment now includes
    them (`kmcpy.structure.neighbors.within_cutoff`, matching pymatgen's
    sphere search).
  NASICON events and models are unchanged. An empty local environment now
  says "No active site within ... of the center; use a larger cutoff".

- `LatticeStructure.make_supercell()` (in place) failed for a lattice without
  variable sites, after it had already changed `supercell_shape`. It now
  works like the constructor and `in_place=False` (no active-site order;
  `n_active_sites` is 0), and a failure leaves the lattice unchanged.

- Reading an NEB entry onto a model's local environment accepted the first
  symmetry rotation that did not raise. When every local site may be vacant,
  a rotation that does not fit the hop read empty positions as vacancies and
  ignored the atoms actually there, without an error: in a P2_1/c Li test
  crystal, 279 of 648 hops were read wrong. Cluster spaces now record the
  fixed atoms near the environment (`fixed_species`, `fixed_offsets`, saved
  in model files), and a rotation is used only if they are found at their
  rotated positions. Model files without them are read as before.

- `CompositeLCEModel.endpoint_pairs` for a site-centered model varied the two
  hop sites along with the environment, although each pair then sets them
  (ion at the start, vacancy at the end), so every environment was listed
  once per hop-site combination (128 pairs, 32 distinct, for a cubic Li
  cell). The hop sites are no longer varied, as for hop-centered models, and
  `species_counts` counts the environment sites only.

- `LatticeStructure` built from partial occupancies makes every site of a
  partially occupied species variable, including sites that are fully
  occupied in the structure, because `site_mapping` is per species. The
  docstring said ordered sites keep their species; it now describes this,
  and kMCpy warns with the fully occupied sites it made variable unless
  `site_mapping` lists the species.

- `Occupation.random` with several species on the same sites (e.g.
  `{"Na": 0.5, "K": 0.25}` on Na/K/vacancy sites) let each entry overwrite
  the sites of the earlier ones, giving 75% Na and no vacancies. Each entry
  now takes its own sites, the remaining sites get the first unlisted species
  (here the vacancy), and fractions that add up to more than 1 raise an
  error. Seeded occupations that list one species per kind of site are
  unchanged.

- Hop-centered event generation and hop-centered cluster spaces found sites
  by rounding their coordinates (to 1e-4 fractional or 1e-3 Angstrom), so a
  site whose coordinate fell on a rounding boundary was not found: for
  example, a cubic Li lattice with Li at 0.0001 in a 6x6x6 cell failed with
  "No symmetry operation of the crystal maps the reference hop onto the hop".
  Sites are now matched by minimum-image distance within 0.01 Angstrom
  (`kmcpy.structure.sites.PeriodicSiteLocator`). Generated events and models
  are otherwise unchanged.

- A model whose local environment did not match the events (for example a
  different cutoff, or the center site counted as a local site) crashed the
  kMC run with a segmentation fault. The simulation now checks this when it
  starts and stops with an error naming the mismatch.

- Event generation silently produced wrong events when the supercell was
  shorter than the local-environment cutoff along some axis: periodic images
  of one site folded onto the same supercell site, giving self-hops such as
  `(0, 0)`, duplicate events, and local environments that counted a site more
  than once. It now raises an error asking for a larger `supercell_shape` (or
  a smaller cutoff).
- `kmcpy run --input` reported every loading error as "Legacy InputSet format
  is no longer supported"; the original error is now shown.
- `example/NASICON.ipynb` used the pre-0.3 API (`cluster_expansion_file`,
  `immutable_sites`, ...) and could not run. It is rewritten around
  `LatticeStructure`/`Simulation` (events, LCE building and in-memory fitting, model
  assembly, swapping models, input files) and its code is run by the test
  suite.
- `example/minimal_example.py` (the Quickstart's first command) and
  `example/tutorial_nasicon.py` failed with "Unknown configuration fields:
  ['immutable_sites']". Both are rewritten with `LatticeStructure`/`Simulation` and
  are now run by the test suite.
- Configuration YAML files written by `Configuration.to`/`kmcpy init`/`kmcpy
  sample` could not be read back with monty 2026.x, which decodes their
  `@module`/`@class` entries into objects; they are now always loaded as plain
  data.
- kMCpy works with pymatgen 2026.x. pymatgen 2026 picks different (equivalent)
  primitive lattice vectors, which changed supercell site indices and made
  existing event, initial-state, and model files silently describe other sites
  (e.g. 2x the NASICON conductivity). Primitive cells loaded from CIF are now
  expressed in a kMCpy-defined lattice basis
  (`kmcpy.structure.lattice_basis.standardize_lattice_basis`), which reproduces
  the files generated with earlier versions under both pymatgen 2025 and 2026.
- `SiteEnergyModel` with a string `initial_occupation` (fixed-width NumPy
  string dtype) silently truncated longer mapped values, e.g. `"Va"` became
  `"V"`. The external occupation dtype is now widened to fit every mapped
  state value.
- The GUI's (`start_kmcpy_gui`) "LocalClusterExpansion" command always failed
  with `UnboundLocalError`: a later function-local import made
  `LocalClusterExpansion` a local name for the whole function.
- Vacancy labels are recognized consistently everywhere. `EventGenerator`
  previously accepted only `X`/`Vacancy` when inferring the mobile species, so
  a `site_mapping` using `Va` failed with "Could not infer mobile species".
  Vacancy labels (`X`, `Va`, `Vacancy`) are now case-insensitive.
- `str(orbit)` returned `None` (and raised `TypeError`) instead of the cluster
  summary.

### Release checks

Run on the release commit:

- Full test suite: `478 passed`.
- Documentation builds with Zensical without warnings, and every link in the
  built site resolves; the Read the Docs build steps were run in a clean
  Python 3.12 environment.
- Wheel and source distribution pass `twine check`.
- The built wheel installs with `pip` (Python 3.13, with the `atommatch`
  extra) and `uv pip` (Python 3.11) in fresh environments, and runs a NASICON
  simulation with a `LocalBarrierModel` and with a fitted LCE (compiled steps)
  with the same results on both.
- A 0.3.0 `events.json` loads (with a warning about missing site positions)
  and gives the same NASICON results as the current file.
- With `rate_sum: sequential`, a seeded 300-pass NASICON run gives the same
  rates, final state, time, and result files as kMCpy 0.3.0, byte for byte,
  on the same machine.

## 0.3.0 - 2026-05-27

This release is a breaking cleanup release focused on making kMCpy easier to
understand, document, and extend for research workflows.

### Breaking API changes

- `KMC.run()` now uses the configuration already attached to the `KMC` object.
  Use `kmc.run()` instead of `kmc.run(config)`.
- Mutable occupations are owned by `State`; `KMC` no longer keeps a separate
  mutable `occ_global` copy.
- Active-site and local-environment order APIs were renamed for clearer domain
  terminology: use `ActiveSiteOrder` and `LocalSiteOrder`.
- Event generation now uses `site_mapping` as the canonical active-site
  convention and no longer exposes `mobile_ion_identifier_type`.
- Hop-direction helpers live in `kmcpy.event.hop`.
- Site-energy models use `compute(...)` consistently for site-energy
  differences.

### Added

- `LocalBarrierModel` for constant barriers, condition-based barriers, wildcard
  local-environment rules, and exact local-environment matching.
- Multicomponent Chebyshev basis support for sites with more than two species.
- Array-backed active-site mapping for external site-energy adapters.
- Explicit unit conventions in `kmcpy.units`, configuration metadata, and
  tracker result metadata.
- Documentation for local barrier models, site-order mapping, external
  site-energy models, and property attachment.
- CI install checks for built wheels, `uv pip`, and pip installs inside Conda
  environments.

### Changed

- Configuration serialization omits loader-only paths by default, while input
  templates still include them for simulation setup.
- Tracker output writing is separated from the core simulation loop.
- Built-in transport metrics are explicit tracker behavior rather than a hidden
  attached callback.
- Model serialization follows Monty-style `as_dict`/`from_dict` patterns more
  consistently.

### Release checks

- Full test suite: `256 passed`.
- Documentation build succeeds.
- Wheel and source distribution pass `twine check`.
- Built wheel installs successfully with `pip` and `uv pip` in fresh Python
  3.13 environments.
