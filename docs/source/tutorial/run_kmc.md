# Prepare Input And Run kMC

After the structure, event library, model and initial occupation are ready,
combine them into a [`Simulation`][kmcpy.simulator.simulation.Simulation]: one
lattice structure plus one component per slot. The same simulation can be
written as an input file and run from the command line.

## Assemble A Simulation In Python

```python
import kmcpy

lattice = kmcpy.LatticeStructure.from_cif(
    "nasicon.cif",
    site_mapping={"Na": ["Na", "X"], "Si": ["Si", "P"]},
    primitive=True,
)
lattice.make_supercell((2, 1, 1))  # in place, like pymatgen

simulation = kmcpy.Simulation(
    lattice,
    events="events.json",
    model="model.json",
    occupation="initial_state.json",
    temperature=298.0,         # K
    attempt_frequency=5e12,    # Hz
    equilibration_passes=100,
    kmc_passes=500,
    random_seed=12345,
    name="NASICON_298K",
)
results = simulation.run(output="NASICON_298K.h5")
print(results.conductivity, "+/-", results.conductivity_error, "mS/cm")
```

The mobile species (`Na`, the one species with a vacancy state) and its
charge (+1, from the structure's oxidation states) are derived; pass
`mobile_species` or `mobile_charge` only to override them.

The [`LatticeStructure`][kmcpy.structure.lattice_structure.LatticeStructure] is
the part every component shares. It is the disordered structure: every site
that can be occupied and the species it may hold. Partial occupancies in the
CIF define these (`Na: 0.75` means Na or vacancy); `site_mapping` lists what
may vary for fully occupied sites, and unlisted species are fixed. Both work
per species: if one Na site is partially occupied, every Na site may hold Na
or a vacancy, and kMCpy warns when that includes sites the CIF lists as fully
occupied (pass `site_mapping` for that species to confirm it).
`make_supercell(...)` turns it into the simulated supercell, and from it comes
the order of the active sites. Event files, models and occupations are checked
against it, so they cannot silently refer to a different cell.

`run` returns a [`Results`][kmcpy.simulator.results.Results] and, with
`output=`, writes everything to one HDF5 file while it runs. Each call of
`run` starts again from the initial occupation. See
[Analyze Results](analysis.md) for the values, their errors and the time
series.

## Occupations

A configuration is an [`Occupation`][kmcpy.structure.occupation.Occupation]
(`kmcpy.structure.Occupation`): the species on every active site of the
simulated cell.

```python
from kmcpy.structure import Occupation

occupation = Occupation.random(lattice, {"Na": 0.75}, seed=1)   # random start, exact fractions
final = results.final_occupation                                # after a run
print(final.counts())     # {"Na": ..., "X": ..., ...}
final.as_structure()      # ordered pymatgen Structure (vacancies left out)
```

`Occupation.from_structure(lattice, structure)` reads an ordered (for example
relaxed) pymatgen `Structure` of the simulated cell.

In `Occupation.random`, each fraction is a share of the active sites that
allow that species, and the sites no listed species takes get the first
unlisted one (usually the vacancy). On sites that allow Na, K and a vacancy,
`{"Na": 0.5, "K": 0.25}` gives 50% Na, 25% K and 25% vacancies; fractions
that add up to more than 1 on the same sites raise an error.

`lattice.as_structure()` is the other view: the cell with what each site may
hold (disordered sites with equal occupancies), for example to check the
setup or write it as a CIF.

## The Slots

Each slot accepts files or objects:

| Slot | Accepts |
|---|---|
| `events` | an event-file path, an `EventLibrary`, or a generator such as `kmcpy.HopEvents(cutoff=4.0)`; leave it out for a model from `LCEBarrierModel.build`, which brings its own hop |
| `model` | a model-file path of any registered type, or a model object such as `RuleBarrierModel` or `LCEBarrierModel` |
| `occupation` | an `Occupation`, an ordered pymatgen `Structure`, a list of active-site occupations, or an initial-state file path |

`kmcpy.HopEvents` picks the hops in one of three ways:

- `HopEvents(cutoff=4.0)`: every site of the mobile species hops to its
  neighbors within `cutoff`; the local environment is the sphere around the
  start site.
- `HopEvents(cutoff=4.0, site="Na1")`: only hops that start on `Na1` sites.
- `HopEvents(cutoff=4.0, hop=("Na1", "Na2"))`: one event per Na1-Na2 hop,
  with an environment centered on the hop (the sites within `cutoff` of
  either end). Every hop lists its sites in the same order relative to the
  hop direction, so one set of coefficients covers all hops. The cell has to
  be large enough that no site appears twice in an environment.

Your own model class plugs in the same way. Register it to load model files
by type name (see [Write A Custom Model](../howto/custom_model.md)):

```python
@kmcpy.register_model("my_model")
class MyModel(kmcpy.RateModel):
    ...
```

## Run Settings

The other keyword arguments are run settings
([`SimulationSettings`][kmcpy.simulator.settings.SimulationSettings]). A run
needs `temperature` (K) and `kmc_passes`; the most used others are:

- `equilibration_passes` (default 1000): passes run first, without recording
  or advancing time. A pass is one step per site that can hold the mobile
  species.
- `attempt_frequency` (Hz, default 1e13) and `random_seed` (`None` gives a
  different run each time).
- `n_blocks` (default 10) and `transport_estimator` (default `"blocks"`): how
  transport values and their errors are estimated (see
  [Analyze Results](analysis.md)).
- `property_sampling_interval`, `trajectory_keyframe_interval`,
  `trajectory_events`: what is recorded during the run (see
  [Record Outputs](tracker_outputs.md)).
- `rate_sum`: how rates are summed to pick events. The default `"tree"` keeps
  partial sums in a tree, so a step costs about the same in large cells.
  `"sequential"` keeps a running total and picks events exactly as kMCpy 0.3
  did, so on the same machine a seed gives the same trajectory as in 0.3.
  The two modes pick events with the same probabilities but round
  differently, so the same seed gives different trajectories.
- `dimension`, `mobile_species`, `mobile_charge`: transport metadata.

A misspelled or old setting raises an error that lists the valid settings or
names the replacement. `simulation.attach(func, interval=...)` records a
custom property during the run (see
[Attach properties](../howto/attach_properties.md)).

## Several Seeds And Temperatures

`run_seeds` runs the simulation once per seed and combines the runs (see
[Analyze Results](analysis.md#several-runs)):

```python
ensemble = simulation.run_seeds([1, 2, 3], output="seeds")   # seeds/NASICON_298K_seed1.h5, ...
print(ensemble.conductivity, "+/-", ensemble.conductivity_error)
```

For a temperature sweep, build one simulation per temperature from the same
parts. Generate the events once and pass the `EventLibrary`, so they are not
generated again for every temperature:

```python
events = kmcpy.HopEvents(cutoff=4.0).generate(lattice)
model = kmcpy.RuleBarrierModel.constant_barrier(300.0)   # meV
start = Occupation.random(lattice, {"Na": 0.75}, seed=1)

for temperature in [500.0, 600.0, 700.0]:
    run = kmcpy.Simulation(
        lattice, events=events, model=model, occupation=start,
        temperature=temperature, equilibration_passes=100, kmc_passes=500,
        random_seed=1, name=f"NASICON_{temperature:.0f}K",
    ).run()
    print(temperature, run.conductivity, run.conductivity_error)
```

## Write And Run An Input File

An input file has one section per part. Written by hand:

```yaml
lattice_structure:
  structure: nasicon.cif
  site_mapping: {Na: [Na, X], Si: [Si, P]}
  supercell_shape: [2, 1, 1]
  primitive: true
events: events.json
model: model.json
occupation: initial_state.json
run:
  temperature: 298.0
  attempt_frequency: 5.0e+12
  equilibration_passes: 100
  kmc_passes: 500
  random_seed: 12345
  name: NASICON_298K
  output: NASICON_298K.h5
```

Relative paths are resolved from the file's folder. `run` holds the
settings plus `output`, the result file. A section can also describe the
component in place: `events: {type: hop, cutoff: 4.0}`,
`model: {type: rule_barrier, default_barrier: 300.0}`,
`occupation: {type: random, fractions: {Na: 0.75}, seed: 1}`.

`simulation.to("input.yaml")` writes a simulation built in Python as a
complete input file: the structure is stored in it, and objects such as an
`EventLibrary`, a model or an `Occupation` are stored in their serialized
form. A model of an external Python callable cannot be stored that way;
writing such a simulation works, but loading it raises an error that asks
for the model again in Python.

Load and run it in Python:

```python
simulation = kmcpy.Simulation.from_file("input.yaml")
results = simulation.run()
```

or from the command line:

```shell
kmcpy run --input input.yaml
```

`kmcpy init --output input.yaml` writes a commented template, and
`kmcpy sample all` a small toy simulation that runs as it is; see
[Command Line Interface](../cli.md). Input files of kMCpy 0.3 and 0.4 are
converted when read (with a warning); `kmcpy convert` writes the converted
file.

Next: [Record Outputs](tracker_outputs.md).
