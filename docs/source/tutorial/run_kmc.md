# Prepare Input And Run kMC

After the structure, event library, model, and initial occupations are ready,
combine them into a run. In Python, plug them into a
[`Simulation`][kmcpy.simulator.simulation.Simulation]; for input files and the CLI, use a
[`Configuration`][kmcpy.simulator.config.Configuration].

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
    state="initial_state.json",
    temperature=298.0,
    attempt_frequency=5e12,
    equilibration_passes=1000,
    kmc_passes=10000,
    random_seed=12345,
    name="NASICON_298K",
)
tracker = simulation.run(output_dir="results")
```

The mobile ion (`Na`), its charge (+1, from the structure's oxidation states),
and the hop length used for the correlation factor (from the events) are
derived; pass `mobile_ion_specie`, `mobile_ion_charge`, or
`elementary_hop_distance` only to override them.

The [`LatticeStructure`][kmcpy.structure.lattice_structure.LatticeStructure] is the part every
component shares. It is the disordered structure: every site that can be
occupied and the species it may hold. Partial occupancies in the CIF define
these (`Na: 0.75` means Na or vacancy); `site_mapping` lists what may vary for
fully occupied sites, and unlisted species are fixed. Both work per species:
if one Na site is partially occupied, every Na site may hold Na or a vacancy,
and kMCpy warns when that includes sites the CIF lists as fully occupied
(pass `site_mapping` for that species to confirm it). `make_supercell(...)` turns
it into the simulated supercell, and from it comes the order of the active sites. Event
files, models, and states are checked against it, so they cannot silently refer
to a different cell.

A configuration is an [`Occupation`][kmcpy.structure.occupation.Occupation]
(`kmcpy.structure.Occupation`): the species on every active site of the
simulated cell.

```python
from kmcpy.structure import Occupation

occupation = Occupation.random(lattice, {"Na": 0.75}, seed=1)   # random start, exact fractions
occupation = Occupation.from_structure(lattice, structure)      # from an ordered (e.g. relaxed) Structure of the cell
occupation = Occupation.from_structure(lattice, snapshot, align=True)  # also shifted / turned / other cell vectors
final = Occupation(lattice, tracker.state.occupations)          # after a run
final.counts()            # {"Na": 21, "X": 7, ...}
final.as_structure()      # ordered pymatgen Structure (vacancies left out)
```

In `Occupation.random`, each fraction is a share of the active sites that
allow that species, and the sites no listed species takes get the first
unlisted one (usually the vacancy). On sites that allow Na, K and a vacancy,
`{"Na": 0.5, "K": 0.25}` gives 50% Na, 25% K and 25% vacancies; fractions
that add up to more than 1 on the same sites raise an error. The input-file
form is `state: {type: random, fractions: {Na: 0.5, K: 0.25}, seed: 1}`.

`from_structure` expects the simulated cell as kMCpy builds it (strain and
relaxation are fine). With `align=True` the structure may also be shifted,
turned, or written with other cell vectors of the same periodicity, e.g. a
Monte Carlo snapshot from smol or CLEASE: it is placed on the lattice first
(with `atommatch`). A cell built from the lattice keeps its orientation;
otherwise, when several symmetry operations fit equally well, the first is
used, so a structure is read as one of its symmetry-equivalent
configurations (the same physics, not necessarily the same site indices). A
structure with another periodicity (e.g. a larger supercell) raises an error.

`lattice.as_structure()` is the other view: the cell with what each site may
hold (disordered sites with equal occupancies), for example to check the setup
or write it as a CIF.

Each slot accepts files or objects:

| Slot | Accepts |
|---|---|
| `events` | an event-file path, an `EventLibrary`, or a generator such as `kmcpy.HopEvents(cutoff=4.0)`; leave it out for a model from `LCEBarrierModel.build`, which brings its own hop |
| `model` | a model-file path of any registered type, or a model object such as `RuleBarrierModel` or `LCEBarrierModel` |
| `state` | an `Occupation` (e.g. `Occupation.random(lattice, {"Na": 0.75}, seed=1)`), an ordered pymatgen `Structure`, a list of active-site occupations, an initial-state file path, or a `State` |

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

Other keyword arguments are run settings with the same names as the
`Configuration` fields below. `simulation.attach(func, interval=...)` records a
custom property during the run (see [Attach properties](../howto/attach_properties.md)),
and `simulation.build()` returns the underlying `KMC` object.

Your own model class plugs in the same way. Register it to load model files by
type name:

```python
@kmcpy.register_model("my_model")
class MyModel(kmcpy.RateModel):
    ...
```

## Create A Configuration (Input Files)

```python
from kmcpy.simulator import Configuration, run

config = Configuration(
    structure_file="nasicon.cif",
    model_file="model.json",
    event_file="events.json",
    initial_state_file="initial_state.json",
    supercell_shape=(2, 1, 1),
    mobile_ion_specie="Na",
    elementary_hop_distance=3.47782,
    site_mapping={"Na": ["Na", "X"], "Zr": "Zr", "Si": ["Si", "P"], "O": "O"},
    convert_to_primitive_cell=True,
    temperature=298.0,
    attempt_frequency=5e12,
    equilibration_passes=1000,
    kmc_passes=10000,
    random_seed=12345,
    name="NASICON_298K",
)

tracker = run(config)
```

[`run(config)`][kmcpy.simulator.kmc.run] loads the files, runs the
simulation, writes standard outputs, and returns the
[`Tracker`][kmcpy.simulator.tracker.Tracker].

The important `Configuration` fields are:

- `structure_file`, `model_file`, `event_file`, `initial_state_file` (or
  `initial_occupations`): loader paths used to start the run.
- `supercell_shape`, `site_mapping`, `convert_to_primitive_cell`: must match
  the event library and model.
- `temperature`, `attempt_frequency`: rate-model runtime conditions.
- `equilibration_passes`, `kmc_passes`, `random_seed`: simulation controls.
- `rate_sum`: how rates are summed to pick events. The default `tree` keeps
  partial sums in a tree, so a step costs about the same in large cells.
  `sequential` keeps a running total and picks events exactly as kMCpy 0.3
  did, so on the same machine a seed gives the same trajectory as in 0.3.
  The two modes pick events with the same probabilities but round
  differently, so the same seed gives different trajectories.
- `mobile_ion_specie`, `mobile_ion_charge`, `elementary_hop_distance`,
  `dimension`: transport-output metadata.

## Write A Reloadable Input File

Loader-only paths such as `structure_file`, `model_file`, and `event_file` are
needed to start a run, but they are not intrinsic recorded metadata after the
objects are loaded. Use `include_loader_paths=True` when writing a file that
should be used as an input later:

```python
config.to("input.yaml", include_loader_paths=True)
```

Load and run it:

```python
config = Configuration.from_file("input.yaml")
tracker = run(config)
```

## Run From The CLI

Create a commented template:

```shell
kmcpy init --output input_template.yaml
```

Edit the fields, then run:

```shell
kmcpy run --input input_template.yaml
```

The standalone `run_kmc --input input_template.yaml` command is also supported.

For concrete starter files, generate a small local-barrier sample set:

```shell
kmcpy sample all --output-dir kmcpy_sample
```

This writes `input.yaml`, `model.json`, and `initial_state.json`. Replace the
placeholder `structure_file` and `event_file` values with files prepared for
your system.

## Change Runtime Conditions

Use `with_runtime_changes(...)` for temperature sweeps without rebuilding the
system setup:

```python
for temperature in [300.0, 400.0, 500.0]:
    sweep_config = config.with_runtime_changes(
        temperature=temperature,
        name=f"NASICON_{temperature:.0f}K",
    )
    run(sweep_config)
```

Keep the event library and model fixed unless the physical system or active-site
order changes.

Next: [Track Outputs](tracker_outputs.md).
