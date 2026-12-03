# Quickstart

This page runs one small kMC simulation after kMCpy is installed. For
installation options, see [Install](install.md).

## Run The Bundled Example From Source

```shell
uv run python example/minimal_example.py
```

It runs Na diffusion in NASICON with a fitted cluster expansion and writes
`example/output/minimal.h5`. Use a source checkout, because the example data
files live in the repository (`tests/files/`).

## Run From Python

A simulation is one **lattice structure** plus one component per **slot**:
events, rate model and initial occupation. Any component that fits a slot can
be plugged in.

```python
import kmcpy
from kmcpy.structure import Occupation

# Every site and what it may hold: Na or vacancy ("X"), Si or P; the other
# species are fixed. Partial occupancies in the CIF work the same way.
lattice = kmcpy.LatticeStructure.from_cif(
    "nasicon.cif",
    site_mapping={"Na": ["Na", "X"], "Si": ["Si", "P"]},
    primitive=True,
)
lattice.make_supercell((2, 2, 2))  # in place, like pymatgen

simulation = kmcpy.Simulation(
    lattice,
    events=kmcpy.HopEvents(cutoff=4.0),                       # or an events.json path
    model=kmcpy.RuleBarrierModel.constant_barrier(300.0),    # meV; or a model.json path
    occupation=Occupation.random(lattice, {"Na": 0.75}, seed=1),  # or an initial-state path
    temperature=573.0,     # K
    kmc_passes=200,
    random_seed=1,
)
results = simulation.run(output="nasicon.h5")
print(results.conductivity, "+/-", results.conductivity_error, "mS/cm")
```

Swapping a component changes one line; the rest of the setup stays the same.
`example/tutorial_nasicon.py` runs the same system with a fitted cluster
expansion or a constant barrier, from a stored or a random occupation.

A run needs only `temperature` (K) and `kmc_passes`, plus `random_seed` for a
reproducible run; `attempt_frequency` (Hz), `equilibration_passes` and
`name` are optional (all settings: [`SimulationSettings`][kmcpy.simulator.settings.SimulationSettings]).
The mobile species and its charge come from `site_mapping` and the
structure's oxidation states.

`results` is a [`Results`][kmcpy.simulator.results.Results]: transport
coefficients with error bars, the sampled time series, the final occupation
and displacements. `output=` also writes everything to one HDF5 file;
`kmcpy.Results.from_file("nasicon.h5")` reads it back. A single run's
conductivity is uncertain by tens of percent: quote the error, see
[Analyze Results](tutorial/analysis.md).

## Run From An Input File

The same setup as a YAML file has one section per part:

```yaml
lattice_structure:
  structure: nasicon.cif
  site_mapping: {Na: [Na, X], Si: [Si, P]}
  supercell_shape: [2, 2, 2]
  primitive: true
events: {type: hop, cutoff: 4.0}                            # or: events.json
model: {type: rule_barrier, default_barrier: 300.0}        # or: model.json
occupation: {type: random, fractions: {Na: 0.75}, seed: 1}  # or: initial_state.json
run: {temperature: 573.0, kmc_passes: 200, random_seed: 1, output: nasicon.h5}
```

Relative paths are resolved from the folder of the YAML file.

```python
simulation = kmcpy.Simulation.from_file("input.yaml")
results = simulation.run()
```

`simulation.to("input.yaml")` writes a simulation built in Python as such a
file. Input files of kMCpy 0.3 and 0.4 are converted when read (with a
warning); `kmcpy convert` writes the converted file.

## Run From The Command Line

Create a commented template input file, edit it, and run it:

```shell
uv run kmcpy init --output input.yaml
uv run kmcpy run --input input.yaml        # writes run.output, else <name>.h5
```

To write concrete starter files instead of a commented template:

```shell
uv run kmcpy sample all --output-dir kmcpy_sample
```

This writes a small toy simulation (`input.yaml`, `structure.cif`, a
constant-barrier `model.json` and `initial_state.json`) that runs as it is
with `cd kmcpy_sample && uv run kmcpy run --input input.yaml`. Replace its
parts with your own. See [Command Line Interface](cli.md) for all
commands.

## Common Problems

`Unknown settings [...]` / `Not run settings: ...`
: A setting is misspelled or from an old version. The first error lists the
  valid settings; the second names the replacement of an old one (e.g.
  `mobile_ion_specie -> use mobile_species=`).

`The cell is too small ...` / `... two equally near periodic images ...`
: The supercell is too small for the cutoff or for the hops; use a larger
  `make_supercell(...)` shape.

`No event can happen: the total rate is 0 Hz`
: No hop is possible from the occupation, for example no vacancies next to
  a mobile ion. Check the fractions of `Occupation.random`.

Missing files
: Relative paths in Python are resolved from the working directory; in an
  input file, from the file's folder.
