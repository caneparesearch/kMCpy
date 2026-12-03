# Record Outputs

A run records the data below. All of it is in the
[`Results`][kmcpy.simulator.results.Results] that `run` returns and, with
`output=`, in one HDF5 file:

| Data | In `Results` | Recorded |
|---|---|---|
| transport time series | `series` (DataFrame) | every `property_sampling_interval` steps (default: once per pass) |
| block records | `blocks` (DataFrame) | at the end of each of the `n_blocks` blocks |
| attached properties | `properties[name]` | at each property's own interval |
| final state | `final_occupation`, `final_displacement`, `final_hop_counter`, `final_time` | at the end |
| trajectory | `trajectory` | only with `trajectory_keyframe_interval` |

The file is written while the run goes (every `write_interval` seconds of
wall time and at the end), so a run that is stopped keeps what was written;
`results.complete` is `False` then.

```python
import kmcpy
from kmcpy.structure import Occupation

lattice = kmcpy.LatticeStructure.from_cif(
    "nasicon.cif", site_mapping={"Na": ["Na", "X"], "Si": ["Si", "P"]}, primitive=True
)
lattice.make_supercell((2, 2, 2))

simulation = kmcpy.Simulation(
    lattice,
    events=kmcpy.HopEvents(cutoff=4.0),
    model=kmcpy.RuleBarrierModel.constant_barrier(300.0),
    occupation=Occupation.random(lattice, {"Na": 0.75}, seed=1),
    temperature=573.0,
    equilibration_passes=50,
    kmc_passes=200,
    random_seed=1,
    property_sampling_interval=100,       # steps
    trajectory_keyframe_interval=1000,    # steps
    trajectory_events=True,
)
results = simulation.run(output="nasicon.h5")
results = kmcpy.Results.from_file("nasicon.h5")    # the same, read back

print(results.series.tail(3))
print(results.final_occupation.counts(), results.final_time, "s")
```

The values, their errors and the time series are described in
[Analyze Results](analysis.md); this page covers what is recorded and how
to read it.

## Trajectory

`trajectory_keyframe_interval` stores the full occupation every that many
steps, and `trajectory_events=True` also stores the event and time of every
step. With the events, any step can be rebuilt from the keyframe before it:

```python
trajectory = results.trajectory
print(trajectory)                                  # keyframes and events
occupation = trajectory.occupation_at(trajectory.start_step + 1234)

for step, time, occupation in trajectory.frames(every=500):
    n_na = occupation.counts()["Na"]
```

Steps count all steps, equilibration included; only production steps are
recorded. Occupations are `Occupation` objects (species indices of the
active sites; `as_structure()` gives a pymatgen `Structure`). Keyframes alone
take one byte per active site each; the event log takes 12 bytes per step.

## Attached Properties

`simulation.attach(func, interval=...)` records `func(state, step, time)`
during the run:

```python
import numpy as np

def vacancy_count(state, step, time):
    return int(np.count_nonzero(state.occupations == 1))

simulation.attach(vacancy_count, interval=500)
results = simulation.run()
print(results.properties["vacancy_count"][:2])    # [{"step": ..., "time": ..., "value": ...}, ...]
```

To keep an attached property in an input file, use the
`property_callbacks` setting with an import path; see
[Attach Properties](../howto/attach_properties.md).

## The Result File

The HDF5 file can also be read without kMCpy, for example with `h5py`:

```python
import h5py

with h5py.File("nasicon.h5") as f:
    time = f["series/time"][:]
    msd = f["series/msd"][:]
    occupation = f["final/occupation"][:]
    print(dict(f["units"].attrs))
```

| Group | Content |
|---|---|
| `simulation` | the whole input as JSON (`Simulation.as_dict()`) |
| `units` | unit of each quantity (attributes) |
| `series/` | one 1-D dataset per series column |
| `blocks/` | one entry per block: steps, times, summed displacements |
| `properties/<name>/` | `step`, `time`, `value` |
| `final/` | `occupation`, `displacement`, `hop_counter`, `squared_hop_sum`, `step`, `time` |
| `events/sites` | the two end sites of each event |
| `trajectory/` | keyframes, and the event log with `trajectory_events` |

The file attributes hold the random seed, the versions of kMCpy and its
libraries, and `complete`. The full layout is in the
[`results`][kmcpy.simulator.results] module documentation.

Next: [Analyze Results](analysis.md).
