# Performance

How fast kMCpy runs, how much memory it needs and how large its result
files get, as the system grows. The numbers below are for NASICON
(Na<sub>1+x</sub>Zr<sub>2</sub>Si<sub>3-x</sub>P<sub>x</sub>O<sub>12</sub>,
the bundled `tests/files/EntryWithCollCode15546_Na4Zr2Si3O12_573K.cif`
with Na/vacancy and Si/P sites). They were measured on one core of an
Intel i9-13900KF; kMCpy runs on one core.

`scripts/benchmark_scale.py` measures setup time, peak memory and the time
per step for growing supercells, so you can check them on your own
machine:

```shell
uv run python scripts/benchmark_scale.py --shapes 8,8,8 24,24,24 64,64,64
uv run python scripts/benchmark_scale.py --model constant --events hop --shapes 24,24,24
```

## Rules Of Thumb

| | Large systems (millions of atoms) |
|---|---|
| Time per KMC step | 0.4 to 1.5 µs (compiled models, see below) |
| Setup (structure, events, engine) | about 0.1 µs per atom |
| Peak memory | about 50 bytes per atom, plus about 250 MB for Python and the libraries |
| Result file | about 40 bytes per mobile ion, plus what you choose to record |

A pass is one step per mobile-capable site (Na sites here), so the wall
time of a run is about `kmc_passes` × (number of those sites) × (time per
step). For example, 11 million atoms of NASICON (64x64x64) have 2.1 million
Na sites: with the LCE a pass takes about 3 s, and 1000 passes under an
hour.

## Simulation Speed And Memory

Setup is everything before the first step: reading the structure, making
the supercell, generating events, and the engine (event dependencies, hop
vectors, initial rates). The first run in a new Python environment also
compiles the kernels (a few seconds, then cached on disk), which is not
included here.

| Model, events | Supercell | Atoms | Events | Events generated | Engine setup | Peak memory | Time per step |
|---|---|---:|---:|---:|---:|---:|---:|
| Fitted LCE (`model.json`), `site="Na1"` | 8x8x8 | 21,504 | 6,144 | 0.14 s | 0.03 s | 0.30 GB | 0.80 µs |
| | 24x24x24 | 580,608 | 165,888 | 0.14 s | 0.05 s | 0.33 GB | 0.88 µs |
| | 64x64x64 | 11,010,048 | 3,145,728 | 0.18 s | 0.57 s | 0.75 GB | 1.4 µs |
| Constant barrier, `hop=("Na1", "Na2")` | 8x8x8 | 21,504 | 6,144 | 0.07 s | 0.01 s | 0.30 GB | 0.40 µs |
| | 24x24x24 | 580,608 | 165,888 | 0.07 s | 0.03 s | 0.33 GB | 0.48 µs |
| | 64x64x64 | 11,010,048 | 3,145,728 | 0.11 s | 0.56 s | 0.76 GB | 0.92 µs |
| Constant barrier, `site="Na1"` | 64x64x64 | 11,010,048 | 3,145,728 | 0.18 s | 0.52 s | 0.75 GB | 0.88 µs |

A step gets a little slower in larger systems: the event picked at each
step can be anywhere in the system, so its data is rarely in the
processor caches, and the rate tree is deeper. The cost per step does not
grow with the number of events otherwise.

### Compiled And Python Steps

A step picks an event, applies it and updates the rates of the events
that depend on it. Whole stretches of steps run in compiled code when the
model has a compiled rate kernel:

| Model | Steps |
|---|---|
| `LCEBarrierModel` whose parts are plain `LocalClusterExpansion` objects | compiled |
| `RuleBarrierModel` with constant and count rules | compiled |
| `RuleBarrierModel` with exact rules | Python |
| `ExternalDeltaEModel`, your own models, subclasses of the models above | Python |

Python steps take about 20 to 50 µs each, so they suit small systems and
testing. A stretch of compiled steps ends where the run has something to
record, so sampling properties every step (`property_sampling_interval:
1`) also makes every step a Python step. Attached properties with their own
intervals do not.

### LCE Rates

A rate of the LCE model depends only on the occupations of its event's
environment and the hop direction. When an environment has few enough
configurations (at most 2<sup>20</sup> of them: up to 20 binary sites),
each rate is computed once per configuration and then looked up. Larger
environments compute the correlation functions for each rate update; for
sites with two species (values -1 and +1) every cluster is a 64-bit mask
and its value a parity, which is several times faster than summing
products. An 8 Å environment around a Na site (48 sites) costs about
0.4 µs per rate on a low-power Intel N100.

## Event Generation

`HopEvents` finds the events of one unit cell (hop-centered events, `hop=`,
are placed in a small supercell just large enough for their environments)
and keeps them as templates: every other event is a lattice translation of
one of them. The library stores only the two end sites of each event (8
bytes); the engine computes an event's local sites, and the events whose
rates change when it happens, from the templates when it needs them. Per
event, a run then holds the end sites, the hop state codes (4 bytes), the
rate (8 bytes) and its place in the rate tree (16 bytes), about 40 bytes.

The local sites (4 bytes each) and the dependencies (4 bytes per dependent
event, 7 to 17 per event for the NASICON events above) are stored as
arrays only where the templates do not apply: events added by hand, event
files written from such libraries, and supercells smaller than twice the
environment along some axis. Event files and result files of a library
made from templates store the templates (a few kB).
`EventLibrary.local_sites` and `dependency_arrays()` write them out when
you read them.

## Building An LCE

`LCEBarrierModel.build` enumerates the clusters of the local environment
and groups them into orbits. The time follows the number of clusters, not
the number of site combinations:

| Environment | Cutoff | Sites | Clusters | Orbits | Build |
|---|---|---:|---:|---:|---:|
| `site="Na1"` | 8 Å | 48 | 911 | 64 | 0.05 s |
| | 12 Å | 170 | 5,093 | 64 | 0.32 s |
| `hop=("Na1", "Na2")` | 8 Å | 65 | 1,352 | 1,352 | 0.05 s |
| | 12 Å | 215 | 6,607 | 6,607 | 0.23 s |

Cluster cutoffs: pairs 7 Å, triplets 6 Å, quadruplets 5 Å. A site-centered
environment groups clusters by shape, so the number of orbits (fitted
coefficients) stops growing once the environment is larger than the
cluster cutoffs. A hop-centered environment groups them by the symmetry
operations that keep the hop in place; Na1 and Na2 are different sites, so
only the identity does, and every cluster is its own orbit. Keep the
cluster cutoffs of hop-centered models small enough for your number of NEB
calculations.

## Result File Size

The result file is HDF5; arrays that grow are compressed (gzip). What it
holds, and what each part costs:

| Part | Size |
|---|---|
| `final/`: displacement, hop counter and squared hop sum of each mobile ion | 40 bytes per ion |
| `final/occupation` | 1 byte per active site, compressed |
| `events/sites`: the two end sites of each event | 8 bytes per event, about 2 compressed |
| `events/library/`: the events, when `events=` is an `EventLibrary` object (not a generator or a file) | 4 bytes per event site, about 0.6 compressed |
| `series/`, `blocks/` | about 330 kB for up to 4096 samples (stored in blocks of 4096 values), then 8 bytes per value |
| `trajectory/` keyframes (`trajectory_keyframe_interval`) | 1 byte per active site per keyframe, often about 0.1 compressed |
| `trajectory/` event log (`trajectory_events: true`) | 12 bytes per step, about 8 compressed |

Measured with the fitted LCE, one keyframe per pass:

| Supercell | Steps | Default | With keyframes | With keyframes and the event log |
|---|---:|---:|---:|---:|
| 8x8x8 (7,168 active sites) | 409,600 (100 passes) | 0.55 MB | 0.63 MB | 3.9 MB |
| 24x24x24 (193,536 active sites) | 1,105,920 (10 passes) | 4.7 MB | 4.9 MB | 14.3 MB |

The event log is what grows with the length of a run. Turn it on only
when you need every step; keyframes are enough to look at configurations
along the run.

## Tips

- Use a model with compiled steps for anything beyond small tests. For
  your own barriers, try `RuleBarrierModel` count rules or an
  `LCEBarrierModel` before a custom Python model.
- Sample at the interval you need (`property_sampling_interval`, the
  intervals of attached properties): each sample ends a stretch of
  compiled steps.
- `run_seeds` runs one seed after another. To use several cores, start one
  process per seed (each with its own `random_seed` and output file) and
  combine the files with `EnsembleResults.from_files`.
- Pass events as a generator (`HopEvents(...)`) or an event file rather
  than an `EventLibrary` object when you do not need the object: the
  result file then records the generator instead of the events. An
  `EventLibrary` made from templates is recorded as its templates; one
  stored as arrays (events added by hand, small supercells) is recorded
  event by event.
