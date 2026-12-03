# Attach Custom Properties

Attach a property to measure something during a run that is not one of the
built-in transport properties, for example:

- the fraction of occupied active sites,
- an order parameter,
- the number of ions in a region,
- a diagnostic value from a custom model.

## Minimal Example

```python
import numpy as np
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
    temperature=573.0, equilibration_passes=20, kmc_passes=100, random_seed=1,
)


def occupied_fraction(state, step, time):
    return float(np.mean(state.occupations == 0))


simulation.attach(occupied_fraction, interval=100)
results = simulation.run(output="nasicon.h5")
records = results.properties["occupied_fraction"]   # [{"step", "time", "value"}, ...]
```

This calls `occupied_fraction` every 100 steps of production. Each attached
property is stored in `results.properties` and in the result file
(`properties/<name>/` with `step`, `time` and `value`).

## The Function

```python
def property_fn(state, step, time):
    ...
```

- `state`: the simulation state. `state.occupations` is the species index of
  every active site, an `int8` array that the run changes in place: return a
  number or a copy (`state.occupations.copy()`), not the array itself.
- `step`: the step number, counted from the start of the run (equilibration
  included); properties are only sampled in production.
- `time`: the simulated time in s.

Return a number, an array, or another JSON-serializable value (string, list,
dictionary). Numbers are stored as numeric datasets, other values as JSON
text. Do not change `state`.

## When It Is Called

```python
simulation.attach(occupied_fraction, interval=500, name="every_500_steps")
simulation.attach(occupied_fraction, time_interval=1e-9, name="every_ns")   # simulated time, s
simulation.attach(occupied_fraction, name="every_pass")   # the run's sampling schedule
```

Without `interval` or `time_interval`, a property follows the run's
schedule: the `property_sampling_interval` or
`property_sampling_time_interval` setting, by default once per pass, the
same as the transport series.

Other options of `attach`:

- `name`: the name in the results (default: the function name); two
  properties may not share a name.
- `store=False`: call the function without storing its values.
- `max_records`: keep only the latest records.
- `enabled=False`: attach it switched off.

## Errors

An exception in a property stops the run. The result file then keeps what
was written, marked incomplete. For a diagnostic property that should not
stop the run, pass `on_error`:

```python
def on_error(exc, state, step, time):
    print(f"occupied_fraction failed at step {step}: {exc}")
    return True  # continue the run


simulation.attach(occupied_fraction, interval=100, on_error=on_error, name="occupied_fraction_safe")
```

Return `True` to continue, `False` (or raise) to stop.

## Built-In Properties

The transport series (`results.series`) holds these built-in properties:

| Property | Unit |
| --- | --- |
| `msd` | Angstrom^2 |
| `jump_diffusivity` | cm^2/s |
| `tracer_diffusivity` | cm^2/s |
| `conductivity` | mS/cm |
| `havens_ratio` | dimensionless |
| `correlation_factor` | dimensionless |

The `builtin_properties` setting selects which are computed, e.g.
`builtin_properties=("msd", "conductivity")`; the others are `NaN` in the
series. The final values and their errors (`results.conductivity`, ...)
come from the block records, not from the series, so they do not depend on
this setting.

## In An Input File

A function attached in Python is not written to an input file. To keep a
property in an input file, give its import path in the
`property_callbacks` setting:

```yaml
run:
  temperature: 573.0
  kmc_passes: 1000
  property_callbacks:
    - callable: "myproject.kmc_props:occupied_fraction"
      name: occupied_fraction
      interval: 100
```

The module (`myproject.kmc_props`) must be importable when the run starts.
The keys are those of `attach` except `on_error`.

## Checklist

- Keep properties cheap; they run inside the kMC loop.
- Do not change `state` inside a property.
- Return numbers or copies, not views of `state.occupations`.
- Give properties explicit names for stable keys in the results.
- Use `on_error` only for non-critical diagnostics.
