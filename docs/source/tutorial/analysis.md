# Analyze Results

A run returns a [`Results`][kmcpy.simulator.results.Results] (also written to
the HDF5 file given as `output=`, and read back with `Results.from_file`).

```python
results = simulation.run(output="nasicon.h5")
# or later: results = kmcpy.Results.from_file("nasicon.h5")

print(results.conductivity, "+/-", results.conductivity_error, "mS/cm")
print(results.transport())          # all five quantities with errors
```

## How Uncertain Is One Run?

The jump diffusivity, and with it the conductivity and the Haven ratio, comes
from the displacement of all mobile ions together, $R = \sum_i r_i$. A run
gives one sample of $|R|^2$, and its relative spread is about
$\sqrt{2/d}$ (82 % in 3D), however long the run or large the cell. The
tracer diffusivity and the correlation factor average over ions and are much
less noisy.

So kMCpy reports every transport quantity with an error:

| Attribute | Unit | Error |
| --- | --- | --- |
| `jump_diffusivity` | cm^2/s | `jump_diffusivity_error` |
| `tracer_diffusivity` | cm^2/s | `tracer_diffusivity_error` |
| `conductivity` | mS/cm | `conductivity_error` |
| `havens_ratio` | dimensionless | `havens_ratio_error` |
| `correlation_factor` | dimensionless | `correlation_factor_error` |

Errors are one standard error. Quote them; a single conductivity or Haven
ratio without an error can be off by tens of percent.

## Estimators

An estimator turns what the run recorded into values and errors.
`Results.transport(estimator)` gives any of them; the attributes above use
the `transport_estimator` setting (default `"blocks"`).

`"blocks"` (default)
: The production run is cut into `n_blocks` blocks (setting, default 10) of
  equal passes. Each block records the displacements it added and how long
  it lasted (`results.blocks`). Values are ratios of sums over blocks, e.g.
  $D_\mathrm{jump} = \sum_b |\Delta R_b|^2 / (2 d N \sum_b \Delta t_b)$, and
  errors are jackknife errors over blocks. With fewer than 2 blocks the
  errors are NaN.

`"start"`
: The values measured from the start of production to the end: the last
  row of `results.series`. No errors.

```python
blocks = results.transport("blocks")
start = results.transport("start")
print(blocks.havens_ratio, blocks.havens_ratio_error, start.havens_ratio)
```

Choosing `n_blocks`: every block must be long enough for the ions to
forget where they started (many hops per ion), and errors from fewer than
about 10 blocks are themselves uncertain. In a test on NASICON (3x3x3, 2000
passes, 64 seeds), the jackknife errors with 10 or 50 blocks matched the
spread between seeds, and the block values agreed with the seed average of
the `"start"` values; with 2 blocks the errors were off by up to 40 %.
Prefer longer runs over more, shorter blocks.

Your own estimator is a function of the `Results` that returns a
[`TransportEstimate`][kmcpy.simulator.transport.TransportEstimate]; register
it with `kmcpy.simulator.transport.register_transport_estimator("name")` and
use it with `results.transport("name")` or `transport_estimator="name"`.
`kmcpy.simulator.transport` also has the plain functions
(`jump_diffusivity`, `tracer_diffusivity`, `conductivity`,
`correlation_factor`, `estimate_from_sums`).

## Several Runs

Independent runs give the most reliable errors. `Simulation.run_seeds`
runs the same simulation once per seed (one after another) and returns an
[`EnsembleResults`][kmcpy.simulator.ensemble.EnsembleResults]:

```python
ensemble = simulation.run_seeds(range(1, 9), output="runs")  # runs/kmc_seed1.h5, ...
print(ensemble.conductivity, "+/-", ensemble.conductivity_error)
print(ensemble.transport("blocks"))   # the blocks of all runs pooled
ensemble[0]                           # the Results of the first run
```

The default estimator `"runs"` treats each run as one sample over its whole
production run: $|R|^2$ and the other sums are added over runs before
dividing (a ratio of sums, not a mean of per-run values), and the errors are
jackknife errors over runs. Seeds are given explicitly, so the same seeds
give the same runs. `EnsembleResults.from_files(paths)` reads the result
files back.

## Time Series

`results.series` is a pandas DataFrame with one row per sample, measured from
the start of production:

- `time` (s), `msd` (Angstrom^2),
- `jump_diffusivity`, `tracer_diffusivity` (cm^2/s), `conductivity` (mS/cm),
  `havens_ratio`, `correlation_factor`,
- `total_displacement_x/y/z` (Angstrom): $R(t)$, the displacement of all
  mobile ions together.

Check that the run reached a diffusive regime: the MSD should grow about
linearly with time.

```python
import matplotlib.pyplot as plt

series = results.series
plt.plot(series["time"], series["msd"])
plt.xlabel("time / s")
plt.ylabel("MSD / Angstrom^2")
plt.show()
```

`results.series.to_csv("series.csv")` writes the table as CSV.

## Reproducibility

The result file keeps the whole input (`results.simulation`), the settings,
the random seed and the versions of kMCpy, numpy, numba and h5py
(`results.versions`). `kmcpy.Simulation.from_dict(results.simulation)`
rebuilds the simulation.

Next: [Units And Interoperability](units_interoperability.md).
