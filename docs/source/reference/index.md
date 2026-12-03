# Reference Overview

Use the reference section when you need exact API names, class signatures, or
module-level documentation. For task-oriented workflows, start with the
[workflow tutorial](../tutorial/index.md) or
[advanced pages](../howto/index.md).

## API Reference

The API reference is generated from the Python source and docstrings, one
page per module. Start from the [`kmcpy`][kmcpy] package or a subpackage:

- [`kmcpy.simulator`][kmcpy.simulator]: `Simulation`, `SimulationSettings`,
  `Results`, `EnsembleResults`, `Trajectory`, transport estimators, and rate
  sums.
- [`kmcpy.models`][kmcpy.models]: `RuleBarrierModel`, `LocalClusterExpansion`,
  `LCEBarrierModel`, site-energy models, and fitting.
- [`kmcpy.structure`][kmcpy.structure]: `LatticeStructure`, `Occupation`, site
  orders, local environments, clusters, and basis functions.
- [`kmcpy.event`][kmcpy.event]: events, event generation, and hop direction.
- [`kmcpy.io`][kmcpy.io]: CIF reading, model files, and `NEBEntry`.
- [`kmcpy.units`][kmcpy.units]: unit conventions.

## Run Settings

The run settings, their defaults and units are listed in
[`SimulationSettings`][kmcpy.simulator.settings.SimulationSettings]. From
your installed version:

```shell
uv run python -c "from kmcpy.simulator.settings import SETTING_NAMES, SETTING_UNITS; print(sorted(SETTING_NAMES)); print(SETTING_UNITS)"
```

## Input Files

An input file has the sections `lattice_structure`, `events`, `model`,
`occupation` and `run` (see
[Prepare Input And Run kMC](../tutorial/run_kmc.md#write-and-run-an-input-file)).
`kmcpy init` writes a commented template; `kmcpy convert` converts files of
kMCpy 0.3 and 0.4.

## Performance

Time per step, setup time, memory and result-file size as the system
grows: see [Performance](performance.md).
