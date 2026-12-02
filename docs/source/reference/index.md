# Reference Overview

Use the reference section when you need exact API names, class signatures, or
module-level documentation. For task-oriented workflows, start with the
[workflow tutorial](../tutorial/index.md) or
[advanced pages](../howto/index.md).

## API Reference

The API reference is generated from the Python source and docstrings, one
page per module. Start from the [`kmcpy`][kmcpy] package or a subpackage:

- [`kmcpy.simulator`][kmcpy.simulator]: `Simulation`, `KMC`, `Configuration`,
  `State`, `Tracker`, and rate sums.
- [`kmcpy.models`][kmcpy.models]: `LocalBarrierModel`, `LocalClusterExpansion`,
  `CompositeLCEModel`, site-energy models, and fitting.
- [`kmcpy.structure`][kmcpy.structure]: `LatticeStructure`, `Occupation`, site
  orders, local environments, clusters, and basis functions.
- [`kmcpy.event`][kmcpy.event]: events, event generation, and hop direction.
- [`kmcpy.io`][kmcpy.io]: CIF reading, model files, and `NEBEntry`.
- [`kmcpy.units`][kmcpy.units]: unit conventions.

## Configuration Fields

To inspect valid configuration fields from your installed version:

```shell
uv run python -c "from kmcpy.simulator.config import Configuration; Configuration.help_fields()"
```

This is often the fastest way to check whether a field belongs to the physical
system configuration or runtime controls.
