---
hide:
  - navigation
---

# kMCpy

![kMCpy](_static/kmcpy_logo.svg#only-light){ width="400" }
![kMCpy](_static/kmcpy_logo_dark.svg#only-dark){ width="400" }

kMCpy is an open-source Python package for studying atomic migration in
crystalline materials with kinetic Monte Carlo. It provides a Python workflow
for preparing site occupations and event libraries, assigning event barriers,
running rejection-free kMC, and extracting transport properties.

```python
import kmcpy
from kmcpy.structure import Occupation

lattice = kmcpy.LatticeStructure.from_cif(
    "nasicon.cif", site_mapping={"Na": ["Na", "X"], "Si": ["Si", "P"]}, primitive=True
)
lattice.make_supercell((2, 1, 1))

simulation = kmcpy.Simulation(
    lattice,
    events=kmcpy.HopEvents(cutoff=4.0),
    model=kmcpy.LocalBarrierModel.constant_barrier(300.0),  # meV
    state=Occupation.random(lattice, {"Na": 0.75}, seed=1),
    temperature=298.0,
    kmc_passes=1000,
)
tracker = simulation.run(output_dir="results")
```

## Where To Start

<div class="grid cards" markdown>

- **[Install](install.md)**: install kMCpy with pip or uv.
- **[Quickstart](quickstart.md)**: run one small simulation.
- **[Tutorial](tutorial/index.md)**: the full workflow, from a CIF to
  fitted models and transport properties.
- **[How-To](howto/index.md)**: custom properties, custom models, and
  external codes.
- **[Theory](mechanism.md)**: the kMC equations and transport definitions.
- **[API Reference](reference/index.md)**: every module, class, and function.

</div>

The methodology has been used to study Na-ion transport in NASICON solid
electrolytes. See [About](about.md) for citation information.
