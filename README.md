
<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/caneparesearch/kMCpy/master/docs/source/_static/kmcpy_logo_dark.svg">
    <img alt="Logo" src="https://raw.githubusercontent.com/caneparesearch/kMCpy/master/docs/source/_static/kmcpy_logo.svg" height="120">
  </picture>
</h1>

[![GitHub release](https://img.shields.io/github/release/caneparesearch/kmcpy.svg)](https://GitHub.com/caneparesearch/kmcpy/releases/)
[![Documentation Status](https://readthedocs.org/projects/kmcpy/badge/?version=latest)](https://kmcpy.readthedocs.io/en/latest/?badge=latest)
[![CI Status](https://github.com/caneparesearch/kmcpy/actions/workflows/test-ubuntu.yml/badge.svg)](https://github.com/caneparesearch/kmcpy/actions/workflows/test-ubuntu.yml)
[![PyPI Version](https://img.shields.io/pypi/v/kmcpy?logo=pypi&logoColor=white&color=blue&label=PyPI)](https://pypi.org/project/kmcpy)
[![Requires Python 3.11+](https://img.shields.io/badge/Python-3.11+-blue.svg?logo=python&logoColor=white)](https://python.org/downloads)
[![Paper](https://img.shields.io/badge/Comp.Mater.Sci.-2023.112394-blue?logo=elsevier&logoColor=white)](https://doi.org/10.1016/j.commatsci.2023.112394)

Kinetic Monte Carlo Simulation with Python (kMCpy) is an open-source Python package for studying ion diffusion using the kinetic Monte Carlo (kMC) technique. It offers a comprehensive Python-based approach to compute kinetic properties, suitable for research, development, and prediction of new functional materials.

Key features include a local cluster expansion model toolkit, a rejection-free kinetic Monte Carlo (rf-kMC) solver, and tools to extract ion transport properties like diffusivities and conductivities. The local cluster expansion model toolkit facilitates model fitting from ab initio or empirical barrier calculations. Post-training, the local cluster expansion model can compute migration barriers in crystalline materials within the transition state theory.

Advantages of using kMCpy:

1.  Written entirely in Python with a modular design, promoting developer-centricity and easy feature addition.
2.  Cross-platform compatibility, supporting Windows, macOS, and Linux.
3.  Performance-optimized kMC routines using [Numba](https://numba.pydata.org/), resulting in significant speed improvements.

> [!WARNING]
> kMCpy is under active development.
>
> APIs and serialized file formats may change before a stable release. Check the release notes and current documentation when updating existing workflows.

Release notes are maintained in the [changelog](https://github.com/caneparesearch/kmcpy/blob/master/CHANGELOG.md).

## Installation

### Install with `pip`

You can install the latest PyPI release directly into a Python environment:

```shell
pip install kmcpy
```

Using a virtual environment is recommended:

```shell
python -m venv kmcpy-env
source kmcpy-env/bin/activate  # On Windows use `kmcpy-env\Scripts\activate`
pip install kmcpy
```

### Install with `uv pip`

If you manage Python environments with [uv](https://docs.astral.sh/uv/), use
the same PyPI package:

```shell
uv venv kmcpy-env
source kmcpy-env/bin/activate
uv pip install kmcpy
```

### Install with Conda

Use Conda to create the Python environment, then install the PyPI package
inside that environment:

```shell
conda create -n kmcpy python=3.11 pip
conda activate kmcpy
python -m pip install kmcpy
```

### Install from source

You can install kMCpy from source using either `pip` or `uv`. First, clone the
repository and navigate to its root directory.

To install normally with `pip`:

```shell
pip install .
```

For development with `pip`:

```shell
pip install -e ".[dev]"
```

For development with `uv`:

```shell
uv sync
uv sync --extra dev
uv pip install -e .
```

> [!WARNING]
> Windows users
>
> Windows users (not applicable to WSL) need to install [Microsoft C++ build tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/) for `pymatgen`. 


## Build documentation
You can access the documentation at [https://kmcpy.readthedocs.io/](https://kmcpy.readthedocs.io/). However, if you want to build the documentation locally, you can do so by following these steps:
```shell
uv sync --extra doc
uv run zensical serve   # live preview at http://localhost:8000
uv run zensical build   # static site in site/
```

The API reference is generated from the docstrings on every build.

## Quickstart
Run a minimal end-to-end simulation with bundled example files:

```shell
uv sync
uv run python example/minimal_example.py
```

Unit conventions are fixed and listed in `kmcpy.units`: barriers in meV,
rates/probabilities in Hz, temperatures in K, time in s, distance in Angstrom,
diffusivity in cm^2/s, and conductivity in mS/cm. `Results.units` lists the
unit of each recorded quantity.

## Run kMCpy
### API usage
A `Simulation` is a lattice structure plus one component per slot (events,
rate model, initial occupation) and the run settings. `run` returns the
`Results`; with `output=` they are also written to an HDF5 file while the run
goes, which also keeps the memory of a long run from growing. See the
`example` directory for scripts and a notebook.

```python
import kmcpy
from kmcpy.structure import Occupation

lattice = kmcpy.LatticeStructure.from_cif(
    "nasicon.cif", site_mapping={"Na": ["Na", "X"], "Si": ["Si", "P"]}
).make_supercell((2, 1, 1))
simulation = kmcpy.Simulation(
    lattice,
    events=kmcpy.HopEvents(cutoff=4.0),
    model=kmcpy.RuleBarrierModel.constant_barrier(300.0),
    occupation=Occupation.random(lattice, {"Na": 0.75}, seed=1),
    temperature=573.0,
    kmc_passes=1000,
    random_seed=1,
)

def na_fraction(state, step, sim_time):
    counts = state.occupation.counts()       # state.occupation is an Occupation
    return counts["Na"] / (counts["Na"] + counts["X"])

simulation.attach(na_fraction, interval=100)
results = simulation.run(output="nasicon.h5")
print(results.conductivity, "+/-", results.conductivity_error, "mS/cm")
print(results.transport())                                 # all transport values with errors
print(results.series.tail())                               # every sample
print(results.properties["na_fraction"][-1])               # {"step", "time", "value"}

same = kmcpy.Results.from_file("nasicon.h5")
```

To record the trajectory, set `trajectory_keyframe_interval` (steps between
stored occupations) and, to replay every step, `trajectory_events=True`;
`results.trajectory.occupation_at(step)` and `results.trajectory.frames(every=...)`
return the occupations.

A single run's values are uncertain by tens of percent; the errors come from
blocks of the run (`n_blocks`, default 10), and `simulation.run_seeds(seeds)`
combines several runs. See the "Analyze Results" page of the documentation.

### Command line usage
A wrapper is provided if you want to run kMCpy from the command line.

1. Generate a commented template input file:
```shell
kmcpy init --output input.yaml
```

Or generate concrete starter files:
```shell
kmcpy sample all --output-dir kmcpy_sample
```

This writes a small toy simulation (`input.yaml`, `structure.cif`, a
constant-barrier `model.json` and `initial_state.json`) that runs as it is:
`cd kmcpy_sample && kmcpy run --input input.yaml`.

2. Edit the required file paths and simulation settings in `input.yaml`
   or `kmcpy_sample/input.yaml`. The sample input expects your `structure.cif`
   and `events.json` next to it, and its `initial_state.json` is a two-site
   placeholder. For your own structure, generate the events and the occupation,
   e.g. `events: {type: hop, cutoff: 4.0}` and
   `occupation: {type: random, fractions: {Li: 0.5}, seed: 1}`.

3. Run the simulation with the input you edited:
```shell
kmcpy run --input input.yaml
# or, for the sample files:
kmcpy run --input kmcpy_sample/input.yaml
```

The results go to the HDF5 file in `run.output` (or `--output results.h5`).
Relative paths in the input are resolved from its folder.

Input files of kMCpy 0.3/0.4 are converted when they are read;
`kmcpy convert old.yaml -o input.yaml` writes the converted file.

To print out all arguments, you can run:
```shell
kmcpy run --help
```

## Build local barrier models
For direct barrier logic, use `RuleBarrierModel`. It supports constant barriers,
count rules ("how many sites around the hop carry a species") and tables of
exact local environments, matched in every symmetry-equivalent order. Barrier
values are in meV.

Constant barrier:
```python
from kmcpy.models import RuleBarrierModel

model = RuleBarrierModel.constant_barrier(300.0)
model.to("model.json")
```

Count rule, for example "more than 3 Si in the local environment":
```python
model = RuleBarrierModel(default_barrier=300.0)
model.add_count_rule(name="si_rich", species="Si", min_count=4, barrier=420.0)
model.to("model.json")
```

Exact local environment, taken from an event in a simulation state:
```python
entry = RuleBarrierModel.entry_from_event_state(event, state, {"barrier": 250.0})
model = RuleBarrierModel.from_exact_entries([entry], default_barrier=300.0)
```

Use the generated model file in a simulation input by pointing to it:
```yaml
model: model.json
```

## Citation
If you use kMCpy in your research, please cite it as follows:

```bibtex
@article{deng2022fundamental,
          title={Fundamental investigations on the sodium-ion transport properties of mixed polyanion solid-state battery electrolytes},
          author={Deng, Zeyu and Mishra, Tara P and Mahayoni, Eunike and Ma, Qianli and Tieu, Aaron Jue Kang and Guillon, Olivier and Chotard, Jean-No{\"e}l and Seznec, Vincent and Cheetham, Anthony K and Masquelier, Christian and Gautam, Gopalakrishnan Sai and Canepa, Pieremanuele},
          journal={Nature Communications},
          volume={13},
          number={1},
          pages={1--14},
          year={2022},
          publisher={Nature Publishing Group}
        }
@article{deng2023kmcpy,
          title = {kMCpy: A python package to simulate transport properties in solids with kinetic Monte Carlo},
          journal = {Computational Materials Science},
          volume = {229},
          pages = {112394},
          year = {2023},
          issn = {0927-0256},
          doi = {https://doi.org/10.1016/j.commatsci.2023.112394},
          author = {Zeyu Deng and Tara P. Mishra and Weihang Xie and Daanyal Ahmed Saeed and Gopalakrishnan Sai Gautam and Pieremanuele Canepa},
          }
```
