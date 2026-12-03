# Command Line Interface

kMCpy installs two commands:

- `kmcpy`: `init`, `sample`, `run` and `convert`;
- `run_kmc`: the same as `kmcpy run`.

A typical workflow:

```shell
kmcpy init --output input.yaml     # commented template
# edit input.yaml: structure, site_mapping, events, model, occupation, run
kmcpy run --input input.yaml
```

Paths in an input file are resolved from the input file's folder.

## Create Input Files

`kmcpy init` writes a commented template:

```shell
kmcpy init --output input.yaml     # --force to overwrite
```

It has one section per part of a simulation (`lattice_structure`, `events`,
`model`, `occupation`, `run`) and lists the run settings with their units
as comments.

`kmcpy sample` writes concrete starter files instead:

```shell
kmcpy sample all --output-dir kmcpy_sample
```

This writes `input.yaml`, `model.json` (a constant-barrier
[`RuleBarrierModel`][kmcpy.models.rule_barrier_model.RuleBarrierModel],
`--barrier` in meV, default 300) and `initial_state.json` (`--occupations`).
They show the file formats; they are not a physical system until
`lattice_structure.structure` and `events` point to real data.

Single files:

```shell
kmcpy sample config --output input.yaml
kmcpy sample model --output model.json --barrier 300
kmcpy sample state --output initial_state.json --occupations 0,1,0
```

Occupation values are state indices of the active sites: for a site mapping
`{"Li": ["Li", "X"]}`, `0` is Li and `1` a vacancy.

## Run A Simulation

```shell
kmcpy run --input input.yaml
kmcpy run --input input.yaml --output results/run1.h5
```

The result file is `--output`, else `run.output` of the input file, else
`<name>.h5` in the working directory. It holds everything the run recorded;
read it with `kmcpy.Results.from_file` (see
[Analyze Results](tutorial/analysis.md)). `run_kmc --input input.yaml` is
the same command.

## Convert Old Input Files

Input files of kMCpy 0.3 and 0.4 (flat `Configuration` fields, or sections
with `state:` / `output_dir`) are converted when read, with a warning that
lists the changes. `kmcpy convert` writes the converted file:

```shell
kmcpy convert old_input.yaml --output input.yaml
```

## Help

Every command has `--help`:

```shell
kmcpy --help
kmcpy sample all --help
kmcpy run --help
```

## Related Pages

- [Quickstart](quickstart.md)
- [Prepare Input And Run kMC](tutorial/run_kmc.md)
- [`Simulation`][kmcpy.simulator.simulation.Simulation] and
  [`SimulationSettings`][kmcpy.simulator.settings.SimulationSettings]
