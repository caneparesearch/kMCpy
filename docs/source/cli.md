# Command Line Interface

kMCpy installs the `kmcpy` command with the subcommands `init`, `sample`,
`run` and `convert`.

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

This writes a small simulation that runs as it is:

- `structure.cif`: a cubic cell (a = 4 Å) with a Li site at the corner and
  a fixed Cl at the center;
- `input.yaml`: a 4x4x4 supercell (64 Li sites), Li hops to the six
  neighboring Li sites (`events: {type: hop, cutoff: 4.1}`), 100 passes at
  300 K;
- `model.json`: a constant-barrier
  [`RuleBarrierModel`][kmcpy.models.rule_barrier_model.RuleBarrierModel]
  (`--barrier` in meV, default 300);
- `initial_state.json`: one state index per Li site, 8 of the 64 vacant
  (`--occupations` to change it).

```shell
cd kmcpy_sample
kmcpy run --input input.yaml      # writes results.h5
```

It is a toy system, not a physical one: replace the structure, events,
model and occupation with your own one at a time.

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
[Analyze Results](tutorial/analysis.md)).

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
