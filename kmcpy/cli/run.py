"""``kmcpy run``: run a simulation input file."""

import argparse

from kmcpy.simulator.results import default_output
from kmcpy.simulator.simulation import Simulation

RUN_HELP_EPILOG = """
Workflow:
  kmcpy init --output input.yaml
  # or: kmcpy sample all --output-dir kmcpy_sample
  kmcpy run --input input.yaml

The input file has lattice_structure/events/model/occupation/run sections.
kMCpy 0.3/0.4 input files are converted when read; `kmcpy convert` writes
the converted file.
"""


def configure_parser(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Add run arguments to ``parser`` and return it."""
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Simulation input file (YAML/JSON). Generate one with `kmcpy init` or `kmcpy sample all`.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="HDF5 result file (default: run.output of the input, else <name>.h5).",
    )
    return parser


def run_simulation_command(args) -> None:
    """Run the simulation in ``args.input`` and write its results file."""
    simulation = Simulation.from_file(args.input)
    output = args.output or simulation.output or default_output(simulation.settings)
    print(f"Running {simulation.settings.name} from {args.input} ...")
    results = simulation.run(output=output)
    print(f"Done: {results.time:.6g} s simulated; conductivity {results.conductivity:.6g} mS/cm")
    print(f"Results written to {output}")

