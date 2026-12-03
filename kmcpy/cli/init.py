"""CLI utilities to scaffold a kMCpy input-file template."""

from __future__ import annotations

import argparse
from pathlib import Path
from textwrap import dedent
from typing import Sequence


DEFAULT_TEMPLATE_FILENAME = "input_template.yaml"


def build_template() -> str:
    """Return the commented YAML input template (read by ``Simulation.from_file`` and ``kmcpy run``)."""
    return build_simulation_template()


def build_simulation_template() -> str:
    """Return a commented YAML template for ``Simulation.from_file``."""
    return dedent(
        """\
        # kMCpy simulation input
        #
        # Usage:
        #   1) Point lattice_structure.structure at your CIF; set what may vary.
        #   2) Choose events, model, and initial occupation (file paths or built-in types).
        #   3) Run: kmcpy run --input input_template.yaml
        # Relative paths are resolved from the folder of this file.
        #
        # Python: kmcpy.Simulation.from_file("input_template.yaml").run()

        lattice_structure:
          # CIF with every site that can be occupied. Partial occupancies
          # define what a site may hold (Li: 0.5 -> Li or vacancy).
          structure: path/to/structure.cif
          # What may vary, for species whose sites are fully occupied in the
          # CIF. "X" is the vacancy; unlisted species are fixed. Not needed if
          # the CIF has the partial occupancies.
          site_mapping:
            Li: [Li, X]
          # Repetitions of the cell that are simulated [a, b, c]
          supercell_shape: [1, 1, 1]
          # Reduce the CIF to its primitive cell first
          primitive: false

        # Events: an event file, or a generator, for example
        #   events: {type: hop, cutoff: 4.0}                       # Angstrom
        #   events: {type: hop, cutoffs: [[Li+, Li+, 4.0]], site: Li1}   # hops from Li1 sites
        # Leave it out for a model from LCEBarrierModel.build (it brings its hop).
        events: path/to/events.json

        # Rate model: a model file of any registered type, or inline parameters
        #   model: {type: rule_barrier, default_barrier: 300.0}   # meV
        model: path/to/model.json

        # Initial occupation: a state file, explicit species indices, or a builder
        #   occupation: {occupations: [0, 1, 0, 1]}
        #   occupation: {type: random, fractions: {Li: 0.5}, seed: 1}
        occupation: path/to/initial_state.json

        run:
          temperature: 300.0              # K
          kmc_passes: 10000
          random_seed: null               # set an integer for reproducible runs
          output: results.h5              # HDF5 result file
          # Optional (defaults shown):
          # attempt_frequency: 1.0e+13    # Hz
          # equilibration_passes: 1000
          # rate_sum: tree                # sequential: pick events as kMCpy 0.3 did
          # name: kmc                     # label of the run
          # dimension: 3                  # dimensionality of diffusion
          # The mobile species and its charge are taken from site_mapping and
          # the structure; set mobile_species / mobile_charge here only to
          # override them.
          #
          # Results: msd (Angstrom^2), jump_diffusivity and tracer_diffusivity
          # (cm^2/s), conductivity (mS/cm), havens_ratio, correlation_factor.
          # Sampling and custom properties (see the docs: Attach properties):
          # property_sampling_interval: null      # steps; null = once per pass
          # property_sampling_time_interval: null # s
          # builtin_properties: [msd, jump_diffusivity, tracer_diffusivity,
          #                      conductivity, havens_ratio, correlation_factor]
          # property_callbacks:
          #   - callable: "myproject.kmc_props:calc_occupation"
          #     name: occupied_fraction
          #     interval: 100
          # Transport values come with errors from blocks of equal passes
          # (jackknife); "start" gives the values from the start, without errors.
          # n_blocks: 10
          # transport_estimator: blocks
          # Trajectory (stored in the result file):
          # trajectory_keyframe_interval: null    # steps between full occupations
          # trajectory_events: false              # also every event, to replay each step
          # Result file: written every write_interval s of wall time and at the end.
          # write_interval: 10                    # s; 0 = after every pass
        """
    )


def write_template(output: str | Path, force: bool = False) -> Path:
    """Write the template to ``output`` and return the output path."""
    output_path = Path(output).expanduser()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if output_path.exists() and not force:
        raise FileExistsError(
            f"Refusing to overwrite existing file: {output_path}. "
            "Use --force to overwrite."
        )

    output_path.write_text(build_template(), encoding="utf-8")
    return output_path


INIT_DESCRIPTION = (
    "Generate a commented YAML template for a kMCpy input file. "
    "Edit the paths and runtime settings before running it."
)
INIT_EPILOG = (
    "Examples:\n"
    "  kmcpy init --output input_template.yaml\n"
    "  kmcpy init --output input.yaml --force\n"
    "  kmcpy run --input input.yaml"
)


def build_parser() -> argparse.ArgumentParser:
    """Build parser for the standalone ``kmcpy-init`` style command."""
    parser = argparse.ArgumentParser(
        description=INIT_DESCRIPTION,
        epilog=INIT_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    return configure_parser(parser)


def configure_parser(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Add ``init`` arguments to ``parser`` and return it."""
    parser.add_argument(
        "-o",
        "--output",
        default=DEFAULT_TEMPLATE_FILENAME,
        help=f"Output YAML path (default: {DEFAULT_TEMPLATE_FILENAME})",
    )
    parser.add_argument(
        "-f",
        "--force",
        action="store_true",
        help="Overwrite output file if it already exists.",
    )
    return parser


def run_init_command(args: argparse.Namespace) -> Path:
    """Write the template requested by parsed ``init`` arguments."""
    output_path = write_template(args.output, force=args.force)
    print(f"Template written to: {output_path}")
    print(f"Next step: kmcpy run --input {output_path}")
    return output_path


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for generating template files."""
    run_init_command(build_parser().parse_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
