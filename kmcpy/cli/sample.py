"""``kmcpy sample``: write a small simulation that runs as it is.

``kmcpy sample all`` writes ``input.yaml``, ``structure.cif`` (a cubic cell
with one Li site and a fixed Cl), ``model.json`` (a constant barrier) and
``initial_state.json`` (a 4x4x4 supercell with 8 of its 64 Li sites
vacant). ``kmcpy run --input input.yaml`` in that folder runs it. Replace
the parts one at a time with your own.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from monty.serialization import dumpfn

from kmcpy.models import RuleBarrierModel


DEFAULT_SAMPLE_CONFIG_FILENAME = "input.yaml"
DEFAULT_SAMPLE_MODEL_FILENAME = "model.json"
DEFAULT_SAMPLE_STATE_FILENAME = "initial_state.json"
DEFAULT_SAMPLE_STRUCTURE_FILENAME = "structure.cif"

# A cubic cell (a = 4 Angstrom) with a Li site at the corner and Cl at the
# center: each Li site has six Li neighbors 4 Angstrom away.
SAMPLE_STRUCTURE_CIF = """data_kmcpy_sample
_symmetry_space_group_name_H-M   'P 1'
_cell_length_a   4.0
_cell_length_b   4.0
_cell_length_c   4.0
_cell_angle_alpha   90.0
_cell_angle_beta   90.0
_cell_angle_gamma   90.0
_symmetry_Int_Tables_number   1
loop_
 _symmetry_equiv_pos_as_xyz
  'x, y, z'
loop_
 _atom_site_label
 _atom_site_type_symbol
 _atom_site_fract_x
 _atom_site_fract_y
 _atom_site_fract_z
 _atom_site_occupancy
  Li1  Li  0.0  0.0  0.0  1.0
  Cl1  Cl  0.5  0.5  0.5  1.0
"""
SAMPLE_SUPERCELL_SHAPE = [4, 4, 4]
# One state index per Li site of the 4x4x4 supercell: 0 is Li, 1 a vacancy.
SAMPLE_OCCUPATIONS = tuple(1 if index % 8 == 0 else 0 for index in range(64))
SAMPLE_EVENTS = {"type": "hop", "cutoff": 4.1}


def _prepare_output_path(output: str | Path, force: bool = False) -> Path:
    output_path = Path(output).expanduser()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists() and not force:
        raise FileExistsError(
            f"Refusing to overwrite existing file: {output_path}. "
            "Use --force to overwrite."
        )
    return output_path


def sample_simulation_input(
    model_file: str = DEFAULT_SAMPLE_MODEL_FILENAME,
    initial_state_file: str = DEFAULT_SAMPLE_STATE_FILENAME,
    event_file: str | None = None,
    structure_file: str = DEFAULT_SAMPLE_STRUCTURE_FILENAME,
) -> dict:
    """Return the sample simulation input (``Simulation.from_dict`` sections).

    Events are generated (Li hops to the six neighboring Li sites) unless
    ``event_file`` names an event file.
    """
    return {
        "lattice_structure": {
            "structure": structure_file,
            "site_mapping": {"Li": ["Li", "X"]},
            "supercell_shape": list(SAMPLE_SUPERCELL_SHAPE),
            "primitive": False,
        },
        "events": event_file if event_file is not None else dict(SAMPLE_EVENTS),
        "model": model_file,
        "occupation": initial_state_file,
        "run": {
            "temperature": 300.0,
            "attempt_frequency": 1e13,
            "equilibration_passes": 0,
            "kmc_passes": 100,
            "random_seed": 12345,
            "name": "SampleSimulation",
            "output": "results.h5",
        },
    }


def write_sample_structure(output: str | Path, force: bool = False) -> Path:
    """Write the sample structure (``SAMPLE_STRUCTURE_CIF``)."""
    output_path = _prepare_output_path(output, force=force)
    output_path.write_text(SAMPLE_STRUCTURE_CIF)
    return output_path


def write_sample_config(
    output: str | Path,
    force: bool = False,
    model_file: str = DEFAULT_SAMPLE_MODEL_FILENAME,
    initial_state_file: str = DEFAULT_SAMPLE_STATE_FILENAME,
    event_file: str | None = None,
    structure_file: str = DEFAULT_SAMPLE_STRUCTURE_FILENAME,
) -> Path:
    """Write a sample input file for ``Simulation.from_file``/``kmcpy run`` (YAML or JSON by suffix)."""
    output_path = _prepare_output_path(output, force=force)
    data = sample_simulation_input(
        model_file=model_file,
        initial_state_file=initial_state_file,
        event_file=event_file,
        structure_file=structure_file,
    )
    if output_path.suffix.lower() in {".yaml", ".yml"}:
        dumpfn(data, str(output_path))
    else:
        dumpfn(data, str(output_path), indent=2)
    return output_path


def write_sample_model(
    output: str | Path,
    force: bool = False,
    barrier: float = 300.0,
) -> Path:
    """Write a constant-barrier RuleBarrierModel JSON file."""
    output_path = _prepare_output_path(output, force=force)
    model = RuleBarrierModel.constant_barrier(float(barrier))
    model.to(str(output_path))
    return output_path


def write_sample_state(
    output: str | Path,
    occupations: Sequence[int] = SAMPLE_OCCUPATIONS,
    force: bool = False,
) -> Path:
    """Write an initial-state JSON file: ``{"occupation": [...]}``, one species index per active site."""
    output_path = _prepare_output_path(output, force=force)
    dumpfn({"occupation": [int(value) for value in occupations]}, str(output_path), indent=2)
    return output_path


def write_sample_set(
    output_dir: str | Path,
    force: bool = False,
    barrier: float = 300.0,
    occupations: Sequence[int] = SAMPLE_OCCUPATIONS,
) -> dict[str, Path]:
    """Write the sample input, structure, model and state into ``output_dir`` (runs with ``kmcpy run``)."""
    root = Path(output_dir).expanduser()
    paths = {
        "config": root / DEFAULT_SAMPLE_CONFIG_FILENAME,
        "structure": root / DEFAULT_SAMPLE_STRUCTURE_FILENAME,
        "model": root / DEFAULT_SAMPLE_MODEL_FILENAME,
        "state": root / DEFAULT_SAMPLE_STATE_FILENAME,
    }
    existing = [path for path in paths.values() if path.exists()]
    if existing and not force:
        names = ", ".join(str(path) for path in existing)
        raise FileExistsError(
            f"Refusing to overwrite existing files: {names}. "
            "Use --force to overwrite."
        )

    root.mkdir(parents=True, exist_ok=True)
    write_sample_structure(paths["structure"], force=force)
    write_sample_model(paths["model"], force=force, barrier=barrier)
    write_sample_state(paths["state"], occupations=occupations, force=force)
    # Relative names: the input resolves them from its own folder.
    write_sample_config(
        paths["config"],
        force=force,
        model_file=paths["model"].name,
        initial_state_file=paths["state"].name,
        structure_file=paths["structure"].name,
    )
    return paths


def _occupations_argument(values: Sequence[str]) -> list[int]:
    occupations: list[int] = []
    for value in values:
        parts = [part for part in value.split(",") if part]
        try:
            occupations.extend(int(part) for part in parts)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(
                "occupations must be integers, separated by spaces or commas"
            ) from exc
    if not occupations:
        raise argparse.ArgumentTypeError("at least one occupation value is required")
    return occupations


def _sample_occupations(values: Sequence[str] | None) -> Sequence[int]:
    return SAMPLE_OCCUPATIONS if values is None else _occupations_argument(values)


def configure_parser(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Add sample subcommands to ``parser`` and return it."""
    subparsers = parser.add_subparsers(dest="sample_command", required=True)

    config_parser = subparsers.add_parser(
        "config",
        help="Write a sample input YAML or JSON file.",
        description="Write a sample input file.",
        epilog=(
            "Examples:\n"
            "  kmcpy sample config --output input.yaml\n"
            "  kmcpy sample config --output input.json --model-file model.json"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    config_parser.add_argument(
        "-o",
        "--output",
        default=DEFAULT_SAMPLE_CONFIG_FILENAME,
        help=f"Output YAML or JSON path (default: {DEFAULT_SAMPLE_CONFIG_FILENAME}).",
    )
    config_parser.add_argument(
        "-f",
        "--force",
        action="store_true",
        help="Overwrite output file if it already exists.",
    )
    config_parser.add_argument(
        "--model-file",
        default=DEFAULT_SAMPLE_MODEL_FILENAME,
        help=f"Model path written into the sample config (default: {DEFAULT_SAMPLE_MODEL_FILENAME}).",
    )
    config_parser.add_argument(
        "--initial-state-file",
        default=DEFAULT_SAMPLE_STATE_FILENAME,
        help=(
            "Initial state path written into the sample config "
            f"(default: {DEFAULT_SAMPLE_STATE_FILENAME})."
        ),
    )
    config_parser.add_argument(
        "--event-file",
        default=None,
        help="Event file written into the sample config (default: generated Li hops).",
    )
    config_parser.add_argument(
        "--structure-file",
        default=DEFAULT_SAMPLE_STRUCTURE_FILENAME,
        help=f"Structure path written into the sample config (default: {DEFAULT_SAMPLE_STRUCTURE_FILENAME}).",
    )

    model_parser = subparsers.add_parser(
        "model",
        help="Write a constant-barrier RuleBarrierModel JSON file.",
        description="Write a constant-barrier RuleBarrierModel JSON file.",
        epilog=(
            "Examples:\n"
            "  kmcpy sample model --output model.json\n"
            "  kmcpy sample model --output model.json --barrier 450"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    model_parser.add_argument(
        "-o",
        "--output",
        default=DEFAULT_SAMPLE_MODEL_FILENAME,
        help=f"Output model JSON path (default: {DEFAULT_SAMPLE_MODEL_FILENAME}).",
    )
    model_parser.add_argument(
        "-f",
        "--force",
        action="store_true",
        help="Overwrite output file if it already exists.",
    )
    model_parser.add_argument(
        "--barrier",
        type=float,
        default=300.0,
        help="Constant migration barrier in meV (default: 300).",
    )

    state_parser = subparsers.add_parser(
        "state",
        help="Write an initial-state JSON file.",
        description="Write an initial-state JSON file with active-site occupations.",
        epilog=(
            "Examples:\n"
            "  kmcpy sample state --output initial_state.json\n"
            "  kmcpy sample state --output initial_state.json --occupations 0,1,0"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    state_parser.add_argument(
        "-o",
        "--output",
        default=DEFAULT_SAMPLE_STATE_FILENAME,
        help=f"Output state JSON path (default: {DEFAULT_SAMPLE_STATE_FILENAME}).",
    )
    state_parser.add_argument(
        "-f",
        "--force",
        action="store_true",
        help="Overwrite output file if it already exists.",
    )
    state_parser.add_argument(
        "--occupations",
        nargs="+",
        default=None,
        help="Active-site occupations (state indices), separated by spaces or commas "
        "(default: the 64 Li sites of the sample, 8 of them vacant).",
    )

    all_parser = subparsers.add_parser(
        "all",
        help="Write input.yaml, structure.cif, model.json, and initial_state.json.",
    )
    all_parser.description = (
        "Write a small simulation that runs as it is: input.yaml, structure.cif, "
        "model.json, and initial_state.json. Then: kmcpy run --input input.yaml"
    )
    all_parser.epilog = (
        "Examples:\n"
        "  kmcpy sample all --output-dir kmcpy_sample\n"
        "  kmcpy sample all --output-dir demo --barrier 450 --occupations 0,1"
    )
    all_parser.formatter_class = argparse.RawDescriptionHelpFormatter
    all_parser.add_argument(
        "-o",
        "--output-dir",
        default="kmcpy_sample",
        help="Directory for the generated sample files (default: kmcpy_sample).",
    )
    all_parser.add_argument(
        "-f",
        "--force",
        action="store_true",
        help="Overwrite existing sample files in the output directory.",
    )
    all_parser.add_argument(
        "--barrier",
        type=float,
        default=300.0,
        help="Constant migration barrier in meV for model.json (default: 300).",
    )
    all_parser.add_argument(
        "--occupations",
        nargs="+",
        default=None,
        help="Active-site occupations (state indices), separated by spaces or commas "
        "(default: the 64 Li sites of the sample, 8 of them vacant).",
    )
    return parser


def build_parser() -> argparse.ArgumentParser:
    """Build parser for the standalone sample command."""
    parser = argparse.ArgumentParser(
        description="Generate concrete sample kMCpy input artifacts.",
        epilog=(
            "Examples:\n"
            "  kmcpy sample all --output-dir kmcpy_sample\n"
            "  kmcpy sample model --output model.json --barrier 300"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    return configure_parser(parser)


def run_sample_command(args: argparse.Namespace):
    """Execute a parsed sample subcommand."""
    if args.sample_command == "config":
        return write_sample_config(
            args.output,
            force=args.force,
            model_file=args.model_file,
            initial_state_file=args.initial_state_file,
            event_file=args.event_file,
            structure_file=args.structure_file,
        )
    if args.sample_command == "model":
        return write_sample_model(args.output, force=args.force, barrier=args.barrier)
    if args.sample_command == "state":
        return write_sample_state(
            args.output,
            occupations=_sample_occupations(args.occupations),
            force=args.force,
        )
    if args.sample_command == "all":
        return write_sample_set(
            args.output_dir,
            force=args.force,
            barrier=args.barrier,
            occupations=_sample_occupations(args.occupations),
        )
    raise ValueError(f"Unknown sample command: {args.sample_command}")


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for generating sample files."""
    parser = build_parser()
    args = parser.parse_args(argv)
    result = run_sample_command(args)
    if isinstance(result, dict):
        for name, path in result.items():
            print(f"{name}: {path}")
    else:
        print(f"Sample written to: {result}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
