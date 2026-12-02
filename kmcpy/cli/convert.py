"""``kmcpy convert``: write a kMCpy 0.3/0.4 input file in the current format."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from monty.serialization import dumpfn

from kmcpy.io.files import load_raw_data
from kmcpy.simulator.simulation import upgrade_input

CONVERT_DESCRIPTION = (
    "Convert a kMCpy 0.3/0.4 input file (flat Configuration fields, or "
    "sections with state:/output_dir) to the current sections. Paths are kept "
    "as they are."
)


def convert_input_file(source: str | Path, output: str | Path, force: bool = False) -> Path:
    """Write ``source`` converted to the current input format to ``output``."""
    output_path = Path(output).expanduser()
    if output_path.exists() and not force:
        raise FileExistsError(f"Refusing to overwrite existing file: {output_path}. Use --force to overwrite.")
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        data = upgrade_input(load_raw_data(source))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    dumpfn(data, str(output_path))
    return output_path


def configure_parser(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Add ``convert`` arguments to ``parser`` and return it."""
    parser.add_argument("input", help="kMCpy 0.3/0.4 input file (YAML/JSON).")
    parser.add_argument("-o", "--output", required=True, help="Converted input file (YAML/JSON by suffix).")
    parser.add_argument("-f", "--force", action="store_true", help="Overwrite the output file.")
    return parser


def run_convert_command(args: argparse.Namespace) -> Path:
    output_path = convert_input_file(args.input, args.output, force=args.force)
    print(f"Converted input written to: {output_path}")
    return output_path


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=CONVERT_DESCRIPTION)
    run_convert_command(configure_parser(parser).parse_args(argv))
    return 0
