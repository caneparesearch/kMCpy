#!pythonw
"""Gooey GUI of kMCpy (``start_kmcpy_gui``, needs the ``gui`` extra).

``build_parser`` builds the commands and ``run_command`` runs one, so both
work without Gooey (tests use them); ``main`` shows the GUI.
"""
import argparse
import ast
from pathlib import Path

import numpy as np
from pymatgen.core import Structure

try:
    from gooey import Gooey, GooeyParser
    HAS_GOOEY = True
except ImportError:
    # main() requires Gooey; without it the parser is a plain argparse parser.
    HAS_GOOEY = False

    def Gooey(*args, **kwargs):
        def decorator(func):
            return func
        return decorator

    class GooeyParser(argparse.ArgumentParser):
        """``argparse`` parser that ignores Gooey's ``widget=`` option."""

        def add_argument(self, *args, widget=None, **kwargs):
            return super().add_argument(*args, **kwargs)

from kmcpy.simulator.simulation import Simulation
from kmcpy.structure.lattice_structure import LatticeStructure
from kmcpy.models.lce_barrier_model import LCEBarrierModel
from kmcpy.models.parameters import LCEParameters
from kmcpy.event.generators import EventGenerator
from kmcpy.io.cif import load_labeled_structure_from_cif
from kmcpy.models.local_cluster_expansion import LocalClusterExpansion
from kmcpy.structure.local_lattice_structure import LocalLatticeStructure
import kmcpy._version


def _resolve_center_index(structure: Structure, identifier) -> int:
    """Resolve a GUI center identifier to a primitive-template site index."""
    try:
        return int(identifier)
    except (TypeError, ValueError):
        pass

    identifier = str(identifier)
    for index, site in enumerate(structure):
        if site.properties.get("label") == identifier:
            return index
        if str(site.specie) == identifier or site.species_string == identifier:
            return index

    raise ValueError(
        "Could not resolve local-environment center "
        f"{identifier!r}. Use a site index, CIF label, or species string."
    )

@Gooey(optional_cols=2, program_name="kMCpy GUI", default_size=(1024, 768))
def main():
    """
    Entry point for the kmcpy GUI wrapper CLI.
    
    This function sets up a Gooey-based command-line interface for various kmcpy tasks,
    including local cluster expansion generation, event generation, model fitting, and
    kinetic Monte Carlo (KMC) simulation. It parses user input, processes arguments,
    and dispatches to the appropriate functionality based on the selected subcommand.
    
    Subcommands:
        - LocalClusterExpansion: Generates files required for local cluster expansion.
        - GenerateEvents: Generates events and related files for simulations.
        - fitLCEmodel: Fits the local cluster expansion model using provided data.
        - KMCSimulation: Runs a kinetic Monte Carlo simulation using specified input files.
    
    The function handles argument parsing, input validation, and conversion of GUI-friendly
    arguments to internal representations. It also manages file paths, working directories,
    and invokes the relevant kmcpy modules for each subcommand.
    
    Raises:
        SystemExit: If argument parsing fails or required arguments are missing.
    """
    if not HAS_GOOEY:
        raise ImportError(
            "Gooey is not installed. To use the GUI, install kmcpy with GUI dependencies:\n"
            "pip install kmcpy[gui]"
        )
    run_command(build_parser().parse_args())


def build_parser() -> argparse.ArgumentParser:
    """The GUI's commands (a ``GooeyParser``; a plain ``argparse`` parser without Gooey)."""
    settings_msg = "kmcpy version " + kmcpy._version.__version__
    parser = GooeyParser(description=settings_msg)

    subs = parser.add_subparsers(help="commands", dest="command")

    # local cluster expansion
    lce_parser = subs.add_parser(
        "LocalClusterExpansion",
        help="generate files required for local cluster expansion",
    )
    lce_parser.add_argument(
        "prim_cif_name",
        help="path to the cif file for generating local cluster expansion",
        type=str,
        widget="FileChooser",
        default="~/Documents/GitHub/kmcPy_dev/test/v3_nasicon_bulk/EntryWithCollCode15546_Na4Zr2Si3O12_573K.cif",
    )
    lce_parser.add_argument(
        "convert_to_primitive_cell", choices=["yes", "no"], default="yes"
    )
    lce_parser.add_argument("mobile_ion_specie_identifier", default="Na1")
    lce_parser.add_argument("mobile_ion_specie_2_identifier", default="Na2")
    lce_parser.add_argument("site_mapping", default="{'Na': ['Na', 'X'], 'Zr': 'Zr', 'Si': ['Si', 'P'], 'O': 'O'}")
    lce_parser.add_argument("cutoff_region", default=4.0)
    lce_parser.add_argument("cutoff_for_point_cluster", default=10, type=int)
    lce_parser.add_argument("cutoff_for_pair_cluster", default=6, type=int)
    lce_parser.add_argument("cutoff_for_triplet_cluster", default=6, type=int)
    lce_parser.add_argument("cutoff_for_quadruplet_cluster", default=0, type=int)
    lce_parser.add_argument(
        "local_cluster_expansion_json",
        default="~/Documents/GitHub/kmcPy_dev/test/v3_nasicon_bulk/lce.json",
    )

    # event generator + local cluster expansion
    event_parser = subs.add_parser("GenerateEvents", help="generate events")
    event_parser.add_argument(
        "prim_cif_name",
        help="path to the cif file for generating local cluster expansion",
        type=str,
        widget="FileChooser",
        default="~/Documents/GitHub/kmcPy_dev/dev/v3_nasicon_bulk",
    )
    event_parser.add_argument(
        "convert_to_primitive_cell", choices=["yes", "no"], default="yes"
    )
    event_parser.add_argument("mobile_ion_specie_identifier", default="Na1")
    event_parser.add_argument("mobile_ion_specie_2_identifier", default="Na2")
    event_parser.add_argument(
        "local_env_cutoff_dict", default="Na+,Na+,4.0;Na+,Si4+,4.0"
    )
    event_parser.add_argument("site_mapping", default="{'Na': ['Na', 'X'], 'Zr': 'Zr', 'Si': ['Si', 'P'], 'O': 'O'}")
    event_parser.add_argument(
        "events_output_dir",
        default="~/Documents/GitHub/kmcPy_dev/dev/v3_nasicon_bulk",
        widget="DirChooser",
    )
    event_parser.add_argument("supercell_shape", default="2,1,1")
    # event_parser.add_argument("generate_events")

    # output
    event_parser.add_argument(
        "verbosity", choices=["INFO", "WARNING", "CRITICAL"], default="WARNING"
    )
    event_parser.add_argument("--export_local_env_structure", action="store_true")

    # things that shouldn't change at all
    event_parser.add_argument("event_fname", default="events.json")

    event_parser.add_argument("--distance_matrix_rtol", default=0.01, type=float)
    event_parser.add_argument("--distance_matrix_atol", default=0.01, type=float)
    event_parser.add_argument("--find_nearest_if_fail", default=False)

    fitting_parser = subs.add_parser(
        "fitLCEmodel", help="fit the local cluster expansion model."
    )

    fitting_parser.add_argument("alpha", default=1.5, type=float)
    fitting_parser.add_argument("max_iter", default=1000000, type=int)
    fitting_parser.add_argument("ekra_fname", default="ekra.txt", type=str)
    fitting_parser.add_argument("keci_fname", default="keci.txt", type=str)
    fitting_parser.add_argument("weight_fname", default="weight.txt", type=str)
    fitting_parser.add_argument(
        "corr_fname", default="correlation_matrix.txt", type=str
    )
    fitting_parser.add_argument(
        "fit_results_fname", default="fitting_results.json", type=str
    )
    fitting_parser.add_argument(
        "work_dir", default="~/Documents/GitHub/kmcPy_dev/dev/v3_nasicon_bulk"
    )

    # kmc task
    kmc_parser = subs.add_parser(
        "KMCSimulation", help="generate files required for local cluster expansion"
    )
    # directory and read files
    kmc_parser.add_argument(
        "work_dir", default="~/Documents/GitHub/kmcPy_dev/dev/v3_nasicon_bulk"
    )
    kmc_parser.add_argument(
        "fitting_results", default="./input/fitting_results.json", type=str
    )
    kmc_parser.add_argument(
        "fitting_results_site", default="./input/fitting_results_site.json", type=str
    )
    kmc_parser.add_argument("model_file", default="./input/lce.json", type=str)
    kmc_parser.add_argument("lce_site_fname", default="./input/lce_site.json", type=str)
    kmc_parser.add_argument(
        "structure_file",
        default="./input/EntryWithCollCode15546_Na4Zr2Si3O12_573K.cif",
        type=str,
    )
    kmc_parser.add_argument("event_file", default="./input/events.json", type=str)
    kmc_parser.add_argument(
        "initial_state_file", default="./input/initial_state.json", type=str
    )

    # cell
    kmc_parser.add_argument("site_mapping", default="{'Na': ['Na', 'X'], 'Zr': 'Zr', 'Si': ['Si', 'P'], 'O': 'O'}", type=str)
    kmc_parser.add_argument("supercell_shape", default="2,1,1")
    kmc_parser.add_argument(
        "convert_to_primitive_cell", choices=["yes", "no"], default="yes"
    )

    # simulation condition
    kmc_parser.add_argument("attempt_frequency", default=5000000000000, type=float)
    kmc_parser.add_argument("kmc_passes", default=100, type=int)
    kmc_parser.add_argument("temperature", default=298, type=int)
    kmc_parser.add_argument("mobile_ion_charge", default=1.0, type=float)
    kmc_parser.add_argument("dimension", default=3, type=int)

    # random
    kmc_parser.add_argument("--random_seed", default=12345, type=int)

    # no need to change?
    kmc_parser.add_argument("--structure_idx", default=1, type=int)
    kmc_parser.add_argument("--comp", default=1, type=int)
    kmc_parser.add_argument("equilibration_passes", default=1, type=int)

    return parser


def _fitted_lce(model_file: Path, parameters_file: Path, target: str) -> LocalClusterExpansion:
    """A ``LocalClusterExpansion`` file with the coefficients of a fitting-results file."""
    model = LocalClusterExpansion.from_file(model_file)
    model.target = target
    model.set_parameters(LCEParameters.from_file(parameters_file))
    return model


def run_command(args: argparse.Namespace) -> None:
    """Run one GUI command from its parsed arguments."""
    if hasattr(args, "convert_to_primitive_cell"):
        args.convert_to_primitive_cell = args.convert_to_primitive_cell == "yes"

    if args.command == "LocalClusterExpansion":
        args.site_mapping = ast.literal_eval(args.site_mapping)
        cluster_cutoffs = {
            2: float(args.cutoff_for_pair_cluster),
            3: float(args.cutoff_for_triplet_cluster),
            4: float(args.cutoff_for_quadruplet_cluster),
        }
        print((vars(args)))
        template_structure = load_labeled_structure_from_cif(
            args.prim_cif_name,
            primitive=args.convert_to_primitive_cell,
        )
        center = _resolve_center_index(
            template_structure,
            args.mobile_ion_specie_identifier,
        )
        local_lattice_structure = LocalLatticeStructure(
            template_structure=template_structure,
            center=center,
            cutoff=float(args.cutoff_region),
            site_mapping=args.site_mapping,
        )
        a = LocalClusterExpansion.build(local_lattice_structure, cluster_cutoffs=cluster_cutoffs)
        a.to(args.local_cluster_expansion_json)

    if args.command == "GenerateEvents":
        np.set_printoptions(precision=2)
        args.site_mapping = ast.literal_eval(args.site_mapping)
        tmp_local_env_cutoff_dict = {}

        for cutoff in args.local_env_cutoff_dict.split(";"):
            cutoff = cutoff.split(",")
            tmp_local_env_cutoff_dict[(str(cutoff[0]), str(cutoff[1]))] = float(
                cutoff[2]
            )

        args.local_env_cutoff_dict = tmp_local_env_cutoff_dict

        # supercell
        args.supercell_shape = [int(scale) for scale in args.supercell_shape.split(",")]

        # fanme_path
        args.event_fname = str(Path(args.events_output_dir).expanduser() / args.event_fname)

        if isinstance(args.find_nearest_if_fail, str):
            args.find_nearest_if_fail = args.find_nearest_if_fail.lower() in {
                "1",
                "true",
                "yes",
                "y",
            }

        print((vars(args)))

        generator = EventGenerator()
        generator.generate_events(
            structure_file=args.prim_cif_name,
            convert_to_primitive_cell=args.convert_to_primitive_cell,
            local_env_cutoff_dict=args.local_env_cutoff_dict,
            mobile_ion_identifiers=(
                args.mobile_ion_specie_identifier,
                args.mobile_ion_specie_2_identifier,
            ),
            site_mapping=args.site_mapping,
            distance_matrix_rtol=args.distance_matrix_rtol,
            distance_matrix_atol=args.distance_matrix_atol,
            find_nearest_if_fail=args.find_nearest_if_fail,
            export_local_env_structure=args.export_local_env_structure,
            supercell_shape=args.supercell_shape,
            event_file=args.event_fname,
        )

    if args.command == "KMCSimulation":
        work_dir = Path(args.work_dir).expanduser()
        supercell_shape = [int(scale) for scale in args.supercell_shape.split(",")]
        lattice = LatticeStructure.from_cif(
            work_dir / args.structure_file,
            site_mapping=ast.literal_eval(args.site_mapping),
            primitive=args.convert_to_primitive_cell,
        )
        lattice.make_supercell(supercell_shape)
        model = LCEBarrierModel(
            kra_model=_fitted_lce(work_dir / args.model_file, work_dir / args.fitting_results, "kra"),
            delta_e_model=_fitted_lce(
                work_dir / args.lce_site_fname, work_dir / args.fitting_results_site, "delta_e"
            ),
        )
        simulation = Simulation(
            lattice,
            events=work_dir / args.event_file,
            model=model,
            occupation=work_dir / args.initial_state_file,
            temperature=args.temperature,
            attempt_frequency=args.attempt_frequency,
            equilibration_passes=args.equilibration_passes,
            kmc_passes=args.kmc_passes,
            random_seed=args.random_seed,
            mobile_charge=args.mobile_ion_charge,
            dimension=args.dimension,
            name="KMCSimulation",
        )
        output = work_dir / "kmc_results.h5"
        results = simulation.run(output=output)
        print(f"Conductivity: {results.conductivity:.4g} +/- {results.conductivity_error:.2g} mS/cm")
        print(f"Results written to {output}")

    if args.command == "fitLCEmodel":
        work_dir = Path(args.work_dir).expanduser()
        parameters, y_pred, y_true = LocalClusterExpansion().fit_correlations(
            np.loadtxt(work_dir / args.corr_fname),
            np.loadtxt(work_dir / args.ekra_fname),
            weights=np.loadtxt(work_dir / args.weight_fname),
            alpha=args.alpha,
            max_iter=args.max_iter,
        )
        np.savetxt(work_dir / args.keci_fname, parameters.keci, fmt="%.8f")
        parameters.to(work_dir / args.fit_results_fname)
        print(f"RMSE {parameters.rmse:.2f} meV, LOOCV {parameters.loocv:.2f} meV")
        print("fitted:", y_pred)
        print("target:", y_true)

if __name__ == "__main__":
    main()
