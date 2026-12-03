"""The GUI commands (``start_kmcpy_gui``), run through the parser without Gooey."""

import ast
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from kmcpy.cli.gui_wrapper import build_parser, run_command
from kmcpy.event import EventLibrary, HopEvents
from kmcpy.models.parameters import LCEParameters
from kmcpy.simulator.results import Results
from kmcpy.structure.lattice_structure import LatticeStructure

FILES = Path(__file__).parent / "files"
CIF = FILES / "EntryWithCollCode15546_Na4Zr2Si3O12_573K.cif"
SITE_MAPPING = "{'Na': ['Na', 'X'], 'Zr': 'Zr', 'Si': ['Si', 'P'], 'O': 'O'}"


def _run(*argv):
    run_command(build_parser().parse_args([str(arg) for arg in argv]))


def test_fit_lce_model_writes_coefficients_and_results(tmp_path):
    for name in ("correlation_matrix.txt", "e_kra.txt", "weight.txt"):
        shutil.copy(FILES / "fitting" / "local_cluster_expansion" / name, tmp_path / name)

    _run("fitLCEmodel", 1.5, 1000000, "e_kra.txt", "keci.txt", "weight.txt",
         "correlation_matrix.txt", "fitting_results.json", tmp_path)

    keci = np.loadtxt(tmp_path / "keci.txt")
    parameters = LCEParameters.from_file(tmp_path / "fitting_results.json")
    assert keci.shape == (np.loadtxt(tmp_path / "correlation_matrix.txt").shape[1],)
    np.testing.assert_allclose(parameters.keci, keci, atol=1e-8)
    assert parameters.rmse > 0


def test_local_cluster_expansion_and_generate_events(tmp_path):
    _run("LocalClusterExpansion", CIF, "yes", "Na1", "Na2", SITE_MAPPING, 4.0, 10, 6, 6, 0,
         tmp_path / "lce.json")
    _run("GenerateEvents", CIF, "yes", "Na1", "Na+,Na+,4.0;Na+,Si4+,4.0", SITE_MAPPING,
         tmp_path, "2,1,1", "WARNING", "events.json")

    assert json.loads((tmp_path / "lce.json").read_text())
    events = EventLibrary.from_file(tmp_path / "events.json")
    lattice = LatticeStructure.from_cif(CIF, ast.literal_eval(SITE_MAPPING), primitive=True).make_supercell((2, 1, 1))
    expected = HopEvents(cutoffs={("Na+", "Na+"): 4.0, ("Na+", "Si4+"): 4.0}, site="Na1").generate(lattice)
    np.testing.assert_array_equal(events.mobile_site_indices, expected.mobile_site_indices)
    np.testing.assert_array_equal(events.local_sites, expected.local_sites)


@pytest.mark.slow
def test_kmc_simulation_runs_the_fitted_lce(tmp_path):
    work = tmp_path / "run"
    shutil.copytree(FILES / "input", work / "input")
    shutil.copy(CIF, work / "input" / CIF.name)

    _run("KMCSimulation", work, "./input/fitting_results.json", "./input/fitting_results_site.json",
         "./input/lce.json", "./input/lce_site.json", f"./input/{CIF.name}", "./input/events.json",
         "./input/initial_state.json", SITE_MAPPING, "2,1,1", "yes",
         5e12, 5, 298, 1.0, 3, 1)

    results = Results.from_file(work / "kmc_results.h5")
    assert results.complete
    assert results.settings.kmc_passes == 5
    assert np.isfinite(results.conductivity)
