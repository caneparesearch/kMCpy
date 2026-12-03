"""Seeded NASICON runs must reproduce stored reference results exactly.

This is the guard for the 0.5 refactor: renames and restructuring must not
change any number. Integers (occupations, hop counters, steps) must match
exactly and floats bit for bit. A change that is meant to alter results
(for example a new estimator) regenerates the affected reference on purpose:

    KMCPY_REGENERATE_REGRESSION=1 uv run --extra dev pytest tests/test_regression_nasicon.py

Only ``_run_case`` touches the public API, so API changes are made there.
"""

import os
from pathlib import Path

import numpy as np
import pytest

import kmcpy
from kmcpy.simulator.compiled_steps import CompiledSteps
from kmcpy.simulator.engine import KMCEngine
from kmcpy.structure import Occupation

FILES = Path(__file__).parent / "files"
CIF = FILES / "EntryWithCollCode15546_Na4Zr2Si3O12_573K.cif"
REFERENCE = FILES / "regression" / "nasicon_reference.npz"
REGENERATE = os.environ.get("KMCPY_REGENERATE_REGRESSION") == "1"

SITE_MAPPING = {"Na": ["Na", "X"], "Si": ["Si", "P"]}
EVENTS = dict(cutoffs={("Na+", "Na+"): 4.0, ("Na+", "Si4+"): 4.0}, site="Na1")

# Quantities whose definition is planned to change in 0.5 (D21, D22) are kept
# apart, so the rest stays a strict guard when they are regenerated.
SERIES = (
    "time", "msd", "jump_diffusivity", "tracer_diffusivity", "conductivity",
    "total_displacement_x", "total_displacement_y", "total_displacement_z",
)
SERIES_TO_REDEFINE = ("havens_ratio", "correlation_factor")

# name -> (model, rate_sum, compiled steps)
CASES = {
    "lce_tree_compiled": ("lce", "tree", True),
    "lce_tree_python": ("lce", "tree", False),
    "lce_sequential": ("lce", "sequential", True),
    "constant_barrier": ("constant", "tree", False),
}
# Compiled and Python steps must give identical results, so they share a reference.
REFERENCE_NAME = {"lce_tree_python": "lce_tree_compiled"}


@pytest.fixture(scope="module")
def lattice():
    return kmcpy.LatticeStructure.from_cif(CIF, SITE_MAPPING, primitive=True).make_supercell((2, 2, 1))


def _run_case(lattice, model_name, rate_sum, compiled, output_dir, monkeypatch):
    """Run one seeded case and return its results as plain arrays."""
    model = (
        FILES / "input" / "model.json"
        if model_name == "lce"
        else kmcpy.RuleBarrierModel.constant_barrier(300.0)
    )
    simulation = kmcpy.Simulation(
        lattice,
        events=kmcpy.HopEvents(**EVENTS),
        model=model,
        occupation=Occupation.random(lattice, {"Na": 0.75}, seed=7),
        temperature=573.0,
        attempt_frequency=5e12,
        equilibration_passes=5,
        kmc_passes=30,
        random_seed=12345,
        rate_sum=rate_sum,
        name="regression",
    )
    engine = KMCEngine(simulation)
    initial_rates = np.array(engine.prob_list, dtype=np.float64)
    if not compiled:
        monkeypatch.setattr(CompiledSteps, "for_kmc", classmethod(lambda cls, kmc: None))
    results = engine.run(output=output_dir / "regression.h5")
    monkeypatch.undo()

    state = engine.state
    data = {
        "initial_rates": initial_rates,
        "final_rates": np.array(engine.prob_list, dtype=np.float64),
        "final_occupation": np.array(state.occupations, dtype=np.int64),
        "final_time": np.array([state.time], dtype=np.float64),
        "final_step": np.array([state.step], dtype=np.int64),
        "displacement": np.array(results.final_displacement, dtype=np.float64),
        "hop_counter": np.array(results.final_hop_counter, dtype=np.int64),
    }
    for name in SERIES + SERIES_TO_REDEFINE:
        data[f"series_{name}"] = np.array(results.series[name], dtype=np.float64)
    for name, values in results.blocks.items():
        data[f"block_{name}"] = values.to_numpy(dtype=np.float64)
    return data


def _load_reference():
    if not REFERENCE.exists():
        return {}
    with np.load(REFERENCE) as stored:
        return {key: stored[key] for key in stored.files}


@pytest.mark.regression
@pytest.mark.parametrize("case", list(CASES))
def test_seeded_run_matches_reference(lattice, case, tmp_path, monkeypatch):
    model_name, rate_sum, compiled = CASES[case]
    data = _run_case(lattice, model_name, rate_sum, compiled, tmp_path, monkeypatch)
    reference_name = REFERENCE_NAME.get(case, case)

    if REGENERATE and reference_name == case:
        stored = _load_reference()
        stored.update({f"{case}/{key}": value for key, value in data.items()})
        REFERENCE.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(REFERENCE, **stored)

    reference = _load_reference()
    keys = [key for key in reference if key.startswith(f"{reference_name}/")]
    if not keys:
        pytest.fail(f"No reference for {reference_name}; regenerate with KMCPY_REGENERATE_REGRESSION=1")
    assert sorted(key.split("/", 1)[1] for key in keys) == sorted(data)
    for key in keys:
        name = key.split("/", 1)[1]
        np.testing.assert_array_equal(data[name], reference[key], err_msg=f"{case}: {name}")
