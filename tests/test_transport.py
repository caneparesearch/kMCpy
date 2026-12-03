"""Transport functions, estimators and the block records of a run."""

from pathlib import Path

import numpy as np
import pytest

import kmcpy
from kmcpy.simulator.transport import (
    TRANSPORT_ESTIMATORS,
    TransportEstimate,
    TransportSystem,
    conductivity,
    correlation_factor,
    estimate_from_sums,
    jump_diffusivity,
    register_transport_estimator,
    tracer_diffusivity,
)
from kmcpy.simulator import SimulationSettings
from kmcpy.structure import Occupation
from kmcpy.units import ANGSTROM_SQUARED_TO_CM_SQUARED, BOLTZMANN_CONSTANT_MEV_PER_K, CONDUCTIVITY_MS_PER_CM_FACTOR

FILES = Path(__file__).parent / "files"
CIF = FILES / "EntryWithCollCode15546_Na4Zr2Si3O12_573K.cif"
SYSTEM = TransportSystem(n_ions=4, volume=100.0, charge=1.0, temperature=500.0, dimension=3)


@pytest.mark.unit
def test_transport_functions():
    assert jump_diffusivity(24.0, 2.0, n_ions=2, dimension=3) == pytest.approx(1.0 * ANGSTROM_SQUARED_TO_CM_SQUARED)
    assert tracer_diffusivity(12.0, 1.0, n_ions=2, dimension=3) == pytest.approx(1.0 * ANGSTROM_SQUARED_TO_CM_SQUARED)
    assert np.isnan(jump_diffusivity(1.0, 0.0, n_ions=1))
    expected = 2e-5 * (4 / 100.0) * 4.0 / (BOLTZMANN_CONSTANT_MEV_PER_K * 500.0) * CONDUCTIVITY_MS_PER_CM_FACTOR
    assert conductivity(2e-5, n_ions=4, volume=100.0, charge=2.0, temperature=500.0) == pytest.approx(expected)
    assert correlation_factor(4.0, 10.0) == pytest.approx(0.4)
    assert np.isnan(correlation_factor(0.0, 0.0))
    np.testing.assert_allclose(jump_diffusivity(np.array([6.0, 12.0]), np.array([1.0, 1.0]), 1, 3),
                               np.array([1.0, 2.0]) * ANGSTROM_SQUARED_TO_CM_SQUARED)


@pytest.mark.unit
def test_estimate_from_sums_is_a_ratio_of_sums_with_jackknife_errors():
    dR2 = np.array([10.0, 30.0, 20.0, 40.0])
    dr2 = np.array([12.0, 14.0, 10.0, 16.0])
    hops = np.array([30.0, 28.0, 32.0, 30.0])
    dt = np.array([1.0, 1.5, 1.0, 0.5])
    estimate = estimate_from_sums(SYSTEM, dR2, dr2, hops, dt, "test")

    assert estimate.samples == 4 and estimate.estimator == "test"
    assert estimate.jump_diffusivity == pytest.approx(jump_diffusivity(dR2.sum(), dt.sum(), 4, 3))
    assert estimate.havens_ratio == pytest.approx(dr2.sum() / dR2.sum())
    assert estimate.correlation_factor == pytest.approx(dr2.sum() / hops.sum())
    # Jackknife by hand for the jump diffusivity.
    replicas = np.array([jump_diffusivity(dR2.sum() - dR2[i], dt.sum() - dt[i], 4, 3) for i in range(4)])
    expected = np.sqrt(3 / 4 * np.sum((replicas - replicas.mean()) ** 2))
    assert estimate.jump_diffusivity_error == pytest.approx(expected)
    assert estimate.conductivity_error / estimate.conductivity == pytest.approx(
        estimate.jump_diffusivity_error / estimate.jump_diffusivity
    )
    # One piece: values without errors.
    single = estimate_from_sums(SYSTEM, dR2[:1], dr2[:1], hops[:1], dt[:1], "test")
    assert np.isfinite(single.jump_diffusivity) and np.isnan(single.jump_diffusivity_error)


@pytest.mark.unit
def test_registering_an_estimator():
    def constant(results):
        return estimate_from_sums(SYSTEM, [1.0], [1.0], [1.0], [1.0], "constant")

    try:
        register_transport_estimator("constant")(constant)
        with pytest.raises(ValueError, match="already registered"):
            register_transport_estimator("constant")(lambda results: None)
        settings = SimulationSettings(temperature=300, kmc_passes=1, transport_estimator="constant")
        assert settings.transport_estimator == "constant"
    finally:
        TRANSPORT_ESTIMATORS.pop("constant", None)
    with pytest.raises(ValueError, match="transport_estimator must be one of"):
        SimulationSettings(temperature=300, kmc_passes=1, transport_estimator="constant")


@pytest.mark.integration
def test_blocks_add_up_to_the_whole_run(tmp_path):
    lattice = kmcpy.LatticeStructure.from_cif(CIF, {"Na": ["Na", "X"], "Si": ["Si", "P"]}, primitive=True)
    lattice.make_supercell((2, 2, 1))
    simulation = kmcpy.Simulation(
        lattice,
        events=kmcpy.HopEvents(cutoff=4.0, site="Na1"),
        model=kmcpy.RuleBarrierModel.constant_barrier(300.0),
        occupation=Occupation.random(lattice, {"Na": 0.75}, seed=1),
        temperature=573.0,
        equilibration_passes=2,
        kmc_passes=23,
        n_blocks=5,
        random_seed=4,
    )
    results = simulation.run(output=tmp_path / "run.h5")
    blocks = results.blocks

    assert len(blocks) == 5
    np.testing.assert_array_equal(blocks["start_time"].iloc[1:].to_numpy(), blocks["end_time"].iloc[:-1].to_numpy())
    assert blocks["end_time"].iloc[-1] == results.final_time
    assert blocks["end_step"].iloc[-1] == results.final_step
    total = blocks[["total_displacement_x", "total_displacement_y", "total_displacement_z"]].sum().to_numpy()
    np.testing.assert_allclose(total, results.final_displacement.sum(axis=0), atol=1e-9)
    np.testing.assert_allclose(
        total, results.series[["total_displacement_x", "total_displacement_y", "total_displacement_z"]].iloc[-1],
        atol=1e-9,
    )
    # The "start" estimator is the last sample of the series.
    start = results.transport("start")
    assert start.jump_diffusivity == results.series["jump_diffusivity"].iloc[-1]
    assert np.isnan(start.jump_diffusivity_error)
    # Default: blocks, with errors; the same after reading the file back.
    estimate = results.transport()
    assert isinstance(estimate, TransportEstimate) and estimate.estimator == "blocks" and estimate.samples == 5
    assert results.havens_ratio == estimate.havens_ratio and np.isfinite(results.havens_ratio_error)
    assert results.transport_system.n_ions == len(results.final_displacement)
    again = kmcpy.Results.from_file(tmp_path / "run.h5")
    assert again.blocks.equals(blocks)
    assert again.transport() == estimate
    copy_path = tmp_path / "copy.h5"
    again.to(copy_path)
    assert kmcpy.Results.from_file(copy_path).transport() == estimate
