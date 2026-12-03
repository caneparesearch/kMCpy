"""Simulation.run_seeds and EnsembleResults."""

from pathlib import Path

import numpy as np
import pytest

import kmcpy
from kmcpy.simulator import EnsembleResults
from kmcpy.simulator.transport import estimate_from_sums
from kmcpy.structure import Occupation

FILES = Path(__file__).parent / "files"
CIF = FILES / "EntryWithCollCode15546_Na4Zr2Si3O12_573K.cif"


@pytest.fixture(scope="module")
def lattice():
    lattice = kmcpy.LatticeStructure.from_cif(CIF, {"Na": ["Na", "X"], "Si": ["Si", "P"]}, primitive=True)
    return lattice.make_supercell((2, 2, 1))


def _simulation(lattice, random_seed=99, kmc_passes=12, **settings):
    return kmcpy.Simulation(
        lattice,
        events=kmcpy.HopEvents(cutoff=4.0, site="Na1"),
        model=kmcpy.RuleBarrierModel.constant_barrier(300.0),
        occupation=Occupation.random(lattice, {"Na": 0.75}, seed=1),
        temperature=573.0,
        equilibration_passes=2,
        kmc_passes=kmc_passes,
        n_blocks=4,
        random_seed=random_seed,
        **settings,
    )


@pytest.mark.integration
def test_run_seeds_runs_each_seed_and_combines_runs_as_a_ratio_of_sums(lattice, tmp_path):
    simulation = _simulation(lattice)
    ensemble = simulation.run_seeds([3, 1, 2], output=tmp_path / "runs")

    assert simulation.settings.random_seed == 99  # restored
    assert ensemble.seeds == [3, 1, 2] and len(ensemble) == 3
    assert sorted(path.name for path in (tmp_path / "runs").iterdir()) == [
        "kmc_seed1.h5", "kmc_seed2.h5", "kmc_seed3.h5"
    ]
    # A run of the ensemble is the run with that seed.
    assert ensemble[1].series.equals(_simulation(lattice, random_seed=1).run().series)

    # "runs": one sample per run, |R|^2 summed over runs before dividing.
    sums = []
    for results in ensemble:
        r = results.final_displacement
        sums.append((np.sum(r.sum(axis=0) ** 2), np.sum(r**2), results.final_squared_hop_sum.sum(), results.final_time))
    expected = estimate_from_sums(ensemble.transport_system, *np.array(sums).T, "runs")
    got = ensemble.transport().as_dict()
    for key, value in expected.as_dict().items():
        assert got[key] == (value if isinstance(value, str) else pytest.approx(value, rel=1e-12)), key
    assert ensemble.conductivity == expected.conductivity and np.isfinite(ensemble.conductivity_error)
    assert ensemble.transport().samples == 3

    pooled = ensemble.transport("blocks")
    assert pooled.samples == sum(len(results.blocks) for results in ensemble) == 12
    with pytest.raises(ValueError, match="Unknown ensemble estimator"):
        ensemble.transport("start")

    again = EnsembleResults.from_files(sorted((tmp_path / "runs").iterdir()))
    assert sorted(again.seeds) == [1, 2, 3]
    assert again.transport().conductivity == pytest.approx(expected.conductivity)


@pytest.mark.integration
def test_run_seeds_output_pattern_and_checks(lattice, tmp_path):
    simulation = _simulation(lattice, kmc_passes=2)
    ensemble = simulation.run_seeds([5], output=tmp_path / "nasicon_{seed}.h5")
    assert (tmp_path / "nasicon_5.h5").exists()
    assert np.isnan(ensemble.conductivity_error)  # one run: no error

    with pytest.raises(ValueError, match="different"):
        simulation.run_seeds([1, 1])
    with pytest.raises(ValueError, match="at least one seed"):
        simulation.run_seeds([])

    hotter = _simulation(lattice, kmc_passes=2).run_seeds([5])[0]
    hotter.transport_system = type(hotter.transport_system)(**{**hotter.transport_system.as_dict(), "temperature": 900.0})
    with pytest.raises(ValueError, match="different systems"):
        EnsembleResults([ensemble[0], hotter])
