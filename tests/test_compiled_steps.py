"""Compiled KMC steps must give the same results as the Python steps."""

import math
from pathlib import Path

import numpy as np
import pytest

import kmcpy
from kmcpy.simulator.compiled_steps import CompiledSteps
from kmcpy.simulator.rate_sums import build_rate_tree, select_from_rate_tree, update_rate_tree
from kmcpy.simulator.config import RuntimeConfig
from kmcpy.simulator.kmc import KMC
from kmcpy.structure import Occupation

FILES = Path(__file__).parent / "files"
CIF = FILES / "EntryWithCollCode15546_Na4Zr2Si3O12_573K.cif"
SITE_MAPPING = {"Na": ["Na", "X"], "Zr": "Zr", "Si": ["Si", "P"], "O": "O"}
EVENTS = dict(cutoffs={("Na+", "Na+"): 4.0, ("Na+", "Si4+"): 4.0}, site="Na1")


@pytest.fixture(scope="module")
def lattice():
    return kmcpy.LatticeStructure.from_cif(CIF, SITE_MAPPING, primitive=True).make_supercell((2, 2, 1))


def _simulation(lattice, model=None, fractions=None, **settings):
    simulation = kmcpy.Simulation(
        lattice,
        events=kmcpy.HopEvents(**EVENTS),
        model=model or FILES / "input" / "model.json",
        state=Occupation.random(lattice, fractions or {"Na": 0.75}, seed=2),
        temperature=573,
        attempt_frequency=5e12,
        equilibration_passes=2,
        kmc_passes=6,
        random_seed=11,
        **settings,
    )
    return simulation


def _run(simulation, tmp_path, compiled, monkeypatch, built=None):
    if not compiled:
        monkeypatch.setattr(CompiledSteps, "for_kmc", classmethod(lambda cls, kmc: None))
    kmc = simulation.build()
    if built is not None:
        built["kmc"] = kmc
    tracker = kmc.run(output_dir=tmp_path)
    monkeypatch.undo()
    return kmc, tracker


def _swap_two_ions(built):
    """Callback that relabels ions 0 and 1 in the running tracker (same physics, stale site index)."""
    def swap(state, step, time):
        tracker = built["kmc"]._active_tracker
        for values in (tracker.mobile_ion_specie_locations, tracker.displacement, tracker.hop_counter):
            values[[0, 1]] = values[[1, 0]]
    return swap


@pytest.mark.integration
@pytest.mark.parametrize("rate_sum", ["tree", "sequential"])
@pytest.mark.parametrize("sampling", ["uneven", "every_step", "relabelled_ions"])
def test_compiled_steps_match_python_steps(lattice, tmp_path, monkeypatch, rate_sum, sampling):
    built = {}

    def record(simulation):
        if sampling == "every_step":
            return simulation
        # Uneven step and time intervals make the compiled steps stop mid-pass.
        simulation.attach(lambda state, step, time: list(state.occupations), interval=7, name="occ")
        simulation.attach(lambda state, step, time: (step, time), time_interval=2e-10, name="clock")
        if sampling == "relabelled_ions":
            # Both step paths must notice the stale ion-at-site index and rebuild it.
            simulation.attach(_swap_two_ions(built), interval=5, name="swap", store=False)
        return simulation

    results = []
    for compiled in (False, True):
        # Sampling every step makes every stretch one step: those run in Python.
        every_step = {"property_sampling_interval": 1} if sampling == "every_step" else {}
        simulation = record(_simulation(lattice, rate_sum=rate_sum, **every_step))
        kmc, tracker = _run(simulation, tmp_path / str(compiled), compiled, monkeypatch, built)
        results.append((kmc, tracker))
    (python_kmc, python_tracker), (compiled_kmc, compiled_tracker) = results

    assert CompiledSteps.for_kmc(compiled_kmc) is not None
    assert python_kmc.simulation_state.step == compiled_kmc.simulation_state.step
    assert python_kmc.simulation_state.time == compiled_kmc.simulation_state.time
    assert python_kmc.simulation_state.occupations == compiled_kmc.simulation_state.occupations
    np.testing.assert_array_equal(python_kmc.prob_list, compiled_kmc.prob_list)
    assert compiled_kmc.rate_sums.mode == rate_sum
    np.testing.assert_array_equal(python_kmc.rate_sums.tree, compiled_kmc.rate_sums.tree)
    np.testing.assert_array_equal(python_kmc.rate_sums.cumulative, compiled_kmc.rate_sums.cumulative)
    assert python_kmc.rng.random() == compiled_kmc.rng.random()
    np.testing.assert_array_equal(python_tracker.displacement, compiled_tracker.displacement)
    np.testing.assert_array_equal(python_tracker.hop_counter, compiled_tracker.hop_counter)
    np.testing.assert_array_equal(
        python_tracker.mobile_ion_specie_locations, compiled_tracker.mobile_ion_specie_locations
    )
    assert python_tracker.results == compiled_tracker.results
    assert python_tracker.get_property_records() == compiled_tracker.get_property_records()
    if sampling != "every_step":
        assert len(compiled_tracker.get_property_records("clock")) > 1


@pytest.mark.integration
def test_compiled_steps_raise_when_no_event_can_happen(lattice, tmp_path):
    kmc = _simulation(lattice, fractions={"Na": 0.0}).build()
    assert CompiledSteps.for_kmc(kmc) is not None
    with pytest.raises(RuntimeError, match="No event can happen"):
        kmc.run(output_dir=tmp_path)


@pytest.mark.integration
def test_kernels_without_cached_steps_give_the_same_results(lattice, tmp_path, monkeypatch):
    from kmcpy.simulator import compiled_steps

    runs = []
    for cached_steps in (compiled_steps.CACHED_STEPS, {}):
        monkeypatch.setattr(compiled_steps, "CACHED_STEPS", cached_steps)
        kmc = _simulation(lattice).build()
        tracker = kmc.run(output_dir=tmp_path / str(len(runs)))
        runs.append((kmc, tracker))
    (cached_kmc, cached_tracker), (generic_kmc, generic_tracker) = runs
    assert cached_kmc.simulation_state.occupations == generic_kmc.simulation_state.occupations
    assert cached_kmc.simulation_state.time == generic_kmc.simulation_state.time
    np.testing.assert_array_equal(cached_kmc.prob_list, generic_kmc.prob_list)
    np.testing.assert_array_equal(cached_tracker.displacement, generic_tracker.displacement)


CACHE_CHECK = """
import sys
from pathlib import Path
import kmcpy
from kmcpy.simulator.compiled_steps import run_composite_lce_steps
from kmcpy.structure import Occupation
files = Path(sys.argv[1])
lattice = kmcpy.LatticeStructure.from_cif(
    files / "EntryWithCollCode15546_Na4Zr2Si3O12_573K.cif",
    {"Na": ["Na", "X"], "Si": ["Si", "P"]}, primitive=True).make_supercell((2, 1, 1))
kmcpy.Simulation(
    lattice, events=kmcpy.HopEvents(cutoffs={("Na+", "Na+"): 4.0, ("Na+", "Si4+"): 4.0}, site="Na1"),
    model=files / "input" / "model.json", state=Occupation.random(lattice, {"Na": 0.75}, seed=1),
    temperature=573, attempt_frequency=5e12, equilibration_passes=1, kmc_passes=2, random_seed=1,
).build().run(output_dir=sys.argv[2])
stats = run_composite_lce_steps.stats
print(sum(stats.cache_hits.values()), sum(stats.cache_misses.values()))
"""


@pytest.mark.slow
def test_compiled_steps_load_from_the_numba_cache_in_a_new_process(tmp_path):
    import os
    import subprocess
    import sys

    env = dict(os.environ, NUMBA_CACHE_DIR=str(tmp_path / "numba_cache"))
    counts = []
    for run in range(2):
        completed = subprocess.run(
            [sys.executable, "-c", CACHE_CHECK, str(FILES), str(tmp_path / f"run{run}")],
            env=env, capture_output=True, text=True, check=True,
        )
        assert "Cannot cache" not in completed.stderr
        counts.append(tuple(int(value) for value in completed.stdout.split()[-2:]))
    assert counts == [(0, 1), (1, 0)]  # compiled and saved once, then loaded


@pytest.mark.unit
def test_python_steps_for_models_and_subclasses_without_a_kernel(lattice):
    rules = _simulation(lattice, model=kmcpy.LocalBarrierModel.constant_barrier(300.0)).build()
    assert rules._compiled_steps() is None

    kmc = _simulation(lattice).build()
    assert kmc._compiled_steps() is not None

    class CountingKMC(KMC):
        def update(self, event, dt=0.0, event_index=None):
            super().update(event, dt=dt, event_index=event_index)

    kmc.__class__ = CountingKMC
    assert kmc._compiled_steps() is None

    patched = _simulation(lattice).build()
    patched.update = lambda event, dt=0.0, event_index=None: KMC.update(patched, event, dt, event_index)
    assert patched._compiled_steps() is None


@pytest.mark.unit
def test_kmc_needs_a_base_model(lattice):
    class DuckModel:
        def compute_probability(self, event, runtime_config, simulation_state):
            return 1.0

    with pytest.raises(TypeError, match="BaseModel"):
        _simulation(lattice, model=DuckModel()).build()


@pytest.mark.unit
def test_python_steps_for_tracker_subclasses(lattice, tmp_path, monkeypatch):
    import kmcpy.simulator.kmc as kmc_module
    from kmcpy.simulator.tracker import Tracker

    updates = []

    class RecordingTracker(Tracker):
        def update(self, event, dt):
            updates.append(dt)
            super().update(event, dt)

    monkeypatch.setattr(kmc_module, "Tracker", RecordingTracker)
    kmc = _simulation(lattice).build()
    kmc.run(output_dir=tmp_path)
    assert len(updates) == kmc.simulation_state.step - 2 * kmc._mobile_site_count_for_pass()


@pytest.mark.unit
def test_rate_tree_updates_match_a_rebuilt_tree():
    rng = np.random.default_rng(4)
    rates = rng.random(37) * 10.0 ** rng.integers(-5, 13, 37)
    rates[::5] = 0.0
    tree = build_rate_tree(rates)
    assert len(tree) == 2 * 64 and tree[1] == tree[2] + tree[3]
    for _ in range(200):
        changed = rng.choice(37, size=rng.integers(1, 8), replace=False).astype(np.int64)
        rates[changed] = rng.random(len(changed)) * 10.0 ** rng.integers(-5, 13, len(changed))
        rates[changed[::3]] = 0.0
        # Listed events whose rate did not change, and repeated indices.
        listed = np.concatenate([changed, rng.integers(0, 37, 3), changed[:2]]).astype(np.int64)
        update_rate_tree(tree, rates, listed, np.empty(len(listed), dtype=np.int64))
        np.testing.assert_array_equal(tree, build_rate_tree(rates))
    single = build_rate_tree(np.array([2.0]))
    update_rate_tree(single, np.array([5.0]), np.array([0, 0]), np.empty(2, dtype=np.int64))
    assert single.tolist() == [0.0, 5.0]


@pytest.mark.unit
def test_rate_tree_picks_by_share_and_never_a_zero_rate():
    rates = np.array([1.0, 0.0, 2.0, 0.0, 0.0])
    tree = build_rate_tree(rates)
    picks = {target: select_from_rate_tree(tree, target) for target in (0.0, 0.5, 1.0, 2.5, 3.0, 5.0)}
    # Shares: event 0 covers [0, 1), event 2 covers [1, 3); boundaries and
    # targets past the total still land on an event with a nonzero rate.
    assert picks == {0.0: 0, 0.5: 0, 1.0: 2, 2.5: 2, 3.0: 2, 5.0: 2}
    assert select_from_rate_tree(build_rate_tree(np.array([0.0, 0.0, 0.0, 4.0])), 0.0) == 3
    assert select_from_rate_tree(build_rate_tree(np.array([7.0])), 3.0) == 0


@pytest.mark.unit
def test_rate_sum_must_be_a_known_mode():
    assert RuntimeConfig().rate_sum == "tree"
    with pytest.raises(ValueError, match="rate_sum"):
        RuntimeConfig(rate_sum="pairwise")


@pytest.mark.unit
def test_sequential_picks_follow_kmcpy_03():
    from kmcpy.simulator.rate_sums import RateSums

    rng = np.random.default_rng(7)
    for _ in range(200):
        rates = rng.random(23) * 10.0 ** rng.integers(-3, 13, 23)
        rates[rng.integers(0, 23, 4)] = 0.0
        sums = RateSums(rates, "sequential")
        seed = int(rng.integers(1 << 30))
        index, dt = sums.pick(np.random.default_rng(seed))
        # kMCpy 0.3: normalized cumulative sums, then the log of the second
        # draw (np.log inside numba, i.e. the C library log, like math.log).
        reference = np.random.default_rng(seed)
        cumulative = np.cumsum(rates)
        expected = np.searchsorted(cumulative / cumulative[-1], reference.random(), side="right")
        assert index == expected
        assert dt == (-1.0 / cumulative[-1]) * math.log(reference.random())
