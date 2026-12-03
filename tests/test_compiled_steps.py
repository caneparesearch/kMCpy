"""Compiled KMC steps must give the same results as the Python steps."""

import math
from pathlib import Path

import numpy as np
import pytest

import kmcpy
from kmcpy.simulator.compiled_steps import CompiledSteps
from kmcpy.simulator.rate_sums import build_rate_tree, select_from_rate_tree, update_rate_tree
from kmcpy.simulator.engine import KMCEngine
from kmcpy.simulator.settings import SimulationSettings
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
        occupation=Occupation.random(lattice, fractions or {"Na": 0.75}, seed=2),
        temperature=573,
        attempt_frequency=5e12,
        equilibration_passes=2,
        kmc_passes=6,
        random_seed=11,
        **settings,
    )
    return simulation


def _run(simulation, output, compiled, monkeypatch, built=None):
    if not compiled:
        monkeypatch.setattr(CompiledSteps, "for_kmc", classmethod(lambda cls, kmc: None))
    kmc = KMCEngine(simulation)
    if built is not None:
        built["kmc"] = kmc
    results = kmc.run(output=output)
    monkeypatch.undo()
    return kmc, results


def _swap_two_ions(built):
    """Callback that relabels ions 0 and 1 in the running tracker (same physics, stale site index)."""
    def swap(state, step, time):
        tracker = built["kmc"]._active_tracker
        for values in (tracker.mobile_ion_specie_locations, tracker.displacement, tracker.hop_counter):
            values[[0, 1]] = values[[1, 0]]
    return swap


def _assert_same_properties(first, second):
    assert first.keys() == second.keys()
    for name in first:
        assert [(r["step"], r["time"]) for r in first[name]] == [(r["step"], r["time"]) for r in second[name]]
        for a, b in zip(first[name], second[name]):
            np.testing.assert_array_equal(a["value"], b["value"])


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

    runs = []
    for compiled in (False, True):
        # Sampling every step makes every stretch one step: those run in Python.
        every_step = {"property_sampling_interval": 1} if sampling == "every_step" else {}
        simulation = record(
            _simulation(
                lattice, rate_sum=rate_sum, trajectory_keyframe_interval=13, trajectory_events=True, **every_step
            )
        )
        runs.append(_run(simulation, tmp_path / f"{compiled}.h5", compiled, monkeypatch, built))
    (python_kmc, python_results), (compiled_kmc, compiled_results) = runs
    python_tracker, compiled_tracker = python_kmc._active_tracker, compiled_kmc._active_tracker

    assert CompiledSteps.for_kmc(compiled_kmc) is not None
    assert python_kmc.state.step == compiled_kmc.state.step
    assert python_kmc.state.time == compiled_kmc.state.time
    assert python_kmc.state.occupations.tolist() == compiled_kmc.state.occupations.tolist()
    np.testing.assert_array_equal(python_kmc.prob_list, compiled_kmc.prob_list)
    assert compiled_kmc.rate_sums.mode == rate_sum
    np.testing.assert_array_equal(python_kmc.rate_sums.tree, compiled_kmc.rate_sums.tree)
    np.testing.assert_array_equal(python_kmc.rate_sums.cumulative, compiled_kmc.rate_sums.cumulative)
    assert python_kmc.rng.random() == compiled_kmc.rng.random()
    np.testing.assert_array_equal(python_results.final_displacement, compiled_results.final_displacement)
    np.testing.assert_array_equal(python_results.final_hop_counter, compiled_results.final_hop_counter)
    np.testing.assert_array_equal(
        python_tracker.mobile_ion_specie_locations, compiled_tracker.mobile_ion_specie_locations
    )
    np.testing.assert_array_equal(python_tracker.squared_hop_sum, compiled_tracker.squared_hop_sum)
    assert python_results.series.equals(compiled_results.series)
    _assert_same_properties(python_results.properties, compiled_results.properties)
    if sampling != "every_step":
        assert len(compiled_results.properties["clock"]) > 1

    # Both paths log the same events and keyframes, in memory and in the file.
    for results in (compiled_results, kmcpy.Results.from_file(tmp_path / "True.h5")):
        trajectory, reference = results.trajectory, python_results.trajectory
        np.testing.assert_array_equal(trajectory.events, reference.events)
        np.testing.assert_array_equal(trajectory.times, reference.times)
        np.testing.assert_array_equal(trajectory.keyframe_steps, reference.keyframe_steps)
        assert trajectory.occupation_at(trajectory.last_step) == compiled_results.final_occupation
    assert len(reference.events) == compiled_kmc.settings.kmc_passes * compiled_kmc.pass_length()


@pytest.mark.integration
@pytest.mark.parametrize("shared_space", [False, True])
def test_lce_rates_are_identical_on_every_correlation_path(lattice, monkeypatch, shared_space):
    """Shared or separate correlations, bit masks or gathered site values, with or without the rate table."""
    import kmcpy.models.lce_batch_rates as batch_module
    import kmcpy.models.local_cluster_expansion as lce_module
    from kmcpy.models.lce_kernels import NO_CLUSTER_MASKS

    model = kmcpy.LCEBarrierModel.from_file(FILES / "input" / "model.json")
    if shared_space:
        # A ΔE part on the KRA cluster space: one correlation vector serves both.
        kra = model.kra_model
        model.delta_e_model = lce_module.LocalClusterExpansion(kra.cluster_space, target="delta_e")
        model.delta_e_model.keci = np.random.default_rng(3).normal(0.0, 20.0, len(kra.keci))
        model.delta_e_model.empty_cluster = 0.0
    kmc = KMCEngine(_simulation(lattice, model=model, fractions={"Na": 0.75, "P": 0.5}))
    batch = kmc.model._batch_rates
    events = np.arange(len(kmc.prob_list))

    def rates(table=True):
        batch._inputs_key = None
        env_length = batch.env_length
        if not table:
            batch.env_length = None
        try:
            return batch.compute(event_indices=events, settings=kmc.settings, state=kmc.state)
        finally:
            batch.env_length = env_length

    arguments = batch._kernel_arguments(kmc.settings)
    assert arguments[10] is shared_space  # shared_correlations
    assert len(arguments[6]) > 0  # kra cluster masks: binary sites
    reference = rates(table=False)
    assert np.all(np.isfinite(reference)) and len(np.unique(reference)) > 2
    np.testing.assert_array_equal(rates(), reference)
    np.testing.assert_array_equal(kmc.prob_list, reference)
    python_rates = super(kmcpy.LCEBarrierModel, kmc.model).compute_rates(
        events=kmc.event_lib.events, event_indices=events, settings=kmc.settings, state=kmc.state
    )
    np.testing.assert_array_equal(python_rates, reference)
    monkeypatch.setattr(batch_module, "_same_correlations", lambda a, b: False)
    np.testing.assert_array_equal(rates(table=False), reference)
    monkeypatch.setattr(lce_module, "binary_cluster_masks", lambda *args: NO_CLUSTER_MASKS)
    np.testing.assert_array_equal(rates(table=False), reference)
    monkeypatch.undo()
    np.testing.assert_array_equal(rates(table=False), reference)


@pytest.mark.integration
def test_compiled_steps_raise_when_no_event_can_happen(lattice, tmp_path):
    kmc = KMCEngine(_simulation(lattice, fractions={"Na": 0.0}))
    assert CompiledSteps.for_kmc(kmc) is not None
    with pytest.raises(RuntimeError, match="No event can happen"):
        kmc.run()


@pytest.mark.integration
def test_kernels_without_cached_steps_give_the_same_results(lattice, tmp_path, monkeypatch):
    from kmcpy.simulator import compiled_steps

    runs = []
    for cached_steps in (compiled_steps.CACHED_STEPS, {}):
        monkeypatch.setattr(compiled_steps, "CACHED_STEPS", cached_steps)
        kmc = KMCEngine(_simulation(lattice))
        runs.append((kmc, kmc.run()))
    (cached_kmc, cached_results), (generic_kmc, generic_results) = runs
    assert cached_kmc.state.occupations.tolist() == generic_kmc.state.occupations.tolist()
    assert cached_kmc.state.time == generic_kmc.state.time
    np.testing.assert_array_equal(cached_kmc.prob_list, generic_kmc.prob_list)
    np.testing.assert_array_equal(cached_results.final_displacement, generic_results.final_displacement)


CACHE_CHECK = """
import sys
from pathlib import Path
import kmcpy
from kmcpy.simulator.compiled_steps import run_lce_barrier_steps
from kmcpy.structure import Occupation
files = Path(sys.argv[1])
lattice = kmcpy.LatticeStructure.from_cif(
    files / "EntryWithCollCode15546_Na4Zr2Si3O12_573K.cif",
    {"Na": ["Na", "X"], "Si": ["Si", "P"]}, primitive=True).make_supercell((2, 1, 1))
kmcpy.Simulation(
    lattice, events=kmcpy.HopEvents(cutoffs={("Na+", "Na+"): 4.0, ("Na+", "Si4+"): 4.0}, site="Na1"),
    model=files / "input" / "model.json", occupation=Occupation.random(lattice, {"Na": 0.75}, seed=1),
    temperature=573, attempt_frequency=5e12, equilibration_passes=1, kmc_passes=2, random_seed=1,
).run(output=sys.argv[2])
stats = run_lce_barrier_steps.stats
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
            [sys.executable, "-c", CACHE_CHECK, str(FILES), str(tmp_path / f"run{run}.h5")],
            env=env, capture_output=True, text=True, check=True,
        )
        assert "Cannot cache" not in completed.stderr
        counts.append(tuple(int(value) for value in completed.stdout.split()[-2:]))
    assert counts == [(0, 1), (1, 0)]  # compiled and saved once, then loaded


@pytest.mark.unit
def test_python_steps_for_models_and_subclasses_without_a_kernel(lattice):
    class OwnRules(kmcpy.RuleBarrierModel):
        """A subclass may change how barriers are found: its steps run in Python."""

    rules = KMCEngine(_simulation(lattice, model=OwnRules(default_barrier=300.0)))
    assert rules.compiled_steps() is None
    assert KMCEngine(_simulation(lattice, model=kmcpy.RuleBarrierModel.constant_barrier(300.0))).compiled_steps() is not None

    kmc = KMCEngine(_simulation(lattice))
    assert kmc.compiled_steps() is not None

    class CountingEngine(KMCEngine):
        def update(self, event_index, dt=0.0):
            super().update(event_index, dt=dt)

    kmc.__class__ = CountingEngine
    assert kmc.compiled_steps() is None

    patched = KMCEngine(_simulation(lattice))
    patched.update = lambda event_index, dt=0.0: KMCEngine.update(patched, event_index, dt)
    assert patched.compiled_steps() is None


@pytest.mark.unit
def test_kmc_needs_a_rate_model(lattice):
    class DuckModel:
        def compute_rate(self, event, settings, state):
            return 1.0

    with pytest.raises(TypeError, match="RateModel"):
        KMCEngine(_simulation(lattice, model=DuckModel()))


@pytest.mark.unit
def test_python_steps_for_tracker_subclasses(lattice, tmp_path, monkeypatch):
    import kmcpy.simulator.engine as engine_module
    from kmcpy.simulator.tracker import Tracker

    updates = []

    class RecordingTracker(Tracker):
        def update(self, event, dt, *args):
            updates.append(dt)
            super().update(event, dt, *args)

    monkeypatch.setattr(engine_module, "Tracker", RecordingTracker)
    kmc = KMCEngine(_simulation(lattice))
    kmc.run()
    assert len(updates) == kmc.state.step - 2 * kmc.pass_length()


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
    assert SimulationSettings(temperature=300.0, kmc_passes=1).rate_sum == "tree"
    with pytest.raises(ValueError, match="rate_sum"):
        SimulationSettings(temperature=300.0, kmc_passes=1, rate_sum="pairwise")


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


@pytest.mark.integration
def test_in_memory_keyframes_match_the_file(lattice, tmp_path, monkeypatch):
    # Keyframes kept in memory must be copies, not views of the running occupation array.
    runs = []
    for output in (None, tmp_path / "run.h5"):
        simulation = _simulation(lattice, trajectory_keyframe_interval=13)
        runs.append(_run(simulation, output, True, monkeypatch)[1].trajectory)
    memory, stored = runs
    np.testing.assert_array_equal(memory.keyframe_steps, stored.keyframe_steps)
    occupations = [memory.occupation_at(step) for step in memory.keyframe_steps.tolist()]
    assert len(occupations) > 2 and occupations[0] != occupations[-1]
    for step, occupation in zip(stored.keyframe_steps.tolist(), occupations):
        assert stored.occupation_at(step) == occupation
