"""Tests for caches used on the per-step KMC rate-update path."""

import math

import numpy as np
import pytest

from kmcpy.event import EventLibrary, HopEvent
from kmcpy.models.lce_kernels import (
    NO_CLUSTER_MASKS,
    binary_cluster_masks,
    decorated_correlation,
    event_correlation,
    flatten_cluster_indices,
    typed_nested_indices,
)
from kmcpy.models.local_cluster_expansion import LocalClusterExpansion
from kmcpy.models.local_cluster_space import LocalClusterSpace
from kmcpy.models.external.delta_e import ExternalDeltaEModel
from tests.helpers import make_state


# Ragged orbits, including an empty orbit, to exercise the flat offsets. Plain
# lists are used because numba typed lists cannot represent an empty orbit.
CLUSTER_SITE_INDICES = [
    [[0]],
    [[1], [2], [3]],
    [],
    [[0, 1], [2, 3]],
    [[0, 1, 2]],
]
CLUSTER_BASIS_INDICES = [
    [[0]],
    [[1], [0], [1]],
    [],
    [[0, 1], [1, 0]],
    [[1, 1, 0]],
]


def _reference_decorated_corr(occupation, cluster_site_indices, basis_indices, values):
    corr = []
    for orbit, basis_orbit in zip(cluster_site_indices, basis_indices):
        total = 0.0
        for cluster, basis_cluster in zip(orbit, basis_orbit):
            product = 1.0
            for site, basis_index in zip(cluster, basis_cluster):
                product *= values[site, int(occupation[site]), basis_index]
            total += product
        corr.append(total)
    return np.array(corr)


@pytest.mark.unit
def test_flat_decorated_kernel_matches_nested_reference():
    occupation = np.array([0, 2, 1, 2], dtype=np.int64)
    rng = np.random.default_rng(0)
    site_basis_values = rng.normal(size=(4, 3, 2))
    orbit_offsets, cluster_offsets, sites, basis = flatten_cluster_indices(
        CLUSTER_SITE_INDICES,
        CLUSTER_BASIS_INDICES,
    )
    corr = np.empty(len(CLUSTER_SITE_INDICES))

    decorated_correlation(
        corr,
        occupation,
        orbit_offsets,
        cluster_offsets,
        sites,
        basis,
        site_basis_values,
    )

    np.testing.assert_array_equal(
        corr,
        _reference_decorated_corr(
            occupation,
            CLUSTER_SITE_INDICES,
            CLUSTER_BASIS_INDICES,
            site_basis_values,
        ),
    )



def _event_correlation(occupation, cluster_site_indices, basis_indices, site_basis_values, cluster_masks):
    """``event_correlation`` for one event whose environment is listed out of order in a larger occupation."""
    n_local = len(occupation)
    env_sites = np.arange(n_local)[::-1] + 3
    occupations = np.zeros(n_local + 5, dtype=np.int8)
    occupations[env_sites] = occupation
    orbit_offsets, cluster_offsets, sites, basis = flatten_cluster_indices(cluster_site_indices, basis_indices)
    corr = np.full(len(cluster_site_indices), np.nan)
    work = np.empty((site_basis_values.shape[0], site_basis_values.shape[2]))
    full_env = np.concatenate([[0], env_sites])
    event_correlation(
        corr, work, occupations, full_env, 1, n_local + 1,
        orbit_offsets, cluster_offsets, sites, basis, site_basis_values, cluster_masks,
    )
    return corr


@pytest.mark.unit
@pytest.mark.parametrize("n_local", [4, 64])
def test_binary_parity_correlation_equals_the_decorated_correlation(n_local):
    rng = np.random.default_rng(n_local)
    clusters = [[]] + [
        [sorted(rng.choice(n_local, size, replace=False).tolist()) for _ in range(rng.integers(1, 6))]
        for size in (1, 2, 2, 3, 4)
    ]
    basis_indices = [[[0] * len(cluster) for cluster in orbit] for orbit in clusters]
    values = np.tile(np.array([[-1.0], [1.0]]), (n_local, 1, 1))
    orbit_offsets, cluster_offsets, sites, basis = flatten_cluster_indices(clusters, basis_indices)
    masks = binary_cluster_masks(cluster_offsets, sites, basis, values)
    assert len(masks) == len(cluster_offsets) - 1
    for _ in range(20):
        occupation = rng.integers(0, 2, n_local)
        reference = np.empty(len(clusters))
        decorated_correlation(reference, occupation, orbit_offsets, cluster_offsets, sites, basis, values)
        np.testing.assert_array_equal(_event_correlation(occupation, clusters, basis_indices, values, masks), reference)
        np.testing.assert_array_equal(
            _event_correlation(occupation, clusters, basis_indices, values, NO_CLUSTER_MASKS), reference
        )


@pytest.mark.unit
def test_gathered_correlation_equals_the_decorated_correlation():
    occupation = np.array([0, 2, 1, 2], dtype=np.int64)
    site_basis_values = np.random.default_rng(0).normal(size=(4, 3, 2))
    orbit_offsets, cluster_offsets, sites, basis = flatten_cluster_indices(CLUSTER_SITE_INDICES, CLUSTER_BASIS_INDICES)
    assert len(binary_cluster_masks(cluster_offsets, sites, basis, site_basis_values)) == 0
    reference = np.empty(len(CLUSTER_SITE_INDICES))
    decorated_correlation(reference, occupation, orbit_offsets, cluster_offsets, sites, basis, site_basis_values)
    corr = _event_correlation(occupation, CLUSTER_SITE_INDICES, CLUSTER_BASIS_INDICES, site_basis_values, NO_CLUSTER_MASKS)
    np.testing.assert_array_equal(corr, reference)


@pytest.mark.unit
@pytest.mark.parametrize(
    "values, basis_index",
    [
        (np.tile(np.array([[-1.0], [1.0]]), (65, 1, 1)), 0),  # more than 64 sites
        (np.tile(np.array([[1.0], [-1.0]]), (4, 1, 1)), 0),  # state 0 is not -1
        (np.tile(np.array([[-1.0], [0.5]]), (4, 1, 1)), 0),
        (np.random.default_rng(1).normal(size=(4, 3, 2)), 0),  # three species
        (np.tile(np.array([[-1.0, 0.0], [1.0, 0.0]]), (4, 1, 1)), 1),  # second site function
    ],
)
def test_binary_cluster_masks_only_for_plus_minus_one_sites(values, basis_index):
    orbit_offsets, cluster_offsets, sites, basis = flatten_cluster_indices(
        [[[0, 1], [2, 3]]], [[[basis_index, 0], [0, 0]]]
    )
    assert binary_cluster_masks(cluster_offsets, sites, basis, values) is NO_CLUSTER_MASKS



def _set_clusters(space, clusters):
    """Give a hand-made cluster space its clusters, one site function per site.

    States 0..3 take the values -1, 1, 2, 3 (0 and 1 as in the binary Chebyshev basis).
    """
    space.cluster_site_indices = typed_nested_indices(clusters)
    space.correlation_basis_indices = typed_nested_indices(
        [[[0] * len(cluster) for cluster in orbit] for orbit in clusters]
    )
    space.site_basis_values = np.tile(np.array([[-1.0], [1.0], [2.0], [3.0]]), (8, 1, 1))


def _plain_lce():
    model = LocalClusterExpansion(LocalClusterSpace())
    _set_clusters(model.cluster_space, [[[0]], [[1]]])
    model.keci = [1.0, 10.0]
    model.empty_cluster = 0.5
    return model


@pytest.mark.unit
def test_lce_predict_uses_reassigned_parameters_and_clusters():
    model = _plain_lce()
    state = make_state([0, 1, 1])
    event = HopEvent(mobile_site_indices=(0, 1), local_site_indices=(1, 2))

    # Active sites 1 and 2 are in state 1: site values [1, 1].
    assert model.predict(events=[event], event_indices=[0], state=state)[0] == pytest.approx(11.5)

    model.keci = [2.0, 3.0]
    assert model.predict(events=[event], event_indices=[0], state=state)[0] == pytest.approx(5.5)

    model.keci[1] = 4.0
    assert model.predict(events=[event], event_indices=[0], state=state)[0] == pytest.approx(6.5)

    _set_clusters(model.cluster_space, [[[0, 1]], [[1]]])
    state.occupations[2] = 0
    # States [1, 0]: site values [1, -1], corr = [1 * -1, -1], keci = [2, 4].
    assert model.predict(events=[event], event_indices=[0], state=state)[0] == pytest.approx(-5.5)


@pytest.mark.unit
def test_lce_predict_revalidates_reassigned_keci_length():
    model = _plain_lce()
    model.get_orbit_fingerprints = lambda: ["a", "b"]
    model.parameter_orbit_fingerprints = ["a", "b"]
    state = make_state([1, 1])
    event = HopEvent(mobile_site_indices=(0, 1), local_site_indices=(0, 1))
    model.predict(events=[event], event_indices=[0], state=state)[0]

    model.keci = [1.0]
    with pytest.raises(ValueError, match="keci length"):
        model.predict(events=[event], event_indices=[0], state=state)[0]


@pytest.mark.unit
def test_event_lib_dependency_cache_follows_regenerated_matrix():
    event_lib = EventLibrary()
    event_lib.add_event(HopEvent(mobile_site_indices=(0, 1), local_site_indices=(2,)))
    event_lib.add_event(HopEvent(mobile_site_indices=(2, 3), local_site_indices=()))
    event_lib.add_event(HopEvent(mobile_site_indices=(4, 5), local_site_indices=()))
    event_lib.generate_event_dependencies()

    # Event 0 changes sites 0 and 1, which only event 0 uses; event 1 changes
    # site 2, which is in event 0's environment.
    assert event_lib.get_dependent_events(0) == [0]
    assert sorted(event_lib.get_dependent_events(1)) == [0, 1]
    assert event_lib.get_dependent_events(2) == [2]

    event_lib.add_event(HopEvent(mobile_site_indices=(5, 6), local_site_indices=()))
    event_lib.generate_event_dependencies()

    assert sorted(event_lib.get_dependent_events(2)) == [2, 3]
    with pytest.raises(IndexError):
        event_lib.get_dependent_events(99)


@pytest.mark.unit
def test_event_lib_take_reorders_events_with_their_local_sites():
    event_lib = EventLibrary.from_arrays([[0, 1], [2, 3], [4, 5]], [0, 1, 1, 4], [7, 8, 9, 6])
    taken = event_lib.take([2, 0])
    assert taken.mobile_site_indices.tolist() == [[4, 5], [0, 1]]
    assert [taken.local_site_indices(i) for i in range(len(taken))] == [(8, 9, 6), (7,)]
    assert taken.local_offsets.tolist() == [0, 3, 4]
    assert taken.mobile_site_indices.dtype == np.int32 and taken.local_offsets.dtype == np.int64


@pytest.mark.unit
def test_external_delta_e_rejects_unused_delta_kwargs_on_every_call():
    def delta_fn(changes):
        return 0.0

    model = ExternalDeltaEModel(
        delta_fn=delta_fn,
        delta_kwargs={"not_a_parameter": 1.0},
        external_sites=[0, 1],
    )
    state = make_state([0, 1])
    event = HopEvent(mobile_site_indices=(0, 1), local_site_indices=())

    for _ in range(2):
        with pytest.raises(TypeError, match="not_a_parameter"):
            model.predict(events=[event], event_indices=[0], state=state)[0]


# --- Batched composite rate evaluation -------------------------------------

from kmcpy.models.lce_barrier_model import LCEBarrierModel
from kmcpy.simulator.settings import SimulationSettings
from kmcpy.simulator.rate_sums import RateSums

RUNTIME_CONFIG = SimulationSettings(temperature=300.0, attempt_frequency=1e13, kmc_passes=1)
BATCH_EVENTS = [
    HopEvent(mobile_site_indices=(0, 1), local_site_indices=(2, 3)),
    HopEvent(mobile_site_indices=(1, 2), local_site_indices=(0, 3)),
    HopEvent(mobile_site_indices=(2, 3), local_site_indices=(0, 1)),
    HopEvent(mobile_site_indices=(3, 0), local_site_indices=(1, 2)),
    HopEvent(mobile_site_indices=(0, 2), local_site_indices=(1, 3)),
]


def _lce(keci, empty_cluster, target="kra"):
    model = LocalClusterExpansion(LocalClusterSpace(), target=target)
    _set_clusters(model.cluster_space, [[[0]], [[1]], [[0, 1]]])
    model.keci = list(keci)
    model.empty_cluster = empty_cluster
    return model


def _scalar_rates(model, events, state):
    return np.array(
        [
            model.compute_rate(
                event=event,
                settings=RUNTIME_CONFIG,
                state=state,
            )
            for event in events
        ]
    )


def _batched_rates(model, events, state):
    return model.compute_rates(
        events=events,
        event_indices=list(range(len(events))),
        settings=RUNTIME_CONFIG,
        state=state,
    )


def _initialized_composite(delta_e_model, state, events=BATCH_EVENTS):
    model = LCEBarrierModel(
        kra_model=_lce([12.0, -7.5, 3.25], 250.0),
        delta_e_model=delta_e_model,
    )
    model.initialize_state(state=state, event_library=events)
    return model


@pytest.mark.unit
@pytest.mark.parametrize("with_site_model", [True, False])
def test_batched_composite_rates_match_scalar_rates_exactly(with_site_model):
    state = make_state([0, 1, 0, 1])
    delta_e_model = _lce([4.0, 9.0, -2.0], 1.5, target="delta_e") if with_site_model else None
    model = _initialized_composite(delta_e_model, state)

    assert model._batch_rates is not None
    batched = _batched_rates(model, BATCH_EVENTS, state)
    scalar = _scalar_rates(model, BATCH_EVENTS, state)

    # Forward, backward, and inactive events all occur in this state.
    assert (scalar > 0).any() and (scalar == 0).any()
    np.testing.assert_array_equal(batched, scalar)


@pytest.mark.unit
def test_batched_composite_rates_follow_state_changes():
    state = make_state([0, 1, 0, 1])
    model = _initialized_composite(_lce([4.0, 9.0, -2.0], 1.5, target="delta_e"), state)

    # Accepted event committed through the model hook.
    state.apply_event(BATCH_EVENTS[0], dt=0.0)
    model.apply_event(event=BATCH_EVENTS[0], state=state)
    np.testing.assert_array_equal(
        _batched_rates(model, BATCH_EVENTS, state),
        _scalar_rates(model, BATCH_EVENTS, state),
    )

    # Occupations replaced outside the model; the step change forces a resync.
    state.occupations = [1, 0, 1, 0]
    state.step += 1
    np.testing.assert_array_equal(
        _batched_rates(model, BATCH_EVENTS, state),
        _scalar_rates(model, BATCH_EVENTS, state),
    )

    # A different state object also forces a resync.
    other_state = make_state([1, 1, 0, 0])
    np.testing.assert_array_equal(
        _batched_rates(model, BATCH_EVENTS, other_state),
        _scalar_rates(model, BATCH_EVENTS, other_state),
    )


@pytest.mark.unit
def test_batched_composite_rates_fall_back_for_custom_submodels():
    class OffsetLCE(LocalClusterExpansion):
        def predict(self, *, events, event_indices, state):
            return super().predict(events=events, event_indices=event_indices, state=state) + 100.0

    state = make_state([0, 1, 0, 1])
    delta_e_model = OffsetLCE(LocalClusterSpace(), target="delta_e")
    _set_clusters(delta_e_model.cluster_space, [[[0]]])
    delta_e_model.keci = [1.0]
    delta_e_model.empty_cluster = 0.0
    model = _initialized_composite(delta_e_model, state)

    assert model._batch_rates is None
    np.testing.assert_array_equal(
        _batched_rates(model, BATCH_EVENTS, state),
        _scalar_rates(model, BATCH_EVENTS, state),
    )


@pytest.mark.unit
def test_batched_composite_rates_fall_back_for_other_event_lists():
    state = make_state([0, 1, 0, 1])
    model = _initialized_composite(None, state)
    other_events = list(BATCH_EVENTS)

    np.testing.assert_array_equal(
        _batched_rates(model, other_events, state),
        _scalar_rates(model, other_events, state),
    )


@pytest.mark.integration
def test_batched_rates_match_scalar_rates_for_nasicon_model():
    from pathlib import Path

    import kmcpy
    from kmcpy.simulator.engine import KMCEngine

    files = Path(__file__).parent / "files"
    lattice = kmcpy.LatticeStructure.from_cif(
        files / "EntryWithCollCode15546_Na4Zr2Si3O12_573K.cif",
        {"Na": ["Na", "X"], "Si": ["Si", "P"]},
        primitive=True,
    ).make_supercell((2, 1, 1))
    kmc = KMCEngine(
        kmcpy.Simulation(
            lattice,
            events=files / "input" / "events.json",
            model=files / "input" / "model.json",
            occupation=files / "input" / "initial_state.json",
            temperature=298,
            attempt_frequency=5e12,
            equilibration_passes=0,
            kmc_passes=3,
            random_seed=7,
        )
    )
    kmc.run()

    assert kmc.model._batch_rates is not None
    events = kmc.event_lib.events
    state = kmc.state
    scalar = np.array(
        [
            kmc.model.compute_rate(
                event=event,
                settings=kmc.settings,
                state=state,
            )
            for event in events
        ]
    )
    batched = kmc.model.compute_rates(
        events=events,
        event_indices=list(range(len(events))),
        settings=kmc.settings,
        state=state,
    )
    np.testing.assert_array_equal(batched, scalar)
    # The incrementally maintained rates agree with a full recomputation.
    np.testing.assert_array_equal(kmc.prob_list, scalar)


@pytest.mark.unit
@pytest.mark.parametrize("mode", ["tree", "sequential"])
def test_rate_sums_pick_returns_python_scalars_from_the_rng_stream(mode):
    rates = np.array([1.0, 2.0, 3.0])
    event_index, dt = RateSums(rates, mode).pick(np.random.default_rng(3))

    reference = np.random.default_rng(3)
    first, second = reference.random(), reference.random()
    assert isinstance(event_index, int) and isinstance(dt, float)
    cumulative = np.cumsum(rates)
    assert event_index == int(np.searchsorted(cumulative, first * cumulative[-1], side="right"))
    assert dt == (-1.0 / cumulative[-1]) * math.log(second)


class _FixedDraws:
    def __init__(self, *values):
        self.values = list(values)

    def random(self):
        return self.values.pop(0)


@pytest.mark.unit
@pytest.mark.parametrize("mode", ["tree", "sequential"])
def test_rate_sums_never_pick_an_event_with_zero_rate(mode):
    # Rates 1, 0, 2, 0, 0: the largest draw below 1 still picks event 2, and
    # a draw on a boundary goes to the next event with a nonzero rate.
    sums = RateSums(np.array([1.0, 0.0, 2.0, 0.0, 0.0]), mode)
    largest = np.nextafter(1.0, 0.0)
    assert sums.pick(_FixedDraws(largest, 0.5))[0] == 2
    assert sums.pick(_FixedDraws(1 / 3, 0.5))[0] == 2
    assert sums.pick(_FixedDraws(0.0, 0.5))[0] == 0
    with pytest.raises(RuntimeError, match="No event can happen"):
        RateSums(np.zeros(3), mode).pick(_FixedDraws(0.5, 0.5))


@pytest.mark.unit
@pytest.mark.parametrize("mode", ["tree", "sequential"])
def test_rate_sums_follow_updated_rates(mode):
    rates = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    sums = RateSums(rates, mode)
    rates[[1, 3]] = [0.0, 10.0]
    sums.update(rates, np.array([3, 1], dtype=np.int64))
    assert sums.total == 19.0
    # Rates 1, 0, 3, 10, 5: event 2 covers [1, 4) of the total.
    assert sums.pick(_FixedDraws(3.5 / 19.0, 0.5))[0] == 2
    assert sums.pick(_FixedDraws(4.5 / 19.0, 0.5))[0] == 3


@pytest.mark.unit
def test_per_event_and_batched_rates_overflow_to_inf_alike():
    state = make_state([0, 1, 0, 1])
    # A site model extrapolating a huge energy drop: -E/kT overflows exp at 5 K.
    model = LCEBarrierModel(
        kra_model=_lce([0.0, 0.0, 0.0], 50.0),
        delta_e_model=_lce([0.0, 0.0, 0.0], -1.0e6, target="delta_e"),
    )
    model.initialize_state(state=state, event_library=BATCH_EVENTS)
    settings = SimulationSettings(temperature=5.0, attempt_frequency=1e13, kmc_passes=1)
    batched = model.compute_rates(
        events=BATCH_EVENTS,
        event_indices=list(range(len(BATCH_EVENTS))),
        settings=settings,
        state=state,
    )
    scalar = [
        model.compute_rate(event=event, settings=settings, state=state)
        for event in BATCH_EVENTS
    ]
    np.testing.assert_array_equal(batched, scalar)
    assert np.isinf(batched).any()


@pytest.mark.unit
def test_stored_rates_reset_when_parameters_or_conditions_change():

    state = make_state([0, 1, 0, 1])
    model = _initialized_composite(_lce([4.0, 9.0, -2.0], 1.5, target="delta_e"), state)
    events = list(range(len(BATCH_EVENTS)))

    def check(settings, state=state):
        batched = model.compute_rates(
            events=BATCH_EVENTS,
            event_indices=events,
            settings=settings,
            state=state,
        )
        scalar = [
            model.compute_rate(
                event=event, settings=settings, state=state
            )
            for event in BATCH_EVENTS
        ]
        np.testing.assert_array_equal(batched, scalar)

    check(RUNTIME_CONFIG)
    rate_table = model._batch_rates._inputs_key[2][-3]
    assert np.isfinite(rate_table).any()  # rates were stored
    check(RUNTIME_CONFIG)  # served from the table

    check(SimulationSettings(temperature=600.0, attempt_frequency=1e13, kmc_passes=1))
    check(SimulationSettings(temperature=600.0, attempt_frequency=2e13, kmc_passes=1))
    model.kra_model.keci = [1.0, 2.0, 3.0]
    check(RUNTIME_CONFIG)
    model.delta_e_model.empty_cluster = -4.0
    check(RUNTIME_CONFIG)
    # A wider range of occupation values needs a larger table.
    check(RUNTIME_CONFIG, make_state([0, 1, 2, 1]))


@pytest.mark.unit
def test_cumulative_sum_from_matches_full_cumsum():
    from kmcpy.simulator.rate_sums import cumulative_sum_from

    rng = np.random.default_rng(0)
    values = rng.random(50) * 10.0 ** rng.integers(-20, 13, 50)
    expected = np.cumsum(values)
    for start in (0, 1, 25, 49):
        cumulative = expected.copy()
        cumulative[start:] = -1.0
        cumulative_sum_from(values, cumulative, start)
        np.testing.assert_array_equal(cumulative, expected)


@pytest.mark.unit
def test_stored_rates_skip_occupations_outside_the_table_range():
    state = make_state([0, 1, 0, 1])
    model = _initialized_composite(_lce([4.0, 9.0, -2.0], 1.5, target="delta_e"), state)
    _batched_rates(model, BATCH_EVENTS, state)

    # Values replaced in place without a step change: the evaluator's copy
    # is only updated at the hop endpoints, here sites 0 and 1.
    state.occupations[:] = [3, 0, 0, 1]  # in place, past the checks of a new Occupation
    model.apply_event(event=BATCH_EVENTS[0], state=state)
    np.testing.assert_array_equal(
        _batched_rates(model, BATCH_EVENTS, state),
        _scalar_rates(model, BATCH_EVENTS, state),
    )
