import numpy as np
import pytest
from pymatgen.core import Lattice, Structure

from kmcpy.event import HopEvent
from kmcpy.models.base import PropertyModel, RateModel
from kmcpy.models.lce_barrier_model import LCEBarrierModel
from kmcpy.models.local_cluster_expansion import LocalClusterExpansion
from kmcpy.models.local_cluster_space import LocalClusterSpace
from kmcpy.models.external.delta_e import ExternalDeltaEModel
from kmcpy.simulator.engine import KMCEngine
from kmcpy.simulator.rate_sums import RateSums
from kmcpy.simulator.settings import SimulationSettings
from tests.helpers import make_state
from kmcpy.structure.active_site_order import ActiveSiteOrder
from kmcpy.units import BOLTZMANN_CONSTANT_MEV_PER_K
from kmcpy.event.periodic import EMPTY_CELLS, EMPTY_INDEX


class FixedLCE(LocalClusterExpansion):
    def __init__(self, value):
        super().__init__()
        self.value = float(value)

    def predict(self, *, events, event_indices, state):
        return np.full(len(event_indices), self.value)


class FixedSiteDifferenceModel(PropertyModel):
    MODEL_TYPE = "fixed_site_difference_model"

    def __init__(self, energy_difference):
        super().__init__()
        self.energy_difference = float(energy_difference)

    def predict(self, *, events, event_indices, state):
        return np.full(len(event_indices), self.energy_difference)

    def as_dict(self):
        return {"energy_difference": self.energy_difference}

    @classmethod
    def from_dict(cls, data):
        return cls(data["energy_difference"])


class StatefulSiteDifferenceModel(FixedSiteDifferenceModel):
    def __init__(self, energy_difference):
        super().__init__(energy_difference)
        self.initialized_occupations = None
        self.applied_occupations = []

    def initialize_state(self, *, state, event_library=None, settings=None):
        self.initialized_occupations = list(state.occupations)

    def apply_event(self, *, event, state):
        self.applied_occupations.append(list(state.occupations))


class HookedProbabilityModel(RateModel):
    def __init__(self):
        super().__init__()
        self.applied_occupations = []

    def compute_rates(self, *, events, event_indices, settings, state):
        return np.ones(len(event_indices))

    def apply_event(self, *, event, state):
        self.applied_occupations.append(list(state.occupations))

    def as_dict(self):
        return {}

    @classmethod
    def from_dict(cls, data):
        return cls()


class MinimalEventLib:
    def __init__(self, event):
        self.events = [event]

    def get_dependent_events(self, event_index):
        return [0]


class FakeSmolProcessor:
    def __init__(self):
        self.coefs = np.array([0.5])
        self.calls = []

    def compute_feature_vector_change(self, occupancy, flips):
        self.calls.append((occupancy.copy(), list(flips)))
        delta = sum(new_code - int(occupancy[index]) for index, new_code in flips)
        return np.array([float(delta)])


class FakeCleaseEvaluator:
    def __init__(self, energy=5.0, proposed_delta=0.025):
        self.energy = float(energy)
        self.proposed_delta = float(proposed_delta)
        self.proposed_changes = []
        self.applied_changes = []

    def get_energy(self, applied_changes=None):
        return self.energy

    def get_energy_given_change(self, system_changes):
        self.proposed_changes.append(list(system_changes))
        return self.energy + self.proposed_delta

    def apply_system_changes(self, system_changes, keep=False):
        self.applied_changes.append((list(system_changes), keep))
        if keep:
            self.energy += self.proposed_delta


def smol_runtime_delta(runtime, external_occupation, changes, coefficients, **kwargs):
    flips = [change.as_flip() for change in changes]
    delta_features = runtime.compute_feature_vector_change(external_occupation, flips)
    return float(np.dot(delta_features, coefficients))


def clease_runtime_delta(runtime, external_occupation, changes, **kwargs):
    system_changes = [change.as_system_change_tuple() for change in changes]
    return runtime.get_energy_given_change(system_changes) - runtime.get_energy()


def clease_runtime_apply(runtime, external_occupation, changes, **kwargs):
    system_changes = [change.as_system_change_tuple() for change in changes]
    runtime.apply_system_changes(system_changes, keep=True)


@pytest.fixture
def hop_event():
    return HopEvent(mobile_site_indices=(0, 1), local_site_indices=())


def _active_site_order():
    structure = Structure(
        Lattice.cubic(4.0),
        ["Na", "Na"],
        [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]],
    )
    return ActiveSiteOrder.from_structure_and_mapping(
        structure,
        {"Na": ["Na", "X"]},
    )


@pytest.mark.unit
def test_composite_lce_accepts_external_site_difference_model(hop_event):
    model = LCEBarrierModel(
        kra_model=FixedLCE(200.0),
        delta_e_model=FixedSiteDifferenceModel(40.0),
    )
    settings = SimulationSettings(temperature=300.0, kmc_passes=1)
    state = make_state([0, 1])

    probability = model.compute_rate(
        event=hop_event,
        settings=settings,
        state=state,
    )

    expected_barrier = 200.0 + 40.0 / 2.0
    expected = 1e13 * np.exp(
        -expected_barrier / (BOLTZMANN_CONSTANT_MEV_PER_K * 300.0)
    )
    assert np.isclose(probability, expected)


@pytest.mark.unit
def test_a_delta_e_lce_gives_the_energy_change_for_the_events_direction():
    from kmcpy.models.lce_kernels import nested_indices

    event = HopEvent(mobile_site_indices=(0, 1), local_site_indices=(0, 1))
    delta_e = LocalClusterExpansion(LocalClusterSpace(), target="delta_e")
    delta_e.cluster_space.cluster_site_indices = nested_indices([[[0]]])
    delta_e.cluster_space.correlation_basis_indices = nested_indices([[[0]]])
    delta_e.cluster_space.site_basis_values = np.array([[[-1.0], [1.0]]] * 2)
    delta_e.keci = [0.0]
    delta_e.empty_cluster = 40.0
    values = {
        occupation: delta_e.predict(events=[event], event_indices=[0], state=make_state(list(occupation)))[0]
        for occupation in ((0, 1), (1, 0), (0, 0))
    }
    assert values == {(0, 1): 40.0, (1, 0): -40.0, (0, 0): 0.0}

    # The barrier model adds it as it is: E_KRA + Delta E / 2.
    model = LCEBarrierModel(kra_model=FixedLCE(200.0), delta_e_model=delta_e)
    settings = SimulationSettings(temperature=300.0, kmc_passes=1)
    for occupation, barrier in (((0, 1), 220.0), ((1, 0), 180.0)):
        rate = model.compute_rate(event=event, settings=settings, state=make_state(list(occupation)))
        assert np.isclose(rate, 1e13 * np.exp(-barrier / (BOLTZMANN_CONSTANT_MEV_PER_K * 300.0)))
    assert model.compute_rate(event=event, settings=settings, state=make_state([0, 0])) == 0.0
    with pytest.raises(ValueError, match="target='kra'"):
        LCEBarrierModel(kra_model=FixedLCE(200.0), delta_e_model=FixedLCE(40.0))


@pytest.mark.unit
def test_external_delta_e_model_converts_ev_to_mev(hop_event):
    model = ExternalDeltaEModel(
        delta_ref="kmcpy.models.external.delta_e:constant_delta_e",
        units="eV",
        delta_kwargs={"value": 0.04},
    )

    delta = model.predict(events=[hop_event], event_indices=[0], state=make_state([0, 1]))[0]

    assert np.isclose(delta, 40.0)


@pytest.mark.unit
def test_external_delta_e_model_roundtrip_keeps_callable(hop_event):
    model = ExternalDeltaEModel(
        delta_ref="kmcpy.models.external.delta_e:constant_delta_e",
        units="meV",
        delta_kwargs={"value": 35.0},
    )

    reloaded = ExternalDeltaEModel.from_dict(model.as_dict())

    assert reloaded.as_dict() == model.as_dict()
    assert reloaded.predict(events=[hop_event], event_indices=[0], state=make_state([0, 1]))[0] == 35.0


@pytest.mark.unit
def test_energy_fn_gives_the_energy_after_minus_before(hop_event):
    calls = []

    def total_energy(external_occupation):
        calls.append(external_occupation.copy())
        return float(np.dot(external_occupation, [0.010, 0.025]))  # eV

    model = ExternalDeltaEModel(energy_fn=total_energy)
    state = make_state([1, 0])
    model.initialize_state(state=state)
    assert np.isclose(model.predict(events=[hop_event], event_indices=[0], state=state)[0], 15.0)
    # The energy before is cached: one evaluation per prediction afterwards.
    model.predict(events=[hop_event], event_indices=[0], state=state)
    assert len(calls) == 3

    state.apply_event(hop_event, 0.0)
    model.apply_event(event=hop_event, state=state)
    assert np.isclose(model.predict(events=[hop_event], event_indices=[0], state=state)[0], -15.0)


@pytest.mark.unit
def test_delta_fn_and_energy_fn_are_exclusive():
    with pytest.raises(ValueError, match="not both"):
        ExternalDeltaEModel(delta_fn=lambda changes: 0.0, energy_fn=lambda external_occupation: 0.0)


@pytest.mark.unit
def test_a_site_energy_model_file_from_before_0_5_loads(hop_event, tmp_path):
    from monty.serialization import dumpfn

    old = {
        "@module": "kmcpy.models.site_energy",
        "@class": "SiteEnergyModel",
        "name": "SiteEnergyModel",
        "compute_ref": "kmcpy.models.site_energy:constant_site_energy_difference",
        "compute_kwargs": {"value": 0.02},
        "site_mapping": {"0": 1, "1": 0},
        "units": "eV",
    }
    dumpfn(old, tmp_path / "payload.json")
    dumpfn({"filetype": "kmcpy.model_file", "model_type": "site_energy", "site_energy": old}, tmp_path / "envelope.json")
    for name in ("payload.json", "envelope.json"):
        model = RateModel.load(tmp_path / name)
        assert isinstance(model, ExternalDeltaEModel)
        assert model.delta_kwargs == {"value": 0.02}
        assert model.external_mapping.external_sites == {0: 1, 1: 0}
        assert model.predict(events=[hop_event], event_indices=[0], state=make_state([1, 0]))[0] == 20.0


@pytest.mark.unit
def test_composite_lce_delegates_stateful_site_model_hooks(hop_event):
    delta_e_model = StatefulSiteDifferenceModel(40.0)
    model = LCEBarrierModel(kra_model=FixedLCE(200.0), delta_e_model=delta_e_model)
    state = make_state([0, 1])

    model.initialize_state(state=state)
    state.apply_event(hop_event, dt=0.0)
    model.apply_event(event=hop_event, state=state)

    assert delta_e_model.initialized_occupations == [0, 1]
    assert delta_e_model.applied_occupations == [[1, 0]]


@pytest.mark.unit
def test_engine_update_commits_model_hook_after_state_update(hop_event):
    state = make_state([0, 1])
    model = HookedProbabilityModel()
    kmc = KMCEngine.__new__(KMCEngine)
    kmc.state = state
    kmc.model = model
    kmc.event_lib = MinimalEventLib(hop_event)
    kmc.settings = SimulationSettings(temperature=300.0, kmc_passes=1)
    kmc._dependency_source = (
        np.array([0, 1], dtype=np.int64), np.array([0], dtype=np.int64), EMPTY_INDEX, EMPTY_INDEX, EMPTY_INDEX, EMPTY_CELLS,
    )
    kmc._dependent_buffer = np.empty(1, dtype=np.int64)
    kmc.prob_list = np.array([1.0])
    kmc.rate_sums = RateSums(kmc.prob_list)

    KMCEngine.update(kmc, 0, dt=0.1)

    assert state.occupations.tolist() == [1, 0]
    assert kmc.state.occupations.tolist() == [1, 0]
    assert model.applied_occupations == [[1, 0]]


@pytest.mark.unit
def test_external_delta_e_model_uses_cached_occupation_and_local_flips(hop_event):
    processor = FakeSmolProcessor()
    model = ExternalDeltaEModel(
        runtime=processor,
        delta_fn=smol_runtime_delta,
        delta_kwargs={"coefficients": np.array([0.5])},
        external_sites={0: 2, 1: 4},
        state_mapping_by_site={
            0: {0: 10, 1: 20},
            1: {0: 100, 1: 200},
        },
        external_size=6,
        external_dtype="int32",
        units="eV",
    )
    state = make_state([0, 1])

    model.initialize_state(state=state)
    assert np.array_equal(model.external_mapping.site_lookup, np.array([2, 4]))
    assert model.external_mapping.state_lookup_by_site is not None

    # Runtime evaluation should use cached lookup arrays, not mapping dicts.
    model.external_mapping.external_sites = {}
    model.external_mapping.state_mapping_by_site = {}
    delta = model.predict(events=[hop_event], event_indices=[0], state=state)[0]

    assert np.array_equal(
        model.external_occupation,
        np.array([0, 0, 10, 0, 200, 0], dtype=np.int32),
    )
    assert len(processor.calls) == 1
    occupancy_seen, flips = processor.calls[0]
    assert np.array_equal(
        occupancy_seen,
        np.array([0, 0, 10, 0, 200, 0], dtype=np.int32),
    )
    assert flips == [(2, 20), (4, 100)]
    assert np.isclose(delta, -45000.0)

    state.apply_event(hop_event, dt=0.0)
    model.apply_event(event=hop_event, state=state)

    assert np.array_equal(
        model.external_occupation,
        np.array([0, 0, 20, 0, 100, 0], dtype=np.int32),
    )


@pytest.mark.unit
def test_external_delta_e_model_records_site_order_hashes(hop_event):
    active_site_order = _active_site_order()
    model = ExternalDeltaEModel(
        delta_fn=smol_runtime_delta,
        delta_kwargs={"coefficients": np.array([1.0])},
        external_sites={0: 4, 1: 2},
        active_site_order=active_site_order,
        external_size=5,
    )

    payload = model.as_dict()
    reloaded = ExternalDeltaEModel.from_dict(payload)

    assert payload["active_site_order"]["fingerprint"] == active_site_order.fingerprint
    assert payload["active_site_order_hash"] == active_site_order.fingerprint
    assert payload["external_site_order_hash"] == model.external_site_order_hash
    assert reloaded.active_site_order_hash == active_site_order.fingerprint
    assert reloaded.external_site_order_hash == model.external_site_order_hash


@pytest.mark.unit
def test_external_delta_e_model_rejects_wrong_active_site_order(hop_event):
    active_site_order = _active_site_order()
    model = ExternalDeltaEModel(
        delta_fn=smol_runtime_delta,
        delta_kwargs={"coefficients": np.array([1.0])},
        external_sites={0: 0, 1: 1},
        active_site_order=active_site_order,
    )

    with pytest.raises(ValueError, match="active-site order"):
        model.initialize_state(state=make_state([0]))


@pytest.mark.unit
def test_composite_lce_forwards_active_site_order_to_external_delta_e_model(hop_event):
    state = make_state([0, 1])
    active_site_order = state.lattice_structure.active_site_order
    delta_e_model = ExternalDeltaEModel(
        delta_fn=smol_runtime_delta,
        delta_kwargs={"coefficients": np.array([1.0])},
        external_sites={0: 0, 1: 1},
        active_site_order=None,
    )
    model = LCEBarrierModel(kra_model=FixedLCE(200.0), delta_e_model=delta_e_model)

    model.initialize_state(state=state, event_library=MinimalEventLib(hop_event))

    assert delta_e_model.active_site_order_hash == active_site_order.fingerprint


@pytest.mark.unit
def test_external_delta_e_model_can_commit_runtime_object(hop_event):
    evaluator = FakeCleaseEvaluator(energy=5.0, proposed_delta=0.025)
    model = ExternalDeltaEModel(
        runtime=evaluator,
        delta_fn=clease_runtime_delta,
        apply_fn=clease_runtime_apply,
        external_sites={0: 3, 1: 5},
        state_mapping={0: "Li", 1: "X"},
        external_size=6,
        units="eV",
    )
    state = make_state([0, 1])

    model.initialize_state(state=state)
    delta = model.predict(events=[hop_event], event_indices=[0], state=state)[0]

    assert np.isclose(delta, 25.0)
    proposed = evaluator.proposed_changes[0]
    assert proposed == [
        (3, "Li", "X"),
        (5, "X", "Li"),
    ]

    state.apply_event(hop_event, dt=0.0)
    model.apply_event(event=hop_event, state=state)

    applied, keep = evaluator.applied_changes[0]
    assert keep is True
    assert applied == [
        (3, "Li", "X"),
        (5, "X", "Li"),
    ]
    assert np.array_equal(
        model.external_occupation,
        np.array([0, 0, 0, "X", 0, "Li"], dtype=object),
    )


@pytest.mark.unit
def test_external_delta_e_model_validates_external_sites_coverage(hop_event):
    model = ExternalDeltaEModel(
        delta_fn=smol_runtime_delta,
        delta_kwargs={"coefficients": np.array([1.0])},
        external_sites={0: 2},
        external_size=3,
    )

    with pytest.raises(ValueError, match="external_sites does not cover"):
        model.initialize_state(state=make_state([0, 1]))


@pytest.mark.unit
def test_external_delta_e_model_validates_event_state_mappings(hop_event):
    model = ExternalDeltaEModel(
        delta_fn=smol_runtime_delta,
        delta_kwargs={"coefficients": np.array([1.0])},
        state_mapping_by_site={
            0: {0: 10},
            1: {1: 20},
        },
    )

    with pytest.raises(ValueError, match="occupation mapping is incompatible"):
        model.initialize_state(
            state=make_state([0, 1]),
            event_library=MinimalEventLib(hop_event),
        )


@pytest.mark.unit
def test_string_initial_occupation_is_widened_for_mapped_labels(hop_event):
    model = ExternalDeltaEModel(
        delta_fn=lambda changes: 0.0,
        external_sites=[0, 2],
        state_mapping={0: "Na", 1: "Vacancy"},
        initial_occupation=["O", "O", "O"],
    )
    state = make_state([0, 1])

    model.initialize_state(state=state)
    assert model.external_occupation.tolist() == ["Na", "O", "Vacancy"]

    state.apply_event(hop_event, dt=0.0)
    model.apply_event(event=hop_event, state=state)
    assert model.external_occupation.tolist() == ["Vacancy", "O", "Na"]


def _chain_event_lib():
    """Ten Na sites 1 Angstrom apart along a periodic 10 Angstrom axis."""
    from kmcpy.event import EventLibrary

    chain = Structure(
        Lattice.orthorhombic(10.0, 20.0, 20.0),
        ["Na"] * 10,
        [[index / 10, 0.0, 0.0] for index in range(10)],
    )
    active_site_order = ActiveSiteOrder.from_structure_and_mapping(chain, {"Na": ["Na", "X"]})
    event_lib = EventLibrary()
    event_lib.add_event(HopEvent(mobile_site_indices=(0, 1), local_site_indices=()))
    event_lib.add_event(HopEvent(mobile_site_indices=(3, 4), local_site_indices=()))
    event_lib.set_index_metadata(active_site_order)
    return event_lib


@pytest.mark.unit
def test_external_delta_e_model_interaction_cutoff_widens_rate_sites():
    event_lib = _chain_event_lib()
    model = ExternalDeltaEModel(delta_fn=lambda event: 0.0, interaction_cutoff=2.5)

    extra_sites = model.extra_sites(event_lib)

    # Sites within 2.5 Angstrom of either end site, across the periodic boundary.
    assert extra_sites == [[0, 1, 2, 3, 8, 9], [1, 2, 3, 4, 5, 6]]
    # The (3, 4) hop reads site 1, so it is updated after the (0, 1) hop.
    event_lib.generate_event_dependencies(extra_sites)
    assert event_lib.get_dependent_events(0) == [0, 1]
    assert ExternalDeltaEModel.from_dict(model.as_dict()).interaction_cutoff == 2.5


@pytest.mark.unit
def test_external_delta_e_model_without_interaction_cutoff_warns_and_keeps_event_sites():
    event_lib = _chain_event_lib()
    composite = LCEBarrierModel(
        kra_model=FixedLCE(200.0),
        delta_e_model=ExternalDeltaEModel(delta_fn=lambda event: 0.0),
    )

    with pytest.warns(UserWarning, match="interaction_cutoff"):
        extra_sites = composite.extra_sites(event_lib)

    assert extra_sites is None
    event_lib.generate_event_dependencies(extra_sites)
    assert event_lib.get_dependent_events(0) == [0]


@pytest.mark.unit
def test_external_delta_e_model_interaction_cutoff_must_be_positive():
    with pytest.raises(ValueError, match="positive"):
        ExternalDeltaEModel(delta_fn=lambda event: 0.0, interaction_cutoff=0.0)
