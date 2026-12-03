"""The 0.5 public API (DESIGN.md sections 3, 5 and 6), written down as tests.

Every test here is expected to fail until the matching part of 0.5 is done
(``xfail(strict=True)``): when one starts passing, pytest reports it, and its
marker is removed so it guards the API from then on. After 0.5 the stable
names below change only on purpose.
"""

import dataclasses
import importlib

import pytest

target = pytest.mark.xfail(strict=True, reason="0.5 API not implemented yet")

REQUIRED = {
    "kmcpy": [
        "Simulation", "LatticeStructure", "HopEvents", "LCEBarrierModel",
        "RuleBarrierModel", "NEBEntry", "RateModel", "register_model", "Results",
    ],
    "kmcpy.structure": ["Occupation", "LocalLatticeStructure"],
    "kmcpy.models": [
        "Model", "PropertyModel", "RateModel", "BarrierModel",
        "LocalClusterExpansion", "LocalClusterSpace", "BarrierRule",
        "ExternalDeltaEModel", "ExternalSiteMapping", "FitReport",
    ],
    "kmcpy.event": ["HopEvent", "register_event_generator"],
    "kmcpy.simulator": ["SimulationSettings", "SimulationState", "Trajectory", "TransportEstimate"],
}

REMOVED = {
    "kmcpy": ["CompositeLCEModel", "LocalBarrierModel", "BaseModel"],
    "kmcpy.models": ["CompositeLCEModel", "LocalBarrierModel", "BaseModel", "SiteEnergyModel"],
    "kmcpy.simulator": ["KMC", "Configuration", "SystemConfig", "RuntimeConfig", "State", "run"],
    "kmcpy.structure": ["SiteMapping", "ActiveSiteOrder", "LocalSiteOrder", "BasisOccupation", "OccupationBasis"],
    "kmcpy.event": ["EventLib", "EventGenerator"],
}

REMOVED_MODULES = ["kmcpy.api", "kmcpy.simulation"]

SETTINGS_FIELDS = {
    "temperature", "kmc_passes", "equilibration_passes", "attempt_frequency",
    "random_seed", "rate_sum", "name", "dimension", "mobile_species",
    "mobile_charge", "property_sampling_interval",
    "property_sampling_time_interval", "builtin_properties",
    "property_callbacks", "trajectory_keyframe_interval", "trajectory_events",
    "n_blocks", "transport_estimator", "write_interval",
}


# Modules whose required names are already exported guard the API now.
REQUIRED_DONE = {"kmcpy", "kmcpy.event", "kmcpy.structure", "kmcpy.simulator"}
# Modules whose removed names are all gone.
REMOVED_DONE = {"kmcpy", "kmcpy.event", "kmcpy.models", "kmcpy.simulator"}


def _params(modules, done):
    return [pytest.param(m, marks=() if m in done else target) for m in sorted(modules)]


@pytest.mark.parametrize("module", _params(REQUIRED, REQUIRED_DONE))
def test_required_names_are_exported(module):
    exported = set(importlib.import_module(module).__all__)
    assert set(REQUIRED[module]) <= exported, sorted(set(REQUIRED[module]) - exported)


@pytest.mark.parametrize("module", _params(REMOVED, REMOVED_DONE))
def test_removed_names_are_gone(module):
    mod = importlib.import_module(module)
    present = [name for name in REMOVED[module] if hasattr(mod, name) or name in getattr(mod, "__all__", ())]
    assert not present, present


@pytest.mark.parametrize("module", REMOVED_MODULES)
def test_removed_modules_are_gone(module):
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module(module)


def test_settings_fields():
    from kmcpy.simulator import SimulationSettings

    assert {field.name for field in dataclasses.fields(SimulationSettings)} == SETTINGS_FIELDS


def test_model_contract():
    from kmcpy.models import BarrierModel, Model, PropertyModel, RateModel

    for name in ("as_dict", "from_dict", "initialize_state", "apply_event", "extra_sites"):
        assert hasattr(Model, name), name
    assert issubclass(PropertyModel, Model) and hasattr(PropertyModel, "predict")
    assert issubclass(RateModel, Model) and hasattr(RateModel, "compute_rates")
    assert issubclass(BarrierModel, RateModel) and hasattr(BarrierModel, "compute_barriers")


def test_event_fields():
    from kmcpy.event import Event, HopEvent

    event = HopEvent(mobile_site_indices=(0, 1), local_site_indices=(2, 3))
    assert isinstance(event, Event)
    assert event.mobile_site_indices == (0, 1)
    assert event.local_site_indices == (2, 3)
