import importlib
import pytest

@pytest.mark.parametrize("module_path", [
    "kmcpy.io.cif",
    "kmcpy.structure.sites",
    "kmcpy.structure.neighbors",
    "kmcpy.structure.species",
    "kmcpy.event.hop",
    "kmcpy.models.rule_barrier_model",
    "kmcpy.models.lce_kernels",
    "kmcpy.models.external.site_mapping",
    "kmcpy.callables",
    "kmcpy.simulator",
    "kmcpy.simulator.engine",
    "kmcpy.simulator.results",
    "kmcpy.simulator.settings",
    "kmcpy.simulator.transport",
    "kmcpy.simulator.ensemble",
    "kmcpy.event",
    "kmcpy.io",
    "kmcpy.simulator.simulation",
    "kmcpy.cli.main",
    "kmcpy.cli.init",
    "kmcpy.cli.convert",
    "kmcpy.simulator.tracker",
    "kmcpy.units",
])
def test_module_imports(module_path):
    """Test that modules can be imported without circular import errors."""
    try:
        importlib.import_module(module_path)
    except ImportError as e:
        pytest.fail(f"Failed to import {module_path}: {e}")

def test_top_level_names():
    import kmcpy
    import kmcpy.simulator

    assert set(kmcpy.__all__) == {
        "__version__", "LatticeStructure", "Simulation", "Results", "HopEvents", "RuleBarrierModel",
        "LCEBarrierModel", "NEBEntry", "RateModel", "register_model",
    }
    assert all(hasattr(kmcpy, name) for name in kmcpy.__all__)
    assert set(kmcpy.simulator.__all__) == {
        "Simulation", "SimulationSettings", "Results", "Trajectory", "SimulationState",
        "TransportEstimate", "TransportSystem", "EnsembleResults",
    }
    assert all(hasattr(kmcpy.simulator, name) for name in kmcpy.simulator.__all__)


def test_names_removed_in_0_5_are_gone():
    import kmcpy.models.base
    import kmcpy.simulator

    for name in ("KMC", "Configuration", "SystemConfig", "RuntimeConfig", "run", "Tracker", "State"):
        assert not hasattr(kmcpy.simulator, name), name
    assert not hasattr(kmcpy.models.base.RateModel, "from_config")
    import kmcpy.simulator.simulation as simulation_module

    for name in ("RandomOccupation", "register_state_builder"):
        assert not hasattr(simulation_module, name), name
    for old_module in ("kmcpy.simulator.kmc", "kmcpy.simulator.config"):
        with pytest.raises(ModuleNotFoundError):
            importlib.import_module(old_module)


def test_names_removed_in_0_4_are_gone():
    import importlib

    import kmcpy
    import kmcpy.event
    import kmcpy.structure
    import kmcpy.models.basis

    for module, name in (
        (kmcpy, "Configuration"),
        (kmcpy, "UNIT_CONVENTIONS"),
        (kmcpy.event, "HopStateLookup"),
        (kmcpy.structure, "enumerate_local_environments"),
        (kmcpy.models.basis, "Occupation"),
    ):
        assert not hasattr(module, name), name
    for old_module in ("kmcpy.api", "kmcpy.simulation", "kmcpy.io.neb.data"):
        with pytest.raises(ModuleNotFoundError):
            importlib.import_module(old_module)

def test_units_lookup():
    from kmcpy.units import unit_for

    assert unit_for("conductivity") == "mS/cm"
