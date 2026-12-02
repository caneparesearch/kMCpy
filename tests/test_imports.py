import importlib
import pytest

@pytest.mark.parametrize("module_path", [
    "kmcpy.io.cif",
    "kmcpy.structure.sites",
    "kmcpy.structure.neighbors",
    "kmcpy.structure.species",
    "kmcpy.event.hop",
    "kmcpy.models.local_barrier_model",
    "kmcpy.models.lce_kernels",
    "kmcpy.models.external_site_mapping",
    "kmcpy.callables",
    "kmcpy.simulator",  # New simulator module
    "kmcpy.simulator.kmc",
    "kmcpy.event",
    "kmcpy.io",
    "kmcpy.simulator.simulation",
    "kmcpy.cli.main",
    "kmcpy.cli.init",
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
        "__version__", "LatticeStructure", "Simulation", "HopEvents", "LocalBarrierModel",
        "CompositeLCEModel", "NEBEntry", "BaseModel", "register_model",
    }
    assert all(hasattr(kmcpy, name) for name in kmcpy.__all__)
    assert callable(kmcpy.simulator.run) and kmcpy.simulator.KMC.__name__ == "KMC"
    assert kmcpy.simulator.Tracker.__name__ == "Tracker"


def test_names_removed_in_0_4_are_gone():
    import importlib

    import kmcpy
    import kmcpy.event
    import kmcpy.structure
    import kmcpy.structure.basis

    for module, name in (
        (kmcpy, "Configuration"),
        (kmcpy, "UNIT_CONVENTIONS"),
        (kmcpy.event, "HopStateLookup"),
        (kmcpy.structure, "enumerate_local_environments"),
        (kmcpy.structure.basis, "Occupation"),
    ):
        assert not hasattr(module, name), name
    for old_module in ("kmcpy.api", "kmcpy.simulation", "kmcpy.io.neb.data"):
        with pytest.raises(ModuleNotFoundError):
            importlib.import_module(old_module)

def test_simulation_config_classes():
    """Test that configuration classes can be imported and instantiated."""
    from kmcpy.simulator.config import (
        Configuration,
        RuntimeConfig,
        SystemConfig,
    )
    from tests.test_utils import create_nasicon_config, create_temperature_series
    
    runtime_config = RuntimeConfig(
        name="Runtime_Test",
        temperature=300.0,
        attempt_frequency=1e13,
    )
    system_config = SystemConfig(
        structure_file="test.cif",
        event_file="events.json",
    )
    assert runtime_config.name == "Runtime_Test"
    
    simulation_config = Configuration(
        system_config=system_config,
        runtime_config=runtime_config,
        name="KMC_Test",
        temperature=400.0,
        attempt_frequency=1e13,
        equilibration_passes=1000,
        kmc_passes=5000,
    )
    assert simulation_config.equilibration_passes == 1000
    # Test convenience functions exist
    assert callable(create_nasicon_config)
    assert callable(create_temperature_series)

def test_kmc_simulation_config_integration():
    """Test that KMC class has Configuration integration methods."""
    from kmcpy.simulator.kmc import KMC
    
    # Test that new methods exist (updated method names)
    assert hasattr(KMC, 'from_config'), "KMC missing from_config method"
    assert hasattr(KMC, 'run'), "KMC missing run method"
    
    # Test that methods are callable
    assert callable(getattr(KMC, 'from_config'))
    assert callable(getattr(KMC, 'run'))
    
    # Verify that InputSet methods have been removed (no longer supported)
    assert not hasattr(KMC, 'from_inputset'), "KMC should not have from_inputset method (InputSet deprecated)"


def test_units_lookup():
    from kmcpy.units import unit_for

    assert unit_for("conductivity") == "mS/cm"
