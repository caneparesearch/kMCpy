import numpy as np

from kmcpy.simulator.property import BUILTIN_PROPERTY_UNITS, compute_transport_properties
from kmcpy.units import (
    ANGSTROM_SQUARED_TO_CM_SQUARED,
    BOLTZMANN_CONSTANT_MEV_PER_K,
    CONDUCTIVITY_MS_PER_CM_FACTOR,
    TRANSPORT_PROPERTY_UNITS,
)



def test_compute_transport_properties_values():
    displacement = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    squared_hop_sum = np.array([1.0, 2.0])  # one and two hops of 1 Angstrom

    metrics = compute_transport_properties(
        displacement,
        squared_hop_sum,
        sim_time=2.0,
        dimension=3,
        n_mobile_ion_specie=2,
        volume=10.0,
        mobile_ion_charge=1.0,
        temperature=300.0,
    )

    assert np.isclose(metrics["msd"], 1.0)
    assert np.isclose(
        metrics["jump_diffusivity"],
        (2.0 / 24.0) * ANGSTROM_SQUARED_TO_CM_SQUARED,
    )
    assert np.isclose(
        metrics["tracer_diffusivity"],
        (1.0 / 12.0) * ANGSTROM_SQUARED_TO_CM_SQUARED,
    )
    assert np.isclose(metrics["havens_ratio"], 1.0)
    assert np.isclose(metrics["correlation_factor"], 2.0 / 3.0)

    expected_conductivity = (
        (2.0 / 24.0)
        * ANGSTROM_SQUARED_TO_CM_SQUARED
        * (2.0 / 10.0)
        / (BOLTZMANN_CONSTANT_MEV_PER_K * 300.0)
        * CONDUCTIVITY_MS_PER_CM_FACTOR
    )
    assert np.isclose(metrics["conductivity"], expected_conductivity)



def test_compute_transport_properties_disabled_fields_emit_nan():
    displacement = np.array([[1.0, 0.0, 0.0]])
    metrics = compute_transport_properties(
        displacement,
        np.array([1.0]),
        sim_time=1.0,
        dimension=3,
        n_mobile_ion_specie=1,
        volume=1.0,
        mobile_ion_charge=1.0,
        temperature=300.0,
        enabled={"conductivity": False, "havens_ratio": False},
    )

    assert np.isnan(metrics["conductivity"])
    assert np.isnan(metrics["havens_ratio"])
    assert np.isfinite(metrics["jump_diffusivity"])



def test_correlation_factor_is_nan_before_the_first_hop():
    displacement = np.zeros((2, 3), dtype=float)

    metrics = compute_transport_properties(
        displacement,
        np.zeros(2),
        sim_time=1.0,
        dimension=3,
        n_mobile_ion_specie=2,
        volume=1.0,
        mobile_ion_charge=1.0,
        temperature=300.0,
    )

    assert np.isnan(metrics["correlation_factor"])


def test_builtin_property_units_are_explicit():
    assert BUILTIN_PROPERTY_UNITS == {
        key: TRANSPORT_PROPERTY_UNITS[key]
        for key in (
            "msd",
            "jump_diffusivity",
            "tracer_diffusivity",
            "conductivity",
            "havens_ratio",
            "correlation_factor",
        )
    }
    assert TRANSPORT_PROPERTY_UNITS["jump_diffusivity"] == "cm^2/s"
    assert TRANSPORT_PROPERTY_UNITS["conductivity"] == "mS/cm"


def test_correlation_factor_is_a_ratio_of_sums_over_ions_with_their_own_hop_lengths():
    # Ion 0: two 1 A hops forward (r = 2); ion 1: a 2 A hop and back (r = 0);
    # ion 2 never hopped and adds nothing.
    displacement = np.array([[2.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    squared_hop_sum = np.array([2.0, 8.0, 0.0])

    metrics = compute_transport_properties(
        displacement,
        squared_hop_sum,
        sim_time=1.0,
        dimension=3,
        n_mobile_ion_specie=3,
        volume=1.0,
        mobile_ion_charge=1.0,
        temperature=300.0,
    )

    assert np.isclose(metrics["correlation_factor"], 4.0 / 10.0)
