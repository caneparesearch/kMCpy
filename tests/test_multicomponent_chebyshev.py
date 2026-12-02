from pathlib import Path
import warnings

import numpy as np
import pytest
from pymatgen.core import Lattice, Structure

from kmcpy.models.lce_barrier_model import LCEBarrierModel

from kmcpy.models.local_cluster_expansion import LocalClusterExpansion
from kmcpy.models.basis import ChebyshevBasis
from kmcpy.structure.lattice_structure import LatticeStructure
from kmcpy.structure.local_lattice_structure import LocalLatticeStructure
from kmcpy.structure import LocalEnvironmentEnumerator
from kmcpy.io.neb import match_neb_entry


def test_chebyshev_basis_uses_q_minus_one_functions_for_multicomponent_sites():
    basis = ChebyshevBasis(max_states=4)

    assert basis.uses_state_indices
    assert basis.valid_values == {0, 1, 2, 3}
    assert basis.num_site_basis_functions(4) == 3
    a, b = 3 / np.sqrt(5), 1 / np.sqrt(5)
    np.testing.assert_allclose(
        basis.site_basis_values(4),
        np.array(
            [
                [-a, 1.0, -b],
                [-b, -1.0, a],
                [b, -1.0, -a],
                [a, 1.0, b],
            ]
        ),
    )
    # Two species: the spin variable -1, +1.
    assert basis.site_basis_values(2).tolist() == [[-1.0], [1.0]]
    # With the constant, orthonormal on the states (mean over the states).
    for n_states in range(2, 7):
        functions = np.hstack([np.ones((n_states, 1)), basis.site_basis_values(n_states)])
        np.testing.assert_allclose(functions.T @ functions / n_states, np.eye(n_states), atol=1e-12)


def test_lattice_structure_maps_multicomponent_species_to_distinct_states():
    lattice = Lattice.cubic(4.0)
    template = Structure(
        lattice,
        ["Al", "Al"],
        [[0, 0, 0], [0.5, 0.5, 0.5]],
    )
    model = LatticeStructure(
        template_structure=template,
        site_mapping={"Al": ["Al", "X", "Mg", "Si"]},
    )
    structure = Structure(
        lattice,
        ["Al", "Mg"],
        [[0, 0, 0], [0.5, 0.5, 0.5]],
    )

    occ = model.get_occ_from_structure(structure)

    assert occ.tolist() == [0, 2]
    assert model.state_index_for_species(0, "Si") == 3
    assert model.species_for_state_index(1, 2).symbol == "Mg"


def test_local_environment_enumeration_allows_more_than_two_species():
    lattice = Lattice.cubic(10.0)
    structure = Structure(
        lattice,
        ["Na", "Si"],
        [[0, 0, 0], [1, 0, 0]],
        coords_are_cartesian=True,
    )
    model = LatticeStructure(
        template_structure=structure,
        site_mapping={"Na": ["Na", "X"], "Si": ["Si", "P", "Ge"]},
    )

    results = LocalEnvironmentEnumerator(model).enumerate(
        center=0,
        cutoff=2.0,
        variable_species=["Si", "P", "Ge"],
        variable_site_indices=[1],
    )

    assert [result.label for result in results] == ["1:Si", "1:P", "1:Ge"]
    assert [result.full_occupation[1] for result in results] == [0, 1, 2]


def test_lce_expands_multicomponent_chebyshev_decorated_features():
    lattice = Lattice.cubic(10.0)
    template = Structure(
        lattice,
        ["Al", "Al"],
        [[0, 0, 0], [1, 0, 0]],
        coords_are_cartesian=True,
    )
    local_lattice = LocalLatticeStructure(
        template_structure=template,
        site_mapping={"Al": ["Al", "X", "Mg"]},
        center=0,
        cutoff=2.0,
        local_site_order={
            "name": "cartesian_x",
            "sort_keys": ["cartesian_x"],
            "exclude_center_site": False,
        },
    )
    model = LocalClusterExpansion.build(local_lattice, cluster_cutoffs={2: 3.0})

    structure = Structure(
        lattice,
        ["Al", "Mg"],
        [[0, 0, 0], [1, 0, 0]],
        coords_are_cartesian=True,
    )
    _, corr = model.cluster_space.get_occ_corr_from_structure(structure)

    # Al = 0 -> (-1.2247, 0.7071), Mg = 2 -> (1.2247, 0.7071). The point orbit
    # has both sites; the pair's (0, 1) and (1, 0) decorations are one
    # feature (the two sites are equivalent), summed over both orderings.
    assert model.cluster_space.basis.uses_state_indices
    assert [meta["basis_indices"] for meta in model.cluster_space.correlation_feature_metadata] == [
        [0], [1], [0, 0], [0, 1], [1, 1],
    ]
    assert len(model.get_orbit_fingerprints()) == 5
    np.testing.assert_allclose(corr, np.array([0.0, np.sqrt(2), -1.5, 0.0, 0.5]), atol=1e-12)

    payload = model.as_dict()
    reloaded = LocalClusterExpansion.from_dict(payload)
    reloaded_corr = np.empty(len(reloaded.cluster_space.cluster_site_indices))
    reloaded.cluster_space.fill_correlations(
        reloaded_corr,
        np.array([0, 2]),
    )
    np.testing.assert_allclose(reloaded_corr, corr)


def _local_symmetries(space):
    """Permutations of the local sites given by rotations that map the environment onto itself."""
    offsets = np.asarray(space.local_env_structure.cart_coords)
    labels = [site.species_string for site in space.local_env_structure]
    hop = None if space.hop_vector is None else np.asarray(space.hop_vector)
    permutations = []
    for rotation in map(np.asarray, space.symmetry_rotations):
        if hop is not None and not np.allclose(rotation @ hop, hop, atol=1e-3):
            continue
        turned = offsets @ rotation.T
        distances = np.linalg.norm(turned[:, None] - offsets[None], axis=-1)
        permutation = distances.argmin(axis=1)
        if distances.min(axis=1).max() < 1e-3 and [labels[j] for j in permutation] == labels:
            permutations.append(permutation)
    return permutations


@pytest.mark.parametrize("environment", [{"site": "Li1", "cutoff": 4.3}, {"hop": ("Li1", "Li1"), "cutoff": 3.1}])
def test_multicomponent_features_do_not_change_under_the_environment_symmetry(environment):
    """Turning a configuration by a symmetry of its environment leaves every feature as it is.

    Before 0.5, a decoration with different functions on equivalent sites
    depended on which site came first, so features changed under these
    operations (and NEB fitting and simulations could see different ones).
    """
    cubic = Structure(Lattice.cubic(3.0), ["Li"], [[0, 0, 0]], site_properties={"label": ["Li1"]})
    lattice = LatticeStructure(cubic, {"Li": ["Li", "Na", "X"]})
    model = LCEBarrierModel.build(lattice, cluster_cutoffs={2: 4.3, 3: 4.3}, **environment).kra_model
    space = model.cluster_space
    symmetries = _local_symmetries(space)
    assert len(symmetries) == (48 if "site" in environment else 8)
    assert any(len(set(meta["basis_indices"])) > 1 for meta in space.correlation_feature_metadata)

    rng = np.random.default_rng(0)
    counts = np.asarray(space.basis_site_state_counts)
    for _ in range(5):
        states = rng.integers(0, counts)
        expected = space.correlations(states)
        for permutation in symmetries:
            turned = np.empty_like(states)
            turned[permutation] = states
            np.testing.assert_allclose(space.correlations(turned), expected, atol=1e-10)


def test_multicomponent_models_built_before_0_5_warn_when_loaded():
    cubic = Structure(Lattice.cubic(3.0), ["Li"], [[0, 0, 0]], site_properties={"label": ["Li1"]})
    model = LCEBarrierModel.build(
        LatticeStructure(cubic, {"Li": ["Li", "Na", "X"]}), site="Li1", cutoff=3.1, cluster_cutoffs={2: 3.1}
    ).kra_model
    payload = model.as_dict()
    assert payload["feature_version"] == 2
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        LocalClusterExpansion.from_dict(payload)

    del payload["feature_version"]
    with pytest.warns(UserWarning, match="built before kMCpy 0.5"):
        LocalClusterExpansion.from_dict(payload)


def test_binary_model_files_from_before_0_5_load_without_a_warning():
    from kmcpy.io.files import load_raw_data

    data = load_raw_data(Path(__file__).parent / "files" / "input" / "lce.json")
    assert "feature_version" not in data
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        LocalClusterExpansion.from_dict(data)


@pytest.mark.parametrize("environment", [{"site": "Li1", "cutoff": 4.3}, {"hop": ("Li1", "Li1"), "cutoff": 3.1}])
def test_neb_fitting_and_simulation_see_the_same_features(environment):
    """An NEB of an event, read as in fitting, gives the features the simulation uses for it."""
    from kmcpy.io.neb.entry import NEBEntry
    from kmcpy.structure import Occupation

    cubic = Structure(Lattice.cubic(3.0), ["Li"], [[0, 0, 0]], site_properties={"label": ["Li1"]})
    lattice = LatticeStructure(cubic, {"Li": ["Li", "Na", "X"]})
    model = LCEBarrierModel.build(lattice, cluster_cutoffs={2: 4.3, 3: 4.3}, **environment)
    space = model.kra_model.cluster_space
    cell = lattice.make_supercell((4, 4, 4), in_place=False)
    events = model.hop_events().generate(cell)
    occupation = Occupation.random(cell, {"Li": 0.4, "Na": 0.3}, seed=2)
    values = np.asarray(occupation.values)
    initial = occupation.as_structure()
    position = {tuple(np.round(site.frac_coords, 6) % 1): index for index, site in enumerate(initial)}
    frac = np.asarray(cell.active_site_order.active_site_frac_coords)

    checked = 0
    for event in events.events:
        start, end = (int(index) for index in event.mobile_site_indices)
        if values[start] != 0 or values[end] != 2:  # a Li hopping into a vacancy
            continue
        atom = position[tuple(np.round(frac[start], 6) % 1)]
        final = initial.copy()
        final.replace(atom, "Li", coords=frac[end], coords_are_cartesian=False)
        entry = NEBEntry(initial, final, [0.0, 0.3, 0.0], name=f"event {start}->{end}")
        states, direction = match_neb_entry(space, entry)
        assert direction == 1
        np.testing.assert_allclose(
            space.correlations(states), space.correlations(values[list(event.local_site_indices)]), atol=1e-10
        )
        checked += 1
    assert checked > 10
