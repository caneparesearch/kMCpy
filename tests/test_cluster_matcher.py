import numpy as np
import pytest
from pymatgen.core import Lattice, Structure

from kmcpy.structure.cluster import Cluster, ClusterMatcher, Orbit


def _sites(species, coords):
    lattice = Lattice.cubic(20)
    structure = Structure(
        lattice,
        species,
        coords,
        coords_are_cartesian=True,
    )
    return list(structure)


def _neighbor_info(sites, site_indices):
    return [
        {
            "site": site,
            "image": (0, 0, 0),
            "weight": 1.0,
            "site_index": site_index,
            "local_index": index,
        }
        for index, (site, site_index) in enumerate(zip(sites, site_indices))
    ]


def test_cluster_matcher_returns_reference_order_for_permuted_sites():
    sites = _sites(
        ["Na", "Cl", "Cl"],
        [[0, 0, 0], [1, 0, 0], [0, 2, 0]],
    )
    reference = Cluster.from_sites(sites, site_indices=[10, 20, 30])
    candidate = Cluster.from_sites(
        [sites[2], sites[0], sites[1]],
        site_indices=[30, 10, 20],
    )

    match = ClusterMatcher(reference).match(candidate, require_unique=True)

    assert match.reference_to_candidate == (1, 2, 0)
    assert match.candidate_to_reference == (2, 0, 1)
    assert match.ordered_candidate_indices == (10, 20, 30)
    assert match.is_unique


def test_cluster_matcher_rejects_species_mismatch():
    reference = Cluster(
        species=["Na", "Cl"],
        coords=[[0, 0, 0], [1, 0, 0]],
    )
    candidate = Cluster(
        species=["Na", "Br"],
        coords=[[0, 0, 0], [1, 0, 0]],
    )

    with pytest.raises(ValueError, match="signatures do not match"):
        ClusterMatcher(reference).match(candidate)


def test_cluster_matcher_detects_ambiguous_symmetric_sites():
    reference = Cluster(
        species=["Na", "Na"],
        coords=[[0, 0, 0], [1, 0, 0]],
    )
    candidate = Cluster(
        species=["Na", "Na"],
        coords=[[1, 0, 0], [0, 0, 0]],
    )

    match = ClusterMatcher(reference).match(candidate)
    assert not match.is_unique

    with pytest.raises(ValueError, match="ambiguous"):
        ClusterMatcher(reference).match(candidate, require_unique=True)


def test_cluster_roles_disambiguate_symmetric_sites():
    reference = Cluster(
        species=["Na", "Na"],
        coords=[[0, 0, 0], [1, 0, 0]],
        site_indices=[0, 1],
        roles=["from_site", "to_site"],
    )
    candidate = Cluster(
        species=["Na", "Na"],
        coords=[[1, 0, 0], [0, 0, 0]],
        site_indices=[10, 11],
        roles=["to_site", "from_site"],
    )

    match = ClusterMatcher(reference).match(candidate, require_unique=True)

    assert match.reference_to_candidate == (1, 0)
    assert match.ordered_candidate_indices == (11, 10)
    assert match.is_unique


def test_neighbor_info_can_be_matched_directly():
    sites = _sites(
        ["Na", "Cl", "Cl"],
        [[0, 0, 0], [1, 0, 0], [0, 2, 0]],
    )
    reference_neighbors = _neighbor_info(sites, [10, 20, 30])
    candidate_neighbors = _neighbor_info([sites[2], sites[0], sites[1]], [30, 10, 20])

    match = ClusterMatcher(
        Cluster.from_neighbor_info(reference_neighbors)
    ).match(Cluster.from_neighbor_info(candidate_neighbors))

    matched = [candidate_neighbors[index] for index in match.reference_to_candidate]
    assert [neighbor["site_index"] for neighbor in matched] == [10, 20, 30]


def test_cluster_equivalence_uses_cluster_matcher():
    sites = _sites(
        ["Na", "Cl", "Cl"],
        [[0, 0, 0], [1, 0, 0], [0, 2, 0]],
    )
    cluster = Cluster([0, 1, 2], sites)
    permuted_cluster = Cluster([2, 0, 1], [sites[2], sites[0], sites[1]])

    assert cluster == permuted_cluster


def test_orbit_str_returns_cluster_summary():
    assert str(Orbit()) == "No cluster in this orbit!"

    orbit = Orbit()
    orbit.attach_cluster(
        Cluster.from_sites(
            _sites(["Na", "Cl"], [[0, 0, 0], [1, 0, 0]]),
            site_indices=[3, 7],
        )
    )
    summary = str(orbit)
    assert summary.startswith("Cluster[0]:")
    assert "(3, 7)" in summary


def test_nearest_match_recovers_a_distorted_large_environment():
    rng = np.random.default_rng(0)
    species = ["Na"] * 7 + ["Si"] * 7
    coords = rng.uniform(-4, 4, size=(14, 3))
    reference = Cluster(species=species, coords=coords)
    shuffle = np.concatenate([rng.permutation(7), 7 + rng.permutation(7)])
    distorted = coords[shuffle] + rng.normal(0, 0.03, size=coords.shape)
    candidate = Cluster(species=species, coords=distorted)

    with pytest.raises(ValueError, match="No matching"):
        ClusterMatcher(reference).match(candidate)
    # Trying every permutation would take 7! * 7! (25 million) tries.
    match = ClusterMatcher(reference).match(candidate, find_nearest_if_fail=True)
    assert [int(shuffle[i]) for i in match.reference_to_candidate] == list(range(14))
    assert match.score > 0


def _grid_molecule(seed):
    """A small cubic grid of two species (many clusters of equal shape), slightly shuffled."""
    from pymatgen.core import Molecule

    rng = np.random.default_rng(seed)
    coords = np.array([[x, y, z] for x in range(3) for y in range(3) for z in range(2)], dtype=float) * 2.0
    coords = coords[rng.permutation(len(coords))]
    species = rng.choice(["Na", "Si"], len(coords)).tolist()
    return Molecule(species, coords)


@pytest.mark.unit
@pytest.mark.parametrize("cutoffs", [(4.1, 3.0, 2.9), (2.1, 4.1, 4.1), (3.0, 0, 3.0)])
def test_enumerate_clusters_keeps_combinations_below_their_cutoff(cutoffs):
    from itertools import combinations

    from kmcpy.structure.cluster import enumerate_clusters

    molecule = _grid_molecule(0)
    distances = molecule.distance_matrix
    limits = [np.inf, *cutoffs]
    expected = [
        indices
        for size in (1, 2, 3, 4)
        for indices in combinations(range(len(molecule)), size)
        if max((distances[i, j] for i, j in combinations(indices, 2)), default=0.0) < limits[size - 1]
    ]
    clusters = enumerate_clusters(molecule, cutoffs)
    assert [cluster.site_indices for cluster in clusters] == expected
    for cluster in clusters[-5:]:
        reference = Cluster(cluster.site_indices, [molecule[i] for i in cluster.site_indices])
        np.testing.assert_array_equal(cluster.distance_matrix, reference.distance_matrix)


@pytest.mark.unit
def test_orbits_by_shape_groups_like_a_plain_scan():
    from kmcpy.structure.cluster import enumerate_clusters, orbits_by_shape

    clusters = enumerate_clusters(_grid_molecule(1), (4.1, 3.0, 2.9))
    representatives, groups = [], []
    for cluster in clusters:
        if cluster in representatives:
            groups[representatives.index(cluster)].append(cluster.site_indices)
        else:
            representatives.append(cluster)
            groups.append([cluster.site_indices])
    orbits = orbits_by_shape(clusters)
    assert [[c.site_indices for c in orbit.clusters] for orbit in orbits] == groups
    assert len(groups) < len(clusters) / 3
